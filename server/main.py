"""VoiceGuard 서버 — 시그널링·세션·VocalCrypt 를 한 프로세스에서 다룬다.

실행:
  pip install -r requirements.txt
  python main.py                 # 0.0.0.0:8080

엔드포인트
  WS   /           시그널링 (기존 8종 프로토콜 + session_start/end)
  WS   /audio      오디오 패킷 채널 (세션에 묶인 PCM16 스트림)
  POST /protect    WAV 한 개를 VocalCrypt 처리 (기존 :8765 계약과 동일)
  POST /detect     청크 채점 + 세션 누적 상태 갱신
  GET  /health     상태

Android 에뮬레이터: ws://10.0.2.2:8080 , http://10.0.2.2:8080
"""
from __future__ import annotations

import logging
import time

import anyio
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import audio
import protect
import signaling
from config import settings
from detect import api as detect_api
from protect import api as protect_api

logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO),
                    format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("main")

app = FastAPI(title="VoiceGuard Server")

if settings.allowed_origins:
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.allowed_origins),
                       allow_methods=["GET", "POST"], allow_headers=["*"])


def _lan_addresses() -> list[str]:
    """이 컴퓨터의 내부망 IPv4 주소들 (앱에 입력할 서버 주소 안내용). 표준 라이브러리만 쓴다."""
    import socket
    found: list[str] = []
    try:  # 기본 경로의 주소: UDP connect 는 패킷을 보내지 않고 출발 주소만 정한다
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    return [ip for i, ip in enumerate(found) if not ip.startswith("127.") and ip not in found[:i]]


def _local_hostname() -> str | None:
    """macOS 의 Bonjour 이름 (<이름>.local). 와이파이가 바뀌어도 같은 이름으로 접속된다."""
    import platform
    import subprocess
    if platform.system() != "Darwin":
        return None
    try:
        name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True,
                              text=True, timeout=2).stdout.strip()
        return f"{name}.local" if name else None
    except Exception:
        return None


@app.on_event("startup")
async def _startup() -> None:
    # /protect, /detect 는 동기 엔드포인트라 anyio 스레드풀에서 돈다.
    # 기본값(40)은 CPU 바운드 작업에 과하다 — CPU 수만큼으로 줄여 경합을 막는다.
    anyio.to_thread.current_default_thread_limiter().total_tokens = settings.threads
    log.info("VoiceGuard 서버 :%d  인증=%s  스레드=%d",
             settings.port, "on" if settings.auth_enabled else "OFF(로컬)",
             settings.threads)
    if not settings.auth_enabled:
        log.warning("VOICEGUARD_AUTH_TOKEN 이 없습니다 — 누구나 접속할 수 있습니다")
    # 통화 경로에 들어가는 알고리즘이 어느 파일의 어느 판인지 기동할 때마다 남긴다.
    src = protect.SOURCE
    log.info("VocalCrypt 원본 연결: %s/%s  (수정 %s)", src.parent.name, src.name,
             time.strftime("%m-%d %H:%M", time.localtime(src.stat().st_mtime)))
    # 통화 중계 경로의 실시간 탐지. 모델을 미리 올려 첫 통화가 기다리지 않게 한다.
    if audio.detection_enabled():
        await anyio.to_thread.run_sync(audio.get_scorer)
    else:
        log.info("실시간 탐지 꺼짐 (VOICEGUARD_DETECT=on 으로 켬)")
    if settings.dump_dir:
        log.info("원음 저장 켜짐: %s", settings.dump_dir)
    # 시연 장소마다 IP 가 바뀌므로, 앱에 입력할 주소를 기동 마지막 줄에 보여 준다.
    ips = _lan_addresses()
    if ips:
        for ip in ips:
            log.info("앱에 입력할 서버 주소 → ws://%s:%d", ip, settings.port)
    else:
        log.warning("내부망 IP 를 찾지 못했습니다 — 와이파이 연결을 확인하세요")
    host = _local_hostname()
    if host:
        log.info("  (같은 와이파이의 iPhone 은 ws://%s:%d 도 가능)", host, settings.port)
app.include_router(signaling.router)
app.include_router(audio.router)
app.include_router(protect_api.router)
app.include_router(detect_api.router)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "peers": len(signaling.manager.peers),
        "sessions": len(signaling.manager.sessions),
        "detect": settings.detect or "off",
    }


if __name__ == "__main__":
    # 워커는 반드시 1개. 세션 상태가 프로세스 메모리에 있어서, 워커가 여러 개면
    # 1번 워커에서 만든 세션을 2번 워커가 모른다(/detect 가 404).
    uvicorn.run(app, host=settings.host, port=settings.port, workers=1,
                log_level="warning", ws_ping_interval=10.0, ws_ping_timeout=10.0)
