"""실행 설정 — 환경변수로만 바꾼다. 기본값은 로컬 개발 기준이다.

로컬에서는 아무것도 설정하지 않아도 지금까지와 똑같이 돈다.
배포에서는 최소한 VOICEGUARD_AUTH_TOKEN 을 설정해야 한다.

  VOICEGUARD_HOST            bind 주소            (기본 0.0.0.0)
  VOICEGUARD_PORT            포트                 (기본 8080)
  VOICEGUARD_AUTH_TOKEN      공유 토큰. 비우면 인증 없음 (로컬 전용)
  VOICEGUARD_ALLOWED_ORIGINS 쉼표 구분 CORS 출처. 기본 없음
  VOICEGUARD_MAX_UPLOAD_MB   업로드 상한          (기본 32)
  VOICEGUARD_MAX_FRAME_MB    오디오 프레임 상한   (기본 4)
  VOICEGUARD_LOG_LEVEL       INFO / WARNING / ...  (기본 INFO)
  VOICEGUARD_THREADS         무거운 연산용 스레드 수 (기본 CPU 수, 최대 8)

통화 중계 경로의 실시간 탐지 (기본은 꺼짐 — 켜지 않으면 지금까지와 같다)
  VOICEGUARD_DETECT          on = 최종 모델(server/models/detector.pth) / fake = 모델 없이 동작 확인 / 비우면 끔
                             fusion = 실험용 (run_test_server.sh 가 사용)
  VOICEGUARD_DETECT_MODELS   fusion 의 체크포인트 폴더 (기본: 레포의 data/models)
  VOICEGUARD_DETECT_DEVICE   auto / mps / cpu  (기본 auto = 맥이면 mps)
  VOICEGUARD_DETECT_THREADS  탐지용 torch CPU 스레드 수 (기본 2, VocalCrypt 와 나눠 쓰기)
  VOICEGUARD_DUMP_DIR        설정하면 VocalCrypt 이전 원음 wav 와 청크별 판정 csv 를 저장
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    host: str = os.environ.get("VOICEGUARD_HOST", "0.0.0.0")
    port: int = _int("VOICEGUARD_PORT", 8080)
    auth_token: str = os.environ.get("VOICEGUARD_AUTH_TOKEN", "")
    allowed_origins: tuple[str, ...] = tuple(
        o.strip() for o in os.environ.get("VOICEGUARD_ALLOWED_ORIGINS", "").split(",")
        if o.strip())
    max_upload_bytes: int = _int("VOICEGUARD_MAX_UPLOAD_MB", 32) * 1024 * 1024
    max_frame_bytes: int = _int("VOICEGUARD_MAX_FRAME_MB", 4) * 1024 * 1024
    log_level: str = os.environ.get("VOICEGUARD_LOG_LEVEL", "INFO").upper()
    threads: int = min(_int("VOICEGUARD_THREADS", os.cpu_count() or 4), 8)
    detect: str = os.environ.get("VOICEGUARD_DETECT", "").strip().lower()
    detect_models: str = os.environ.get("VOICEGUARD_DETECT_MODELS", "")
    detect_device: str = os.environ.get("VOICEGUARD_DETECT_DEVICE", "auto")
    detect_threads: int = _int("VOICEGUARD_DETECT_THREADS", 2)
    dump_dir: str = os.environ.get("VOICEGUARD_DUMP_DIR", "")

    @property
    def auth_enabled(self) -> bool:
        return bool(self.auth_token)


settings = Settings()
