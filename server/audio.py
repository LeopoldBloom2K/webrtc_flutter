"""통화 음성 중계 채널 — 서버가 보호한 음성을 상대방에게 넘긴다.

    폰A 마이크 ─PCM16─▶ /audio(caller) ─VocalCrypt─▶ /audio(callee) ─▶ 폰B 스피커
    폰B 마이크 ─PCM16─▶ /audio(callee) ─VocalCrypt─▶ /audio(caller) ─▶ 폰A 스피커

상대방이 듣는 소리는 언제나 서버에서 보호된 음성이다. 통화 음성은 WebRTC 를
거치지 않는다.

흐름
  1) ws://host:8080/audio 접속
  2) 첫 프레임은 텍스트(JSON) 핸드셰이크
       {"session_id": "...", "role": "caller"|"callee",
        "sample_rate": 16000, "target_snr": 22.0}
     서버는 {"type":"audio_ready", ...} 로 응답한다.
  3) 이후 내가 보내는 바이너리 프레임 = 내 마이크, 16-bit little-endian PCM 모노.
     내가 받는 바이너리 프레임 = **상대방**의 보호된 음성, 같은 형식.
     상대방 채널이 아직 열리지 않았으면 그 사이 프레임은 버린다(연결 직후의 짧은 구간).
  4) (VOICEGUARD_DETECT 를 켰을 때) 서버는 **상대방 목소리**의 판정을 텍스트 프레임으로도 보낸다.
       {"type":"detect", "speaker":"caller", "t":12.0, "state":"ai_suspected",
        "is_ai":false, "risk_level":7, "llr":0.83, "mean5":0.41, "chunks":12, "scorer":"..."}
     발화가 있는 1초 청크마다 한 번. state = analyzing / human / ai_suspected / ai_detected.

주의 (측정으로 확인된 제약)
  - 알고리즘이 청크마다 F0 를 새로 추정하고 피크 정규화를 다시 하므로 청크 경계에서
    노이즈 성분이 불연속이 된다. 100ms 청크에서 경계 점프가 청크 내부의 약 2.4배,
    신호 대비 약 -32dB 이다. 짧을수록 심해진다(20ms 에서 5.5배).
  - 프레임당 처리 시간은 고정비가 대부분이다. 100ms 청크면 RTF 0.12 안팎으로 여유가 있다.
"""
from __future__ import annotations

import asyncio
import contextlib
import csv
import json
import logging
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from scipy.signal import resample_poly

from auth import check_ws
from config import settings
from detect.live import SR as DETECT_SR, LiveTrack
from protect import vocalcrypt_v3_protect
from signaling import end_session, manager

log = logging.getLogger("audio")
router = APIRouter()

ALLOWED_RATES = {8000, 16000, 24000, 48000}
OTHER = {"caller": "callee", "callee": "caller"}

# 세션별로 열려 있는 오디오 채널. session_id -> {role: WebSocket}
_channels: dict[str, dict[str, WebSocket]] = {}

# 이 길이(초)만큼 오디오가 지날 때마다 방향별 레벨을 한 줄 남긴다.
LOG_EVERY_S = 2.0


def _process(pcm: bytes, sr: int, target_snr: float) -> bytes:
    """PCM16 -> VocalCrypt -> PCM16. 이벤트 루프 밖(스레드)에서 실행한다."""
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
    if audio.size == 0:
        return pcm
    out = vocalcrypt_v3_protect(audio, sr, target_snr=target_snr, verbose=False)
    out = np.clip(out, -1.0, 1.0)
    return (out * 32767.0).astype("<i2").tobytes()


def _dbfs(x: float) -> float:
    return 20.0 * np.log10(x) if x > 0.0 else -999.0


class _Window:
    """한 방향의 레벨·처리 시간을 LOG_EVERY_S 동안 모은다.

    입력 peak 와 RMS 를 함께 남기는 이유: 둘의 차이(crest factor)가 3~4dB 면
    목소리가 아니라 연속 톤이 들어오고 있는 것이다(정상 음성은 15dB 이상).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.samples = 0
        self.in_sq = 0.0
        self.in_peak = 0
        self.out_sq = 0.0
        self.proc_ms = 0.0
        self.frames = 0

    def add(self, pcm: bytes, out: bytes, proc_ms: float) -> None:
        a = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
        b = np.frombuffer(out, dtype="<i2").astype(np.float64)
        self.samples += a.size
        self.in_sq += float(np.dot(a, a))
        self.in_peak = max(self.in_peak, int(np.max(np.abs(a))) if a.size else 0)
        self.out_sq += float(np.dot(b, b))
        self.proc_ms += proc_ms
        self.frames += 1

    def line(self) -> str:
        n = max(self.samples, 1)
        rms_in = np.sqrt(self.in_sq / n) / 32768.0
        rms_out = np.sqrt(self.out_sq / n) / 32768.0
        return (f"입력 RMS {_dbfs(rms_in):6.1f} / peak {_dbfs(self.in_peak / 32768.0):5.1f} dBFS  "
                f"출력 RMS {_dbfs(rms_out):6.1f} dBFS  "
                f"처리 {self.proc_ms / max(self.frames, 1):5.1f}ms/프레임")


# ── 실시간 탐지 ────────────────────────────────────────────────────────────
# VOICEGUARD_DETECT 가 비어 있으면 아래는 전부 쓰이지 않고, 중계는 지금까지와 같다.
#
#   받은 프레임 ─▶ (원음) _Tap.feed ─▶ 1초 버퍼 ─▶ 큐 ─▶ 탐지 전용 스레드(모델) ─▶ 듣는 쪽에 텍스트
#              └▶ VocalCrypt ─▶ 상대 (기존 경로, 탐지를 기다리지 않음)
#
# 탐지는 VocalCrypt 를 거치기 전 원음으로 한다. 탐지 스레드는 VocalCrypt 가 쓰는 기본 스레드 풀과
# 따로 둔다(모델 추론이 VocalCrypt 를 밀어내 통화가 끊기지 않게).

_DETECT_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="detect")
_scorer = None
_scorer_lock = threading.Lock()

# 같은 소켓에 중계 음성(바이너리)과 탐지 결과(텍스트)를 서로 다른 태스크가 보내므로 순서를 맞춘다.
_send_locks: dict[int, asyncio.Lock] = {}


def detection_enabled() -> bool:
    return settings.detect in ("on", "fusion", "fake")


def get_scorer():
    """처음 부를 때 모델을 올린다. 서버 기동 시 미리 불러 둔다(main.py)."""
    global _scorer
    with _scorer_lock:
        if _scorer is None:
            from detect.live import make_scorer
            t0 = time.perf_counter()
            _scorer = make_scorer(settings.detect, settings.detect_models,
                                  settings.detect_device, settings.detect_threads)
            log.info("탐지 모델 준비: %s  장치=%s  %.1fs", _scorer.name,
                     getattr(_scorer, "device", "-"), time.perf_counter() - t0)
    return _scorer


async def _send(ws: WebSocket, data) -> None:
    lock = _send_locks.setdefault(id(ws), asyncio.Lock())
    async with lock:
        if isinstance(data, (bytes, bytearray)):
            await ws.send_bytes(data)
        else:
            await ws.send_json(data)


class _Tap:
    """한 화자(role)의 원음을 받아 저장하고, 1초가 찰 때마다 탐지 큐에 넘긴다.

    큐가 밀리면(탐지가 실시간을 못 따라가면) 가장 오래된 청크를 버린다 — 판정이 늦어질 뿐
    통화는 영향받지 않는다. 버린 수는 종료 로그에 남긴다.
    """

    QUEUE_MAX = 3
    CSV_COLS = ["t_s", "voiced", "active", "rms_dbfs", "s_e5b", "s_e6m", "llr", "mean5",
                "state", "risk_level", "ms"]

    def __init__(self, session_id: str, role: str, sr: int, slots: dict) -> None:
        self.session_id, self.role, self.sr, self.slots = session_id, role, sr, slots
        self.detect = detection_enabled()
        self.buf = bytearray()
        self.t_samples = 0
        self.track = LiveTrack() if self.detect else None
        self.scored = self.silent = self.dropped = 0
        self.wav = self.csv_fh = self.csv = None
        if settings.dump_dir:
            d = Path(settings.dump_dir)
            d.mkdir(parents=True, exist_ok=True)
            base = d / f"{time.strftime('%Y%m%d-%H%M%S')}_{session_id}_{role}"
            self.wav = wave.open(str(base.with_suffix(".wav")), "wb")
            self.wav.setnchannels(1)
            self.wav.setsampwidth(2)
            self.wav.setframerate(sr)
            if self.detect:
                self.csv_fh = open(base.with_suffix(".csv"), "w", newline="", encoding="utf-8")
                self.csv = csv.DictWriter(self.csv_fh, fieldnames=self.CSV_COLS)
                self.csv.writeheader()
            log.info("    원음 저장 %s.wav", base)
        self.queue: asyncio.Queue | None = asyncio.Queue(maxsize=self.QUEUE_MAX) if self.detect else None
        self.task = asyncio.create_task(self._worker()) if self.detect else None

    def feed(self, pcm: bytes) -> None:
        """VocalCrypt 를 거치기 전의 프레임. 이벤트 루프에서 부른다 (가벼운 일만)."""
        if self.wav is not None:
            self.wav.writeframes(pcm)
        if not self.detect:
            return
        self.buf += pcm
        need = self.sr * 2                       # 1초, PCM16
        while len(self.buf) >= need:
            chunk = bytes(self.buf[:need])
            del self.buf[:need]
            t = self.t_samples / self.sr
            self.t_samples += self.sr
            if self.queue.full():
                self.queue.get_nowait()
                self.dropped += 1
            self.queue.put_nowait((t, chunk))

    async def _worker(self) -> None:
        loop = asyncio.get_running_loop()
        scorer = await loop.run_in_executor(_DETECT_POOL, get_scorer)
        g = gcd(DETECT_SR, self.sr)
        while True:
            t, chunk = await self.queue.get()
            x = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
            if self.sr != DETECT_SR:
                x = resample_poly(x, DETECT_SR // g, self.sr // g).astype(np.float32)
            try:
                r = await loop.run_in_executor(_DETECT_POOL, scorer.score, x)
            except Exception as e:               # 모델 오류가 통화를 끊지 않게
                log.warning("[!] 탐지 실패 %s/%s t=%.0fs: %s", self.session_id, self.role, t, e)
                continue
            if r["voiced"]:
                self.track.push(r["llr"])
                self.scored += 1
            else:
                self.silent += 1
            row = {"t_s": round(t, 1), **{k: r[k] for k in ("voiced", "active", "rms_dbfs",
                                                              "s_e5b", "s_e6m", "llr", "ms")},
                   "mean5": None if self.track.mean5 is None else round(self.track.mean5, 4),
                   "state": self.track.state, "risk_level": self.track.risk_level}
            if self.csv is not None:
                self.csv.writerow(row)
                self.csv_fh.flush()
            if not r["voiced"]:
                log.debug("    detect %s %s t=%4.0fs 무음 (%.1f dBFS)", self.session_id, self.role,
                          t, r["rms_dbfs"])
                continue
            log.info("    detect %s %s t=%4.0fs  LLR %+6.2f  "
                     "최근5 %s  → %s  위험 %s  (%.0fms)", self.session_id, self.role, t,
                     r["llr"],
                     "-" if row["mean5"] is None else f"{row['mean5']:+.2f}",
                     self.track.state, row["risk_level"], r["ms"])
            # 경고는 이 화자의 목소리를 '듣는' 쪽에 보낸다.
            peer = self.slots.get(OTHER[self.role])
            if peer is not None:
                msg = {"type": "detect", "speaker": self.role, "t": row["t_s"],
                       "state": self.track.state, "is_ai": self.track.is_ai,
                       "risk_level": row["risk_level"], "llr": r["llr"], "mean5": row["mean5"],
                       "chunks": self.scored, "scorer": scorer.name}
                with contextlib.suppress(Exception):
                    await _send(peer, msg)

    async def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.task
        if self.wav is not None:
            self.wav.close()
        if self.csv_fh is not None:
            self.csv_fh.close()
        if self.detect:
            log.info("    detect %s %s 종료  채점 %d / 무음 %d / 밀려서 버림 %d  최종 %s",
                     self.session_id, self.role, self.scored, self.silent, self.dropped,
                     self.track.state)


@router.websocket("/audio")
async def audio_channel(ws: WebSocket) -> None:
    await ws.accept()
    if not await check_ws(ws):
        return
    try:
        hello = json.loads(await ws.receive_text())
    except Exception:
        await ws.close(code=1003, reason="handshake must be JSON")
        return

    session_id = hello.get("session_id")
    sr = int(hello.get("sample_rate", 16000))
    target_snr = float(hello.get("target_snr", 22.0))
    role = hello.get("role")

    if manager.get(session_id) is None:
        await ws.close(code=1008, reason="unknown session_id")
        log.warning("[!] audio: 알 수 없는 session_id=%r", session_id)
        return
    if role not in OTHER:
        await ws.close(code=1003, reason="role must be caller or callee")
        return
    if sr not in ALLOWED_RATES:
        await ws.close(code=1003, reason=f"unsupported sample_rate {sr}")
        return

    # audio_ready 를 먼저 보내고 나서 등록한다. 반대로 하면 상대가 보낸 음성
    # 프레임이 audio_ready 보다 먼저 도착해 클라이언트 핸드셰이크가 꼬일 수 있다.
    await ws.send_json({"type": "audio_ready", "session_id": session_id,
                        "sample_rate": sr, "target_snr": target_snr})
    slots = _channels.setdefault(session_id, {})
    slots[role] = ws
    direction = f"{role}→{OTHER[role]}"
    log.info("[+] audio %s/%s  sr=%d snr=%.1f", session_id, role, sr, target_snr)

    frames = relayed = dropped = 0
    total_samples = 0
    total_ms = 0.0
    win = _Window()
    tap = _Tap(session_id, role, sr, slots) if (detection_enabled() or settings.dump_dir) else None
    try:
        while True:
            pcm = await ws.receive_bytes()
            if len(pcm) > settings.max_frame_bytes:
                await ws.close(code=1009, reason="frame too large")
                return
            if tap is not None:
                tap.feed(pcm)                    # VocalCrypt 이전 원음
            t0 = time.perf_counter()
            out = await asyncio.to_thread(_process, pcm, sr, target_snr)
            ms = (time.perf_counter() - t0) * 1000.0
            total_ms += ms
            frames += 1
            total_samples += len(pcm) // 2

            peer = slots.get(OTHER[role])
            if peer is None:
                dropped += 1
            else:
                try:
                    await _send(peer, out)
                    relayed += 1
                except Exception:            # 상대가 막 끊긴 경우
                    dropped += 1

            win.add(pcm, out, ms)
            if win.samples >= LOG_EVERY_S * sr:
                log.info("    audio %s %s  %s  중계 %d / 버림 %d",
                         session_id, direction, win.line(), relayed, dropped)
                win.reset()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.warning("[!] audio %s/%s: %s", session_id, role, e)
    finally:
        if tap is not None:
            await tap.close()
        _send_locks.pop(id(ws), None)
        if slots.get(role) is ws:
            del slots[role]
        if not slots:
            _channels.pop(session_id, None)
        # 통화 중에 이 음성 채널만 끊긴 경우(앱이 멈추거나 네트워크가 끊김): 세션이 남아 있으면
        # 상대가 계속 '통화 중'에 묶여 다음 전화를 못 받는다(lobby(0)). 세션을 끝내 양쪽을 대기로 돌린다.
        # 정상 종료(hang_up)는 세션이 먼저 끝나 있으므로 여기서는 아무 일도 하지 않는다.
        stale = manager.get(session_id)
        if stale is not None:
            log.warning("[!] audio %s/%s 채널이 통화 중에 끊김 → 세션 종료", session_id, role)
            with contextlib.suppress(Exception):
                await end_session(stale, reason=f"audio_closed_{role}")
        dur = total_samples / sr if sr else 0.0
        rtf = (total_ms / 1000.0 / dur) if dur > 0 else float("nan")
        log.info("[-] audio %s/%s  frames=%d 중계=%d 버림=%d  audio=%.2fs  "
                 "proc=%.0fms  RTF=%.3f",
                 session_id, role, frames, relayed, dropped, dur, total_ms, rtf)
