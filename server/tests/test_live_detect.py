"""통화 중계 경로의 실시간 탐지 검증 — 모델 없이(fake) 배선만 확인한다.

실행:  python3 tests/test_live_detect.py      (server/ 에서)

서버를 VOICEGUARD_DETECT=fake, VOICEGUARD_DUMP_DIR=<임시 폴더> 로 띄운다.
fake 채점기는 발화가 있는 1초 청크마다 LLR +1 을 낸다(무음은 채점하지 않음).

    폰A(caller): 1초 무음 → 6초 음성      폰B(callee): 7초 무음

검사 항목
  1. 중계는 탐지를 켜도 그대로 (양방향 프레임 누락 없음)
  2. A 의 목소리 판정이 B(듣는 쪽)에게만 텍스트로 온다, speaker=caller
  3. 무음 청크는 채점하지 않는다 (첫 1초, B 의 7초 전부)
  4. 판정 순서: 발화 4개까지 analyzing → 5개째부터 ai_suspected, risk_level 은 5개째부터 숫자
  5. 원음 wav 가 VocalCrypt 이전 소리 그대로 저장되고, 청크별 csv 가 남는다
"""
from __future__ import annotations

import asyncio
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import websockets

PORT = 8097
WS = f"ws://127.0.0.1:{PORT}"
SERVER_DIR = Path(__file__).resolve().parent.parent
SR = 16000
FRAME = SR // 10                      # 100ms, 앱과 같음
SILENT_S, VOICE_S = 1.0, 6.0

results: list[tuple[bool, str]] = []


def check(ok: bool, label: str) -> None:
    results.append((ok, label))
    print(f"  {'PASS' if ok else 'FAIL'}  {label}")


def voice(sec: float, f0: float) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    x = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 12))
    return (x * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * t)) / 6).astype(np.float64)


def pcm(a: np.ndarray) -> bytes:
    return (np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()


async def recv_type(ws, want: str, timeout: float = 3.0) -> dict | None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            m = json.loads(await asyncio.wait_for(ws.recv(), end - time.time()))
        except Exception:
            return None
        if m.get("type") == want:
            return m
    return None


async def open_channel(sid: str, role: str):
    ch = await websockets.connect(f"{WS}/audio", max_size=4 * 1024 * 1024)
    await ch.send(json.dumps({"session_id": sid, "role": role, "sample_rate": SR, "target_snr": 22.0}))
    return ch, json.loads(await asyncio.wait_for(ch.recv(), 5.0))


class Phone:
    def __init__(self, ch, src: np.ndarray) -> None:
        self.ch, self.src = ch, src
        self.frames = 0
        self.detects: list[dict] = []

    async def talk(self, t0: float) -> None:
        for i, k in enumerate(range(0, len(self.src) - FRAME + 1, FRAME)):
            await asyncio.sleep(max(0.0, t0 + i * 0.1 - time.perf_counter()))
            await self.ch.send(pcm(self.src[k:k + FRAME]))

    async def listen(self, until: float) -> None:
        while time.perf_counter() < until:
            try:
                m = await asyncio.wait_for(self.ch.recv(), until - time.perf_counter())
            except (asyncio.TimeoutError, Exception):
                break
            if isinstance(m, bytes):
                self.frames += 1
            else:
                msg = json.loads(m)
                if msg.get("type") == "detect":
                    self.detects.append(msg)


async def scenario(dump: Path) -> None:
    print("\n[1] 통화 수립")
    a, b = await websockets.connect(WS), await websockets.connect(WS)
    await asyncio.sleep(0.2)
    await a.send(json.dumps({"type": "call_request"}))
    await recv_type(b, "call_request")
    await b.send(json.dumps({"type": "call_accept"}))
    sa, sb = await recv_type(a, "session_start"), await recv_type(b, "session_start")
    check(sa is not None and sb is not None, "session_start 수신")
    sid = sa["session_id"]
    ch_a, _ = await open_channel(sid, sa["role"])
    ch_b, _ = await open_channel(sid, sb["role"])

    total = SILENT_S + VOICE_S
    src_a = np.concatenate([np.zeros(int(SILENT_S * SR)), voice(VOICE_S, 140.0)])
    src_b = np.zeros(int(total * SR))
    pa, pb = Phone(ch_a, src_a), Phone(ch_b, src_b)
    n_frames = len(src_a) // FRAME
    t0 = time.perf_counter() + 0.05
    until = t0 + total + 8.0                 # 느린 CPU 에서도 마지막 판정이 도착할 여유
    print(f"\n[2] A: 무음 {SILENT_S:.0f}초 + 음성 {VOICE_S:.0f}초 / B: 무음 {total:.0f}초")
    await asyncio.gather(pa.talk(t0), pb.talk(t0), pa.listen(until), pb.listen(until))

    check(pb.frames == n_frames and pa.frames == n_frames,
          f"중계 프레임 누락 없음 (A→B {pb.frames}/{n_frames}, B→A {pa.frames}/{n_frames})")

    print("\n[3] 판정 메시지")
    states = [m["state"] for m in pb.detects]
    print(f"      B 가 받은 판정 {len(pb.detects)}개: {states}")
    print(f"      A 가 받은 판정 {len(pa.detects)}개")
    check(len(pb.detects) == int(VOICE_S), f"B 는 A 의 발화 청크마다 판정을 받음 ({len(pb.detects)}/{int(VOICE_S)})")
    check(all(m["speaker"] == "caller" for m in pb.detects), "판정 대상(speaker)은 caller")
    check(len(pa.detects) == 0, "B 는 무음뿐이라 A 는 판정을 받지 않음 (무음 미채점)")
    check(states[:4] == ["analyzing"] * 4 and all(s == "ai_suspected" for s in states[4:]),
          "발화 4개까지 analyzing, 5개째부터 ai_suspected")
    check(all(m["risk_level"] is None for m in pb.detects[:4])
          and all(isinstance(m["risk_level"], int) for m in pb.detects[4:]),
          "risk_level 은 5개째부터 숫자")
    check([m["chunks"] for m in pb.detects] == list(range(1, len(pb.detects) + 1)), "청크 번호가 빠짐없이 증가")

    await ch_a.close()
    await ch_b.close()
    await asyncio.sleep(1.0)                 # 서버가 파일을 닫을 시간

    print("\n[4] 원음·판정 저장")
    wavs = sorted(dump.glob(f"*_{sid}_caller.wav"))
    csvs = sorted(dump.glob(f"*_{sid}_caller.csv"))
    check(len(wavs) == 1 and len(csvs) == 1, f"caller 원음 wav·csv 생성 ({[p.name for p in wavs + csvs]})")
    if wavs:
        with wave.open(str(wavs[0])) as w:
            raw = np.frombuffer(w.readframes(w.getnframes()), "<i2")
            check(w.getframerate() == SR and len(raw) == n_frames * FRAME,
                  f"wav 길이 = 보낸 샘플 수 ({len(raw)} / {n_frames * FRAME})")
            check(np.array_equal(raw, np.frombuffer(pcm(src_a[: n_frames * FRAME]), "<i2")),
                  "wav 는 VocalCrypt 이전 원음 그대로")
    if csvs:
        rows = list(csv.DictReader(open(csvs[0], encoding="utf-8")))
        voiced = [r["voiced"] == "True" for r in rows]
        print(f"      csv {len(rows)}행, voiced={voiced}")
        check(len(rows) == int(total) and voiced == [False] + [True] * int(VOICE_S),
              "csv 는 1초마다 한 행, 첫 1초는 무음으로 기록")


async def main() -> int:
    dump = Path(tempfile.mkdtemp(prefix="vg_dump_"))
    env = {**os.environ, "VOICEGUARD_DETECT": "fake", "VOICEGUARD_DUMP_DIR": str(dump)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1",
         "--port", str(PORT), "--log-level", "error"],
        cwd=SERVER_DIR, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for _ in range(60):
            try:
                async with websockets.connect(WS) as ws:
                    await ws.close()
                break
            except Exception:
                await asyncio.sleep(0.2)
        else:
            print("서버 기동 실패:", proc.stderr.read().decode()[-800:])
            return 1
        await scenario(dump)
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    passed = sum(1 for ok, _ in results if ok)
    print(f"\n{'=' * 52}\n  {passed}/{len(results)} 통과")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
