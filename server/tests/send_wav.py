"""wav 파일을 '전화 거는 쪽' 목소리로 /audio 에 흘려 보내고, 듣는 쪽이 받는 판정을 출력한다.

폰 없이 서버 탐지 경로(원음 → 1초 청크 → E5b+E6m → 판정 메시지)를 끝까지 확인하는 도구.
앱과 같은 방식(100ms PCM16 프레임, 실시간 속도)으로 보낸다.

  # 1) 서버를 탐지 켜고 띄운다 (server/ 에서)
  VOICEGUARD_DETECT=fusion VOICEGUARD_DUMP_DIR=../data/live_dump python main.py
  # 2) 다른 터미널에서 (server/ 에서)
  python tests/send_wav.py ../data/proc/real_long/<파일>.wav                    # 진짜
  python tests/send_wav.py ../data/proc/gen/xtts/long/<파일>.wav                # 가짜
  python tests/send_wav.py a.wav b.wav c.wav                                    # 여러 개를 이어서 한 통화로

판정은 발화 5초부터 의심/사람, 15초부터 확정이 나오므로 15초 이상 보내야 확정까지 볼 수 있다.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import wave
from math import gcd

import numpy as np
import websockets
from scipy.signal import resample_poly

SR = 16000
FRAME = SR // 10


def load(path: str) -> np.ndarray:
    with wave.open(path) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise SystemExit(f"{path}: 16bit PCM wav 만 지원 (sampwidth={sw})")
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


async def recv_type(ws, want: str, timeout: float = 5.0) -> dict | None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            m = json.loads(await asyncio.wait_for(ws.recv(), end - time.time()))
        except Exception:
            return None
        if m.get("type") == want:
            return m
    return None


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--server", default="ws://127.0.0.1:8080")
    ap.add_argument("--gap", type=float, default=0.5, help="파일 사이 무음(초)")
    a = ap.parse_args()

    parts = []
    for p in a.wavs:
        parts += [load(p), np.zeros(int(a.gap * SR), np.float32)]
    src = np.concatenate(parts)
    print(f"보낼 음성 {len(src) / SR:.1f}초 ({len(a.wavs)}개 파일)")

    caller, callee = await websockets.connect(a.server), await websockets.connect(a.server)
    await asyncio.sleep(0.2)
    await caller.send(json.dumps({"type": "call_request"}))
    await recv_type(callee, "call_request")
    await callee.send(json.dumps({"type": "call_accept"}))
    s1, s2 = await recv_type(caller, "session_start"), await recv_type(callee, "session_start")
    if not (s1 and s2):
        raise SystemExit("통화 수립 실패 — 서버가 떠 있는지, 다른 클라이언트가 붙어 있지 않은지 확인")
    sid = s1["session_id"]
    hello = lambda role: json.dumps({"session_id": sid, "role": role, "sample_rate": SR, "target_snr": 22.0})
    ch_a = await websockets.connect(a.server + "/audio", max_size=4 << 20)
    await ch_a.send(hello(s1["role"]))
    await recv_type(ch_a, "audio_ready")
    ch_b = await websockets.connect(a.server + "/audio", max_size=4 << 20)
    await ch_b.send(hello(s2["role"]))
    await recv_type(ch_b, "audio_ready")
    print(f"세션 {sid}  보내는 쪽 {s1['role']} → 듣는 쪽 {s2['role']}\n")

    detects: list[dict] = []
    heard = 0

    async def talk():
        t0 = time.perf_counter()
        for i, k in enumerate(range(0, len(src) - FRAME + 1, FRAME)):
            await asyncio.sleep(max(0.0, t0 + i * 0.1 - time.perf_counter()))
            await ch_a.send((np.clip(src[k:k + FRAME], -1, 1) * 32767).astype("<i2").tobytes())

    async def listen(until):
        nonlocal heard
        while time.perf_counter() < until:
            try:
                m = await asyncio.wait_for(ch_b.recv(), until - time.perf_counter())
            except Exception:
                break
            if isinstance(m, bytes):
                heard += 1
                continue
            d = json.loads(m)
            if d.get("type") == "detect":
                detects.append(d)
                print(f"  t={d['t']:5.0f}s  LLR {d['llr']:+6.2f}  최근5 "
                      f"{'-' if d['mean5'] is None else format(d['mean5'], '+.2f'):>6}  "
                      f"→ {d['state']:<13} 위험 {d['risk_level'] if d['risk_level'] is not None else '-':>2}"
                      f"  ({d['chunks']}청크, {d['scorer']})")

    async def drain_caller(until):                 # 보내는 쪽으로 중계되는 무음을 읽어 버린다.
        while time.perf_counter() < until:         # 안 읽으면 수신 큐가 차서 ping 응답이 막히고
            try:                                   # 약 40초 뒤 keepalive timeout 으로 끊긴다.
                await asyncio.wait_for(ch_a.recv(), until - time.perf_counter())
            except Exception:
                break

    async def keep_callee_alive():                 # 듣는 쪽도 무음을 보내야 앱과 같은 상황
        z = bytes(FRAME * 2)
        t0 = time.perf_counter()
        for i in range(int(len(src) / FRAME)):
            await asyncio.sleep(max(0.0, t0 + i * 0.1 - time.perf_counter()))
            await ch_b.send(z)

    until = time.perf_counter() + len(src) / SR + 5.0
    await asyncio.gather(talk(), keep_callee_alive(), listen(until), drain_caller(until))
    for ws in (ch_a, ch_b, caller, callee):
        await ws.close()

    print(f"\n중계 프레임 {heard}개 수신, 판정 {len(detects)}개")
    if detects:
        last = detects[-1]
        llrs = [d["llr"] for d in detects]
        print(f"최종 {last['state']}  위험 {last['risk_level']}  "
              f"LLR 평균 {np.mean(llrs):+.2f}, LLR>0 청크 {np.mean(np.array(llrs) > 0) * 100:.0f}%")
    else:
        print("판정 없음 — 서버를 VOICEGUARD_DETECT=fusion 으로 띄웠는지 확인")


if __name__ == "__main__":
    asyncio.run(main())
