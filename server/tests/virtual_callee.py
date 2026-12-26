"""가상 수신자 — iPhone 한 대만으로 '내 목소리 → 서버 → 탐지'를 측정한다.

맥에서 이 스크립트가 전화를 자동으로 받고 무음만 보낸다. 그래서
  - 상대 폰이 없으니 같은 방 소리 섞임·스피커 재녹음이 생기지 않는다
  - iPhone 스피커로는 무음만 나오니 에코도 없다
  - 탐지 결과(내 목소리 판정)는 이 터미널에 실시간으로 찍힌다

  # 서버를 띄운 뒤 (server/ 에서)
  python tests/virtual_callee.py            # 통화를 계속 받는다. Ctrl+C 로 종료
  python tests/virtual_callee.py --wav a.wav  # 무음 대신 a.wav 를 반복해서 보낸다 (앱 화면에서 상대 판정 확인용)
  # iPhone 앱에서 전화 걸기 → 말하기 → 끊기 → python tests/analyze_dump.py --tag caller=조건이름

주의: 다른 폰 앱은 서버에 붙이지 않는다(먼저 받으면 그쪽과 통화가 된다).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import websockets

SR = 16000
FRAME = SR // 10


async def one_call(server: str, voice: bytes | None = None) -> None:
    sig = await websockets.connect(server)
    print("대기 중 — iPhone 에서 전화를 거세요")
    while True:                                           # call_request 올 때까지
        m = json.loads(await sig.recv())
        if m.get("type") == "call_request":
            break
    await sig.send(json.dumps({"type": "call_accept"}))
    while True:
        m = json.loads(await sig.recv())
        if m.get("type") == "session_start":
            break
    sid, role = m["session_id"], m["role"]
    ch = await websockets.connect(server + "/audio", max_size=4 << 20)
    await ch.send(json.dumps({"session_id": sid, "role": role, "sample_rate": SR, "target_snr": 22.0}))
    while True:
        m = await ch.recv()
        if isinstance(m, str) and json.loads(m).get("type") == "audio_ready":
            break
    print(f"통화 시작  세션 {sid}  (이 쪽={role}, 판정 대상=상대 iPhone)\n")

    done = asyncio.Event()
    heard, detects = 0, []

    async def send_silence():
        z, t0, i = bytes(FRAME * 2), time.perf_counter(), 0
        n = len(voice) // (FRAME * 2) if voice else 0
        while not done.is_set():
            await asyncio.sleep(max(0.0, t0 + i * 0.1 - time.perf_counter()))
            k = i % n if n else 0
            try:
                await ch.send(voice[k * FRAME * 2:(k + 1) * FRAME * 2] if n else z)
            except Exception:
                break
            i += 1

    async def listen_audio():
        nonlocal heard
        try:
            async for m in ch:
                if isinstance(m, bytes):
                    heard += 1
                    continue
                d = json.loads(m)
                if d.get("type") == "detect":
                    detects.append(d)
                    print(f"  t={d['t']:5.0f}s  LLR {d['llr']:+6.2f}  최근5 "
                          f"{'-' if d['mean5'] is None else format(d['mean5'], '+.2f'):>6}  "
                          f"→ {d['state']:<13} 위험 {d['risk_level'] if d['risk_level'] is not None else '-':>2}")
        except Exception:
            pass
        done.set()

    async def watch_signaling():
        try:
            async for m in sig:
                if json.loads(m).get("type") in ("session_end", "hang_up"):
                    break
        except Exception:
            pass
        done.set()

    tasks = [asyncio.create_task(c) for c in (send_silence(), listen_audio(), watch_signaling())]
    await done.wait()
    for t in tasks:
        t.cancel()
    for ws in (ch, sig):
        await ws.close()
    llrs = [d["llr"] for d in detects]
    print(f"\n통화 종료  수신 프레임 {heard}개, 판정 {len(detects)}개", end="")
    if llrs:
        print(f"  최종 {detects[-1]['state']}  LLR 평균 {sum(llrs) / len(llrs):+.2f}  "
              f"LLR>0 {100 * sum(x > 0 for x in llrs) / len(llrs):.0f}%")
    else:
        print()
    print("→ python tests/analyze_dump.py --tag caller=<조건이름>\n")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="ws://127.0.0.1:8080")
    ap.add_argument("--wav", nargs="+", help="무음 대신 보낼 wav (여러 개면 이어서, 끝나면 처음부터 반복)")
    a = ap.parse_args()
    voice = None
    if a.wav:
        import numpy as np
        from send_wav import load
        x = np.concatenate([load(p) for p in a.wav] + [np.zeros(SR // 2, np.float32)])
        voice = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
        print(f"보낼 목소리 {len(x) / SR:.1f}초 반복 ({len(a.wav)}개 파일)")
    while True:
        await one_call(a.server, voice)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
