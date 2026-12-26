"""스피커 재생(replay) 실험용 음원 — 같은 문장 ID로 진짜·XTTS·Qwen3 를 이어 붙인다.

    python tests/make_replay_set.py          → data/replay_set/{real,xtts,qwen3}.wav (각 ~70초)

세 파일 모두 같은 문장, 같은 음량(-26 dBFS)이라 차이는 '생성 여부'뿐이다.
real = 진짜 음성을 스피커로 튼 대조군(재녹음 자체가 오탐을 만드는지 확인).
"""
import os, wave
import numpy as np

SR, TARGET, GAP, MIN_S = 16000, -26.0, 0.4, 70.0
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = {"real": "data/proc/real_eval", "xtts": "data/proc/gen/xtts/eval_clean",
       "qwen3": "data/proc/gen/qwen3/eval_clean"}


def load(p):
    with wave.open(p) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1, p
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


ids = sorted(set.intersection(*[set(os.listdir(os.path.join(ROOT, d))) for d in SRC.values()]))
rng = np.random.default_rng(0)
ids = list(rng.permutation(ids))
out = os.path.join(ROOT, "data", "replay_set"); os.makedirs(out, exist_ok=True)

# 세 생성기 모두 MIN_S 이상이 될 때까지 같은 ID를 추가
chosen, segs = [], {k: [] for k in SRC}
for i in ids:
    for k, d in SRC.items():
        x = load(os.path.join(ROOT, d, i))
        x = x * 10 ** ((TARGET - 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)) / 20)
        segs[k] += [np.clip(x, -1, 1), np.zeros(int(GAP * SR), np.float32)]
    chosen.append(i)
    if min(sum(len(s) for s in v) for v in segs.values()) / SR >= MIN_S:
        break

for k, v in segs.items():
    y = (np.concatenate(v) * 32767).astype(np.int16)
    with wave.open(os.path.join(out, f"{k}.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(y.tobytes())
    print(f"{k:6s} {len(y) / SR:5.1f}s")
with open(os.path.join(out, "ids.txt"), "w") as f:
    f.write("\n".join(chosen))
print(f"문장 {len(chosen)}개 → {out}")
