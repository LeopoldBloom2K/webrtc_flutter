"""파일럿 3단계 — 진짜 음성에 전처리 적용 + 전후 지표 비교.

그룹
  eval : pilot/pilot_eval_200.csv (공식 eval, 이미 무음이 잘려 있음)
  raw  : data/raw 에서 같은 기준(태그 없음, 2초 이상)으로 200개 (무음이 남아 있음)
출력: data/proc/real_{eval,raw}/*.wav, data/stats/preprocess_real.csv
"""
import csv, random, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import preprocess as P

TAG = re.compile(r"\b[bnolu]/")
SEED = 20261009


def metrics(x: np.ndarray) -> dict:
    n = len(x) // P.FRAME
    e = 10 * np.log10((x[: n * P.FRAME].reshape(n, P.FRAME) ** 2).mean(1) + 1e-12)
    on = np.where(e > e.max() - 40)[0]
    S = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / P.SR)
    return {"dur_s": len(x) / P.SR,
            "lead_s": on[0] * P.FRAME / P.SR, "trail_s": (n - 1 - on[-1]) * P.FRAME / P.SR,
            "speech_pct": 100 * (e > e.max() - 40).mean(),
            "rms_db": 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12),
            "peak": float(np.abs(x).max()),
            "hf4k_db": 10 * np.log10(S[f >= 4000].sum() / S.sum() + 1e-20)}


def raw_pool(n: int) -> list[Path]:
    cand = []
    for r in csv.DictReader(open("data/stats/kspon_inspect.csv", encoding="utf-8")):
        if not TAG.search(r["text"]) and float(r["dur_s"]) >= 2.0:
            cand.append(Path("data/raw") / r["file"])
    return random.Random(SEED).sample(cand, n)


def main() -> None:
    groups = {
        "eval": [Path("data/eval") / r["subset"] / r["file"]
                 for r in csv.DictReader(open("pilot/pilot_eval_200.csv", encoding="utf-8"))],
        "raw": raw_pool(200),
    }
    rows = []
    for g, paths in groups.items():
        for p in paths:
            x0, sr = P.load(p)
            y, info = P.process(p)
            P.save(y, f"data/proc/real_{g}/{p.stem}.wav")
            b, a = metrics(P.to_16k(x0, sr)), metrics(y)
            rows.append({"group": g, "file": p.name, **info,
                         **{f"before_{k}": v for k, v in b.items()},
                         **{f"after_{k}": v for k, v in a.items()}})
    with open("data/stats/preprocess_real.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files -> data/proc/real_*/, data/stats/preprocess_real.csv")


if __name__ == "__main__":
    main()
