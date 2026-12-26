"""파일럿 7단계 — 억양·쉼·강세의 '평탄함'을 수치로 (생성기 품질 비교 기준).

F0 추적은 server/detect/features.f0_track 을 그대로 쓴다 (40ms 창, 10ms 간격, 60~400Hz,
정규화 자기상관 0.30 미만은 무성). 행렬 버전을 따로 짰다가 결과가 달라 버림.
사용: python pilot/07_prosody.py <그룹이름> <wav폴더> [<그룹이름> <wav폴더> ...]
출력: data/stats/prosody.csv (그룹별로 이어 씀)
"""
import csv, sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SR = 16000
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from detect.features import f0_track      # 탐지 서버와 같은 F0 추적기


def prosody(x: np.ndarray) -> dict:
    f0 = f0_track(x, SR)
    v = f0[~np.isnan(f0)]
    st = 12 * np.log2(v / np.median(v)) if v.size else np.array([0.0])
    cons = ~np.isnan(f0[1:]) & ~np.isnan(f0[:-1])
    dst = np.abs(np.diff(12 * np.log2(np.where(np.isnan(f0), 1, f0))))[cons]
    n = len(x) // 320
    e = 10 * np.log10((x[: n * 320].reshape(n, 320) ** 2).mean(1) + 1e-12)
    sp = e > e.max() - 40
    runs, c = [], 0
    for s in list(~sp) + [False]:
        if s: c += 1
        elif c: runs.append(c * 0.02); c = 0
    dur = len(x) / SR
    return {"dur_s": dur,
            "f0_med_hz": float(np.median(v)) if v.size else np.nan,
            "f0_range_st": float(np.percentile(st, 95) - np.percentile(st, 5)),   # 억양 폭 (반음)
            "f0_std_st": float(st.std()),
            "f0_move_st": float(np.median(dst)) if dst.size else np.nan,        # 10ms 당 음높이 움직임
            "voiced_pct": 100 * v.size / max(len(f0), 1),
            "pause_per_10s": 10 * sum(r >= 0.15 for r in runs) / dur,          # 0.15초 이상 쉼 횟수
            "max_pause_s": max(runs, default=0.0),
            "energy_std_db": float(e[sp].std())}                                 # 강세(크기) 변화


def main(args: list[str]) -> None:
    out = Path("data/stats/prosody.csv")
    rows = []
    for g, d in zip(args[::2], args[1::2]):
        for w in sorted(Path(d).glob("*.wav")):
            sr, x = wavfile.read(w)
            assert sr == SR
            rows.append({"group": g, "file": w.stem, **prosody(x.astype(np.float64) / 32768)})
        print(g, sum(r["group"] == g for r in rows))
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new: w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1:])
