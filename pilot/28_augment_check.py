"""증강 확인 — ① 귀로 듣는 비교 소리, ② 지름길 단서가 실제로 지워지는지 숫자로 (numpy·scipy 만, VM 가능)
  python pilot/28_augment_check.py
① data/stats/aug_demo/<출처>_<문장>.wav : 원본 → 단계별 하나씩 → 전체 증강 2회 를 0.6초 무음으로 이어 붙임
② S1 dev(진짜 280 + 생성기별 약 93) 에서 증강 전/후 단서 AUC (진짜 대비, 0.5 = 구분 안 됨)
   digital_frac : 문장 안 쉼 중 디지털 무음 비율 (18 과 같은 정의)
   pause_floor  : 쉼 구간 에너지 − 발화 에너지 (dB)
   edge76       : 7.6~8kHz − 1~4kHz (dB, 10 과 같은 정의)
   증강 후 AUC 가 0.5 쪽으로 가면 그 단서가 지름길로 쓰이기 어려워진 것
"""
import csv
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, welch
from scipy.stats import rankdata

import augment as A

ROOT = Path(__file__).resolve().parents[1]; SR = 16000
GENS = ["melo", "gptsovits", "xtts"]
STAGES = list(A.PROBS)
rows = [r for r in csv.DictReader(open(ROOT / "pilot/s1_real.csv", encoding="utf-8")) if r["subset"] == "s1_dev"]

def load(p): _, x = wavfile.read(p); return x.astype(np.float64) / 32768
def real_p(r): return ROOT / "data/proc/s1/real_dev" / (Path(r["file"]).stem + ".wav")
def fake_p(r): return ROOT / "data/proc/gen" / r["gen"] / "s1_dev" / (Path(r["file"]).stem + ".wav")
def auc(f, r):
    f, r = np.asarray(f, float), np.asarray(r, float); f, r = f[~np.isnan(f)], r[~np.isnan(r)]
    rr = rankdata(np.r_[f, r]); return (rr[:len(f)].sum() - len(f) * (len(f) + 1) / 2) / (len(f) * len(r))

def runs(m):
    m = np.r_[False, m, False].astype(int); d = np.diff(m); return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))

def cues(x):
    _, _, Z = stft(x, SR, nperseg=320, noverlap=160, nfft=512)
    e = 10 * np.log10((np.abs(Z) ** 2).sum(0) + 1e-12); loud = e > e.max() - 35; S = np.median(e[loud])
    idx = np.flatnonzero(loud); a, b = idx[0], idx[-1] + 1
    pauses = [(s + a, t + a) for s, t in runs(~loud[a:b]) if t - s >= 15]
    f, P = welch(x, SR, nperseg=1024)
    edge = 10 * np.log10(P[(f >= 7600) & (f <= 8000)].mean() / P[(f >= 1000) & (f <= 4000)].mean())
    if not pauses: return {"digital_frac": np.nan, "pause_floor": np.nan, "edge76": edge}
    return {"digital_frac": np.mean([np.median(e[s:t]) < S - 60 for s, t in pauses]),
            "pause_floor": float(np.median(np.concatenate([e[s:t] for s, t in pauses])) - S), "edge76": edge}

# ① 청취용
out = ROOT / "data/stats/aug_demo"; out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0); gap = np.zeros(int(0.6 * SR))
picks = [("real", r) for r in rng.choice(rows, 2, replace=False)] + \
        [(g, r) for g in GENS for r in rng.choice([r for r in rows if r["gen"] == g], 1, replace=False)]
for src, r in picks:
    x = load(real_p(r) if src == "real" else fake_p(r)); aug = A.Augmenter(seed=1)
    parts = [A.Augmenter(0).level(x)] + [aug.only(s, x) for s in STAGES] + [aug(x), aug(x)]
    y = np.concatenate([np.r_[p, gap] for p in parts])
    wavfile.write(out / f"{src}_{Path(r['file']).stem}.wav", SR, (np.clip(y, -1, 1) * 32767).astype("<i2"))
print("① 청취용 ->", out, "| 순서: 원본, " + ", ".join(STAGES) + ", 전체 증강 2회 (A.FFMPEG =", A.FFMPEG, ")")

# ② 단서 AUC 전/후
K = ["digital_frac", "pause_floor", "edge76"]; aug = A.Augmenter(seed=2)
res = {}
for src in ["real"] + GENS:
    R = rows if src == "real" else [r for r in rows if r["gen"] == src]
    for r in R:
        x = load(real_p(r) if src == "real" else fake_p(r))
        for tag, y in [("전", x), ("후", aug(x).astype(np.float64))]:
            for k, v in cues(y).items(): res.setdefault((src, tag, k), []).append(v)
print("\n② 단서 AUC (진짜 대비) 증강 전 → 후   [중앙값 전 → 후]")
for g in GENS:
    print(f"{g:10}" + "  ".join(f"{k} {auc(res[(g,'전',k)], res[('real','전',k)]):.2f}→{auc(res[(g,'후',k)], res[('real','후',k)]):.2f}"
                                  f" [{np.nanmedian(res[(g,'전',k)]):.2f}→{np.nanmedian(res[(g,'후',k)]):.2f}]" for k in K))
print(f"{'real':10}" + "  ".join(f"{k} [{np.nanmedian(res[('real','전',k)]):.2f}→{np.nanmedian(res[('real','후',k)]):.2f}]" for k in K))
