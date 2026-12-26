"""16_aasist_scores.py 결과로 발표용 그림 3장 (한 장에 그래프 하나, 15 와 같은 색·양식)
  13_score_distribution.png : 진짜 vs 생성기별 파일 점수 분포 (eval+long, 1초 청크 점수의 파일 평균)
  14_det_curves.png         : 생성기별 DET 곡선 (파일 단위)
  15_band_occlusion.png     : 대역을 하나씩 지웠을 때 EER 변화 (eval 200쌍, 파일 단위)
"""
import csv, importlib.util
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import norm, gaussian_kde
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pf", ROOT / "pilot/15_presentation_figs.py")
# 15 의 색·양식만 가져온다 (15 를 실행하지 않도록 상단 정의만 복사)
src = (ROOT / "pilot/15_presentation_figs.py").read_text(encoding="utf-8").split("# ---------- 1~3. AASIST")[0]
ns = {"__file__": str(ROOT / "pilot/15_presentation_figs.py")}; exec(src, ns)
GENS, SRCS, LABEL, ROLE, COL, INK, INK2, save, tick = (ns[k] for k in ["GENS", "SRCS", "LABEL", "ROLE", "COL", "INK", "INK2", "save", "tick"])

def eer(y, s):
    y, s = np.asarray(y), np.asarray(s, float); o = np.argsort(-s, kind="mergesort"); y = y[o]
    fpr = np.r_[0, np.cumsum(1 - y) / (1 - y).sum()]; tpr = np.r_[0, np.cumsum(y) / y.sum()]
    i = np.argmin(np.abs((1 - tpr) - fpr)); return float(((1 - tpr[i]) + fpr[i]) / 2)

# ---- 파일 점수 (청크 평균)
acc = defaultdict(list)
for r in csv.DictReader(open(ROOT / "data/stats/aasist_chunk_scores.csv", encoding="utf-8")):
    acc[(r["src"], r["set"], r["stem"])].append(float(r["score"]))
F = {k: np.mean(v) for k, v in acc.items()}
def files(src): return np.array([v for (s, _, _), v in F.items() if s == src])

# 13. 점수 분포
fig, ax = plt.subplots(figsize=(8, 4.5))
allv = np.concatenate([files(s) for s in SRCS]); xs = np.linspace(np.percentile(allv, 0.5), np.percentile(allv, 99.5), 400)
for s in SRCS:
    v = files(s); y = gaussian_kde(v)(xs)
    ax.plot(xs, y, color=COL[s], lw=3 if s == "real" else 2, label=f"{LABEL[s]} (중앙 {np.median(v):.2f})")
    if s == "real": ax.fill_between(xs, y, color=COL[s], alpha=0.15)
ax.set_xlabel("AASIST 점수 (logit 가짜 − logit 진짜, 클수록 가짜로 판정)"); ax.set_ylabel("밀도")
ax.legend(fontsize=9, frameon=False); ax.grid(color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
ax.set_title("공개 AASIST 점수 분포 — 진짜(회색)와 겹칠수록 탐지 어려움")
save(fig, "13_score_distribution.png", "eval 200 + long 150 문장 · 파일 점수 = 1초 raw 청크 점수 평균 · 진짜보다 왼쪽에 있으면 진짜보다 더 진짜로 판정")

# 14. DET
fig, ax = plt.subplots(figsize=(8, 4.5)); real = files("real")
ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
for g in GENS:
    fake = files(g); y = np.r_[np.zeros(len(real)), np.ones(len(fake))]; s = np.r_[real, fake]
    th = np.unique(s); fa = np.array([(real >= t).mean() for t in th]); mi = np.array([(fake < t).mean() for t in th])
    fa, mi = np.clip(fa, 1e-3, 1 - 1e-3), np.clip(mi, 1e-3, 1 - 1e-3)
    ax.plot(norm.ppf(fa), norm.ppf(mi), color=COL[g], lw=2, label=f"{LABEL[g]} ({ROLE[g]}) EER {100*eer(y, s):.1f}%")
ax.plot(norm.ppf([0.005, 0.95]), norm.ppf([0.005, 0.95]), color=INK2, ls=":", lw=1)
ax.set_xticks(norm.ppf(ticks), [f"{100*t:g}" for t in ticks]); ax.set_yticks(norm.ppf(ticks), [f"{100*t:g}" for t in ticks])
ax.set_xlim(norm.ppf(0.005), norm.ppf(0.95)); ax.set_ylim(norm.ppf(0.005), norm.ppf(0.95))
ax.set_xlabel("오탐률 (%) — 진짜를 가짜로"); ax.set_ylabel("미탐률 (%) — 가짜를 놓침")
ax.legend(fontsize=9, frameon=False, loc="lower left"); ax.grid(color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
ax.set_title("DET 곡선 — 왼쪽 아래로 붙을수록 좋은 탐지")
save(fig, "14_det_curves.png", "eval 200 + long 150 문장, 파일 단위 · 축은 정규편차 눈금(ASVspoof 표준) · 점선과 만나는 점 = EER")

# 15. 대역 가림
B = defaultdict(dict)
for r in csv.DictReader(open(ROOT / "data/stats/aasist_band_occlusion.csv", encoding="utf-8")):
    B[r["band"]][(r["src"], r["stem"])] = float(r["score_mean"])
bands = [b for b in B if b != "없음"]
def band_eer(b, g):
    d = B[b]; real = [v for (s, _), v in d.items() if s == "real"]; fake = [v for (s, _), v in d.items() if s == g]
    return eer(np.r_[np.zeros(len(real)), np.ones(len(fake))], np.r_[real, fake])
base = {g: band_eer("없음", g) for g in GENS}
M = np.array([[100 * (band_eer(b, g) - base[g]) for b in bands] for g in GENS])
fig, ax = plt.subplots(figsize=(8, 4.5)); lim = max(5, np.abs(M).max())
im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i,j]:+.0f}", ha="center", va="center", fontsize=9, color=INK if abs(M[i, j]) < lim * 0.6 else "white")
ax.set_xticks(range(len(bands)), [b.replace("-", "~").replace("000", "k").replace("500", "0.5k") for b in bands], fontsize=9)
ax.set_yticks(range(len(GENS)), [f"{LABEL[g]} (기준 {100*base[g]:.0f}%)" for g in GENS], fontsize=10)
ax.set_xlabel("지운 대역 (Hz)"); cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("EER 변화 (%p)")
ax.spines[:].set_visible(False); ax.set_title("대역 가림 시험 — 지웠을 때 EER이 오르면(빨강) 모델이 그 대역에 기댐")
save(fig, "15_band_occlusion.png", "공개 AASIST · eval 200쌍, 파일 단위 · 진짜·가짜 모두 같은 대역을 STFT에서 0으로 지운 뒤 재채점 · 파랑 = 지우면 오히려 쉬워짐")
