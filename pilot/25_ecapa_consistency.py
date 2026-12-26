"""통화 안 화자 일관성 감시 실험 2단계 — 24 의 임베딩으로 분석 + 발표용 그림 3장 (numpy·matplotlib 만 필요, VM 가능)
  python pilot/25_ecapa_consistency.py
질문 세 가지
  ① 일관성: 한 파일 안 구간들이 얼마나 같은 목소리인가 — 생성기가 진짜보다 '너무 일정'한가?
  ② 복제 충실도: 복제 음성(같은 문장, 진짜 음성을 참조로 생성)이 원래 화자와 얼마나 같다고 나오나 — ECAPA 가 속는가?
  ③ 목소리 바뀜 탐지: 앞 절반 진짜 + 뒤 절반 (다른 사람 / 같은 사람 복제) 을 이어 붙였을 때 바뀐 지점을 잡는가?
변화 점수 cp = max_k [1 − cos(앞 k구간 평균, 뒤 구간 평균)], 양쪽 최소 2구간. 임계값은 '이어 붙이지 않은 진짜' 의 상위 5% (오경보 5%)
이어 붙이기는 임베딩 수준에서 한다 (경계를 걸친 창이 없어 실제보다 약간 쉬움)
출력: data/stats/ecapa_consistency.csv, 그림 18~20 (data/stats/figs/presentation/)
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
src15 = (ROOT / "pilot/15_presentation_figs.py").read_text(encoding="utf-8").split("# ---------- 1~3. AASIST")[0]
ns = {"__file__": str(ROOT / "pilot/15_presentation_figs.py")}; exec(src15, ns)
GENS, SRCS, LABEL, COL, INK, INK2, save = (ns[k] for k in ["GENS", "SRCS", "LABEL", "COL", "INK", "INK2", "save"])

D = np.load(ROOT / "data/stats/ecapa_segments.npz")
def unit(a): return a / np.linalg.norm(a, axis=-1, keepdims=True)
E, S, T = unit(D["seg_emb"]), D["seg_src"], D["seg_stem"]
seqs = {}
for i in range(len(S)): seqs.setdefault((S[i], T[i]), []).append(i)
seqs = {k: E[v] for k, v in seqs.items()}                       # 시간 순서 (24 가 순서대로 저장)
FE = {(s, t): e for s, t, e in zip(D["file_src"], D["file_stem"], unit(D["file_emb"]))}
stems = sorted({t for (s, t) in seqs if s == "real"})

def auc(f, r):
    f, r = np.asarray(f, float), np.asarray(r, float); f, r = f[~np.isnan(f)], r[~np.isnan(r)]
    rr = rankdata(np.r_[f, r]); return (rr[:len(f)].sum() - len(f) * (len(f) + 1) / 2) / (len(f) * len(r))
def cp(X):
    n = len(X)
    if n < 4: return np.nan
    return max(1 - float(unit(X[:k].mean(0)) @ unit(X[k:].mean(0))) for k in range(2, n - 1))
def metrics(X):
    c = unit(X.mean(0)); cc = X @ c; adj = np.sum(X[1:] * X[:-1], 1)
    return {"n_seg": len(X), "cent_mean": cc.mean(), "cent_min": cc.min(), "adj_mean": adj.mean(), "adj_min": adj.min(), "cp": cp(X)}

# ① 파일별 일관성
rows = [{"src": s, "stem": t, **metrics(X)} for (s, t), X in seqs.items() if len(X) >= 4]
with open(ROOT / "data/stats/ecapa_consistency.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def col(src, k): return np.array([r[k] for r in rows if r["src"] == src], float)
K = ["cent_mean", "cent_min", "adj_mean", "adj_min", "cp"]
print("① 파일 안 일관성 · 중앙값 / AUC(진짜 대비, >0.5 = 생성기가 큼 → 더 일정)")
print(f"{'':11}" + "".join(f"{k:>14}" for k in K))
print(f"{'real':11}" + "".join(f"{np.median(col('real', k)):14.3f}" for k in K))
for g in GENS: print(f"{g:11}" + "".join(f"{np.median(col(g, k)):8.3f}/{auc(col(g, k), col('real', k)):.2f}" for k in K))

# ② 복제 충실도 (파일 전체 임베딩 cos)
same = np.array([float(unit(seqs[('real', t)][:len(seqs[('real', t)]) // 2].mean(0)) @ unit(seqs[('real', t)][len(seqs[('real', t)]) // 2:].mean(0)))
                 for t in stems if len(seqs[("real", t)]) >= 4])
rng = np.random.default_rng(0); perm = rng.permutation(len(stems))
diff = np.array([float(FE[("real", stems[i])] @ FE[("real", stems[j])]) for i, j in zip(range(len(stems)), perm) if i != j])
clone = {g: np.array([float(FE[("real", t)] @ FE[(g, t)]) for t in stems if (g, t) in FE]) for g in GENS}
print("\n② 원래 화자와의 cos (클수록 같은 사람으로 판단)")
print(f"  같은 사람(진짜 앞/뒤 절반) 중앙값 {np.median(same):.3f} · 다른 사람(진짜 A vs B) {np.median(diff):.3f}")
# 같은/다른 사람을 가르는 임계값: 두 분포의 EER 지점
cands = np.sort(np.r_[same, diff]); thr = min(cands, key=lambda c: abs((same < c).mean() - (diff >= c).mean()))
print(f"  같은/다른 사람 EER 임계값 cos {thr:.3f} (오거부 {(same < thr).mean():.1%}, 오수락 {(diff >= thr).mean():.1%})")
for g in GENS: print(f"  {g:11} 중앙값 {np.median(clone[g]):.3f} · 같은 사람으로 통과 {(clone[g] >= thr).mean():.0%}")

# ③ 목소리 바뀜 (이어 붙이기)
def half(X, first): n = len(X) // 2; return X[:n] if first else X[n:]
null = np.array([cp(seqs[("real", t)]) for t in stems])
th5 = np.nanpercentile(null, 95)
tests = {"real→다른 사람": [np.r_[half(seqs[("real", stems[i])], True), half(seqs[("real", stems[j])], False)] for i, j in zip(range(len(stems)), perm) if i != j]}
for g in GENS: tests[f"real→{g}"] = [np.r_[half(seqs[("real", t)], True), half(seqs[(g, t)], False)] for t in stems if (g, t) in seqs]
for g in GENS: tests[f"{g} 단독"] = [seqs[(g, t)] for t in stems if (g, t) in seqs]
det = {k: np.mean([cp(X) > th5 for X in v]) for k, v in tests.items()}
print(f"\n③ 바뀜 탐지율 (임계값 = 진짜 단독 cp 상위 5% = {th5:.3f})")
for k, v in det.items(): print(f"  {k:22} {v:.0%}")

# ---------- 그림 ----------
def box(data, labels, colors, title, ylab, name, note, hline=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                   medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for p, c in zip(b["boxes"], colors): p.set_facecolor(c); p.set_alpha(0.5); p.set_edgecolor(c)
    if hline is not None: ax.axhline(hline, color=INK2, ls=":", lw=1)
    ax.set_xticks(range(1, len(data) + 1), labels, fontsize=10); ax.set_ylabel(ylab)
    ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True); ax.set_title(title); save(fig, name, note)

box([col(s, "cent_mean") for s in SRCS], [LABEL["real"]] + [f"{LABEL[g]}\nAUC {auc(col(g, 'cent_mean'), col('real', 'cent_mean')):.2f}" for g in GENS],
    [COL[s] for s in SRCS], "한 파일 안 목소리 일관성", "구간 ↔ 파일 평균 목소리 cos (높을수록 일정)", "18_ecapa_consistency.png",
    "긴 문장 150쌍 · ECAPA(VoxCeleb 사전학습, 미세조정·등록 없음) · 3초 창 1.5초 간격 · AUC > 0.5 = 생성기가 진짜보다 일정 · 점선 = 진짜 중앙값",
    hline=np.median(col("real", "cent_mean")))
box([same, diff] + [clone[g] for g in GENS], ["같은 사람\n(진짜 앞/뒤)", "다른 사람\n(진짜 A/B)"] + [f"{LABEL[g]}\n통과 {(clone[g] >= thr).mean():.0%}" for g in GENS],
    [COL["real"], "#c9c8c2"] + [COL[g] for g in GENS], "복제 음성을 원래 화자로 볼까", "원래 화자와의 cos",
    "19_ecapa_clone_similarity.png", f"긴 문장 150쌍 · 복제 = 같은 진짜 음성을 참조로 생성 · 점선 = 같은/다른 사람 EER 임계값 cos {thr:.2f} · 통과 = 임계값 이상", hline=thr)

fig, ax = plt.subplots(figsize=(11, 4.8)); keys = list(det)
cs = [COL["real"]] + [COL[g] for g in GENS] + [COL[g] for g in GENS]
ax.bar(range(len(keys)), [det[k] * 100 for k in keys], color=cs)
for i, k in enumerate(keys):
    ax.patches[i].set_alpha(0.9 if "단독" not in k else 0.35); ax.text(i, det[k] * 100 + 1.5, f"{det[k]:.0%}", ha="center", fontsize=9, color=INK)
ax.axhline(5, color=INK2, ls=":", lw=1); ax.set_ylim(0, 105)
ax.set_xticks(range(len(keys)), ["진짜→\n다른 사람"] + [f"진짜→\n{LABEL[g]}" for g in GENS] + [f"{LABEL[g]}\n단독" for g in GENS], fontsize=9)
ax.set_ylabel("목소리 바뀜으로 판단한 비율 (%)"); ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
ax.set_title("통화 중 목소리 바뀜 탐지 (오경보 5% 기준)")
save(fig, "20_ecapa_switch_detection.png", "앞 절반 진짜 + 뒤 절반 다른 음성을 임베딩 수준에서 이어 붙임 · 임계값 = 진짜 단독 파일 변화 점수 상위 5% (점선) · 연한 막대 = 이어 붙이지 않은 생성 음성")
