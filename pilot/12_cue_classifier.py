"""단서(손으로 설계한 신호 특징)만으로 진짜/가짜를 가르는 간단한 분류기 — 단서가 '모델로서' 쓸모 있는지 확인.
특징: 10_spectral_cues.py 의 10개 + 좁은 대역 2개(7.6~8k 대역 끝, 3.9k 노치)
분류기: 표준화 + 로지스틱 회귀. 문장(stem) 단위 5-fold → 같은 문장이 학습·평가에 동시에 들어가지 않음.
실험
 A. 생성기별(같은 생성기로 학습·평가)            — 단서가 그 생성기를 얼마나 가르나
 B. 한 생성기 빼고 학습 → 뺀 생성기로 평가       — 처음 보는 생성기에도 통하나
 C. B 에서 단서 일부를 뺀 경우                    — 공격자·통화 경로가 단서를 지우면
     C1 무음 단서 제거(floor_db, sil_flat)        : 쉼에 배경 잡음을 깔면 사라짐
     C2 + 고역·대역 끝 제거(hf_edge, band_6_8k, edge76) : 통화 코덱·저역통과면 사라짐
출력: 표준출력, data/stats/cue_classifier.csv
"""
import csv
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]; SR = 16000
GENS = ["melo", "gptsovits", "xtts", "qwen3", "cosyvoice3"]
TRAIN_GENS = ["melo", "gptsovits", "xtts"]          # 학습용 / 나머지는 검증 전용
rows = list(csv.DictReader(open(ROOT / "data/stats/spectral_cues.csv", encoding="utf-8")))

def path(r):
    if r["src"] == "real":
        return ROOT / "data/proc" / ("real_long" if r["set"] == "long" else "real_eval") / f"{r['stem']}.wav"
    return ROOT / "data/proc/gen" / r["src"] / r["subset"] / f"{r['stem']}.wav"

def narrow(p):
    _, x = wavfile.read(p); x = x / 32768.
    f, _, Z = stft(x, SR, nperseg=400, noverlap=240, nfft=512); P = np.abs(Z) ** 2 + 1e-12
    e = 10 * np.log10(P.sum(0)); L = P[:, e > e.max() - 35].mean(1)
    b = lambda a, c: L[(f >= a) & (f < c)].mean()
    return 10 * np.log10(b(7600, 8000) / b(1000, 4000)), 10 * np.log10(b(3700, 4100) / b(3000, 3500))

for r in rows:
    r["edge76"], r["notch39"] = narrow(path(r))

ALL = ["band_0_1k", "band_1_2k", "band_2_4k", "band_4_6k", "band_6_8k", "tilt", "hf_edge", "floor_db", "sil_flat", "hnr_proxy", "edge76", "notch39"]
SIL = {"floor_db", "sil_flat"}; HF = {"hf_edge", "band_6_8k", "edge76"}
FEATS = {"전체 단서": ALL, "C1 무음 제거": [k for k in ALL if k not in SIL], "C2 무음+고역 제거": [k for k in ALL if k not in SIL | HF]}

stems = sorted({r["stem"] for r in rows}); rng = np.random.default_rng(0); rng.shuffle(stems)
fold = {s: i % 5 for i, s in enumerate(stems)}

def XY(src_list, feats, folds):
    sel = [r for r in rows if r["src"] in src_list and fold[r["stem"]] in folds]
    return np.array([[float(r[k]) for k in feats] for r in sel]), np.array([0 if r["src"] == "real" else 1 for r in sel])

def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s); i = np.argmin(np.abs(1 - tpr - fpr)); return (fpr[i] + 1 - tpr[i]) / 2

def run(train_src, test_src, feats):
    ys, ss = [], []
    for k in range(5):
        Xtr, ytr = XY(["real"] + train_src, feats, {j for j in range(5) if j != k})
        Xte, yte = XY(["real"] + test_src, feats, {k})
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xtr, ytr)
        ys += list(yte); ss += list(m.predict_proba(Xte)[:, 1])
    return roc_auc_score(ys, ss), eer(ys, ss)

out = []
print("파일 단위, 5-fold(문장 분리). AUC / EER\n")
print(f"{'':22}" + "".join(f"{g:>16}" for g in GENS))
for name, feats in FEATS.items():
    a = [run([g], [g], feats) for g in GENS]
    b = [run([h for h in GENS if h != g], [g], feats) for g in GENS]
    print(f"A 같은 생성기 [{name}]".ljust(22) + "".join(f"{x[0]:8.2f}/{x[1]*100:5.1f}%" for x in a))
    print(f"B 처음 보는   [{name}]".ljust(22) + "".join(f"{x[0]:8.2f}/{x[1]*100:5.1f}%" for x in b))
    for g, x, y in zip(GENS, a, b):
        out.append({"features": name, "generator": g, "same_auc": x[0], "same_eer": x[1], "unseen_auc": y[0], "unseen_eer": y[1]})

# D. 실제 분할: 학습 생성기 3종으로 학습 → 검증 전용 생성기에 적용
print("\nD 학습 3종(melo·gptsovits·xtts) → 검증 생성기")
for name, feats in FEATS.items():
    print(f"  [{name}]".ljust(22) + "".join(f"{g:>10} {run(TRAIN_GENS, [g], feats)[0]:.2f}/{run(TRAIN_GENS, [g], feats)[1]*100:4.1f}%" for g in GENS if g not in TRAIN_GENS))

# 전체 단서 모델의 계수 (4개 생성기 모두로 학습)
X, y = XY(["real"] + GENS, ALL, set(range(5)))
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(X, y)
coef = sorted(zip(ALL, m[-1].coef_[0]), key=lambda t: -abs(t[1]))
print("\n전체 단서 모델 가중치(표준화, +면 클수록 가짜):", ", ".join(f"{k} {v:+.2f}" for k, v in coef))
with open(ROOT / "data/stats/cue_classifier.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
