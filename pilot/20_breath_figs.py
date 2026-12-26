"""18 결과로 발표용 그림 2장 + 숨소리 검출 확인용 소리 모음
  16_digital_silence_ratio.png : 문장 안 쉼 중 디지털 무음 비율 (long, 파일별)
  17_breath_duration.png       : 검출된 숨소리 길이 (long, 파일별)
  data/stats/breath_clips/<src>.wav : 생성기마다 검출된 숨소리 12개를 앞뒤 0.25초 붙여 0.6초 무음으로 이어 붙임 (귀로 검증용)
"""
import csv
from pathlib import Path
import importlib.util
import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
src15 = (ROOT / "pilot/15_presentation_figs.py").read_text(encoding="utf-8").split("# ---------- 1~3. AASIST")[0]
ns = {"__file__": str(ROOT / "pilot/15_presentation_figs.py")}; exec(src15, ns)
GENS, SRCS, LABEL, COL, INK, INK2, save = (ns[k] for k in ["GENS", "SRCS", "LABEL", "COL", "INK", "INK2", "save"])
spec = importlib.util.spec_from_file_location("bp", ROOT / "pilot/18_breath_pause.py"); bp = importlib.util.module_from_spec(spec); spec.loader.exec_module(bp)

rows = list(csv.DictReader(open(ROOT / "data/stats/breath_pause.csv", encoding="utf-8")))
def col(src, k):
    v = np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows if r["src"] == src and r["set"] == "long"]); return v[~np.isnan(v)]
def auc(f, r):
    rr = rankdata(np.r_[f, r]); return (rr[:len(f)].sum() - len(f) * (len(f) + 1) / 2) / (len(f) * len(r))

def box(k, title, ylab, name, note, pct=False):
    fig, ax = plt.subplots(figsize=(8, 4.5)); data = {s: col(s, k) * (100 if pct else 1) for s in SRCS}
    bp_ = ax.boxplot([data[s] for s in SRCS], widths=0.55, patch_artist=True, showfliers=False,
                     medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for p, s in zip(bp_["boxes"], SRCS): p.set_facecolor(COL[s]); p.set_alpha(0.55 if s != "real" else 0.4); p.set_edgecolor(COL[s])
    ax.axhline(np.median(data["real"]), color=INK2, ls=":", lw=1)
    ax.set_xticks(range(1, len(SRCS) + 1), [LABEL["real"]] + [f"{LABEL[g]}\nAUC {auc(data[g], data['real']):.2f}" for g in GENS], fontsize=10)
    ax.set_ylabel(ylab); ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True); ax.set_title(title)
    save(fig, name, note + " · AUC: 0.5 = 구분 안 됨 · 점선 = 진짜 중앙값")

box("digital_frac", "쉼 중 디지털 무음 비율 — Qwen3·CosyVoice3는 진짜처럼 0%", "디지털 무음 쉼 비율 (%)", "16_digital_silence_ratio.png",
    "긴 문장 150쌍, 파일별 · 쉼 = 문장 안 0.15초 이상 조용한 구간 · 디지털 무음 = 쉼 중앙 에너지가 발화보다 60dB 이상 낮음", pct=True)
box("breath_dur_s", "숨소리 길이 — 생성기의 숨은 짧다", "검출된 숨소리 평균 길이 (초)", "17_breath_duration.png",
    "긴 문장 150쌍, 숨소리가 1개 이상 검출된 파일만 · 숨소리 = 무성·잡음성·말보다 8dB 이상 약함·조용한 구간에 붙은 0.1~0.8초 (규칙 기반 추정)")

# 귀로 검증용 소리 모음
out = ROOT / "data/stats/breath_clips"; out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0); stems = sorted({r["stem"] for r in rows if r["set"] == "long"})
for s in SRCS:
    clips = []
    for st in rng.permutation(stems):
        x = bp.load(bp.path(s, "long", "long", st)); r = bp.analyse(x)
        for b0, b1, _ in r["_breaths"][:1]:
            a, b = max(0, int((b0 * 0.01 - 0.25) * 16000)), min(len(x), int((b1 * 0.01 + 0.25) * 16000))
            clips += [x[a:b], np.zeros(int(0.6 * 16000))]
        if len(clips) >= 24: break
    y = np.concatenate(clips) if clips else np.zeros(16000)
    wavfile.write(out / f"{s}.wav", 16000, (np.clip(y / max(1e-9, np.abs(y).max()) * 0.9, -1, 1) * 32767).astype(np.int16))
    print("->", out / f"{s}.wav", f"{len(clips)//2}개")
