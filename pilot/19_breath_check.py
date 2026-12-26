"""18 의 숨소리·쉼 검출이 맞는지 눈으로 확인하는 그림 (같은 긴 문장, 진짜 + 5개 생성기)
초록 상자 = 숨소리 검출, 회색 띠 = 디지털 무음 쉼, 노랑 띠 = 그 외 쉼(배경 잡음)
사용: python pilot/19_breath_check.py [stem]   출력: data/stats/figs/breath_check.png
"""
import sys, importlib.util
from pathlib import Path
import numpy as np
from scipy.signal import stft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for name in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bp", ROOT / "pilot/18_breath_pause.py"); bp = importlib.util.module_from_spec(spec); spec.loader.exec_module(bp)
LABEL = {"real": "진짜", "melo": "MeloTTS", "gptsovits": "GPT-SoVITS", "xtts": "XTTS-v2", "qwen3": "Qwen3-TTS", "cosyvoice3": "CosyVoice3"}
stem = sys.argv[1] if len(sys.argv) > 1 else "KsponSpeech_557885"
srcs = ["real"] + bp.GENS
fig, ax = plt.subplots(len(srcs), 1, figsize=(18, 3.0 * len(srcs)))
for a, src in zip(ax, srcs):
    x = bp.load(bp.path(src, "long", "long", stem)); r = bp.analyse(x)
    f, t, Z = stft(x, bp.SR, nperseg=512, noverlap=432, nfft=1024); D = 10 * np.log10(np.abs(Z) ** 2 + 1e-12); D -= D.max()
    a.pcolormesh(t, f, D, shading="auto", cmap="magma", vmin=-90, vmax=0)
    for s, e in r["_pauses"]:
        a.axvspan(s * 0.01, e * 0.01, ymin=0.96, ymax=1.0, color="#bbbbbb" if (s, e) in r["_digital"] else "#eda100", alpha=0.9)
    for s, e, lv in r["_breaths"]:
        a.add_patch(plt.Rectangle((s * 0.01, 0), (e - s) * 0.01, 7600, fill=False, ec="#1baf7a", lw=2))
    a.set_title(f"{LABEL[src]} | 쉼 {len(r['_pauses'])}개 (디지털 무음 {len(r['_digital'])}) · 숨소리 검출 {len(r['_breaths'])}개", loc="left", fontsize=11)
    a.set_ylabel("Hz"); a.set_ylim(0, 8000)
ax[-1].set_xlabel("초")
fig.suptitle(f"{stem} — 초록 상자 = 숨소리 검출, 위쪽 띠: 회색 = 디지털 무음 쉼, 노랑 = 잡음 있는 쉼", x=0.01, ha="left", fontsize=12)
fig.tight_layout(); out = ROOT / "data/stats/figs/breath_check.png"; fig.savefig(out, dpi=90); print("->", out)
