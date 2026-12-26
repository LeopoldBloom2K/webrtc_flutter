"""파형 생성 흔적이 '어떻게 생겼는지' 보는 그림 — 같은 긴 문장에서 각 음원의 가장 긴 유성(모음) 구간을 확대
  왼쪽  : 파형 50ms (성대 진동 한 주기 한 주기가 보이는 배율)
  가운데: 좁은 대역 스펙트로그램 0~3kHz, 0.6초 (하모닉 줄과 줄 사이 잡음)
  오른쪽: 음높이(F0) 곡선과 부드러운 곡선 — 둘의 차이가 jitter
사용: python pilot/22_waveform_examples.py [stem]   출력: data/stats/figs/waveform_examples.png
"""
import sys, importlib.util
from pathlib import Path
import numpy as np
from scipy.signal import stft, savgol_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for name in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("wt", ROOT / "pilot/21_waveform_traces.py"); wt = importlib.util.module_from_spec(spec); spec.loader.exec_module(wt)
LABEL = {"real": "진짜", "melo": "MeloTTS", "gptsovits": "GPT-SoVITS", "xtts": "XTTS-v2", "qwen3": "Qwen3-TTS", "cosyvoice3": "CosyVoice3"}
COL = {"real": "#52514e", "melo": "#2a78d6", "gptsovits": "#eb6834", "xtts": "#1baf7a", "qwen3": "#eda100", "cosyvoice3": "#e87ba4"}
stem = sys.argv[1] if len(sys.argv) > 1 else "KsponSpeech_557885"; SR = 16000
srcs = ["real"] + wt.GENS
fig, ax = plt.subplots(len(srcs), 3, figsize=(18, 2.6 * len(srcs)), gridspec_kw={"width_ratios": [1.2, 1.4, 1.4]})
for i, s in enumerate(srcs):
    x = wt.load(wt.path(s, stem)); f0 = np.asarray(wt.f0_track(x, SR), float); r = wt.analyse(x)
    rs = [(a, b) for a, b in wt.runs(np.isfinite(f0)) if b - a >= 7]
    a, b = max(rs, key=lambda q: q[1] - q[0]); mid = (a + b) // 2
    # 파형 50ms
    c = mid * 160; seg = x[c:c + 800]; t = np.arange(len(seg)) / SR * 1000
    ax[i, 0].plot(t, seg / (np.abs(seg).max() + 1e-9), color=COL[s], lw=1)
    ax[i, 0].set_title(f"{LABEL[s]} — 파형 50ms (F0 약 {np.nanmedian(f0[a:b]):.0f}Hz)", loc="left", fontsize=10); ax[i, 0].set_yticks([])
    # 좁은 대역 스펙트로그램 0.6초
    s0 = max(0, mid * 160 - 4800); y = x[s0:s0 + 9600]
    f, tt, Z = stft(y, SR, nperseg=1024, noverlap=1024 - 80, nfft=2048); D = 20 * np.log10(np.abs(Z) + 1e-9); D -= D.max()
    m = f <= 3000; ax[i, 1].pcolormesh(tt, f[m], D[m], shading="auto", cmap="magma", vmin=-70, vmax=0)
    ax[i, 1].set_title(f"하모닉 줄 0~3kHz, 0.6초 · HNR {r['hnr_db']:.1f}dB (파일 중앙)", loc="left", fontsize=10); ax[i, 1].set_ylabel("Hz")
    # F0 미세 흔들림
    ff = f0[a:b]; sm = savgol_filter(ff, 7, 2); tf = np.arange(len(ff)) * 0.01
    ax[i, 2].plot(tf, ff, ".", ms=3, color=COL[s], label="F0 (10ms)"); ax[i, 2].plot(tf, sm, color="black", lw=1, label="부드러운 곡선")
    ax[i, 2].set_title(f"음높이 미세 흔들림 · jitter {r['jitter_cents']:.1f}센트 (파일)", loc="left", fontsize=10); ax[i, 2].set_ylabel("Hz")
    if i == 0: ax[i, 2].legend(fontsize=8, frameon=False)
ax[-1, 0].set_xlabel("ms"); ax[-1, 1].set_xlabel("초"); ax[-1, 2].set_xlabel("초 (가장 긴 유성 구간)")
fig.suptitle(f"{stem} — 각 음원에서 가장 긴 유성(모음) 구간 확대", x=0.01, ha="left", fontsize=12); fig.tight_layout()
out = ROOT / "data/stats/figs/waveform_examples.png"; fig.savefig(out, dpi=95); print("->", out)
