"""귀로 구분이 안 되는 Qwen3 음성을 진짜와 나란히 놓고 '어디가 다른지' 보는 그림.
문장 쌍마다 4행 × 3열
  1행: 선형 주파수 스펙트로그램 0~8kHz (진짜 | Qwen3)  + 평균 스펙트럼 겹쳐 그리기
  2행: 6~8kHz 확대 (진짜 | Qwen3)                       + F0(음높이) 곡선 겹쳐 그리기
멜 스펙트로그램은 고역을 압축하므로 대역 끝(7.6kHz 위) 차이가 안 보인다 → 선형 축 사용.
사용: python pilot/13_qwen3_inspect.py [stem ...]   (기본: 짧은 E04521, 긴 581891)
출력: data/stats/figs/qwen3_inspect.png
"""
import sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]; SR = 16000
sys.path.insert(0, str(ROOT / "server"))
from detect.features import f0_track

def find(stem, gen):
    for sub in ("eval_clean", "eval_other", "long"):
        p = ROOT / "data/proc/gen" / gen / sub / f"{stem}.wav"
        if p.exists():
            real = ROOT / "data/proc" / ("real_long" if sub == "long" else "real_eval") / f"{stem}.wav"
            return real, p
    raise FileNotFoundError(stem)

def load(p):
    _, x = wavfile.read(p); return x.astype(np.float64) / 32768

def spec(x):
    f, t, Z = stft(x, SR, nperseg=512, noverlap=512 - 80, nfft=1024)
    P = np.abs(Z) ** 2 + 1e-12; return f, t, 10 * np.log10(P / P.max()), P

stems = sys.argv[1:] or ["KsponSpeech_E04521", "KsponSpeech_581891"]
GEN = "qwen3"
fig = plt.figure(figsize=(20, 7.5 * len(stems)))
gs = fig.add_gridspec(4 * len(stems), 3, width_ratios=[2, 2, 1.3], height_ratios=[3, 1.6, 0.25, 0.4] * len(stems), hspace=0.5, wspace=0.18)
for k, st in enumerate(stems):
    rp, fp = find(st, GEN); xs = {"진짜": load(rp), "Qwen3": load(fp)}
    S = {n: spec(x) for n, x in xs.items()}
    for j, n in enumerate(xs):
        f, t, D, _ = S[n]
        a = fig.add_subplot(gs[4 * k, j]); a.pcolormesh(t, f, D, shading="auto", cmap="magma", vmin=-90, vmax=0)
        a.axhline(7600, color="cyan", ls="--", lw=0.8); a.set_title(f"{st} — {n} (선형 0~8kHz)", fontsize=10, loc="left"); a.set_ylabel("Hz")
        z = fig.add_subplot(gs[4 * k + 1, j]); m = f >= 6000
        z.pcolormesh(t, f[m], D[m], shading="auto", cmap="magma", vmin=-90, vmax=-30)
        z.axhline(7600, color="cyan", ls="--", lw=0.8); z.set_title(f"{n} 6~8kHz 확대 (점선 7.6kHz)", fontsize=9, loc="left"); z.set_xlabel("초")
    # 평균 스펙트럼
    a = fig.add_subplot(gs[4 * k, 2])
    for n, c in (("진짜", "black"), ("Qwen3", "#9467bd")):
        f, _, _, P = S[n]; e = 10 * np.log10(P.sum(0)); L = P[:, e > e.max() - 35].mean(1)
        a.plot(f, 10 * np.log10(L / L.sum()), color=c, lw=1.3, label=n)
    a.axvspan(7600, 8000, color="blue", alpha=0.12); a.set_title("발화 구간 평균 스펙트럼", fontsize=10); a.set_xlabel("Hz"); a.legend(fontsize=9); a.grid(alpha=0.3)
    # F0
    a = fig.add_subplot(gs[4 * k + 1, 2])
    for n, c in (("진짜", "black"), ("Qwen3", "#9467bd")):
        f0 = np.asarray(f0_track(xs[n], SR), float); tt = np.arange(len(f0)) * 0.01
        f0 = np.where(f0 > 0, f0, np.nan); a.plot(tt, f0, ".", ms=2, color=c, label=f"{n} 중앙 {np.nanmedian(f0):.0f}Hz")
    a.set_title("음높이(F0) — 빈칸이 쉼·무성음", fontsize=9); a.set_xlabel("초"); a.set_ylabel("Hz"); a.legend(fontsize=8); a.grid(alpha=0.3)
out = ROOT / "data/stats/figs/qwen3_inspect.png"; out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=100, bbox_inches="tight"); print("->", out)
