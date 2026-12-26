"""긴 문장(long 150쌍)으로 진짜 vs 4개 생성기를 다시 비교.
위: 같은 긴 문장 하나 — 선형 스펙트로그램 0~8kHz(왼쪽), 6~8kHz 확대(오른쪽, 앞 10초)
아래(150쌍 전체):
  ① 평균 스펙트럼의 진짜 대비 차이  ② 쉼 길이 분포(문장 내부 쉼 ≥0.15초)  ③ 음높이 중앙값 분포
  ④ 1분당 쉼 횟수 · 발화 비율 표
사용: python pilot/14_long_compare.py [stem]   (기본: 길이가 중앙값에 가까운 문장 자동 선택)
출력: data/stats/figs/long_compare.png, data/stats/long_compare.csv
"""
import sys, csv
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
SRCS = ["real", "melo", "gptsovits", "xtts", "qwen3", "cosyvoice3"]
LABEL = {"real": "진짜", "melo": "MeloTTS", "gptsovits": "GPT-SoVITS", "xtts": "XTTS-v2", "qwen3": "Qwen3-TTS", "cosyvoice3": "CosyVoice3"}
COL = {"real": "black", "melo": "#d62728", "gptsovits": "#1f77b4", "xtts": "#2ca02c", "qwen3": "#9467bd", "cosyvoice3": "#ff7f0e"}

def path(src, st):
    return ROOT / "data/proc/real_long" / f"{st}.wav" if src == "real" else ROOT / "data/proc/gen" / src / "long" / f"{st}.wav"
def load(p):
    _, x = wavfile.read(p); return x.astype(np.float64) / 32768

def analyse(x):
    f, _, Z = stft(x, SR, nperseg=400, noverlap=240, nfft=512); P = np.abs(Z) ** 2 + 1e-12
    e = 10 * np.log10(P.sum(0)); sp = e > e.max() - 35
    L = P[:, sp].mean(1); ltas = 10 * np.log10(L / L.sum())
    # 문장 내부 쉼: 발화 아닌 프레임이 0.15초(15프레임) 이상 이어진 구간
    idx = np.flatnonzero(sp); pauses = []
    if idx.size:
        run = 0
        for v in sp[idx[0]:idx[-1] + 1]:
            if not v: run += 1
            else:
                if run >= 15: pauses.append(run * 0.01)
                run = 0
    f0 = np.asarray(f0_track(x, SR, hop_ms=20.0), float)
    return dict(ltas=ltas, f=f, pauses=pauses, dur=len(x) / SR, speech=sp.mean(), f0=np.nanmedian(f0) if np.isfinite(f0).any() else np.nan)

stems = sorted(p.stem for p in (ROOT / "data/proc/real_long").glob("*.wav") if all(path(s, p.stem).exists() for s in SRCS))
A = {s: {} for s in SRCS}
for i, st in enumerate(stems):
    for s in SRCS:
        A[s][st] = analyse(load(path(s, st)))
    if i % 30 == 0: print("분석", i, "/", len(stems), flush=True)

if len(sys.argv) > 1: ex = sys.argv[1]
else:
    d = np.array([A["real"][s]["dur"] for s in stems]); ex = stems[int(np.argmin(abs(d - np.median(d))))]
print("예시 문장:", ex)

fig = plt.figure(figsize=(20, 30))
gs = fig.add_gridspec(8, 3, height_ratios=[1, 1, 1, 1, 1, 1, 0.15, 1.5], width_ratios=[3, 1.4, 0.05], hspace=0.55, wspace=0.12)
for i, s in enumerate(SRCS):
    x = load(path(s, ex)); f, t, Z = stft(x, SR, nperseg=512, noverlap=432, nfft=1024)
    D = 10 * np.log10(np.abs(Z) ** 2 + 1e-12); D -= D.max()
    a = fig.add_subplot(gs[i, 0]); im = a.pcolormesh(t, f, D, shading="auto", cmap="magma", vmin=-90, vmax=0)
    a.axhline(7600, color="cyan", ls="--", lw=0.7)
    r = A[s][ex]
    a.set_title(f"{LABEL[s]} | 길이 {r['dur']:.1f}s · 쉼 {len(r['pauses'])}회 · 발화 {r['speech']*100:.0f}% · 음높이 {r['f0']:.0f}Hz", fontsize=10, loc="left")
    a.set_ylabel("Hz")
    m = (f >= 6000); tm = t <= 10
    z = fig.add_subplot(gs[i, 1]); z.pcolormesh(t[tm], f[m], D[m][:, tm], shading="auto", cmap="magma", vmin=-90, vmax=-30)
    z.axhline(7600, color="cyan", ls="--", lw=0.7); z.set_title("6~8kHz 확대 (앞 10초)", fontsize=9, loc="left")
    if i == len(SRCS) - 1: a.set_xlabel("초"); z.set_xlabel("초")
fig.colorbar(im, cax=fig.add_subplot(gs[0:6, 2]), label="dB")
fig.text(0.1, 0.9, f"긴 문장 예시: {ex}", fontsize=13, weight="bold")

bot = gs[7, :].subgridspec(1, 3, wspace=0.25)
a = fig.add_subplot(bot[0]); f = A["real"][stems[0]]["f"]
R = np.median([A["real"][s]["ltas"] for s in stems], 0)
for s in SRCS[1:]:
    a.plot(f, np.median([A[s][st]["ltas"] for st in stems], 0) - R, color=COL[s], label=LABEL[s])
a.axhline(0, color="black"); a.axvspan(7600, 8000, color="blue", alpha=0.1); a.axvspan(3700, 4100, color="red", alpha=0.08)
a.set_title(f"① 평균 스펙트럼 − 진짜 ({len(stems)}쌍)"); a.set_xlabel("Hz"); a.set_ylabel("dB"); a.legend(fontsize=8); a.grid(alpha=0.3)
a = fig.add_subplot(bot[1]); bins = np.linspace(0.15, 2.0, 38)
for s in SRCS:
    p = np.concatenate([A[s][st]["pauses"] for st in stems])
    a.hist(np.clip(p, 0, 2.0), bins=bins, histtype="step", lw=2 if s == "real" else 1.3, color=COL[s], label=f"{LABEL[s]} (중앙 {np.median(p):.2f}s)")
a.set_title("② 문장 내부 쉼 길이 분포"); a.set_xlabel("초 (2초 이상은 2초에 합침)"); a.set_ylabel("쉼 개수"); a.legend(fontsize=8); a.grid(alpha=0.3)
a = fig.add_subplot(bot[2])
data = [[A[s][st]["f0"] for st in stems if np.isfinite(A[s][st]["f0"])] for s in SRCS]
bp = a.boxplot(data, tick_labels=[LABEL[s] for s in SRCS], showfliers=False, patch_artist=True)
for b, s in zip(bp["boxes"], SRCS): b.set_facecolor(COL[s]); b.set_alpha(0.35)
a.set_title("③ 문장별 음높이 중앙값"); a.set_ylabel("Hz"); a.grid(alpha=0.3); a.tick_params(axis="x", labelsize=8)

out = ROOT / "data/stats/figs/long_compare.png"; fig.savefig(out, dpi=95, bbox_inches="tight")
rows = []
print(f"\n{'':11}{'쉼/분':>7}{'쉼 중앙(s)':>11}{'1초+ 쉼 비율':>12}{'발화%':>7}{'음높이':>8}{'진짜와 음높이 차(중앙)':>18}")
for s in SRCS:
    p = np.concatenate([A[s][st]["pauses"] for st in stems]); mins = sum(A[s][st]["dur"] for st in stems) / 60
    df0 = np.nanmedian([A[s][st]["f0"] - A["real"][st]["f0"] for st in stems])
    row = dict(src=s, pauses_per_min=len(p) / mins, pause_median_s=np.median(p), long_pause_frac=np.mean(p >= 1.0),
               speech_pct=100 * np.median([A[s][st]["speech"] for st in stems]), f0_med=np.nanmedian([A[s][st]["f0"] for st in stems]), f0_diff_vs_real=df0)
    rows.append(row)
    print(f"{LABEL[s]:11}{row['pauses_per_min']:7.1f}{row['pause_median_s']:11.2f}{row['long_pause_frac']*100:11.0f}%{row['speech_pct']:7.0f}{row['f0_med']:8.0f}{df0:+18.0f}")
with open(ROOT / "data/stats/long_compare.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("->", out)
