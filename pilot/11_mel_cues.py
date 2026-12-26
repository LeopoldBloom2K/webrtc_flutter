"""생성기별 강한 단서를 눈으로 확인하는 그림 두 장.
 1) mel_examples.png : 같은 문장(짧은 것 1, 긴 것 1)의 진짜 + 4개 생성기 멜스펙트로그램
    - 문장 선택: 모든 생성기에서 정상(길이비 0.5~2)이면서 hf_edge·floor_db 가 각 생성기 중앙값에 가장 가까운(전형적인) 문장
    - 패널 제목에 그 파일의 hf_edge(7~8k − 1~4k), 잡음 바닥, 1~2k 대역 값
    - 점선: 1k / 2k(Melo 1~2k 부족) · 3.9k(Melo 노치) · 7k(GSV·XTTS 고역 감쇠 시작) · 7.6k(Qwen3·GSV 대역 끝 소실)
 2) ltas_compare.png : 전체 파일 중앙 LTAS(위)와 진짜 대비 차이(아래), eval / long
입력: data/proc/..., data/stats/spectral_cues.csv (10_spectral_cues.py 결과)
출력: data/stats/figs/
"""
import csv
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

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
GENS = ["melo", "gptsovits", "xtts", "qwen3", "cosyvoice3"]
LABEL = {"real": "진짜 (KsponSpeech)", "melo": "MeloTTS", "gptsovits": "GPT-SoVITS", "xtts": "XTTS-v2", "qwen3": "Qwen3-TTS", "cosyvoice3": "CosyVoice3"}
OUT = ROOT / "data/stats/figs"; OUT.mkdir(parents=True, exist_ok=True)

def path(src, s, sub, stem):
    if src == "real":
        return ROOT / "data/proc" / ("real_long" if s == "long" else "real_eval") / f"{stem}.wav"
    return ROOT / "data/proc/gen" / src / sub / f"{stem}.wav"

def load(p):
    _, x = wavfile.read(p); return x.astype(np.float64) / 32768

def mel_fb(n_fft=512, n_mels=80):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700); mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(0, hz2mel(SR / 2), n_mels + 2)); fft_f = np.linspace(0, SR / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(fft_f)))
    for i in range(n_mels):
        l, c, r = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((fft_f - l) / (c - l), (r - fft_f) / (r - c)), 0, None)
    return fb, hz2mel
FB, HZ2MEL = mel_fb()
MEL_TOP = HZ2MEL(SR / 2)

def melspec(x):
    _, t, Z = stft(x, SR, nperseg=400, noverlap=240, nfft=512)
    M = FB @ (np.abs(Z) ** 2) + 1e-12
    return 10 * np.log10(M / M.max()), t

# ---- 문장 선택
rows = list(csv.DictReader(open(ROOT / "data/stats/spectral_cues.csv", encoding="utf-8")))
V = {(r["src"], r["set"], r["stem"]): r for r in rows}
def pick(s):
    med = {(g, k): np.median([float(r[k]) for r in rows if r["src"] == g and r["set"] == s]) for g in GENS for k in ("hf_edge", "floor_db")}
    best = None
    for r in rows:
        if r["src"] != "real" or r["set"] != s: continue
        st, sub = r["stem"], r["subset"]
        xr = len(load(path("real", s, sub, st))) / SR
        if s == "eval" and not 3 <= xr <= 6: continue
        sc, ok = 0, True
        for g in GENS:
            p = path(g, s, sub, st)
            if not p.exists() or not 0.5 < (len(load(p)) / SR) / xr < 2: ok = False; break
            v = V[(g, s, st)]
            sc += abs(float(v["hf_edge"]) - med[(g, "hf_edge")]) / 3 + abs(float(v["floor_db"]) - med[(g, "floor_db")]) / 10
        if ok and (best is None or sc < best[0]): best = (sc, st, sub)
    return best[1], best[2]

picks = {"eval": pick("eval"), "long": pick("long")}
print("선택:", picks)

# ---- 그림 1: 멜스펙트로그램
srcs = ["real"] + GENS
fig, ax = plt.subplots(len(srcs), 2, figsize=(18, 19), gridspec_kw={"width_ratios": [1, 2.6]})
for j, s in enumerate(["eval", "long"]):
    st, sub = picks[s]
    for i, src in enumerate(srcs):
        x = load(path(src, s, sub, st)); S, t = melspec(x)
        a = ax[i, j]
        im = a.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0,
                      extent=[0, len(x) / SR, 0, MEL_TOP])
        for f in (1000, 2000, 3900, 7000):
            a.axhline(HZ2MEL(f), color="cyan", lw=0.7, ls="--", alpha=0.7)
        a.set_yticks([HZ2MEL(f) for f in (0, 500, 1000, 2000, 3900, 7000)]); a.set_yticklabels(["0", "500", "1k", "2k", "3.9k", "7k"], fontsize=7)
        v = V[(src, s, st)]
        a.set_title(f"{LABEL[src]}\n7~8k−1~4k {float(v['hf_edge']):.1f}dB · 잡음 바닥 {float(v['floor_db']):.0f}dB · 1~2k {float(v['band_1_2k']):.1f}dB",
                    fontsize=8, loc="left")
        if i == len(srcs) - 1: a.set_xlabel("초")
        if j == 0: a.set_ylabel("Hz (mel)")
    ax[0, j].annotate(f"{'짧은 문장' if s == 'eval' else '긴 문장'}: {st}", (0, 1.25), xycoords="axes fraction", fontsize=11, weight="bold")
fig.subplots_adjust(hspace=0.55)
fig.colorbar(im, ax=ax, shrink=0.5, label="dB (파일 최대값 기준)")
fig.savefig(OUT / "mel_examples.png", dpi=110, bbox_inches="tight"); plt.close(fig)

# ---- 그림 2: 전체 파일 LTAS
def ltas(x):
    f, _, Z = stft(x, SR, nperseg=400, noverlap=240, nfft=512)
    P = np.abs(Z) ** 2 + 1e-12; e = 10 * np.log10(P.sum(0)); sp = e > e.max() - 35
    L = P[:, sp].mean(1); return f, 10 * np.log10(L / L.sum())
fig, ax = plt.subplots(2, 2, figsize=(16, 9), sharex=True)
colors = {"real": "black", "melo": "#d62728", "gptsovits": "#1f77b4", "xtts": "#2ca02c", "qwen3": "#9467bd", "cosyvoice3": "#ff7f0e"}
for j, s in enumerate(["eval", "long"]):
    stems = [(r["stem"], r["subset"]) for r in rows if r["src"] == "real" and r["set"] == s]
    curves = {}
    for src in srcs:
        Ls = [ltas(load(path(src, s, sub, st)))[1] for st, sub in stems if path(src, s, sub, st).exists()]
        curves[src] = np.median(Ls, 0)
    f = ltas(np.random.randn(SR))[0]
    for src in srcs:
        ax[0, j].plot(f, curves[src], color=colors[src], lw=2 if src == "real" else 1.2, label=LABEL[src])
        if src != "real": ax[1, j].plot(f, curves[src] - curves["real"], color=colors[src], lw=1.4, label=LABEL[src])
    for a in ax[:, j]:
        a.axvspan(1000, 2000, color="orange", alpha=0.12); a.axvspan(3700, 4100, color="red", alpha=0.08); a.axvspan(7000, 7600, color="cyan", alpha=0.12); a.axvspan(7600, 8000, color="blue", alpha=0.12); a.grid(alpha=0.3)
    ax[1, j].axhline(0, color="black", lw=1)
    ax[0, j].set_title(f"{'eval (짧은 문장 200쌍)' if s == 'eval' else 'long (긴 문장 150쌍)'} — 발화 구간 평균 스펙트럼 중앙값")
    ax[1, j].set_title("진짜 대비 차이 (생성기 − 진짜)"); ax[1, j].set_xlabel("Hz")
ax[0, 0].set_ylabel("dB (전체 에너지 대비)"); ax[1, 0].set_ylabel("dB 차이"); ax[0, 0].legend(fontsize=9)
for x0, t in ((1050, "1~2k"), (3720, "3.9k 노치"), (7020, "7~7.6k"), (7620, "7.6~8k")): ax[0, 1].text(x0, ax[0, 1].get_ylim()[1] - 3, t, fontsize=8)
fig.savefig(OUT / "ltas_compare.png", dpi=110, bbox_inches="tight"); plt.close(fig)
print("->", OUT)
