"""발표용 지표 그림 — 그림 한 장에 그래프 하나.
입력(같은 기준으로 이미 계산된 결과만 사용): data/stats/generator_compare.csv (09), spectral_cues.csv (10),
       pilot/runs/12_cue_classifier.log (12 의 D 실험), long 세트 쉼 길이는 여기서 14 와 같은 규칙으로 계산
출력: data/stats/figs/presentation/NN_*.png (1600x900)
색: 생성기마다 고정(모든 그림 동일), 진짜는 회색. 팔레트는 색약 분리 검증 통과(dataviz validate_palette).
"""
import csv, re
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.titleweight": "bold", "axes.titlesize": 15, "axes.titlelocation": "left", "font.size": 12,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})

ROOT = Path(__file__).resolve().parents[1]; SR = 16000
OUT = ROOT / "data/stats/figs/presentation"; OUT.mkdir(parents=True, exist_ok=True)
GENS = ["melo", "gptsovits", "xtts", "qwen3", "cosyvoice3"]
SRCS = ["real"] + GENS
LABEL = {"real": "진짜", "melo": "MeloTTS", "gptsovits": "GPT-SoVITS", "xtts": "XTTS-v2", "qwen3": "Qwen3-TTS", "cosyvoice3": "CosyVoice3"}
ROLE = {"melo": "학습", "gptsovits": "학습", "xtts": "학습", "qwen3": "검증", "cosyvoice3": "검증"}
COL = {"real": "#8a8984", "melo": "#2a78d6", "gptsovits": "#eb6834", "xtts": "#1baf7a", "qwen3": "#eda100", "cosyvoice3": "#e87ba4"}
INK, INK2 = "#0b0b0b", "#52514e"

def save(fig, name, note):
    fig.canvas.draw()                      # 축 눈금 글자까지 포함한 영역 아래에 주석을 둔다 (겹침 방지)
    bb = fig.axes[0].get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(bb.x0, bb.y0 - 0.02, note, fontsize=9, color=INK2, va="top")
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight"); plt.close(fig); print("->", name)

def tick(g):
    return f"{LABEL[g]}\n({ROLE[g]})" if g in ROLE else LABEL[g]

def auc(f, r):
    rr = rankdata(np.r_[f, r]); return (rr[:len(f)].sum() - len(f) * (len(f) + 1) / 2) / (len(f) * len(r))

# ---------- 1~3. AASIST
G = {r["generator"]: r for r in csv.DictReader(open(ROOT / "data/stats/generator_compare.csv", encoding="utf-8")) if r["mode"] == "전체"}
def bar_eer(key, title, name, sub):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    v = [100 * float(G[g][key]) for g in GENS]
    b = ax.bar(range(len(GENS)), v, width=0.6, color=[COL[g] for g in GENS], edgecolor="#fcfcfb", linewidth=2)
    for i, x in enumerate(v): ax.text(i, x + 1, f"{x:.1f}%", ha="center", va="bottom", color=INK, fontsize=12)
    ax.axhline(50, color=INK2, ls="--", lw=1); ax.text(-0.45, 50.8, "50% = 찍기", ha="left", color=INK2, fontsize=10)
    ax.set_xticks(range(len(GENS)), [tick(g) for g in GENS]); ax.set_ylim(0, 65); ax.set_ylabel("EER (%) — 높을수록 탐지 어려움")
    ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True); ax.set_title(title)
    save(fig, name, sub)

bar_eer("eval_file_eer", "공개 AASIST — 짧은 문장(파일 평균) EER", "01_aasist_eer_eval_file.png",
        "ASVspoof2019 LA 공개 가중치, 학습 없음 · KsponSpeech 같은 문장 200쌍 · 1초 raw 청크 점수의 파일 평균")
bar_eer("long_win20_eer", "공개 AASIST — 긴 문장(20초 판정 창) EER", "02_aasist_eer_long_win20.png",
        "긴 문장 150쌍 · 앞 20초의 1초 청크 점수 평균")

fig, ax = plt.subplots(figsize=(8, 4.5))
for i, g in enumerate(GENS):
    a, b = 100 * float(G[g]["long_chunk1s_eer"]), 100 * float(G[g]["long_win20_eer"])
    ax.plot([i, i], [a, b], color=COL[g], lw=3, solid_capstyle="round")
    ax.scatter([i], [a], s=70, color="#fcfcfb", edgecolor=COL[g], linewidth=2, zorder=3)
    ax.scatter([i], [b], s=70, color=COL[g], edgecolor="#fcfcfb", linewidth=2, zorder=3)
    ax.text(i + 0.12, a, f"{a:.1f}", va="center", fontsize=10, color=INK2); ax.text(i + 0.12, b, f"{b:.1f}  (−{a-b:.0f}%p)", va="center", fontsize=10, color=INK)
ax.set_xticks(range(len(GENS)), [tick(g) for g in GENS]); ax.set_xlim(-0.5, len(GENS) - 0.2); ax.set_ylim(10, 55)
ax.set_ylabel("EER (%)"); ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
ax.set_title("판정 창 효과 — 1초 청크(○) → 20초 창(●)")
save(fig, "03_window_effect.png", "긴 문장 150쌍 · 같은 1초 청크 점수를 20초 동안 평균 · 줄어든 폭이 작을수록 창으로 해결 안 됨")

# ---------- 4~8. 신호 단서 (파일별 분포)
S = list(csv.DictReader(open(ROOT / "data/stats/spectral_cues.csv", encoding="utf-8")))
def cue_box(key, sset, title, ylab, name, note):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = {s: np.array([float(r[key]) for r in S if r["src"] == s and r["set"] == sset]) for s in SRCS}
    bp = ax.boxplot([data[s] for s in SRCS], widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for p, s in zip(bp["boxes"], SRCS): p.set_facecolor(COL[s]); p.set_alpha(0.55 if s != "real" else 0.4); p.set_edgecolor(COL[s])
    ax.axhline(np.median(data["real"]), color=INK2, ls=":", lw=1)
    labels = [LABEL["real"]] + [f"{LABEL[g]}\nAUC {auc(data[g], data['real']):.2f}" for g in GENS]
    ax.set_xticks(range(1, len(SRCS) + 1), labels, fontsize=10); ax.set_ylabel(ylab)
    ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True); ax.set_title(title)
    save(fig, name, note + " · AUC: 0.5 = 구분 안 됨, 0.8 이상·0.2 이하 = 강한 단서 · 점선 = 진짜 중앙값")

cue_box("edge76", "long", "대역 끝 소실 — 7.6~8kHz 에너지 (1~4kHz 대비)", "dB", "04_cue_band_edge.png",
        "긴 문장 150쌍, 파일별 · 16kHz 전처리 음성")
cue_box("hf_edge", "long", "고역 감쇠 — 7~8kHz 에너지 (1~4kHz 대비)", "dB", "05_cue_hf_edge.png", "긴 문장 150쌍, 파일별")
cue_box("notch39", "long", "4kHz 노치 — 3.7~4.1kHz (3.0~3.5kHz 대비)", "dB", "06_cue_notch_4k.png", "긴 문장 150쌍, 파일별")
cue_box("band_1_2k", "long", "1~2kHz 대역 에너지 비율", "dB (전체 대비)", "07_cue_band_1_2k.png", "긴 문장 150쌍, 파일별")
cue_box("floor_db", "long", "쉼 구간 잡음 바닥 — 낮을수록 디지털 무음에 가까움", "dB (발화 대비)", "08_cue_noise_floor.png",
        "긴 문장 150쌍 · 가장 조용한 10% 프레임 − 발화 프레임 중앙")

# ---------- 9~10. 쉼 (14 와 같은 규칙: 발화 = 최대 −35dB, 문장 안 0.15초 이상)
def pauses(p):
    _, x = wavfile.read(p); x = x / 32768.
    _, _, Z = stft(x, SR, nperseg=400, noverlap=240, nfft=512)
    e = 10 * np.log10((np.abs(Z) ** 2).sum(0) + 1e-12); sp = e > e.max() - 35; idx = np.flatnonzero(sp); out, run = [], 0
    for v in sp[idx[0]:idx[-1] + 1]:
        if not v: run += 1
        else:
            if run >= 15: out.append(run * 0.01)
            run = 0
    return out
stems = sorted(p.stem for p in (ROOT / "data/proc/real_long").glob("*.wav"))
PZ = {}
for s in SRCS:
    PZ[s] = np.concatenate([pauses(ROOT / "data/proc/real_long" / f"{st}.wav" if s == "real" else ROOT / "data/proc/gen" / s / "long" / f"{st}.wav") for st in stems])

fig, ax = plt.subplots(figsize=(8, 4.5)); bins = np.linspace(0.15, 2.0, 38); c = (bins[1:] + bins[:-1]) / 2
for s in SRCS:
    h, _ = np.histogram(np.clip(PZ[s], 0, 1.99), bins=bins); h = h / h.sum() * 100
    ax.plot(c, h, color=COL[s], lw=3 if s == "real" else 2, label=f"{LABEL[s]} (중앙 {np.median(PZ[s]):.2f}s)")
ax.set_xlabel("쉼 길이 (초, 2초 이상은 2초에 합침)"); ax.set_ylabel("쉼 비율 (%)"); ax.legend(fontsize=9, frameon=False)
ax.grid(color="#e6e5e0", lw=0.8); ax.set_axisbelow(True); ax.set_title("문장 안 쉼 길이 분포 — 생성기는 특정 길이에 몰림")
save(fig, "09_pause_length_distribution.png", "긴 문장 150쌍 · 발화 아닌 구간이 0.15초 이상 이어진 것 · 생성기별 전체 쉼 대비 비율")

fig, ax = plt.subplots(figsize=(8, 4.5))
v = [100 * np.mean(PZ[s] >= 1.0) for s in SRCS]
ax.bar(range(len(SRCS)), v, width=0.6, color=[COL[s] for s in SRCS], edgecolor="#fcfcfb", linewidth=2)
for i, x in enumerate(v): ax.text(i, x + 0.2, f"{x:.1f}%", ha="center", va="bottom", color=INK)
ax.set_ylim(0, max(v) * 1.18); ax.set_xticks(range(len(SRCS)), [tick(s) for s in SRCS]); ax.set_ylabel("1초 이상 쉼의 비율 (%)")
ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True); ax.set_title("1초 이상 긴 쉼 — 생성기는 길게 멈추지 않음")
save(fig, "10_long_pause_ratio.png", "긴 문장 150쌍 · 문장 안 쉼 중 1초 이상인 것의 비율")

# ---------- 11. 운율 (억양 변화 AUC)
fig, ax = plt.subplots(figsize=(8, 4.5))
v = [float(G[g]["long_f0_std_st_auc"]) for g in GENS]
ax.bar(range(len(GENS)), [x - 0.5 for x in v], bottom=0.5, width=0.6, color=[COL[g] for g in GENS], edgecolor="#fcfcfb", linewidth=2)   # 기준선 0.5 에서 시작
for i, x in enumerate(v): ax.text(i, x + 0.01, f"{x:.2f}", ha="center", va="bottom", color=INK)
ax.axhline(0.5, color=INK2, lw=1); ax.text(-0.45, 0.485, "0.5 = 사람과 구분 안 됨", ha="left", va="top", color=INK2, fontsize=10)
ax.set_ylim(0.45, 1.05); ax.set_xticks(range(len(GENS)), [tick(g) for g in GENS]); ax.set_ylabel("AUC (진짜 vs 생성)")
ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True); ax.set_title("억양 변화의 사람다움 — 1에 가까울수록 평탄(기계적)")
save(fig, "11_prosody_pitch_variation.png", "긴 문장 150쌍 · 음높이 표준편차(반음) 분포의 분리도")

# ---------- 12. 단서 분류기 D (학습 3종 → 검증 2종)
log = open(ROOT / "pilot/runs/12_cue_classifier.log", encoding="utf-8").read()
D = {}
for line in log.split("D 학습")[1].splitlines()[1:4]:
    k = re.search(r"\[(.+?)\]", line).group(1); D[k] = {g: float(a) for g, a in re.findall(r"(qwen3|cosyvoice3) ([0-9.]+)/", line)}
fig, ax = plt.subplots(figsize=(8, 4.5)); keys = list(D); w = 0.36
for j, g in enumerate(["qwen3", "cosyvoice3"]):
    v = [D[k][g] for k in keys]; xs = np.arange(len(keys)) + (j - 0.5) * w
    ax.bar(xs, v, width=w - 0.04, color=COL[g], edgecolor="#fcfcfb", linewidth=2, label=LABEL[g])
    for x, y in zip(xs, v): ax.text(x, y + 0.01, f"{y:.2f}", ha="center", va="bottom", fontsize=11, color=INK)
ax.axhline(0.5, color=INK2, ls="--", lw=1); ax.text(-0.5, 0.51, "0.5 = 찍기", ha="left", color=INK2, fontsize=10)
ax.set_xticks(range(len(keys)), ["전체 단서", "무음 단서 제거", "무음+고역 단서 제거"]); ax.set_ylim(0, 1); ax.set_ylabel("AUC")
ax.legend(frameon=False); ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
ax.set_title("단서 분류기를 처음 보는 생성기에 적용하면")
save(fig, "12_cue_classifier_unseen.png", "신호 단서 12개 + 로지스틱 회귀 · 학습 생성기 3종(MeloTTS·GPT-SoVITS·XTTS)으로 학습 → 검증 생성기 2종에 적용 · 0.5 아래 = 거꾸로 판정")
