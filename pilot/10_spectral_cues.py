"""생성기별 신호 단서 측정 (탐지기가 보는 16kHz 전처리 음성 기준).
진짜(data/proc/real_eval, real_long) vs 생성기(data/proc/gen/<g>/<sub>) 같은 문장 쌍.
지표
  band_*      : 발화 프레임 평균 스펙트럼(LTAS)의 대역별 에너지 비율 dB (전체 대비)
  tilt        : 100~7000Hz LTAS 기울기 (dB/옥타브)
  hf_edge     : 7~8kHz 대 1~4kHz 에너지 차 (dB) — 저역통과·대역 끝 흔적
  floor_db    : 가장 조용한 10% 프레임 에너지 − 발화 프레임 중앙 에너지 (dB) — 쉼 구간 잡음 바닥
  sil_flat    : 조용한 10% 프레임의 스펙트럼 평탄도 (1=백색잡음, 0=특정 대역에 몰림)
  hnr_proxy   : 발화 프레임 스펙트럼 평탄도 중앙값 (낮을수록 하모닉이 또렷)
  edge76      : 7.6~8kHz − 1~4kHz (dB) — 대역 끝 소실 (Qwen3·GSV)          ← 2026-10-15 추가: 모든 생성기를 같은 스크립트·같은 기준으로
  notch39     : 3.7~4.1kHz − 3.0~3.5kHz (dB) — 4kHz 노치 (MeloTTS)
출력: data/stats/spectral_cues.csv (파일별), 표준출력에 생성기별 중앙값과 AUC
"""
import sys, csv
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
SETS = {"eval": ("eval_clean", "eval_other"), "long": ("long",)}
BANDS = [(0, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000)]

def feats(x):
    f, _, Z = stft(x, SR, nperseg=400, noverlap=240, nfft=512)
    P = np.abs(Z) ** 2 + 1e-12                       # (freq, frame)
    e = 10 * np.log10(P.sum(0))
    sp = e > e.max() - 35
    q = e <= np.percentile(e, 10)
    L = P[:, sp].mean(1); tot = L.sum()
    out = {f"band_{a//1000}_{b//1000}k": 10 * np.log10(L[(f >= a) & (f < b)].sum() / tot) for a, b in BANDS}
    m = (f >= 100) & (f <= 7000)
    out["tilt"] = np.polyfit(np.log2(f[m]), 10 * np.log10(L[m]), 1)[0]
    out["hf_edge"] = 10 * np.log10(L[(f >= 7000) & (f < 8000)].mean() / L[(f >= 1000) & (f < 4000)].mean())
    out["floor_db"] = np.median(e[q]) - np.median(e[sp])
    flat = lambda M: np.exp(np.log(M).mean(0)) / M.mean(0)
    out["sil_flat"] = float(np.median(flat(P[:, q])))
    out["hnr_proxy"] = float(np.median(flat(P[:, sp])))
    bm = lambda a, c: L[(f >= a) & (f < c)].mean()
    out["edge76"] = 10 * np.log10(bm(7600, 8000) / bm(1000, 4000))
    out["notch39"] = 10 * np.log10(bm(3700, 4100) / bm(3000, 3500))
    return out

def load(p):
    _, x = wavfile.read(p); return x.astype(np.float64) / 32768

def auc(a, b):
    r = rankdata(np.r_[a, b]); A = (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)); return A

gens = sorted(p.name for p in (ROOT / "data/proc/gen").iterdir() if p.is_dir())
rows = []
for s, subs in SETS.items():
    rd = ROOT / "data/proc" / ("real_long" if s == "long" else "real_eval")
    for sub in subs:
        stems = sorted(p.stem for p in (ROOT / "data/proc/gen" / gens[0] / sub).glob("*.wav"))
        for st in stems:
            rows.append({"src": "real", "set": s, "subset": sub, "stem": st, **feats(load(rd / f"{st}.wav"))})
            for g in gens:
                p = ROOT / "data/proc/gen" / g / sub / f"{st}.wav"
                if p.exists():
                    rows.append({"src": g, "set": s, "subset": sub, "stem": st, **feats(load(p))})
    print("done", s, file=sys.stderr)

out = ROOT / "data/stats/spectral_cues.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

K = [k for k in rows[0] if k not in ("src", "set", "subset", "stem")]
for s in SETS:
    print(f"\n[{s}] 중앙값 (AUC: 0.5=구분 안 됨, 1/0=완전 분리, >0.5 이면 가짜가 큼)")
    print(f"{'':10}" + "".join(f"{k:>14}" for k in K))
    real = {k: np.array([r[k] for r in rows if r["src"] == "real" and r["set"] == s]) for k in K}
    print(f"{'real':10}" + "".join(f"{np.median(real[k]):14.2f}" for k in K))
    for g in gens:
        fk = {k: np.array([r[k] for r in rows if r["src"] == g and r["set"] == s]) for k in K}
        print(f"{g:10}" + "".join(f"{np.median(fk[k]):8.2f}/{auc(fk[k], real[k]):.2f}" for k in K))
print("->", out)
