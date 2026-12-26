"""21 의 파형 흔적(jitter·shimmer·HNR)에 대한 두 가지 대조 실험
 A. 잡음 맞추기: 생성 음성에 '같은 문장 진짜 음성의 쉼 구간 잡음'을 진짜와 같은 SNR 로 더한 뒤 다시 측정
    → 차이가 그대로면 녹음 잡음 탓이 아니라 생성기 고유 흔적
 B. 구간 길이: 같은 프레임 값으로 1·2·5·20초 창 단위 점수를 만들어 AUC 비교 (실시간 판정은 짧은 창)
사용: python pilot/23_trace_controls.py A|B     출력: data/stats/trace_controls_{A,B}.csv
"""
import sys, csv, importlib.util
from pathlib import Path
import numpy as np
from scipy.signal import stft, savgol_filter
ROOT = Path(__file__).resolve().parents[1]; SR = 16000
spec = importlib.util.spec_from_file_location("wt", ROOT / "pilot/21_waveform_traces.py"); wt = importlib.util.module_from_spec(spec); spec.loader.exec_module(wt)
GENS = wt.GENS; stems = sorted(p.stem for p in (ROOT / "data/proc/gen/cosyvoice3/long").glob("*.wav"))[:wt.N_STEMS]

def noise_and_snr(x):
    """진짜 음성의 쉼 구간(최대 −35dB 이하 프레임)을 이어 붙인 잡음과, 발화 대비 잡음 SNR"""
    fr = x[:len(x) // 160 * 160].reshape(-1, 160); e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    q = e < e.max() - 35; sp = ~q
    noise = fr[q].ravel(); sig_p = (fr[sp] ** 2).mean(); n_p = (noise ** 2).mean() + 1e-15
    return noise, 10 * np.log10(sig_p / n_p)

def add_noise(y, noise, snr):
    fr = y[:len(y) // 160 * 160].reshape(-1, 160); e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    sig_p = (fr[e > e.max() - 35] ** 2).mean()
    n = np.resize(noise, len(y)); n = n / (np.sqrt((n ** 2).mean()) + 1e-12) * np.sqrt(sig_p / 10 ** (snr / 10))
    return y + n

def frame_traces(x):
    """프레임별 jitter 잔차(센트)와 HNR, 프레임 시각(초)"""
    f0 = np.asarray(wt.f0_track(x, SR), float); J, Jt, H, Ht = [], [], [], []
    for s, t in wt.runs(np.isfinite(f0)):
        if t - s < 7: continue
        f = f0[s:t]; r = (1200 * np.log2(f / savgol_filter(f, 7, 2)))[3:-3]
        J += list(r); Jt += list((np.arange(s + 3, t - 3)) * 0.01)
        for i in range(s, t, 2):
            seg = x[i * 160:i * 160 + 640]; T = int(round(SR / f0[i]))
            if len(seg) < 640 or T >= 320: continue
            a, b = seg[:-T], seg[T:]; rr = np.dot(a, b) / (np.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-12)
            if rr > 0: H.append(10 * np.log10(min(rr, .9999) / (1 - min(rr, .9999)))); Ht.append(i * 0.01)
    return np.array(J), np.array(Jt), np.array(H), np.array(Ht)

mode = sys.argv[1]
if mode == "A":
    rows = []
    for st in stems:
        xr = wt.load(wt.path("real", st)); noise, snr = noise_and_snr(xr)
        rows.append({"src": "real", "stem": st, "snr_db": snr, **{k: v for k, v in wt.analyse(xr).items() if k != "voiced_frames"}})
        for g in GENS:
            y = add_noise(wt.load(wt.path(g, st)), noise, snr)
            rows.append({"src": g, "stem": st, "snr_db": snr, **{k: v for k, v in wt.analyse(y).items() if k != "voiced_frames"}})
    out = ROOT / "data/stats/trace_controls_A.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"A. 잡음 맞춤 후 (진짜 SNR 중앙 {np.median([r['snr_db'] for r in rows if r['src']=='real']):.1f}dB) — 중앙값 / AUC")
    for k in ["jitter_cents", "shimmer_db", "hnr_db"]:
        R = [r[k] for r in rows if r["src"] == "real"]
        print(f"  {k:13} 진짜 {np.nanmedian(R):6.2f} | " + "  ".join(f"{g} {np.nanmedian([r[k] for r in rows if r['src']==g]):.2f}/{wt.auc([r[k] for r in rows if r['src']==g], R):.2f}" for g in GENS))
else:
    W = [1, 2, 5, 20]; res = {(s, w): [] for s in ["real"] + GENS for w in W}
    for st in stems:
        for s in ["real"] + GENS:
            J, Jt, H, Ht = frame_traces(wt.load(wt.path(s, st)))
            for w in W:
                for t0 in np.arange(0, 20 - w + 1e-9, w):
                    mj = (Jt >= t0) & (Jt < t0 + w); mh = (Ht >= t0) & (Ht < t0 + w)
                    j = J[mj]; j = j[np.abs(j) < 100]; h = H[mh]
                    if j.size >= 10 and h.size >= 3: res[(s, w)].append((np.std(j), np.median(h)))
    print("B. 창 길이별 AUC (jitter / HNR) — 창 안에 유성 프레임이 충분한 것만, 앞 20초")
    print(f"  {'':11}" + "".join(f"{str(w)+'초':>16}" for w in W))
    for g in GENS:
        cells = []
        for w in W:
            R, F = np.array(res[("real", w)]), np.array(res[(g, w)])
            cells.append(f"{wt.auc(F[:,0], R[:,0]):.2f}/{wt.auc(F[:,1], R[:,1]):.2f}")
        print(f"  {g:11}" + "".join(f"{c:>16}" for c in cells))
    print("  창 개수(진짜):", {w: len(res[('real', w)]) for w in W})
