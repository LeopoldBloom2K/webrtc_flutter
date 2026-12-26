"""파형 생성 흔적 — 성대 진동의 미세한 불규칙성을 진짜와 5개 생성기에 같은 규칙으로 측정
  jitter_cents : 유성 구간에서 음높이(F0)의 프레임 간 미세 흔들림. 부드러운 곡선(Savitzky-Golay 7프레임, 2차)을 뺀 나머지의 표준편차 (센트, |값|>100 은 추적 오류로 제외)
  shimmer_db   : 같은 구간에서 진폭(20ms RMS)의 미세 흔들림 (dB, 같은 방식, |값|>6dB 제외)
  hnr_db       : 하모닉 대 잡음비. 한 주기 뒤와의 정규화 자기상관 r → 10·log10(r/(1−r)). 높을수록 '깨끗한' 주기성
F0 는 server/detect/features.f0_track (40ms 창, 10ms 간격) — 모든 음원 동일
(프레임 단위 근사값이라 Praat 의 주기 단위 jitter 와 절대값은 다르다. 같은 측정기로 비교하는 용도)
사용: python pilot/21_waveform_traces.py [최대초]   — 이어서 실행 가능 (data/stats/waveform_traces_parts.jsonl)
출력: data/stats/waveform_traces.csv, 표준출력에 중앙값·AUC
"""
import sys, csv, json, time
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import savgol_filter
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]; SR = 16000
sys.path.insert(0, str(ROOT / "server"))
from detect.features import f0_track
GENS = ["melo", "gptsovits", "xtts", "qwen3", "cosyvoice3"]
N_STEMS = 60                      # long 세트 앞 60문장 (전체 150 은 오래 걸림)

def runs(mask):
    m = np.r_[False, mask, False].astype(int); d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))

def clipped_sd(v, lim):
    v = np.asarray(v); v = v[np.abs(v) < lim]; return float(np.std(v)) if v.size > 10 else np.nan

def analyse(x):
    f0 = np.asarray(f0_track(x, SR), float); hop, win = 160, 640
    jit, shim, hnr = [], [], []
    for s, t in runs(np.isfinite(f0)):
        if t - s < 7: continue
        f = f0[s:t]; jit.extend((1200 * np.log2(f / savgol_filter(f, 7, 2)))[3:-3])
        rms = np.array([np.sqrt(np.mean(x[i * hop:i * hop + 320] ** 2)) + 1e-9 for i in range(s, t)])
        db = 20 * np.log10(rms); shim.extend((db - savgol_filter(db, 7, 2))[3:-3])
        for i in range(s, t, 2):
            seg = x[i * hop:i * hop + win]; T = int(round(SR / f0[i]))
            if len(seg) < win or T >= win // 2: continue
            a, b = seg[:-T], seg[T:]; r = np.dot(a, b) / (np.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-12)
            if r > 0: hnr.append(10 * np.log10(min(r, 0.9999) / (1 - min(r, 0.9999))))
    return {"jitter_cents": clipped_sd(jit, 100), "shimmer_db": clipped_sd(shim, 6), "hnr_db": float(np.median(hnr)) if hnr else np.nan,
            "voiced_frames": int(np.isfinite(f0).sum())}

def path(src, stem):
    return ROOT / "data/proc/real_long" / f"{stem}.wav" if src == "real" else ROOT / "data/proc/gen" / src / "long" / f"{stem}.wav"
def load(p):
    _, x = wavfile.read(p); return x.astype(np.float64) / 32768
def auc(f, r):
    f, r = np.asarray(f, float), np.asarray(r, float); f, r = f[~np.isnan(f)], r[~np.isnan(r)]
    rr = rankdata(np.r_[f, r]); return (rr[:len(f)].sum() - len(f) * (len(f) + 1) / 2) / (len(f) * len(r))

if __name__ == "__main__":
    part = ROOT / "data/stats/waveform_traces_parts_v2.jsonl"; done = {}
    if part.exists():
        for line in open(part, encoding="utf-8"):
            r = json.loads(line); done[(r["src"], r["stem"])] = r
    t0, limit = time.time(), float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
    stems = sorted(p.stem for p in (ROOT / "data/proc/gen/cosyvoice3/long").glob("*.wav"))[:N_STEMS]
    with open(part, "a", encoding="utf-8") as fh:
        for st in stems:
            for src in ["real"] + GENS:
                if (src, st) in done or not path(src, st).exists(): continue
                if time.time() - t0 > limit: print(f"시간 제한 — {len(done)}/{len(stems)*6} 완료, 다시 실행하면 이어서"); sys.exit(0)
                r = {"src": src, "stem": st, **analyse(load(path(src, st)))}
                r = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
                fh.write(json.dumps(r) + "\n"); fh.flush(); done[(src, st)] = r
    rows = list(done.values()); K = ["jitter_cents", "shimmer_db", "hnr_db"]
    with open(ROOT / "data/stats/waveform_traces.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"긴 문장 {len(stems)}쌍 · 중앙값 / AUC(진짜 대비, >0.5 이면 생성기가 큼)")
    R = {k: np.array([r[k] if r[k] is not None else np.nan for r in rows if r["src"] == "real"], float) for k in K}
    print(f"{'':11}" + "".join(f"{k:>16}" for k in K)); print(f"{'real':11}" + "".join(f"{np.nanmedian(R[k]):16.2f}" for k in K))
    for g in GENS:
        F = {k: np.array([r[k] if r[k] is not None else np.nan for r in rows if r["src"] == g], float) for k in K}
        print(f"{g:11}" + "".join(f"{np.nanmedian(F[k]):10.2f}/{auc(F[k], R[k]):.2f}  " for k in K))
