"""문장 안 쉼의 구성 — 디지털 무음 / 배경 잡음 / 숨소리 — 를 진짜와 5개 생성기에 같은 규칙으로 측정
(분석 전용: 검증 생성기 Qwen3·CosyVoice3 결과를 학습 설계에 쓰지 않는다)

규칙 (16kHz 전처리 음성, 20ms 창 / 10ms 간격)
  발화 기준 S  = 최대 에너지 −35dB 를 넘는 프레임들의 중앙 에너지
  쉼          = 첫 발화 ~ 마지막 발화 사이에서 '최대 −35dB 이하'가 0.15초 이상 이어진 구간 (14 와 같은 정의)
  디지털 무음 쉼 = 쉼의 중앙 에너지가 S − 60dB 미만
  숨소리 후보   = 무성(F0 없음) 프레임이 0.1~0.8초 이어지고
                 · 에너지가 파일의 잡음 바닥(하위 10%)보다 6dB 이상, S − 8dB 이하 (말소리보다 약함)
                 · 스펙트럼 무게중심 4kHz 미만 (치찰음 's'·'ㅅ' 제외)
                 · 0.3~6kHz 스펙트럼 평탄도 0.1 이상 (잡음성, 하모닉 없음)
                 · 앞이나 뒤에 0.1초 이상 조용한 구간(최대 −35dB 이하)이 붙어 있음 (말 사이 숨)
출력: data/stats/breath_pause.csv (파일별), 표준출력에 생성기별 중앙값·AUC
"""
import sys, csv
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]; SR = 16000
sys.path.insert(0, str(ROOT / "server"))
from detect.features import f0_track
GENS = ["melo", "gptsovits", "xtts", "qwen3", "cosyvoice3"]
SETS = {"eval": ("eval_clean", "eval_other"), "long": ("long",)}

def runs(mask):
    """True 가 이어진 [시작, 끝) 목록"""
    m = np.r_[False, mask, False].astype(int); d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))

def analyse(x):
    f, _, Z = stft(x, SR, nperseg=320, noverlap=160, nfft=512)          # 20ms / 10ms
    P = np.abs(Z) ** 2 + 1e-12; e = 10 * np.log10(P.sum(0)); n = len(e)
    loud = e > e.max() - 35
    S = np.median(e[loud]); floor = np.percentile(e, 10)
    idx = np.flatnonzero(loud); a, b = (idx[0], idx[-1] + 1) if idx.size else (0, 0)
    quiet = ~loud
    pauses = [(s, t) for s, t in runs(quiet[a:b]) if t - s >= 15]
    pauses = [(s + a, t + a) for s, t in pauses]
    digital = [p for p in pauses if np.median(e[p[0]:p[1]]) < S - 60]
    # 숨소리
    band = (f >= 300) & (f <= 6000)
    cand = (e >= floor + 6) & (e <= S - 8)
    breaths = []
    for s, t in runs(cand[a:b]):
        s, t = s + a, t + a; dur = (t - s) * 0.01
        if not 0.1 <= dur <= 0.8: continue
        # 무성 확인은 후보 구간에만 (속도): 구간 안 프레임의 과반이 F0 없음
        seg = x[s * 160: t * 160 + 160]
        f0s = np.asarray(f0_track(seg, SR), float)
        if f0s.size and np.isfinite(f0s).mean() > 0.5: continue
        Pm = P[:, s:t].mean(1)
        cent = (f * Pm).sum() / Pm.sum()
        flat = np.exp(np.log(Pm[band]).mean()) / Pm[band].mean()
        pre = quiet[max(0, s - 10):s].all() and s - 10 >= 0
        post = quiet[t:t + 10].all() and t + 10 <= n
        if cent < 4000 and flat >= 0.1 and (pre or post):
            breaths.append((s, t, float(np.mean(e[s:t]) - S)))
    dur_min = len(x) / SR / 60
    return {"dur_s": len(x) / SR, "n_pauses": len(pauses),
            "digital_frac": len(digital) / len(pauses) if pauses else np.nan,
            "breaths_per_min": len(breaths) / dur_min,
            "breath_dur_s": np.mean([(t - s) * 0.01 for s, t, _ in breaths]) if breaths else np.nan,
            "breath_level_db": np.mean([l for *_, l in breaths]) if breaths else np.nan,
            "pause_floor_db": float(np.median(np.concatenate([e[s:t] for s, t in pauses])) - S) if pauses else np.nan,
            "_breaths": breaths, "_pauses": pauses, "_digital": digital}

def path(src, s, sub, stem):
    if src == "real": return ROOT / "data/proc" / ("real_long" if s == "long" else "real_eval") / f"{stem}.wav"
    return ROOT / "data/proc/gen" / src / sub / f"{stem}.wav"

def load(p):
    _, x = wavfile.read(p); return x.astype(np.float64) / 32768

def auc(f, r):
    f, r = np.asarray(f, float), np.asarray(r, float); f, r = f[~np.isnan(f)], r[~np.isnan(r)]
    rr = rankdata(np.r_[f, r]); return (rr[:len(f)].sum() - len(f) * (len(f) + 1) / 2) / (len(f) * len(r))

if __name__ == "__main__":
    import json, time
    part = ROOT / "data/stats/breath_pause_parts.jsonl"          # 이어서 실행 가능 (끊기면 다시 실행)
    done = {}
    if part.exists():
        for line in open(part, encoding="utf-8"):
            r = json.loads(line); done[(r["src"], r["set"], r["stem"])] = r
    t0, limit = time.time(), float(sys.argv[1]) if len(sys.argv) > 1 else 1e9   # 인자: 최대 실행 초
    with open(part, "a", encoding="utf-8") as fh:
        for s, subs in SETS.items():
            for sub in subs:
                for p in sorted((ROOT / "data/proc/gen/melo" / sub).glob("*.wav")):
                    for src in ["real"] + GENS:
                        q = path(src, s, sub, p.stem)
                        if not q.exists() or (src, s, p.stem) in done: continue
                        if time.time() - t0 > limit: print("시간 제한, 다시 실행하면 이어서", len(done)); sys.exit(0)
                        r = analyse(load(q))
                        row = {"src": src, "set": s, "subset": sub, "stem": p.stem, **{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items() if not k.startswith("_")}}
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush(); done[(src, s, p.stem)] = row
    rows = [{k: (np.nan if v is None else v) for k, v in r.items()} for r in done.values()]
    print("전체", len(rows), "파일", flush=True)
    out = ROOT / "data/stats/breath_pause.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    K = ["digital_frac", "breaths_per_min", "breath_dur_s", "breath_level_db", "pause_floor_db"]
    for s in SETS:
        print(f"\n[{s}] 중앙값 / AUC(진짜 대비)")
        print(f"{'':11}" + "".join(f"{k:>18}" for k in K))
        R = {k: np.array([r[k] for r in rows if r["src"] == "real" and r["set"] == s], float) for k in K}
        print(f"{'real':11}" + "".join(f"{np.nanmedian(R[k]):18.2f}" for k in K))
        for g in GENS:
            F = {k: np.array([r[k] for r in rows if r["src"] == g and r["set"] == s], float) for k in K}
            print(f"{g:11}" + "".join(f"{np.nanmedian(F[k]):10.2f}/{auc(F[k], R[k]):.2f}" + " " * 3 for k in K))
        nb = {src: np.mean([r["breaths_per_min"] > 0 for r in rows if r["src"] == src and r["set"] == s]) for src in ["real"] + GENS}
        print("  숨소리 1개 이상 검출된 파일 비율:", {k: f"{100*v:.0f}%" for k, v in nb.items()})
    print("->", out)
