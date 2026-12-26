"""모델이 무엇을 계산하는지 밝히기 — E0·E1·E2 를 같은 평가 음성·같은 기준으로 (맥 analysis 환경, torch 필요)
  cd ~/webrtc_flutter && conda activate analysis
  python pilot/31_explain.py                      # 네 가지 모두 (수십 분)
  python pilot/31_explain.py --parts C,D          # 일부만. 이미 만든 csv 는 --parts 에 넣은 것만 다시 만든다
평가 음성: 파일럿 eval 200문장(eval_clean·eval_other), 진짜 + 5개 생성기 (09·29·30 과 같은 파일, 같은 1초 청크)
프레임 분류 (10ms): 쉼 = 에너지 < 파일 최대 − 35dB (18 과 같은 기준) / 유성 = F0 있음(features.f0_track) / 무성 = 나머지

A 대역 가림   : STFT(512, hop 128)에서 대역 하나를 0 으로 (16 과 같은 방식) → 생성기별 파일 EER 변화
B 구간 가림   : 쉼 / 무성 / 유성 프레임만 약한 백색잡음(파일 RMS −50dB)으로 바꿈 → 진짜·가짜 평균 점수 변화
C 반사실 조작 : 성질 하나만 바꿔 점수가 임계값(그 모델의 오경보 1%)을 넘나드는지
                진짜: 쉼을 디지털 무음으로 / 쉼을 30dB 더 조용하게 / 7.6kHz 저역통과
                가짜: 쉼에 진짜 수준 잡음(발화 −31dB, S1 dev 진짜 중앙값) 채우기 / 전체에 1/f 잡음 SNR 30dB
D 임베딩 탐침 : 160차원 임베딩으로 청크별 계산 특징을 예측 (릿지 회귀, 문장 단위 5겹 교차검증 R²)
                + 그 특징들만으로 모델 점수를 얼마나 설명하는지 (R²)
                특징: 쉼 비율, 디지털 무음 비율, 잡음 바닥(dB), 유성 비율, 대역 끝(7.6~8k − 1~4k), 고역 기울기(4~8k − 0~4k),
                      jitter·shimmer·HNR (21 과 같은 측정기)
출력: data/stats/explain_{band,segment,counterfactual,probe}.csv
"""
import argparse, csv, importlib.util, sys, time, zlib
from pathlib import Path
import numpy as np
from scipy.signal import stft, istft, welch, butter, sosfiltfilt
import torch

ROOT = Path(__file__).resolve().parents[1]
def _mod(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "pilot" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
T = _mod("t29", "29_train_aasist.py")
W = _mod("w21", "21_waveform_traces.py")           # analyse(): jitter·shimmer·HNR, f0_track
A_ = T.A
SR, GENS = 16000, T.EVAL_GENS
BANDS = [(0, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 6000), (6000, 7000), (7000, 8000)]
REAL_FLOOR_DB = -31.0                              # S1 dev 진짜 쉼 구간 에너지 − 발화 (28_augment_check 중앙값)


def items():
    out, seen = [], set()
    for g in GENS:
        for sub in ("eval_clean", "eval_other"):
            for f in sorted((ROOT / "data/proc/gen" / g / sub).glob("*.wav")):
                rp = ROOT / "data/proc/real_eval" / f"{f.stem}.wav"
                if not rp.exists():
                    continue
                out.append((g, f.stem, f))
                if f.stem not in seen:
                    seen.add(f.stem); out.append(("real", f.stem, rp))
    return out


def frame_info(x):
    """10ms 프레임별 에너지(dB, 20ms 창)와 분류 0=쉼 1=무성 2=유성, 발화 기준 에너지 S"""
    n = len(x) // 160
    e = np.array([10 * np.log10(np.mean(x[i * 160:i * 160 + 320] ** 2) + 1e-12) for i in range(n)])
    loud = e > e.max() - 35
    f0 = np.asarray(W.f0_track(x, SR), float)
    voiced = np.zeros(n, bool); voiced[: min(n, len(f0))] = np.isfinite(f0[:n])
    cls = np.where(~loud, 0, np.where(voiced, 2, 1))
    return e, cls, float(np.median(e[loud]))


def mask_frames(x, m):
    """프레임 마스크 m → (그 프레임을 0 으로 만든 신호, 샘플 마스크)"""
    s = np.zeros(len(x), bool); r = np.repeat(m, 160)[: len(x)]; s[: len(r)] = r
    y = x.copy(); y[s] = 0
    return y, s


def replace_frames(x, m, level_rms, rng):
    _, s = mask_frames(x, m); y = x.copy(); y[s] = rng.normal(0, level_rms, s.sum()); return y


def bandstop(x, b):
    f, _, Z = stft(x, SR, nperseg=512, noverlap=384); Z[(f >= b[0]) & (f < b[1])] = 0
    return istft(Z, SR, nperseg=512, noverlap=384)[1][: len(x)].astype(np.float32)


@torch.no_grad()
def embed_chunks(model, dev, x, bs=64):
    ch = [x[i:i + SR] for i in range(0, len(x) - SR + 1, SR)]
    E, S = [], []
    for i in range(0, len(ch), bs):
        emb, o = model(torch.from_numpy(np.stack(ch[i:i + bs]).astype(np.float32)).to(dev))
        E.append(emb.float().cpu().numpy()); S.append((o[:, 0] - o[:, 1]).float().cpu().numpy())
    return (np.concatenate(E), np.concatenate(S)) if E else (np.zeros((0, 160)), np.zeros(0))


def file_eer(S, g):
    st = [s for src, s in S if src == g]
    fy, fs = [], []
    for s in st:
        for lab, k in ((0, ("real", s)), (1, (g, s))):
            if S[k].size:
                fy.append(lab); fs.append(S[k].mean())
    return T.eer(fy, fs)


def write(name, rows):
    out = ROOT / "data/stats" / name; out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
    print("->", out)


def chunk_cues(x, e, cls, S):
    """청크(1초)별 계산 특징"""
    rows = []
    for j in range(len(x) // SR):
        c = x[j * SR:(j + 1) * SR]; fe, fc = e[j * 100:(j + 1) * 100], cls[j * 100:(j + 1) * 100]
        f, P = welch(c, SR, nperseg=512); P += 1e-20
        band = lambda a, b: 10 * np.log10(P[(f >= a) & (f < b)].mean())
        w = W.analyse(c.astype(np.float64))
        rows.append({"pause_frac": float((fc == 0).mean()), "digital_frac": float((fe < S - 60).mean()),
                     "floor_db": float(np.percentile(fe, 10) - S), "voiced_frac": float((fc == 2).mean()),
                     "edge76": band(7600, 8000) - band(1000, 4000), "tilt": band(4000, 8000) - band(0, 4000),
                     "jitter": w["jitter_cents"], "shimmer": w["shimmer_db"], "hnr": w["hnr_db"]})
    return rows


def ridge_cv_r2(X, y, groups, lam=1.0, k=5):
    ok = np.isfinite(y); X, y, groups = X[ok], y[ok], groups[ok]
    ug = np.unique(groups); rng = np.random.default_rng(0); rng.shuffle(ug)
    fold = {g: i % k for i, g in enumerate(ug)}; fi = np.array([fold[g] for g in groups]); pred = np.zeros_like(y)
    for i in range(k):
        tr, te = fi != i, fi == i
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; Xt = (X[tr] - mu) / sd; ym = y[tr].mean()
        w = np.linalg.solve(Xt.T @ Xt + lam * len(Xt) * np.eye(X.shape[1]), Xt.T @ (y[tr] - ym))
        pred[te] = ((X[te] - mu) / sd) @ w + ym
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)), int(ok.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bands", default="", help="A 의 대역 목록 덮어쓰기, 예: 0-80,80-150,150-300,300-500");
    ap.add_argument("--parts", default="A,B,C,D"); ap.add_argument("--models", default="E0,E1,E2"); ap.add_argument("--device", default="auto")
    a = ap.parse_args(); parts = set(a.parts.split(",")); dev = T.pick_device(a.device)
    global BANDS
    if a.bands:
        BANDS = [tuple(int(v) for v in b.split("-")) for b in a.bands.split(",")]
    models = {}
    for m in a.models.split(","):
        if m == "E0":
            models[m] = T.build(dev, "ce")[0]
        elif (ROOT / f"data/models/s1_{m}/best.pth").exists() and T.EXPS[m]["loss"] == "ce":
            models[m] = T.build(dev, "ce", ROOT / f"data/models/s1_{m}/best.pth")[0]
    for m in models.values():
        m.eval()
    its = items(); X = {(s, st): T.load(p) for s, st, p in its}
    t0 = time.time(); FI = {k: frame_info(x.astype(np.float64)) for k, x in X.items()}
    print(f"모델 {list(models)} | {dev} | 음성 {len(X)}개 | 프레임 분류 {time.time()-t0:.0f}s")
    score = lambda m, x: T.score_chunks(m, None, dev, x.astype(np.float32))
    base = {mn: {k: score(m, x) for k, x in X.items()} for mn, m in models.items()}
    thr = {mn: np.percentile(np.concatenate([v for (s, _), v in base[mn].items() if s == "real" and v.size]), 99) for mn in models}

    if "A" in parts:
        print("\n[A 대역 가림] 파일 EER 변화 (%p, +면 그 대역에 기대고 있었음)")
        rows = []
        for mn, m in models.items():
            e0 = {g: file_eer(base[mn], g) for g in GENS}
            for b in BANDS:
                S = {k: score(m, bandstop(x, b)) for k, x in X.items()}
                r = {"model": mn, "band": f"{b[0]}-{b[1]}", **{g: round((file_eer(S, g) - e0[g]) * 100, 2) for g in GENS}}
                rows.append(r); print(f"  {mn} {r['band']:>9} " + " ".join(f"{g[:5]} {r[g]:+6.1f}" for g in GENS), flush=True)
        write("explain_band.csv" if not a.bands else "explain_band_fine.csv", rows)

    if "B" in parts:
        print("\n[B 구간 가림] 평균 점수 변화 (점수 클수록 가짜. 진짜가 +면 그 구간이 '진짜다움'의 근거였음)")
        rows = []
        for mn, m in models.items():
            for cname, cid in [("쉼", 0), ("무성", 1), ("유성", 2)]:
                d = {}
                for k, x in X.items():
                    e, cls, S_ = FI[k]; rng = np.random.default_rng(zlib.crc32(f"{k}|{cid}".encode()))
                    y = replace_frames(x, cls == cid, np.sqrt(np.mean(x ** 2)) * 10 ** (-50 / 20), rng)
                    v, v0 = score(m, y.astype(np.float32)), base[mn][k]
                    if v.size and v0.size:
                        d.setdefault(k[0], []).append(v.mean() - v0.mean())
                r = {"model": mn, "segment": cname, **{s: round(float(np.mean(v)), 3) for s, v in d.items()}}
                rows.append(r); print(f"  {mn} {cname:3} " + " ".join(f"{s[:5]} {r[s]:+6.2f}" for s in ["real"] + GENS), flush=True)
        write("explain_segment.csv", rows)

    if "C" in parts:
        print("\n[C 반사실 조작] 평균 점수 변화 / 임계값(오경보 1%)을 넘어간 청크 비율")
        lp = butter(8, 7600, "lowpass", fs=SR, output="sos")
        def pause_noise(x, cls, S, rng):
            lv = np.sqrt(10 ** ((S + REAL_FLOOR_DB) / 10)); _, s = mask_frames(x, cls == 0)
            y = x.copy(); y[s] = y[s] + A_.colored_noise(len(x), 1.0, rng)[s] * lv; return y
        CF = {"real": {"쉼→디지털 무음": lambda x, c, S, r: mask_frames(x, c == 0)[0],
                       "쉼 30dB 더 조용히": lambda x, c, S, r: np.where(mask_frames(x, c == 0)[1], x * 10 ** (-30 / 20), x),
                       "7.6kHz 저역통과": lambda x, c, S, r: sosfiltfilt(lp, x)},
              "fake": {"쉼에 진짜 수준 잡음": pause_noise,
                       "전체 잡음 SNR 30dB": lambda x, c, S, r: x + A_.colored_noise(len(x), 1.0, r) * np.sqrt(np.mean(x ** 2)) / 10 ** 1.5}}
        rows = []
        for mn, m in models.items():
            for side, fns in CF.items():
                for cname, fn in fns.items():
                    d, flip = {}, {}
                    for k, x in X.items():
                        if (k[0] == "real") != (side == "real"):
                            continue
                        e, cls, S_ = FI[k]; rng = np.random.default_rng(zlib.crc32(f"{k}|{cname}".encode()))
                        v = score(m, np.asarray(fn(x.astype(np.float64), cls, S_, rng), np.float32)); v0 = base[mn][k]
                        if not (v.size and v0.size):
                            continue
                        d.setdefault(k[0], []).append(v.mean() - v0.mean())
                        flip.setdefault(k[0], []).extend(((v > thr[mn]) != (v0 > thr[mn])).astype(float))
                    for s in d:
                        r = {"model": mn, "change": cname, "src": s, "score_shift": round(float(np.mean(d[s])), 3),
                             "flip_rate": round(float(np.mean(flip[s])), 4)}
                        rows.append(r)
                    print(f"  {mn} {cname:14} " + " ".join(f"{s[:5]} {np.mean(d[s]):+6.2f}/{np.mean(flip[s])*100:4.1f}%" for s in d), flush=True)
        write("explain_counterfactual.csv", rows)

    if "D" in parts:
        print("\n[D 임베딩 탐침] 문장 단위 5겹 교차검증 R² (1 에 가까울수록 임베딩에 그 특징이 담겨 있음)")
        t0 = time.time(); cues, meta = [], []
        for k, x in X.items():
            e, cls, S_ = FI[k]
            for j, c in enumerate(chunk_cues(x.astype(np.float64), e, cls, S_)):
                cues.append(c); meta.append((k[0], k[1], j))
        names = list(cues[0]); C = np.array([[c[n] if c[n] is not None else np.nan for n in names] for c in cues], float)
        groups = np.array([zlib.crc32(st.encode()) for _, st, _ in meta]); print(f"  청크 특징 {len(cues)}개 {time.time()-t0:.0f}s")
        rows = []
        for mn, m in models.items():
            E, Sc = [], []
            for k, x in X.items():
                em, sc = embed_chunks(m, dev, x); E.append(em); Sc.append(sc)
            E, Sc = np.concatenate(E), np.concatenate(Sc); assert len(E) == len(C)
            r = {"model": mn}
            for i, n in enumerate(names):
                r[n] = round(ridge_cv_r2(E, C[:, i], groups)[0], 3)
            med = np.nanmedian(C, 0); Ci = np.where(np.isfinite(C), C, med)          # 측정 불가(무성 청크의 jitter 등)는 중앙값 + 결측 표시
            Cx = np.c_[Ci, ~np.isfinite(C[:, [names.index(n) for n in ("jitter", "shimmer", "hnr")]])]
            r["점수←특징전체"] = round(ridge_cv_r2(Cx, Sc, groups, lam=0.01)[0], 3)
            rows.append(r); print(f"  {mn} " + " ".join(f"{n} {r[n]:.2f}" for n in names) + f" | 특징→점수 {r['점수←특징전체']:.2f}", flush=True)
        write("explain_probe.csv", rows)


if __name__ == "__main__":
    main()
