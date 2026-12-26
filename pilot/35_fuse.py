"""모델 점수 결합 — E5(고정 XLS-R, 견고) + E6m(sinc, Qwen3 탐지)를 보정 후 합친다 (맥 analysis 환경, torch 필요)
  cd ~/webrtc_flutter && conda activate analysis
  python pilot/35_fuse.py                     # 기본 E5,E6m
  python pilot/35_fuse.py --models E5,E6m,E2
보정·결합 학습: S1 dev 진짜 vs 학습 출처 가짜(TTS 3종 + 재합성 5계열, 모두 학습에 쓴 계열) — 1초 청크 단위. Qwen3·CosyVoice3 는 쓰지 않음
  단독  : 모델마다 CMLG 보정 (LLR = a·s + b, 32 와 같은 방식)
  합    : 보정된 LLR 의 합 (독립 가정, Negroni 외 2026 에서 최선)
  LR    : 로지스틱 회귀 결합 (가중치를 dev 에서 학습, 화자 인식 점수 결합의 표준)
평가: 파일럿 eval 200문장 × 5개 생성기, 조건 = 원본 / Opus 16kbps / 잡음 SNR 20dB (30 과 같은 변형·같은 난수)
지표: 파일 EER, 1초 오경보 1% 탐지율(임계값 = 그 조건의 평가 진짜 상위 1%), 보정된 판정(LLR>0)의 파일 Recall·Precision(1:1, 1:10)·오경보율, 파일 Cllr
출력: data/stats/fuse_eval.csv, 보정값 data/models/fuse_<모델들>.json
"""
import argparse, csv, importlib.util, json, sys, time, zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def _mod(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "pilot" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
T = _mod("t29", "29_train_aasist.py")
C30 = _mod("c30", "30_channel_eval.py")
GENS, TRAIN = T.EVAL_GENS, T.TRAIN_GENS
CONDS = {"원본": None, "Opus 16kbps": C30.opus16, "잡음 SNR 20dB": C30.noise20}
CAL_FAMS = ["vocos", "bigvgan", "dac16", "encodec", "snac"]


def cmlg(r, f, fsrc=None):
    """LLR = a·s + b. 가짜 평균·분산은 출처별로 구해 균등 평균 (재합성 5계열이 TTS 3종을 수로 누르지 않게). σ 하한 0.5"""
    r, f = np.asarray(r, float), np.asarray(f, float)
    groups = [f] if fsrc is None else [f[fsrc == u] for u in np.unique(fsrc)]
    mr = r.mean(); mf = np.mean([g.mean() for g in groups])
    var = max((r.var() + np.mean([g.var() for g in groups])) / 2, 0.25)
    a = (mf - mr) / var; return float(a), float(-a * (mf + mr) / 2)


def cllr(r, f):
    """보정 품질 (낮을수록 좋음, 1 = 정보 없음). 입력은 LLR (가짜일수록 큼)"""
    r, f = np.asarray(r, float), np.asarray(f, float)
    return float((np.mean(np.logaddexp(0, -f)) + np.mean(np.logaddexp(0, r))) / 2 / np.log(2))


def logreg(X, y, src, l2=1e-3, it=500):
    """가짜=1. 뉴턴법 로지스틱 회귀 (특징 몇 개라 충분). 진짜 0.5 / 가짜 0.5 를 출처별로 균등 배분"""
    X = np.c_[X, np.ones(len(X))]; w = np.zeros(X.shape[1])
    fs = np.unique(src[y == 1]); sw = np.zeros(len(y)); sw[y == 0] = 0.5 / (y == 0).mean()
    for u in fs:
        m = (y == 1) & (src == u); sw[m] = 0.5 / len(fs) / m.mean()
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (sw * (p - y)) / len(y) + l2 * w
        H = (X * (sw * p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="E5,E6m"); ap.add_argument("--device", default="auto")
    a = ap.parse_args(); names = a.models.split(","); dev = T.pick_device(a.device)
    M = {}
    for n in names:
        ck = ROOT / f"data/models/s1_{n}/best.pth"
        if not ck.exists():
            raise SystemExit(f"{ck} 없음")
        m, oc = T.build(dev, T.EXPS[n]["loss"], ck); m.eval(); M[n] = (m, oc)
    sc = lambda n, x: T.score_chunks(M[n][0], M[n][1], dev, np.asarray(x, np.float32))

    # 1) 보정·결합 학습 (S1 dev, 깨끗한 음성)
    t0 = time.time(); items = T.s1_items("s1_dev", None, CAL_FAMS); S = {n: [] for n in names}; Y = []; SRC = []
    for p, lab, src in items:
        x = T.load(p); vs = {n: sc(n, x) for n in names}; k = min(len(v) for v in vs.values())
        if k == 0:
            continue
        for n in names:
            S[n].append(vs[n][:k])
        Y.append(np.full(k, 1 - lab)); SRC.append(np.full(k, src))   # 가짜=1
    S = {n: np.concatenate(v) for n, v in S.items()}; Y = np.concatenate(Y); SRC = np.concatenate(SRC)
    cal = {n: cmlg(S[n][Y == 0], S[n][Y == 1], SRC[Y == 1]) for n in names}
    L = np.stack([cal[n][0] * S[n] + cal[n][1] for n in names], 1)
    w = logreg(L, Y, SRC)
    print(f"보정 (S1 dev 청크 진짜 {int((Y==0).sum())} / 가짜 {int((Y==1).sum())}, {time.time()-t0:.0f}s)")
    for n in names:
        print(f"  {n}: LLR = {cal[n][0]:.3f}·s + {cal[n][1]:+.3f}")
    print("  LR 결합 가중치: " + ", ".join(f"{n} {w[i]:.3f}" for i, n in enumerate(names)) + f", 절편 {w[-1]:+.3f}")
    json.dump({"cal": cal, "lr": w.tolist(), "models": names}, open(ROOT / f"data/models/fuse_{'_'.join(names)}.json", "w"), indent=2)

    # 2) 평가
    def fused(chunks):
        Lm = np.stack([cal[n][0] * chunks[n] + cal[n][1] for n in names], 1)
        out = {n: Lm[:, i] for i, n in enumerate(names)}
        out["합"] = Lm.sum(1); out["LR"] = np.c_[Lm, np.ones(len(Lm))] @ w
        return out
    its = C30.items(); raw = {(s, st): T.load(p) for s, st, p in its}; rows = []
    keys = names + ["합", "LR"]
    for cname, fn in CONDS.items():
        t0 = time.time(); F = {}
        for (s, st), x in raw.items():
            rng = np.random.default_rng(zlib.crc32(f"{s}|{st}|{cname}".encode()))
            y = x if fn is None else C30.renorm(fn(x.astype(np.float64), rng))
            vs = {n: sc(n, y) for n in names}; k = min(len(v) for v in vs.values())
            F[(s, st)] = fused({n: v[:k] for n, v in vs.items()}) if k else None
        print(f"\n[{cname}] {time.time()-t0:.0f}s   칸 = 파일 EER / 1초 오경보1% 탐지율 / 보정 판정(LLR>0) 파일 Recall·Precision(1:10)·오경보율 / 파일 Cllr")
        real_ch = {k: np.concatenate([v[k] for (s, _), v in F.items() if s == "real" and v is not None]) for k in keys}
        for k in keys:
            thr = np.percentile(real_ch[k], 99); line = f"  {k:5}"
            for g in GENS:
                stems = [st for s, st in F if s == g]; fy, fs, det = [], [], []
                for st in stems:
                    for lab, kk in ((0, ("real", st)), (1, (g, st))):
                        v = F.get(kk)
                        if v is None:
                            continue
                        fy.append(lab); fs.append(v[k].mean())
                        if lab:
                            det += list(v[k] > thr)
                fy, fs = np.array(fy), np.array(fs)
                tp, fpr = (fs[fy == 1] > 0).mean(), (fs[fy == 0] > 0).mean()
                prec = tp / (tp + fpr) if tp + fpr > 0 else np.nan
                prec10 = tp / (tp + 10 * fpr) if tp + fpr > 0 else np.nan          # 가짜:진짜 = 1:10 가정
                r = {"cond": cname, "score": k, "generator": g, "file_eer": T.eer(fy, fs), "det_far1": float(np.mean(det)),
                     "recall_llr0": tp, "precision_llr0": prec, "precision_1to10": prec10, "fpr_llr0": fpr,
                     "cllr_file": cllr(fs[fy == 0], fs[fy == 1])}
                rows.append(r)
                line += f" | {g[:5]} {r['file_eer']*100:4.1f}/{r['det_far1']*100:5.1f}/{tp*100:3.0f}·{prec*100:3.0f}({prec10*100:3.0f})·{fpr*100:2.0f}/{r['cllr_file']:.2f}"
            print(line, flush=True)
    out = ROOT / "data/stats/fuse_eval.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("\n결합 방식은 학습 생성기(melo·gptso·xtts) 결과로 고른다. qwen3·cosyv 는 확인용\n->", out)


if __name__ == "__main__":
    main()
