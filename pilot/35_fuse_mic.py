"""[35_fuse_mic] 마이크 경로까지 넣은 점수 결합·보정 — 어떤 모델 조합을 서버에 올릴지 고른다 (맥 analysis 환경, torch 필요)
  cd ~/webrtc_flutter && conda activate analysis
  python pilot/35_fuse_mic.py --models E8,E6m
  python pilot/35_fuse_mic.py --models E8,E8m
배경 (12/12): E8 = E5b + 방 울림·마이크 음색 증강 → 마이크 경로에서 진짜가 거의 안 움직임. E8m(E6m + 같은 증강)은 판별력이 떨어짐
  (학습 3종 eval 1초 EER 7.5 → 10.2%). 그래서 E6m 을 그대로 두고 '보정·결합 가중치'로 마이크 경로를 흡수할 수 있는지,
  E8m 이 나은지, E8 단독이 나은지를 같은 기준으로 비교한다.
보정·결합 학습: S1 dev (학습 출처만, Qwen3·CosyVoice3 안 씀), 1초 청크. 35_fuse_br 의 CMLG·LR 그대로
  보정 방식 두 가지
    원본   : 깨끗한 dev 만 (지금 서버 보정과 같은 방식)
    마이크 : 원본 + 마이크 사본(방 울림 DRR 5~25dB → mic_eq) + 마이크·잡음 사본(+ 색잡음 SNR 15~25dB). 파일마다 고정 난수
평가: 파일럿 eval 200문장 × 5개 생성기 (30·35 와 같은 쌍)
  조건 = 원본 / 마이크 DRR15 / 마이크 DRR10 / 마이크 DRR10 + 잡음 SNR 20dB   (DRR 고정, mic_eq 는 파일마다 무작위 — 보정 사본과 같은 함수, 다른 난수)
  칸 = 파일 EER / 1초 오경보1% 탐지율 / 보정 판정(LLR>0) 파일 탐지율·오경보율 / 진짜 1초 오탐률(LLR>0)
  ※ 서버는 '합'을 쓴다. 진짜 1초 오탐률이 실제 통화 오경보에 가장 가까운 숫자
출력: data/stats/fuse_eval_mic_<모델들>.csv, data/models/fuse_<모델들>_mic.json
"""
import argparse, csv, importlib.util, json, time, zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def _mod(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "pilot" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
FB = _mod("f35br", "35_fuse_br.py")
T, A, C30 = FB.T, FB.T.A, FB.C30
GENS, TRAIN, CAL_FAMS = T.EVAL_GENS, T.TRAIN_GENS, FB.CAL_FAMS
SR = 16000


def room_fixed(ag, x, drr):
    """augment.Augmenter.room 과 같은 모양, DRR 만 고정"""
    r = ag.rng; n = int(r.uniform(0.2, 0.5) * SR); t = np.arange(n) / SR
    h = r.normal(size=n) * np.exp(-6.9 * t / t[-1]); h[: int(0.002 * SR)] = 0
    h *= np.sqrt(1.0 / (np.sum(h ** 2) * 10 ** (drr / 10))); h[0] = 1.0
    return A.fftconvolve(x, h)[: len(x)]


def mic(x, key, drr=None, snr=None):
    ag = A.Augmenter(seed=zlib.crc32(key.encode())); y = np.asarray(x, np.float64)
    y = ag.room(y) if drr is None else room_fixed(ag, y, drr)
    y = ag.mic_eq(y)
    if snr is not None:
        lo, hi = snr
        y = y + A.colored_noise(len(y), ag.rng.uniform(0.5, 2.0), ag.rng) * A.rms(y) / 10 ** (ag.rng.uniform(lo, hi) / 20)
    return y


CAL_CH = {"원본": None, "마이크": lambda x, k: mic(x, k), "마이크잡음": lambda x, k: mic(x, k, snr=(15, 25))}
EVAL_C = {"원본": None,
          "마이크 DRR15": lambda x, k: mic(x, k, drr=15),
          "마이크 DRR10": lambda x, k: mic(x, k, drr=10),
          "마이크 DRR10+잡음20": lambda x, k: mic(x, k, drr=10, snr=(20, 20))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="E8,E6m"); ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="동작 확인용: dev·eval 파일 수 제한")
    a = ap.parse_args(); names = a.models.split(","); dev = T.pick_device(a.device)
    M = {}
    for n in names:
        ck = ROOT / f"data/models/s1_{n}/best.pth"
        if not ck.exists():
            raise SystemExit(f"{ck} 없음")
        m, oc = T.build(dev, T.EXPS[n if n in T.EXPS else n.split("_")[0]]["loss"], ck); m.eval(); M[n] = (m, oc)      # E9_all·E9_hojh → E9 설정
    sc = lambda n, x: T.score_chunks(M[n][0], M[n][1], dev, np.asarray(x, np.float32))

    # 1) 보정 (S1 dev)
    t0 = time.time(); items = T.s1_items("s1_dev", None, CAL_FAMS)
    items = items[: a.limit] if a.limit else items
    S = {n: [] for n in names}; Y, SRC, CH = [], [], []
    for p, lab, src in items:
        x0 = T.load(p)
        for c, fn in CAL_CH.items():
            x = x0 if fn is None else C30.renorm(fn(x0, f"cal|{p}|{c}"))
            vs = {n: sc(n, x) for n in names}; k = min(len(v) for v in vs.values())
            if k == 0:
                continue
            for n in names:
                S[n].append(vs[n][:k])
            Y.append(np.full(k, 1 - lab)); SRC.append(np.full(k, src)); CH.append(np.full(k, c))
    S = {n: np.concatenate(v) for n, v in S.items()}; Y, SRC, CH = map(np.concatenate, (Y, SRC, CH))
    print(f"보정 데이터: S1 dev 청크 진짜 {int((Y == 0).sum())} / 가짜 {int((Y == 1).sum())}, 채널 {list(CAL_CH)} ({time.time() - t0:.0f}s)")

    def fit(mask):
        cal = {n: FB.cmlg(S[n][mask & (Y == 0)], S[n][mask & (Y == 1)], SRC[mask & (Y == 1)]) for n in names}
        L = np.stack([cal[n][0] * S[n][mask] + cal[n][1] for n in names], 1)
        return {"cal": cal, "lr": FB.logreg(L, Y[mask], SRC[mask]).tolist()}
    CAL = {"원본": fit(CH == "원본"), "마이크": fit(np.ones(len(CH), bool))}
    for mode, v in CAL.items():
        print(f"  [{mode}] " + " | ".join(f"{n}: LLR = {v['cal'][n][0]:.3f}·s {v['cal'][n][1]:+.3f}" for n in names)
              + "  | LR " + ", ".join(f"{x:.3f}" for x in v["lr"]))
    tag = "_".join(names)
    if not a.limit:
        json.dump({"models": names, **CAL}, open(ROOT / f"data/models/fuse_{tag}_mic.json", "w"), indent=2, ensure_ascii=False)

    # 2) 평가 (eval 200 × 5 생성기)
    def fused(chunks, v):
        cal, w = v["cal"], np.asarray(v["lr"])
        Lm = np.stack([cal[n][0] * chunks[n] + cal[n][1] for n in names], 1)
        out = {n: Lm[:, i] for i, n in enumerate(names)}
        out["합"] = Lm.sum(1); out["LR"] = np.c_[Lm, np.ones(len(Lm))] @ w
        return out
    its = C30.items(); its = its[: a.limit * 6] if a.limit else its
    raw = {(s, st): T.load(p) for s, st, p in its}; rows = []; keys = names + ["합", "LR"]
    for cname, fn in EVAL_C.items():
        t0 = time.time(); RAWS = {}
        for (s, st), x in raw.items():
            y = x if fn is None else C30.renorm(fn(x, f"eval|{s}|{st}|{cname}"))
            vs = {n: sc(n, y) for n in names}; k = min(len(v) for v in vs.values())
            RAWS[(s, st)] = {n: v[:k] for n, v in vs.items()} if k else None
        el = time.time() - t0
        for mode, v in CAL.items():
            F = {kk: (fused(ch, v) if ch is not None else None) for kk, ch in RAWS.items()}
            print(f"\n[{cname} · 보정 {mode}] {el:.0f}s   칸 = 파일 EER / 1초 오경보1% 탐지율 / LLR>0 파일 탐지율·오경보율   | 진짜 1초 오탐률(LLR>0)")
            real_ch = {k: np.concatenate([vv[k] for (s, _), vv in F.items() if s == "real" and vv is not None]) for k in keys}
            for k in keys:
                thr = np.percentile(real_ch[k], 99); line = f"  {k:5}"
                for g in GENS:
                    fy, fs, det = [], [], []
                    for st in [st for s, st in F if s == g]:
                        for lab, kk in ((0, ("real", st)), (1, (g, st))):
                            vv = F.get(kk)
                            if vv is None:
                                continue
                            fy.append(lab); fs.append(vv[k].mean())
                            if lab:
                                det += list(vv[k] > thr)
                    fy, fs = np.array(fy), np.array(fs)
                    if not len(fy) or fy.min() == fy.max():
                        continue
                    tp, fpr = (fs[fy == 1] > 0).mean(), (fs[fy == 0] > 0).mean()
                    r = {"cond": cname, "cal": mode, "score": k, "generator": g, "file_eer": T.eer(fy, fs),
                         "det_far1": float(np.mean(det)), "recall_llr0": tp, "fpr_file_llr0": fpr,
                         "real_chunk_fa_llr0": float((real_ch[k] > 0).mean())}
                    rows.append(r)
                    line += f" | {g[:5]} {r['file_eer']*100:4.1f}/{r['det_far1']*100:5.1f}/{tp*100:3.0f}·{fpr*100:2.0f}"
                print(line + f"  | 진짜 1초 오탐 {(real_ch[k] > 0).mean()*100:4.1f}%", flush=True)
    if not a.limit:
        out = ROOT / f"data/stats/fuse_eval_mic_{tag}.csv"
        with open(out, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        print("\n->", out)
    print("고르는 기준: 학습 생성기(melo·gptso·xtts) 탐지 + 마이크 조건의 '진짜 1초 오탐'. qwen3·cosyv 는 확인용")


if __name__ == "__main__":
    main()
