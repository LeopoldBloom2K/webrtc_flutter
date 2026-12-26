"""녹음 경로 평가셋 채점 — 같은 문장을 디지털 원본과 재녹음(cut 결과) 두 경로로 채점해 비교한다.

    python tests/score_micpath.py                 # 현재 서버 모델(E5b+E6m), mac30, half a
    python tests/score_micpath.py --cond mac30 --half a --tag base

채점은 서버와 똑같이 한다: 1초 청크(겹침 없음) → detect.live 의 score() (청크마다 −26dBFS 정규화, VAD).
결과: data/eval_micpath/scores_<tag>_<cond>_<half>.csv (청크별) + 요약표 출력.
"""
import argparse, csv, json, os, sys, time, wave
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from detect.live import make_scorer, SR  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRCS = ["real", "melo", "gptsovits", "xtts", "qwen3", "cosyvoice3"]
TRAIN_GENS = ["melo", "gptsovits", "xtts"]        # 판단은 이 3종으로만. qwen3·cosyvoice3 는 보고만


def load(p):
    with wave.open(p) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def digital_path(src, i):
    if src == "real":
        return os.path.join(ROOT, "data/proc/real_eval", i)
    for sub in ("eval_clean", "eval_other"):
        p = os.path.join(ROOT, "data/proc/gen", src, sub, i)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(i)


def auc(neg, pos):
    """P(가짜 점수 > 진짜 점수). 순위 기반."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def eer(neg, pos):
    t = np.unique(np.r_[neg, pos])
    fr = np.array([(np.asarray(pos) < x).mean() for x in t])     # 가짜를 놓친 비율
    fa = np.array([(np.asarray(neg) >= x).mean() for x in t])    # 진짜를 가짜로
    k = int(np.argmin(np.abs(fr - fa)))
    return float((fr[k] + fa[k]) / 2)


def summarize(rows):
    paths = ["digital", "mic"]
    print(f"\n{'경로':8s}{'원천':12s}{'청크':>6s}{'LLR평균':>9s}{'LLR>0':>7s}{'E5b':>7s}{'E6m':>7s}")
    for pk in paths:
        for s in SRCS:
            r = [x for x in rows if x["path"] == pk and x["src"] == s and x["llr"] != ""]
            if not r:
                continue
            l = np.array([float(x["llr"]) for x in r])
            print(f"{pk:8s}{s:12s}{len(r):6d}{l.mean():+9.2f}{(l > 0).mean():7.0%}"
                  f"{np.mean([float(x['l5']) for x in r]):+7.2f}{np.mean([float(x['l6']) for x in r]):+7.2f}")
    print(f"\nReal 대 각 생성기 — AUC (1초 청크 / 문장 평균), 문장 EER")
    print(f"{'원천':12s}" + "".join(f"{pk + ' 청크':>12s}{pk + ' 문장':>12s}{pk + ' EER':>11s}" for pk in paths))
    def utt(pk, s):
        d = {}
        for x in rows:
            if x["path"] == pk and x["src"] == s and x["llr"] != "":
                d.setdefault(x["id"], []).append(float(x["llr"]))
        return [np.mean(v) for v in d.values()]
    def chunks(pk, s):
        return [float(x["llr"]) for x in rows if x["path"] == pk and x["src"] == s and x["llr"] != ""]
    for s in SRCS[1:] + ["학습3종"]:
        gens = TRAIN_GENS if s == "학습3종" else [s]
        line = f"{s:12s}"
        for pk in paths:
            neg_c, neg_u = chunks(pk, "real"), utt(pk, "real")
            pos_c = sum((chunks(pk, g) for g in gens), [])
            pos_u = sum((utt(pk, g) for g in gens), [])
            line += f"{auc(neg_c, pos_c):12.3f}{auc(neg_u, pos_u):12.3f}{eer(neg_u, pos_u):10.1%} "
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="mac30")
    ap.add_argument("--half", default="a")
    ap.add_argument("--tag", default="base", help="결과 파일 이름에 붙일 모델 이름")
    ap.add_argument("--kind", default="fusion", help="fusion(서버 모델) 또는 fake(동작 확인)")
    ap.add_argument("--limit", type=int, default=0, help="원천당 문장 수 제한(시험용)")
    a = ap.parse_args()

    scorer = make_scorer(a.kind)
    cal = getattr(scorer, "cal", {"E5b": (0, 0), "E6m": (0, 0)})
    rows, t0 = [], time.time()
    for s in SRCS:
        meta = json.load(open(os.path.join(ROOT, "data/micpath_set", f"{s}_{a.half}.json")))
        ids = [m["id"] for m in meta["segments"]][: a.limit or None]
        for pk in ("digital", "mic"):
            for i in ids:
                p = digital_path(s, i) if pk == "digital" else os.path.join(ROOT, "data/eval_micpath", a.cond, s, i)
                x = load(p)
                for k in range(len(x) // SR):
                    o = scorer.score(x[k * SR:(k + 1) * SR])
                    l5 = l6 = ""
                    if o["llr"] is not None and o["s_e5b"] is not None:
                        l5 = cal["E5b"][0] * o["s_e5b"] + cal["E5b"][1]
                        l6 = cal["E6m"][0] * o["s_e6m"] + cal["E6m"][1]
                    rows.append({"path": pk, "src": s, "id": i, "k": k, "rms": o["rms_dbfs"],
                                 "llr": "" if o["llr"] is None else o["llr"], "l5": l5, "l6": l6})
        print(f"  {s:12s} 완료 ({time.time() - t0:5.0f}s)", flush=True)
    out = os.path.join(ROOT, "data/eval_micpath", f"scores_{a.tag}_{a.cond}_{a.half}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"→ {out}")
    summarize([{k: str(v) for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    main()
