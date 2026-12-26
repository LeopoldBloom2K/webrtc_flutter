"""Precision·Recall·F1 — 각 모델이 저장한 청크 점수로 계산 (다시 채점하지 않음, numpy 만 필요)
  python pilot/34_metrics.py                    # 있는 모델 모두 (E0 = 파일럿 공개 가중치 점수)
  python pilot/34_metrics.py E2,E6m,E5          # 일부만
입력: data/models/s1_<모델>/eval_chunk_scores.csv (29 가 고정 평가 때 저장), E0 는 data/stats/aasist_chunk_scores.csv
'가짜'를 양성(positive)으로 본다. 점수는 클수록 가짜.
  Recall    = 가짜 중 가짜로 잡은 비율 (= 탐지율)
  Precision = 가짜라고 판정한 것 중 실제 가짜 비율
  F1        = 둘의 조화평균
판정 단위: 파일(1초 청크 점수 평균) / 1초 청크 / long 20초 창(앞 20청크 평균) — 09·29 와 같은 정의
임계값 두 가지
  [기본 0]  점수 > 0 = 가짜 (모델 자체의 판정, logit_가짜 > logit_진짜)
  [오경보 1%] 평가 진짜에서 오경보가 1% 가 되는 값 (단위별로 따로 정함. 평가 진짜로 정한 운영점이므로 '사후 운영점'임을 표기)
쌍 구성: 생성기마다 같은 문장의 진짜·가짜 (1:1). ※ Precision 은 진짜:가짜 비율에 따라 달라짐 — 여기 값은 1:1 기준.
   실제 통화처럼 가짜가 드물면 Precision 은 더 낮아짐 → 비율 1:10 (가짜 1 : 진짜 10) 환산값도 함께 출력
출력: data/stats/metrics_prf.csv
"""
import csv, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN, VAL = ["melo", "gptsovits", "xtts"], ["qwen3", "cosyvoice3"]


def load(model):
    p = ROOT / "data/stats/aasist_chunk_scores.csv" if model == "E0" else ROOT / f"data/models/s1_{model}/eval_chunk_scores.csv"
    if not p.exists():
        return None
    S = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        S.setdefault((r["src"], r["set"], r["stem"]), []).append((int(r["chunk"]), float(r["score"])))
    return {k: np.array([s for _, s in sorted(v)]) for k, v in S.items()}


def units(S, g):
    """{단위: (진짜 점수, 가짜 점수)} — 생성기 g 와 같은 문장의 진짜만"""
    out = {}
    for unit, sset in (("파일", "eval"), ("1초", "eval"), ("20초창", "long")):
        R, Fk = [], []
        for (src, s, st), v in S.items():
            if src != g or s != sset or not v.size:
                continue
            rv = S.get(("real", s, st))
            if rv is None or not rv.size:
                continue
            if unit == "파일":
                R.append([rv.mean()]); Fk.append([v.mean()])
            elif unit == "1초":
                R.append(rv); Fk.append(v)
            elif len(v) >= 20 and len(rv) >= 20:
                R.append([rv[:20].mean()]); Fk.append([v[:20].mean()])
        if R:
            out[unit] = (np.concatenate(R), np.concatenate(Fk))
    return out


def prf(r, f, thr, ratio=1.0):
    """ratio = 진짜 수 / 가짜 수 (1:1 이면 1, 가짜 1 : 진짜 10 이면 10)"""
    tp, fp = (f > thr).mean(), (r > thr).mean()           # 비율 (recall, 오경보율)
    rec = tp; prec = tp / (tp + ratio * fp) if tp + fp > 0 else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and np.isfinite(prec) else 0.0
    return rec, prec, f1, fp


def main():
    models = sys.argv[1].split(",") if len(sys.argv) > 1 else ["E0", "E1", "E2", "E3", "E5", "E6", "E6m", "E7"]
    rows = []
    for m in models:
        S = load(m)
        if S is None:
            continue
        for g in TRAIN + VAL:
            for unit, (r, f) in units(S, g).items():
                for tname, thr in (("기본0", 0.0), ("오경보1%", float(np.percentile(r, 99)))):
                    rec, prec, f1, fpr = prf(r, f, thr)
                    _, p10, f110, _ = prf(r, f, thr, 10.0)
                    rows.append({"model": m, "generator": g, "role": "학습" if g in TRAIN else "검증전용", "unit": unit, "threshold": tname,
                                 "thr": round(thr, 3), "recall": rec, "precision": prec, "f1": f1, "fpr": fpr,
                                 "precision_1to10": p10, "f1_1to10": f110, "n_real": len(r), "n_fake": len(f)})
    out = ROOT / "data/stats/metrics_prf.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for unit in ("파일", "1초", "20초창"):
        for tname in ("기본0", "오경보1%"):
            print(f"\n[{unit} · 임계값 {tname}]  Recall / Precision / F1 (%)  — 1:1 쌍" + ("  · 오경보율은 괄호" if tname == "기본0" else ""))
            print(f"{'':6}" + "".join(f"{g[:10]:>22}" for g in TRAIN + VAL) + f"{'검증평균 R/P/F1':>22}")
            for m in models:
                R = [r for r in rows if r["model"] == m and r["unit"] == unit and r["threshold"] == tname]
                if not R:
                    continue
                line = f"{m:6}"
                for g in TRAIN + VAL:
                    x = next((r for r in R if r["generator"] == g), None)
                    line += f"{'-':>22}" if x is None else f"{x['recall']*100:6.1f}/{x['precision']*100:5.1f}/{x['f1']*100:5.1f}" + (f"({x['fpr']*100:3.0f})" if tname == "기본0" else "    ")
                V = [r for r in R if r["role"] == "검증전용"]
                line += f"   {np.mean([v['recall'] for v in V])*100:5.1f}/{np.mean([v['precision'] for v in V])*100:5.1f}/{np.mean([v['f1'] for v in V])*100:5.1f}"
                print(line)
    print("\n※ Precision 은 1:1 기준. 가짜 1 : 진짜 10 환산값은 csv 의 precision_1to10 열\n->", out)


if __name__ == "__main__":
    main()
