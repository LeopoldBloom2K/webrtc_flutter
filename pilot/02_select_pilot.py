"""파일럿 2단계 — 공식 eval 에서 평가용 발화 선정 (eval_clean, eval_other 각 N개).

사용: python pilot/02_select_pilot.py 100 pilot/pilot_eval_200.csv
입력: data/stats/kspon_inspect_eval_{clean,other}.csv (1단계 결과), data/eval/eval_*.trn
"""
import csv, random, re, sys
from collections import Counter

TAG = re.compile(r"\b[bnolu]/")
DUAL = re.compile(r"\(([^()]*)\)/\(([^()]*)\)")
SEED = 20261009
MIN_DUR = 2.0
MIN_CHARS = 8


def tts_text(t: str) -> str:
    """ETRI 전사 → TTS 입력. 이중전사는 발음 형태(뒤), 기호 제거."""
    t = DUAL.sub(r"\2", t)
    t = re.sub(r"[/+*]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def main(n: int, out: str) -> None:
    rows, reasons = [], Counter()
    for sub in ("clean", "other"):
        trn = {}
        for line in open(f"data/eval/eval_{sub}.trn", encoding="utf-8"):
            p, t = line.rstrip("\n").split(" :: ", 1)
            trn[p.rsplit("/", 1)[1]] = t
        pool = []
        for r in csv.DictReader(open(f"data/stats/kspon_inspect_eval_{sub}.csv", encoding="utf-8")):
            raw = trn[r["file"]]
            txt = tts_text(raw)
            if TAG.search(raw):
                reasons[f"{sub}: 태그"] += 1
            elif float(r["dur_s"]) < MIN_DUR:
                reasons[f"{sub}: 2초 미만"] += 1
            elif re.search(r"[0-9A-Za-z]", txt):
                reasons[f"{sub}: 숫자/영문 남음"] += 1
            elif len(re.sub(r"[^가-힣]", "", txt)) < MIN_CHARS:
                reasons[f"{sub}: 한글 {MIN_CHARS}자 미만"] += 1
            else:
                pool.append({"subset": f"eval_{sub}", "file": r["file"], "dur_s": r["dur_s"],
                             "text_raw": raw, "text_tts": txt})
        reasons[f"{sub}: 후보"] = len(pool)
        rows += random.Random(SEED).sample(pool, n)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k, v in sorted(reasons.items()):
        print(f"{k:22} {v}")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
