"""S1 가짜 음성 전처리 — 파일럿과 같은 함수(preprocess.process: 16k → 앞뒤 trim → −26dBFS)
  python pilot/27_preprocess_s1.py [시간제한초]     (numpy·scipy 만 필요)
입력: data/tts/<생성기>/s1_{train,dev}/*.wav  (pilot/s1_real.csv 에서 그 생성기에 배정된 문장만)
출력: data/proc/gen/<생성기>/s1_{train,dev}/*.wav  (09·16 이 쓰는 파일럿 위치와 같은 구조)
이미 있는 파일은 건너뜀. 생성 중인 파일을 건드리지 않도록 60초 안에 바뀐 파일은 다음 실행으로 미룸
"""
import csv, sys, time
from pathlib import Path

import preprocess as P

ROOT = Path(__file__).resolve().parents[1]
GENS = ["melo", "gptsovits", "xtts"]

t0, limit = time.time(), float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
rows = list(csv.DictReader(open(ROOT / "pilot/s1_real.csv", encoding="utf-8")))
stat = {}
for r in rows:
    g, sub, stem = r["gen"], r["subset"], Path(r["file"]).stem
    src, out = ROOT / "data/tts" / g / sub / f"{stem}.wav", ROOT / "data/proc/gen" / g / sub / f"{stem}.wav"
    k = stat.setdefault((g, sub), {"배정": 0, "완료": 0, "새로": 0, "원본 없음": 0, "대기": 0})
    k["배정"] += 1
    if out.exists():
        k["완료"] += 1; continue
    if not src.exists():
        k["원본 없음"] += 1; continue
    if time.time() - src.stat().st_mtime < 60 or time.time() - t0 > limit:
        k["대기"] += 1; continue
    x, _ = P.process(src); P.save(x, out)
    k["완료"] += 1; k["새로"] += 1
for (g, sub), k in sorted(stat.items()):
    print(f"{g:10} {sub:9} " + " ".join(f"{a} {b}" for a, b in k.items()))
if any(k["대기"] for k in stat.values()):
    print("남은 파일이 있음 — 다시 실행하면 이어서")
