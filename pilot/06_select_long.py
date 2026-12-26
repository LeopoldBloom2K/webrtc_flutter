"""파일럿 6단계 준비 — 20초 이상 단일 발화 선정 (입력 길이·판정 창 곡선용).

입력: pilot/long_candidates_05.csv (전사로 고른 후보: 05 폴더, 태그·숫자/영문 없음, 100음절 이상)
      원본 위치 RAW_ROOT/KsponSpeech_05/...
처리: 실제 .pcm 을 읽어 preprocess 와 같은 trim 을 적용한 '발화 길이'로 거른다
출력: data/raw/long/*.pcm + .txt (복사), pilot/pilot_long.csv
사용: python pilot/06_select_long.py <RAW_ROOT> <최소초> <최대개수>
"""
import csv, random, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import preprocess as P

SEED = 20261009


def main(raw_root: str, min_s: float, n_max: int) -> None:
    root = Path(raw_root)
    cand = list(csv.DictReader(open("pilot/long_candidates_05.csv", encoding="utf-8")))
    ok, missing = [], 0
    for r in cand:
        pcm = root / r["path"]
        if not pcm.exists():
            missing += 1
            continue
        x, _ = P.load(pcm)
        dur_file, dur_trim = len(x) / P.SR, len(P.trim(x)) / P.SR
        if dur_trim >= min_s:
            ok.append({**r, "dur_file_s": round(dur_file, 2), "dur_trim_s": round(dur_trim, 2)})
    pick = sorted(random.Random(SEED).sample(ok, min(n_max, len(ok))), key=lambda r: r["path"])
    out = Path("data/raw/long")
    out.mkdir(parents=True, exist_ok=True)
    for r in pick:
        src = root / r["path"]
        for ext in (".pcm", ".txt"):
            shutil.copy2(src.with_suffix(ext), out / src.with_suffix(ext).name)
        r["file"] = src.name
    with open("pilot/pilot_long.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "path", "syllables", "dur_file_s", "dur_trim_s", "text_raw", "text_tts"])
        w.writeheader()
        w.writerows(pick)
    print(f"후보 {len(cand)} | 파일 없음 {missing} | trim 후 {min_s}s 이상 {len(ok)} | 선택 {len(pick)} -> data/raw/long/, pilot/pilot_long.csv")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]))
