"""파일럿 4단계 후속 — TTS 음성을 진짜와 같은 전처리로 처리하고 지표를 비교한다.

입력: data/tts/melo/<subset>/*.wav (MeloTTS 원본 44.1kHz)
출력: data/proc/tts_melo/*.wav, data/stats/preprocess_tts_melo.csv
비교 대상: data/stats/preprocess_real.csv 의 eval 그룹 (같은 문장의 진짜 음성)
"""
import csv, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import preprocess as P
from importlib import import_module

metrics = import_module("03_preprocess_real").metrics


def main() -> None:
    rows = []
    for wav in sorted(Path("data/tts/melo").rglob("*.wav")):
        x0, sr = P.load(wav)
        y, info = P.process(wav)
        P.save(y, f"data/proc/tts_melo/{wav.stem}.wav")
        b, a = metrics(P.to_16k(x0, sr)), metrics(y)
        rows.append({"group": "tts_melo", "subset": wav.parent.name, "file": wav.stem, **info,
                     **{f"before_{k}": v for k, v in b.items()},
                     **{f"after_{k}": v for k, v in a.items()}})
    with open("data/stats/preprocess_tts_melo.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files -> data/proc/tts_melo/, data/stats/preprocess_tts_melo.csv")


if __name__ == "__main__":
    main()
