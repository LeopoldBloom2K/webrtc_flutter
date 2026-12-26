"""생성기 공통 러너 — 노트북은 '모델 로드'와 synth(row, ref) 만 정의하면 된다.

규칙 (4단계와 동일)
  - 생성기 출력 샘플레이트 그대로 저장. 16k·trim·정규화는 preprocess.py 가 진짜와 같은 함수로 한다
  - 이미 있는 파일은 건너뜀 (끊겨도 다시 실행하면 이어서)
  - 문장 하나 실패해도 계속, 끝에 모아서 보여줌
참조 음성 (화자 복제용)
  - 진짜 발화 자신을 참조로 쓴다 = '피해자 음성 샘플을 가진 공격자' 시나리오. 화자 지름길도 사라짐
  - 원본: data/proc/real_eval/, data/proc/real_long/, data/proc/s1/real_{train,dev}/ (16k, trim, 정규화된 진짜 음성)
  - max_s 보다 길면 앞부분만 잘라 data/ref/<max_s>s/ 에 저장. 이때 참조 문장(전사)은 맞지 않으므로 clipped=True
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def find_root() -> Path:
    r = Path.cwd()
    while not ((r / "pilot").is_dir() and (r / "data").is_dir()):
        if r.parent == r:
            raise FileNotFoundError("webrtc_flutter 루트를 찾지 못했습니다")
        r = r.parent
    return r


ROOT = find_root()
SETS = {"eval": ROOT / "pilot/pilot_eval_200.csv", "long": ROOT / "pilot/pilot_long.csv", "s1": ROOT / "pilot/s1_real.csv"}  # s1: 26_select_s1.py


def load_rows(*sets: str) -> list[dict]:
    rows = []
    for s in sets:
        rows += list(csv.DictReader(open(SETS[s], encoding="utf-8")))
    return rows


def stem(row: dict) -> str:
    return Path(row["file"]).stem


def real_wav(row: dict) -> Path:
    d = {"long": "real_long", "s1_train": "s1/real_train", "s1_dev": "s1/real_dev"}.get(row["subset"], "real_eval")
    return ROOT / "data/proc" / d / f"{stem(row)}.wav"


def ref_clip(row: dict, max_s: float) -> tuple[Path, float, bool]:
    """(참조 wav 경로, 길이 초, 잘렸는지). 잘렸으면 전사와 내용이 다르다."""
    src = real_wav(row)
    sr, x = wavfile.read(src)
    if len(x) <= max_s * sr:
        return src, len(x) / sr, False
    out = ROOT / f"data/ref/{max_s:g}s/{stem(row)}.wav"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(out, sr, x[: int(max_s * sr)])
    return out, max_s, True


FIELDS = ["file", "subset", "text_tts", "ref_s", "ref_clipped", "sr", "audio_dur_s", "gen_time_s", "rtf", "device"]


def run(name: str, rows: list[dict], synth, device: str, ref_max_s: float | None = 10.0,
        limit: int | None = None, progress: int = 25) -> None:
    """synth(row, ref_path_or_None, ref_clipped) -> (float32 오디오, 샘플레이트)"""
    out_root = ROOT / "data/tts" / name
    log = ROOT / f"data/stats/tts_{name}.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    new = not log.exists()
    done = skipped = 0
    errors = []
    todo = rows[:limit] if limit else rows
    with open(log, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, r in enumerate(todo, 1):
            out = out_root / r["subset"] / f"{stem(r)}.wav"
            if out.exists():
                skipped += 1
                continue
            ref, ref_s, clipped = ref_clip(r, ref_max_s) if ref_max_s else (None, 0.0, False)
            try:
                t0 = time.perf_counter()
                audio, sr = synth(r, ref, clipped)
                gen = time.perf_counter() - t0
            except Exception as e:
                errors.append((r["file"], repr(e)[:300]))
                continue
            audio = np.asarray(audio, dtype=np.float32).ravel()
            out.parent.mkdir(parents=True, exist_ok=True)
            wavfile.write(out, int(sr), (np.clip(audio, -1, 1) * 32767).astype("<i2"))
            dur = len(audio) / sr
            w.writerow({"file": out.name, "subset": r["subset"], "text_tts": r["text_tts"],
                        "ref_s": round(ref_s, 2), "ref_clipped": clipped, "sr": int(sr),
                        "audio_dur_s": round(dur, 3), "gen_time_s": round(gen, 3),
                        "rtf": round(gen / max(dur, 1e-6), 3), "device": device})
            fh.flush()
            done += 1
            if i % progress == 0:
                print(f"{i}/{len(todo)}")
    print(f"[{name}] 생성 {done}, 건너뜀 {skipped}, 실패 {len(errors)}")
    for f, e in errors[:10]:
        print("  실패:", f, e)


def summary(name: str) -> None:
    log = ROOT / f"data/stats/tts_{name}.csv"
    R = list(csv.DictReader(open(log, encoding="utf-8")))
    for sub in sorted({r["subset"] for r in R}):
        S = [r for r in R if r["subset"] == sub]
        rtf = np.array([float(r["rtf"]) for r in S]); d = np.array([float(r["audio_dur_s"]) for r in S])
        print(f"[{name}/{sub}] {len(S)}개 | sr {sorted({r['sr'] for r in S})} | 장치 {sorted({r['device'] for r in S})} | "
              f"음성 {d.sum()/60:.1f}분 | RTF 평균 {rtf.mean():.2f} 최대 {rtf.max():.2f} | 참조 잘림 {sum(r['ref_clipped']=='True' for r in S)}")


def length_check(name: str) -> None:
    """같은 문장의 진짜 대비 길이 비. 너무 짧으면 문장이 잘렸거나 건너뛴 것 (긴 문장에서 흔함)."""
    log = ROOT / f"data/stats/tts_{name}.csv"
    R = list(csv.DictReader(open(log, encoding="utf-8")))
    ratio = []
    for r in R:
        sr, x = wavfile.read(real_wav(r))
        ratio.append((float(r["audio_dur_s"]) / (len(x) / sr), r["file"], r["subset"]))
    ratio.sort()
    v = np.array([a for a, *_ in ratio])
    print(f"[{name}] 생성/진짜 길이 비: 중앙 {np.median(v):.2f}, p5 {np.percentile(v,5):.2f}, p95 {np.percentile(v,95):.2f}")
    print("  가장 짧은 5개 (잘림 의심):", [(f, s, round(a, 2)) for a, f, s in ratio[:5]])


def ref_pad(path: Path, min_s: float) -> Path:
    """참조 음성이 min_s 보다 짧으면 끝에 무음을 붙인 사본 경로 (GPT-SoVITS 는 3~10초만 받음)."""
    sr, x = wavfile.read(path)
    if len(x) >= min_s * sr:
        return path
    out = ROOT / f"data/ref/pad{min_s:g}s/{Path(path).stem}.wav"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(out, sr, np.r_[x, np.zeros(int(min_s * sr) - len(x) + int(0.05 * sr), x.dtype)])
    return out
