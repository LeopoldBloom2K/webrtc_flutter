"""파일럿 3단계 — 진짜·가짜 모든 출처에 똑같이 적용하는 전처리.

순서: 모노 → 16kHz 리샘플링 → 앞뒤 무음 trim → 에너지 정규화
  - 리샘플링을 먼저: 모든 출처가 같은 샘플레이트에서 같은 VAD 기준으로 잘리게
  - 정규화를 마지막: 잘라낸 무음이 음량 계산에 섞이지 않게
  - trim 은 앞뒤만. 발화 중간의 쉼은 말투의 일부라 남긴다
"""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 16000
FRAME = 320            # 20ms @16k
TRIM_DB = 35.0         # 최대 프레임 대비 이만큼 낮으면 무음
TARGET_DBFS = -26.0    # 정규화 목표 RMS
PEAK_LIMIT = 0.99


def load(path: str | Path) -> tuple[np.ndarray, int]:
    """KsponSpeech .pcm(16k/16bit/LE, 헤더 없음) 또는 .wav → (float64 모노, sr)."""
    path = Path(path)
    if path.suffix.lower() == ".pcm":
        raw = path.read_bytes()
        return np.frombuffer(raw[: len(raw) // 2 * 2], "<i2").astype(np.float64) / 32768.0, SR
    sr, x = wavfile.read(path)
    if x.dtype.kind == "i":
        x = x.astype(np.float64) / float(np.iinfo(x.dtype).max + 1)
    elif x.dtype.kind == "u":
        x = (x.astype(np.float64) - 128.0) / 128.0
    else:
        x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(sr)


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x
    g = gcd(SR, sr)
    return resample_poly(x, SR // g, sr // g)


def trim(x: np.ndarray) -> np.ndarray:
    n = len(x) // FRAME
    if n < 3:
        return x
    e = 10 * np.log10((x[: n * FRAME].reshape(n, FRAME) ** 2).mean(1) + 1e-12)
    on = np.where(e > e.max() - TRIM_DB)[0]
    return x[on[0] * FRAME: (on[-1] + 1) * FRAME]


def normalize(x: np.ndarray) -> tuple[np.ndarray, bool]:
    """RMS 를 TARGET_DBFS 로. 피크가 넘치면 피크 기준으로 낮춘다(limited=True)."""
    rms = np.sqrt((x ** 2).mean()) + 1e-12
    g = 10 ** (TARGET_DBFS / 20) / rms
    limited = np.abs(x).max() * g > PEAK_LIMIT
    if limited:
        g = PEAK_LIMIT / np.abs(x).max()
    return x * g, bool(limited)


def process(path: str | Path) -> tuple[np.ndarray, dict]:
    x, sr = load(path)
    x = to_16k(x, sr)
    before = len(x)
    x = trim(x)
    x, limited = normalize(x)
    return x, {"src_sr": sr, "dur_in_s": before / SR, "dur_out_s": len(x) / SR,
               "trimmed_s": (before - len(x)) / SR, "limited": limited}


def save(x: np.ndarray, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, SR, (np.clip(x, -1, 1) * 32767).astype("<i2"))
