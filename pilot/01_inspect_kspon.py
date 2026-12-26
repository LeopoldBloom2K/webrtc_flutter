"""파일럿 1단계 — KsponSpeech .pcm/.txt 형식과 분포 점검.

사용: python pilot/01_inspect_kspon.py data/raw data/stats/kspon_inspect.csv
.pcm 은 헤더 없는 16kHz / 16bit / little-endian 모노로 가정한다 (샘플 1개로 확인).
"""
import csv, sys
from pathlib import Path
import numpy as np

SR = 16000
FRAME = 320  # 20ms


def read_txt(p: Path) -> tuple[str, str]:
    raw = p.read_bytes()
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc).strip(), enc
        except UnicodeDecodeError:
            pass
    return "", "unknown"


def inspect(pcm: Path) -> dict:
    raw = pcm.read_bytes()
    x = np.frombuffer(raw[: len(raw) // 2 * 2], "<i2").astype(np.float64) / 32768.0
    r = {"file": pcm.name, "bytes": len(raw), "odd_bytes": len(raw) % 2, "dur_s": len(x) / SR}
    if len(x) < FRAME * 5:
        return r
    fr = x[: len(x) // FRAME * FRAME].reshape(-1, FRAME)
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    sp = np.where(e > e.max() - 40)[0]
    S = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    c = np.cumsum(S) / S.sum()
    r.update(
        peak=float(np.abs(x).max()),
        rms_db=float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12)),
        clip_pct=float(100 * (np.abs(x) > 0.999).mean()),
        lead_s=sp[0] * FRAME / SR,
        trail_s=(len(e) - 1 - sp[-1]) * FRAME / SR,
        speech_pct=float(100 * (e > e.max() - 40).mean()),
        hf4k_db=float(10 * np.log10(S[f >= 4000].sum() / S.sum() + 1e-20)),
        f99_hz=float(f[np.searchsorted(c, 0.99)]),
    )
    return r


def main(src: str, out: str) -> None:
    rows = []
    for pcm in sorted(Path(src).rglob("*.pcm")):
        r = inspect(pcm)
        txt = pcm.with_suffix(".txt")
        r["text"], r["enc"] = read_txt(txt) if txt.exists() else ("", "missing")
        rows.append(r)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "file", k))
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
