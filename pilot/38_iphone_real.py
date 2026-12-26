"""실제 iPhone 마이크로 들어온 사람 목소리(Real)를 학습용 구간으로 자른다 (E9 용).

    python pilot/38_iphone_real.py

원천 (화자별):
  B  data/live_dump 의 실통화 덤프 (caller.wav) — 서버가 실제로 받은 소리 그대로
  A  VoiceGuard/A_녹음_아이폰표준/*.m4a  (음성메모)
  C  VoiceGuard/C_녹음*/*.m4a           (음성메모)
  컴퓨터 녹음(A_컴퓨터_녹음)은 iPhone 이 아니라 뺌. C_real 은 스피커 재생이라 뺌.

자르는 규칙은 서버(server/detect/live.py)와 같음: 1초 단위, 20ms 프레임 RMS > -45dBFS 비율이 0.3 이상이면 '말소리'.
연속된 말소리 1초들을 한 구간으로 묶어 -26dBFS 로 맞춰 저장.
→ data/proc/iphone_real/<화자>/<원천>_<번호>.wav, data/proc/iphone_real/manifest.csv
"""
import csv, os, shutil, subprocess, sys, tempfile, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from detect.live import activity, normalize, SR, VAD_MIN_ACTIVE  # noqa: E402

VG = Path(os.environ.get("VG_REC_DIR", str(ROOT / "VoiceGuard")))      # 팀원 녹음 (12/15 에 Downloads 에서 옮김)
DUMP = ROOT / "data/live_dump"
JUNHAENG = {   # 세션 id → 조건 (summary.csv·12/15 통화)
    "7e9a7a85d6c8": "A_ecOn", "3645d284a77b": "A2_ecOn", "cdcf23934c4e": "B_talk",
    "f1d1e8da6839": "R1215_read", "b141582957c1": "R1215_talk",
}
OUT = ROOT / "data/proc/iphone_real"


def read16(p):
    with wave.open(str(p)) as w:
        if w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2:
            return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return None


def load_any(p):
    if p.suffix.lower() == ".wav":
        x = read16(p)
        if x is not None:
            return x
    with tempfile.TemporaryDirectory() as d:
        o = Path(d) / "a.wav"
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(p), "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", str(o)]
        else:
            cmd = ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", str(p), str(o)]
        subprocess.run(cmd, check=True)
        return read16(o)


def segments(x):
    """서버와 같은 1초 격자에서 말소리 1초들이 이어진 구간 [(시작초, 끝초)]"""
    n = len(x) // SR
    v = [activity(x[i * SR:(i + 1) * SR].astype(np.float64)) >= VAD_MIN_ACTIVE for i in range(n)]
    out, s = [], None
    for i, on in enumerate(v + [False]):
        if on and s is None:
            s = i
        elif not on and s is not None:
            out.append((s, i)); s = None
    return out


def sources():
    for sid, cond in JUNHAENG.items():
        fs = sorted(DUMP.glob(f"*_{sid}_caller.wav"))
        if fs:
            yield "B", cond, fs[0]
        else:
            print(f"  (없음) B {cond} {sid}")
    for spk, dirs in [("A", ["A_녹음_아이폰표준"]), ("C", ["C_녹음", "C_녹음_아이폰표준"])]:
        for d in dirs:
            for f in sorted((VG / d).glob("*")):
                if f.suffix.lower() in (".m4a", ".wav", ".caf", ".aac"):
                    yield spk, f"{d}_{f.stem}", f


def main():
    rows = []          # 같은 이름은 덮어씀. 목록은 manifest.csv 만 믿음 (예전 파일이 남아 있어도 학습에 안 들어감)
    for spk, tag, f in sources():
        x = load_any(f)
        for k, (a, b) in enumerate(segments(x)):
            seg = normalize(x[a * SR:b * SR].astype(np.float64))
            p = OUT / spk / f"{tag}_{k:03d}.wav"; p.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(p), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
                w.writeframes((np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes())
            rows.append({"path": str(p.relative_to(ROOT)), "spk": spk, "src": tag, "sec": b - a})
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "spk", "src", "sec"]); w.writeheader(); w.writerows(rows)
    print(f"{'화자':4} {'구간':>5} {'말소리(초)':>9}  파일 수")
    for spk in sorted({r["spk"] for r in rows}):
        R = [r for r in rows if r["spk"] == spk]
        print(f"{spk:4} {len(R):5d} {sum(r['sec'] for r in R):9d}  {len({r['src'] for r in R})}")
    print("->", OUT / "manifest.csv")


if __name__ == "__main__":
    main()
