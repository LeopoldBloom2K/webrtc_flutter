"""녹음 파일 채점 — 팀원 iPhone 녹음(음성 메모 .m4a), 통화 덤프(.wav) 등을 서버와 똑같이 채점한다.

    python tests/score_files.py ../data/live_rec                     # 폴더 안 음성 파일 전부 (하위 폴더 포함)
    python tests/score_files.py ../data/live_dump/*cdcf2393*_caller.wav   # B 생목소리 덤프
    VOICEGUARD_E5B=E8 VOICEGUARD_E6M=E8m python tests/score_files.py ../data/live_rec   # 새 모델로
    VOICEGUARD_E5B=E8 VOICEGUARD_E6M=E8m VOICEGUARD_FUSE=fuse_E8_E8m_mic.json VOICEGUARD_FUSE_MODE=원본 VOICEGUARD_SINGLE=1 \
        python tests/score_files.py ../data/live_rec                                 # E8 단독, 새 보정

- 16kHz 모노가 아니면 ffmpeg(없으면 macOS afconvert)로 16kHz 모노 16bit 로 바꾼 뒤 채점. 원본은 건드리지 않음
- 정규화는 따로 하지 않음: score() 가 1초 청크마다 −26dBFS 로 맞춤 (서버와 같음)
- 파일 이름이 `이니셜_자세_내용` (예: kdo_ear_read) 이면 화자별·자세별로 묶어서 요약
결과: data/eval_micpath/files_<모델>.csv (청크별) + 파일별·묶음별 표
"""
import argparse, csv, glob, os, shutil, subprocess, sys, tempfile, wave, zlib
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from detect.live import make_scorer, SR  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXTS = (".wav", ".m4a", ".caf", ".aac", ".mp3", ".aiff", ".aif")


def read_wav16(p):
    with wave.open(p) as w:
        if w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2:
            return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return None


def load(p):
    if p.lower().endswith(".wav"):
        x = read_wav16(p)
        if x is not None:
            return x
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "a.wav")
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", p, "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", out]
        elif shutil.which("afconvert"):
            cmd = ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", p, out]
        else:
            raise SystemExit("ffmpeg 또는 afconvert 가 필요합니다")
        subprocess.run(cmd, check=True)
        return read_wav16(out)


def add_noise(x, snr_db, key):
    """원인 확인용: 말소리 프레임 RMS 대비 snr_db 아래로 색잡음(1/f)을 깐다 → 쉼 구간에 방 잡음이 있는 녹음처럼"""
    r = np.random.default_rng(zlib.crc32(key.encode()))
    n = len(x) // 320; e = (x[: n * 320].reshape(n, 320) ** 2).mean(1)
    sp = 10 * np.log10(e + 1e-12) > 10 * np.log10(e.max() + 1e-12) - 30
    speech = np.sqrt(e[sp].mean()) if sp.any() else np.sqrt(e.mean())
    f = np.fft.rfftfreq(len(x), 1 / SR); f[0] = f[1]
    y = np.fft.irfft((r.normal(size=len(f)) + 1j * r.normal(size=len(f))) / np.sqrt(f), len(x))
    return (x + y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * speech / 10 ** (snr_db / 20)).astype(np.float32)


def gate(x, depth_db):
    """원인 확인용: 조용한 프레임(상위 5% 프레임 에너지보다 18dB 아래)을 depth_db 만큼 줄인다 → 잡음 억제된 녹음처럼
    (쉼이 대부분인 통화 덤프에서도 말소리 기준이 흔들리지 않게 상위 5% 를 기준으로 함)"""
    n = len(x) // 320; y = x.copy(); e = 10 * np.log10((x[: n * 320].reshape(n, 320) ** 2).mean(1) + 1e-12)
    q = e < np.percentile(e, 95) - 18
    print(f"    게이트: 프레임 {q.mean():.0%} 를 {depth_db:g}dB 줄임", flush=True)
    y[: n * 320].reshape(n, 320)[q] *= 10 ** (-depth_db / 20)
    return y


def files_of(args):
    out = []
    for a in args:
        if os.path.isdir(a):
            for dp, _, fs in os.walk(a):
                out += [os.path.join(dp, f) for f in fs if f.lower().endswith(EXTS)]
        else:
            out += [f for f in glob.glob(a) if f.lower().endswith(EXTS)]
    return sorted(set(out))


def line(name, l, l5, l6, n_all):
    l = np.asarray(l)
    if not len(l):
        return f"{name:34s}{0:5d}/{n_all:<5d}  (채점된 청크 없음)"
    return (f"{name:34s}{len(l):5d}/{n_all:<5d}{l.mean():+8.2f}{(l > 0).mean():7.0%}"
            f"{np.mean(l5):+8.2f}{np.mean(l6):+8.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--kind", default="fusion", help="fusion(서버 모델) 또는 fake(동작 확인)")
    ap.add_argument("--add-noise", type=float, default=None, metavar="SNR", help="원인 확인: 말소리 대비 SNR dB 의 색잡음 추가")
    ap.add_argument("--gate", type=float, default=None, metavar="DB", help="원인 확인: 쉼 구간을 DB 만큼 줄임(잡음 억제 흉내)")
    ap.add_argument("--suffix", default="", help="결과 파일 이름 뒤에 붙임 (다른 시험의 결과를 덮어쓰지 않게, 예: _clone)")
    a = ap.parse_args()
    fs = files_of(a.paths)
    if not fs:
        raise SystemExit("음성 파일을 찾지 못했습니다")
    scorer = make_scorer(a.kind)
    cal = getattr(scorer, "cal", {"E5b": (0, 0), "E6m": (0, 0)})
    m5, m6 = getattr(scorer, "e5b_name", "E5b"), getattr(scorer, "e6m_name", "E6m")

    rows, per = [], {}
    for p in fs:
        x = load(p); folder = os.path.basename(os.path.dirname(os.path.abspath(p)))
        if a.add_noise is not None:
            x = add_noise(x, a.add_noise, p)
        if a.gate is not None:
            x = gate(x, a.gate)
        name = f"{folder}/{os.path.splitext(os.path.basename(p))[0]}"      # 폴더가 다르면 같은 이름(1번 등)도 따로
        res = []
        for k in range(len(x) // SR):
            o = scorer.score(x[k * SR:(k + 1) * SR])
            r = {"file": name, "k": k, "rms": o["rms_dbfs"], "llr": o["llr"], "l5": "", "l6": ""}
            if o["llr"] is not None:
                r["l5"] = cal["E5b"][0] * o["s_e5b"] + cal["E5b"][1]
                r["l6"] = cal["E6m"][0] * o["s_e6m"] + cal["E6m"][1]
            rows.append(r); res.append(r)
        per[name] = res
        if len(fs) <= 20:
            print(f"  {name}  {len(x) / SR:6.1f}s", flush=True)
    print(f"  파일 {len(fs)}개 채점 완료", flush=True)

    tag = getattr(scorer, "tag", m5 if m6 == "E6m" else f"{m5}+{m6}")
    tag += (f"_noise{a.add_noise:g}" if a.add_noise is not None else "") + (f"_gate{a.gate:g}" if a.gate is not None else "") + a.suffix
    out = os.path.join(ROOT, "data/eval_micpath", f"files_{tag}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def pick(rs):
        v = [r for r in rs if r["llr"] is not None]
        return [r["llr"] for r in v], [r["l5"] for r in v], [r["l6"] for r in v], len(rs)

    head = f"{'':34s}{'채점/전체':>11s}{'LLR평균':>8s}{'LLR>0':>7s}{m5:>8s}{m6:>8s}"
    print(f"\n[채점 {tag}]  LLR>0 = 진짜 녹음이면 오탐 비율 (LLR 열이 판정에 쓰는 값)")
    if len(per) <= 40:
        print(f"파일별\n{head}")
        for name, rs in per.items():
            print(line(name, *pick(rs)))
    groups = {}
    for name, rs in per.items():
        groups.setdefault(f"폴더 {name.split('/')[0]}", []).extend(rs)          # 폴더(화자·녹음 조건)별
        parts = name.split("/")[-1].split("_")
        if len(parts) >= 3 and parts[1] in ("ear", "hand"):
            groups.setdefault(f"화자 {parts[0]}", []).extend(rs)
            groups.setdefault(f"자세 {parts[1]}", []).extend(rs)
            groups.setdefault(f"내용 {parts[2]}", []).extend(rs)
    if groups:
        print(f"\n묶음별\n{head}")
        for g in sorted(groups):
            print(line(g, *pick(groups[g])))
    allr = [r for rs in per.values() for r in rs]
    print(f"\n{head}\n" + line("전체", *pick(allr)))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
