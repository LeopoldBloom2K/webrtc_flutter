"""실시간 탐지 덤프(wav+csv) 요약 — 실기기 오탐 원인 분리 실험용.

    python tests/analyze_dump.py                   # 가장 최근 통화 1건
    python tests/analyze_dump.py --last 3          # 최근 3건
    python tests/analyze_dump.py --tag caller=A_human_ecOn --tag callee=A_human_ecOn
        → 최근 1건을 조건 이름과 함께 <dump>/summary.csv 에 누적 저장

역할(caller/callee) = 그 사람 마이크에서 서버로 올라온 음성. 탐지 결과는 상대에게 표시된다.
"""
import argparse, csv, glob, os, wave
import numpy as np

SR = 16000
CLIP = 0.99      # |x| > 0.99 를 잘림으로 본다
QUIET = -30.0    # rms_dbfs 가 이보다 작으면 '조용한 청크'


def load_wav(path):
    with wave.open(path) as w:
        assert w.getframerate() == SR, f"{path}: {w.getframerate()}Hz"
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return x.astype(np.float32) / 32768


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def role_stats(prefix, role):
    x = load_wav(f"{prefix}_{role}.wav")
    rows = load_csv(f"{prefix}_{role}.csv")
    scored = [r for r in rows if r["llr"] != ""]
    llr = np.array([float(r["llr"]) for r in scored])
    rms = np.array([float(r["rms_dbfs"]) for r in scored])
    clip_s = np.array([(np.abs(x[int(float(r["t_s"]) * SR):int(float(r["t_s"]) * SR) + SR]) > CLIP).mean() * 100
                       for r in scored])
    first = lambda st: next((float(r["t_s"]) for r in rows if r["state"] == st), None)

    def m(mask):
        return (f"{llr[mask].mean():+.2f} (n={mask.sum()})") if mask.any() else "-"

    return dict(
        dur=len(x) / SR, clip=(np.abs(x) > CLIP).mean() * 100,
        rms_med=float(np.median(rms)) if len(rms) else np.nan,
        n=len(llr), n_all=len(rows),
        llr_mean=float(llr.mean()) if len(llr) else np.nan,
        pos=float((llr > 0).mean() * 100) if len(llr) else np.nan,
        llr_noclip=m(clip_s == 0), llr_clip=m(clip_s > 0),
        llr_loud=m(rms >= QUIET), llr_quiet=m(rms < QUIET),
        t_sus=first("ai_suspected"), t_det=first("ai_detected"),
        final=rows[-1]["state"] if rows else "-",
    ), x


def xcorr(a, b, max_lag=SR):
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    if n == 0 or not a.any() or not b.any():
        return np.nan, 0
    L = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(a, L) * np.conj(np.fft.rfft(b, L)), L)
    c /= np.linalg.norm(a) * np.linalg.norm(b)
    lags = np.r_[np.arange(0, max_lag), np.arange(L - max_lag, L)]
    k = lags[np.argmax(np.abs(c[lags]))]
    return float(abs(c[k])), int(k if k < L // 2 else k - L)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--dir", default=os.path.join(here, "..", "..", "data", "live_dump"))
    ap.add_argument("--last", type=int, default=1)
    ap.add_argument("--tag", action="append", default=[], help="role=조건이름 (최근 1건에만 적용)")
    a = ap.parse_args()

    prefixes = sorted({p[: p.rindex("_")] for p in glob.glob(os.path.join(a.dir, "*_c*.csv"))})
    tags = dict(t.split("=", 1) for t in a.tag)
    out = []
    for prefix in prefixes[-a.last:]:
        print(f"\n=== {os.path.basename(prefix)} ===")
        sig = {}
        for role in ("caller", "callee"):
            if not os.path.exists(f"{prefix}_{role}.csv"):
                continue
            s, sig[role] = role_stats(prefix, role)
            if s["n"] == 0:
                print(f"[{role}] {s['dur']:.1f}s  채점된 청크 없음(무음)")
                sig.pop(role)
                continue
            print(f"[{role}] {s['dur']:.1f}s  잘림 {s['clip']:.2f}%  발화 RMS 중앙값 {s['rms_med']:.1f} dBFS  "
                  f"채점 {s['n']}/{s['n_all']}청크")
            print(f"   LLR 평균 {s['llr_mean']:+.2f}   LLR>0 비율 {s['pos']:.0f}%   "
                  f"의심 {s['t_sus']}s  확정 {s['t_det']}s  최종 {s['final']}")
            print(f"   잘림 없는 초 {s['llr_noclip']}  | 잘린 초 {s['llr_clip']}")
            print(f"   큰 소리 청크 {s['llr_loud']}  | 조용한 청크(<{QUIET:.0f}dB) {s['llr_quiet']}")
            if prefix == prefixes[-1] and role in tags:
                out.append(dict(session=os.path.basename(prefix), role=role, cond=tags[role],
                                **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}))
        if len(sig) == 2:
            c, lag = xcorr(sig["caller"], sig["callee"])
            print(f"[두 마이크 상관] {c:.2f} (지연 {lag / SR * 1000:+.0f}ms)  ← 0.1 이상이면 서로의 소리가 섞임")
            for r in out:
                r["xcorr"] = round(c, 3)

    if out:
        path = os.path.join(a.dir, "summary.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            if new:
                w.writeheader()
            w.writerows(out)
        print(f"\n→ {path} 에 {len(out)}행 추가")


if __name__ == "__main__":
    main()
