"""녹음 경로(스피커 → iPhone 마이크) 평가셋 — 재생용 음원 만들기와 통화 덤프에서 문장별로 잘라내기.

    python tests/micpath_set.py make
        → data/micpath_set/<원천>_<half>.wav + .json   (원천 6종 × half a/b, 각 약 8분)
          half a = 개발용(증강 설계 판단), half b = 최종 시험용(마지막에 한 번만 본다)
    python tests/micpath_set.py cut --src real_a --cond mac30
        → 가장 최근 통화 덤프(caller)에서 문장마다 위치를 찾아
          data/eval_micpath/<cond>/<원천>/<id>.wav 로 저장, 정렬 품질 출력
          (--session 으로 덤프 지정 가능)

같은 문장 ID 를 모든 원천에 쓰고, 음량은 -26 dBFS 로 맞춘다 (make_replay_set 과 같은 규칙).
"""
import argparse, glob, json, os, wave
import numpy as np

SR, TARGET, GAP, LEAD = 16000, -26.0, 1.0, 2.0
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GENS = ["melo", "gptsovits", "xtts", "qwen3", "cosyvoice3"]
SET_DIR = os.path.join(ROOT, "data", "micpath_set")


def load(p):
    with wave.open(p) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1, p
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def save(p, x):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with wave.open(p, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def src_path(src, i):
    if src == "real":
        return os.path.join(ROOT, "data/proc/real_eval", i)
    for sub in ("eval_clean", "eval_other"):
        p = os.path.join(ROOT, "data/proc/gen", src, sub, i)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{src} {i}")


def make():
    ids = sorted(os.listdir(os.path.join(ROOT, "data/proc/real_eval")))
    ids = list(np.random.default_rng(0).permutation(ids))
    halves = {"a": ids[:len(ids) // 2], "b": ids[len(ids) // 2:]}
    for src in ["real"] + GENS:
        for h, hid in halves.items():
            parts, segs, pos = [np.zeros(int(LEAD * SR), np.float32)], [], int(LEAD * SR)
            for i in hid:
                x = load(src_path(src, i))
                x = x * 10 ** ((TARGET - 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)) / 20)
                segs.append({"id": i, "start": pos, "len": len(x)})
                parts += [x, np.zeros(int(GAP * SR), np.float32)]
                pos += len(x) + int(GAP * SR)
            name = f"{src}_{h}"
            save(os.path.join(SET_DIR, name + ".wav"), np.concatenate(parts))
            json.dump({"sr": SR, "segments": segs}, open(os.path.join(SET_DIR, name + ".json"), "w"))
            print(f"{name:14s} {len(segs)}문장 {pos / SR / 60:4.1f}분")


HOP = 160  # 10ms


def env(x):
    """10ms 프레임 로그 에너지 포락선. 방 울림·스피커 극성 반전에도 모양이 유지된다."""
    n = len(x) // HOP
    e = 10 * np.log10((x[:n * HOP].reshape(n, HOP) ** 2).mean(1) + 1e-12)
    e = np.maximum(e, e.max() - 35)   # 35dB 아래(쉼·잡음 바닥)는 같은 값으로 — 디지털 무음과 방 잡음 차이를 지운다
    return e - e.mean()


def xcorr_peak(ref, sig):
    """sig 안에서 ref 가 가장 잘 맞는 시작 위치(샘플, 10ms 단위)와 포락선 정규화 상관."""
    r, g = env(ref), env(sig)
    n = 1 << int(np.ceil(np.log2(len(r) + len(g))))
    c = np.fft.irfft(np.fft.rfft(g, n) * np.conj(np.fft.rfft(r, n)), n)[:len(g) - len(r) + 1]
    k = int(np.argmax(c))
    seg = g[k:k + len(r)] - g[k:k + len(r)].mean()
    return k * HOP, float(c[k] / (np.linalg.norm(r) * np.linalg.norm(seg) + 1e-9))


def cut(a):
    dump = os.path.join(ROOT, "data", "live_dump")
    if a.session:
        rec_p = glob.glob(os.path.join(dump, f"*{a.session}*_caller.wav"))[0]
    else:
        rec_p = sorted(glob.glob(os.path.join(dump, "*_caller.wav")))[-1]
    rec = load(rec_p)
    meta = json.load(open(os.path.join(SET_DIR, a.src + ".json")))
    orig = load(os.path.join(SET_DIR, a.src + ".wav"))
    src = a.src.rsplit("_", 1)[0]
    # 전체 시작 위치: 원본 앞 30초를 녹음 앞 3분 안에서 찾는다
    head = orig[int(LEAD * SR):int((LEAD + 30) * SR)]
    k0, c0 = xcorr_peak(head, rec[:int(180 * SR)])
    off = k0 - int(LEAD * SR)
    print(f"{os.path.basename(rec_p)}  시작 오프셋 {off / SR:+.2f}s  상관 {c0:.2f}")
    out = os.path.join(ROOT, "data", "eval_micpath", a.cond, src)
    win, cs, n_bad, offs = int(0.3 * SR), [], 0, []
    for s in meta["segments"]:
        ref = orig[s["start"]:s["start"] + s["len"]]
        lo = max(0, s["start"] + off - win)
        hi = min(len(rec), s["start"] + off + s["len"] + win)
        if hi - lo < len(ref):
            print(f"  {s['id']} 녹음 끝을 넘음 — 통화가 일찍 끝났는지 확인"); n_bad += 1; continue
        k, c = xcorr_peak(ref, rec[lo:hi])
        off = lo + k - s["start"]          # 시계 차이(drift)를 따라간다
        if offs and abs(off - offs[-1]) > 0.03 * SR:   # 정상이면 문장 사이 오프셋은 거의 안 변한다
            n_bad += 1; print(f"  {s['id']} 오프셋이 {(off - offs[-1]) / SR * 1000:+.0f}ms 튐 (상관 {c:.2f}) — 확인 필요")
        cs.append(c); offs.append(off)
        save(os.path.join(out, s["id"]), rec[lo + k:lo + k + len(ref)])
    cs = np.array(cs)
    print(f"  오프셋 변화: 처음 {offs[0] / SR:+.3f}s → 끝 {offs[-1] / SR:+.3f}s")
    print(f"→ {out}  {len(cs)}문장  포락선 상관 중앙값 {np.median(cs):.2f}  튐/누락 {n_bad}  (0 이면 정상)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "cut"])
    ap.add_argument("--src", help="예: real_a, xtts_b")
    ap.add_argument("--cond", default="mac30", help="녹음 조건 이름 (재생 장치·거리)")
    ap.add_argument("--session", help="덤프 세션 ID 일부 (기본: 가장 최근)")
    a = ap.parse_args()
    make() if a.cmd == "make" else cut(a)
