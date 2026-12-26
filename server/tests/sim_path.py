"""T2 — 마이크 경로 흉내 분해 시험 (재학습 없음, 현재 서버 모델로 채점)

디지털 eval 음성에 변형을 '하나씩' 걸고 서버와 똑같이 채점해, 실제 iPhone 생목소리(B)의
점수 이동(디지털 Real −5.74 → B +0.66, 약 +6.4)을 어느 요소가 재현하는지 본다.

    python tests/sim_path.py --conds T2-0,T2-1 --srcs real        # 첫 실행: 숫자 확인용 (몇 분)
    python tests/sim_path.py                                      # 전체: 5조건 × Real + 학습 3종
    python tests/sim_path.py --conds DRR-10,DRR0,DRR5,DRR10,DRR15,DRR20 --srcs real,xtts   # 울림 세기 훑기

조건 (변형은 발화 전체에 건 뒤 1초로 자른다 — 울림 꼬리가 청크 경계에서 끊기지 않게)
  T2-0  없음 (기준)
  T2-1  mic_eq  : 고역 차단 80~300Hz + (0.7 확률) 저역 6~7.8kHz + 피킹 EQ 2개 ±6dB   (pilot/augment.py 와 같음)
  T2-2  room    : 합성 RIR 만 (지수 감쇠 잡음, RT60 0.1~0.4s). replay() 에서 대역통과·포화·잡음을 뺀 것
  T2-3  noise   : 색잡음, SNR 15~25dB (B 실측: 발화 −29.9dB, 잡음 바닥 약 −48dB → 약 18dB)
  T2-4  room → mic_eq → noise (실제 경로 순서: 방 → 마이크 → 잡음)
  DRR<n> 울림 세기 지정: 직접음이 잔향보다 n dB 큼 (RT60 0.2~0.5s). T2-2 의 합성 RIR 은 DRR 약 −19dB(−23~−15, 잔향이 압도적)
난수는 파일 이름으로 고정 → 조건끼리 같은 파일은 같은 무작위 값, 다시 돌려도 같은 숫자.
결과: data/eval_micpath/sim_<조건들>.csv (청크별) + 요약표
"""
import argparse, csv, os, sys, time, wave, zlib
import numpy as np
from scipy.signal import butter, sosfilt, lfilter, fftconvolve

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from detect.live import make_scorer, SR  # noqa: E402
sys.path.insert(0, os.path.dirname(__file__))
from score_micpath import auc, eer, digital_path  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRAIN_GENS = ["melo", "gptsovits", "xtts"]
B_SHIFT = 0.66 - (-5.74)          # 실측 목표: 디지털 Real → B 생목소리


# ---------- 변형 (pilot/augment.py 의 함수를 그대로 옮김, room 만 새로 분리) ----------
def rms(x): return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def colored_noise(n, beta, rng):
    f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1]
    spec = (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) / f ** (beta / 2)
    y = np.fft.irfft(spec, n); return y / rms(y)


def peaking(x, f0, gain_db, q):
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f0 / SR; al = np.sin(w) / (2 * q)
    b = [1 + al * A, -2 * np.cos(w), 1 - al * A]; a = [1 + al / A, -2 * np.cos(w), 1 - al / A]
    return lfilter(np.array(b) / a[0], np.array(a) / a[0], x)


def mic_eq(x, r):
    x = sosfilt(butter(2, r.uniform(80, 300), "highpass", fs=SR, output="sos"), x)
    if r.random() < 0.7:
        x = sosfilt(butter(4, r.uniform(6000, 7800), "lowpass", fs=SR, output="sos"), x)
    for _ in range(2):
        x = peaking(x, r.uniform(300, 6000), r.uniform(-6, 6), r.uniform(0.7, 2.0))
    return x


def room(x, r):
    t = np.arange(int(r.uniform(0.1, 0.4) * SR)) / SR
    rir = r.normal(size=len(t)) * np.exp(-6.9 * t / t[-1]); rir[0] = 1 / r.uniform(0.3, 0.8)
    return fftconvolve(x, rir / np.abs(rir).max())[: len(x)]


def room_drr(x, r, drr_db):
    """직접음 대 잔향 에너지 비(DRR)를 정해 거는 울림. RT60 0.2~0.5s, 잔향은 2ms 뒤부터.
    폰을 입 가까이 대고 말하면 직접음이 압도적(DRR 큼), 방 건너편 스피커는 잔향이 큼(DRR 작음)."""
    n = int(r.uniform(0.2, 0.5) * SR)
    t = np.arange(n) / SR
    tail = r.normal(size=n) * np.exp(-6.9 * t / t[-1]); tail[: int(0.002 * SR)] = 0
    tail *= np.sqrt(1.0 / (np.sum(tail ** 2) * 10 ** (drr_db / 10)))
    tail[0] = 1.0                                              # 직접음 (에너지 1)
    return fftconvolve(x, tail)[: len(x)]


def noise(x, r):
    return x + colored_noise(len(x), r.uniform(0.5, 2.0), r) * rms(x) / 10 ** (r.uniform(15, 25) / 20)


CONDS = {
    "T2-0": lambda x, r: x,
    "T2-1": mic_eq,
    "T2-2": room,
    "T2-3": noise,
    "T2-4": lambda x, r: noise(mic_eq(room(x, r), r), r),
}


def cond_fn(name):
    """T2-0~T2-4, 또는 DRR<dB> (예: DRR10 = 직접음이 잔향보다 10dB 큼)"""
    if name in CONDS:
        return CONDS[name]
    if name.startswith("DRR"):
        d = float(name[3:])
        return lambda x, r: room_drr(x, r, d)
    raise ValueError(name)


def load(p):
    with wave.open(p) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768


def ids_of(src):
    if src == "real":
        return sorted(os.listdir(os.path.join(ROOT, "data/proc/real_eval")))
    out = []
    for sub in ("eval_clean", "eval_other"):
        d = os.path.join(ROOT, "data/proc/gen", src, sub)
        out += sorted(f for f in os.listdir(d) if f.endswith(".wav")) if os.path.isdir(d) else []
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--srcs", default="real," + ",".join(TRAIN_GENS))
    ap.add_argument("--kind", default="fusion", help="fusion(서버 모델) 또는 fake(동작 확인)")
    ap.add_argument("--limit", type=int, default=0, help="원천당 파일 수 제한(시험용)")
    a = ap.parse_args()
    conds, srcs = a.conds.split(","), a.srcs.split(",")

    scorer = make_scorer(a.kind)
    cal = getattr(scorer, "cal", {"E5b": (0, 0), "E6m": (0, 0)})
    rows, t0 = [], time.time()
    for c in conds:
        for s in srcs:
            for i in ids_of(s)[: a.limit or None]:
                r = np.random.default_rng(zlib.crc32(i.encode()))      # 파일마다 고정 (조건 간 같은 값)
                x = cond_fn(c)(load(digital_path(s, i)), r).astype(np.float32)
                for k in range(len(x) // SR):
                    o = scorer.score(x[k * SR:(k + 1) * SR])
                    if o["llr"] is None:
                        continue
                    rows.append({"cond": c, "src": s, "id": i, "k": k, "llr": o["llr"],
                                 "l5": cal["E5b"][0] * o["s_e5b"] + cal["E5b"][1],
                                 "l6": cal["E6m"][0] * o["s_e6m"] + cal["E6m"][1]})
            print(f"  {c} {s:10s} 완료 ({time.time() - t0:5.0f}s)", flush=True)

    tag = getattr(scorer, "e5b_name", "E5b")        # VOICEGUARD_E5B=E8 이면 E5b 자리에 E8 → 파일 이름·기준값도 E8 것만
    if getattr(scorer, "e6m_name", "E6m") != "E6m":
        tag += "+" + scorer.e6m_name
    pre = "sim_" if tag == "E5b" else f"sim_{tag}_"
    out = os.path.join(ROOT, "data/eval_micpath", f"{pre}{'_'.join(conds)}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"→ {out}")

    base_rows = []
    if "T2-0" not in conds:                        # 기준(T2-0)은 이전 실행 결과를 재사용
        import glob
        for f in sorted(glob.glob(os.path.join(ROOT, "data/eval_micpath", f"{pre}T2-0*.csv"))):
            base_rows = [x for x in csv.DictReader(open(f)) if x["cond"] == "T2-0" and x["src"] in srcs]
        print(f"  기준 T2-0: 이전 결과에서 {len(base_rows)}청크 사용" if base_rows else "  기준 T2-0 없음 — 이동은 nan")

    def get(c, s, key="llr"):
        src_rows = rows + base_rows if c == "T2-0" else rows
        return np.array([float(x[key]) for x in src_rows if x["cond"] == c and x["src"] == s])

    print(f"\n[E5b 자리 = {tag}]  {'E5b' if tag == 'E5b' else tag + ' 열은 E5b 보정값을 그대로 씀 → 절대값보다 이동 폭으로 비교'}")
    print(f"{'조건':6s}{'원천':11s}{'청크':>6s}{'LLR평균':>9s}{'LLR>0':>7s}{tag:>7s}{'E6m':>7s}{'이동':>8s}{'B 재현':>8s}")
    for c in conds:
        for s in srcs:
            l = get(c, s)
            if not len(l):
                continue
            base = get("T2-0", s)
            d = l.mean() - base.mean() if len(base) else float("nan")
            rep = f"{d / B_SHIFT:7.0%}" if s == "real" and len(base) else ""
            print(f"{c:6s}{s:11s}{len(l):6d}{l.mean():+9.2f}{(l > 0).mean():7.0%}"
                  f"{get(c, s, 'l5').mean():+7.2f}{get(c, s, 'l6').mean():+7.2f}{d:+8.2f}{rep:>8s}")
    gens = [g for g in TRAIN_GENS if g in srcs]
    if "real" in srcs and gens:
        print(f"\nReal 대 학습 생성기 — 1초 청크 AUC / EER")
        for c in conds:
            neg = get(c, "real"); pos = np.concatenate([get(c, g) for g in gens])
            print(f"  {c}  AUC {auc(neg, pos):.3f}   EER {eer(neg, pos):5.1%}")
    print(f"\n(B 재현 = 이동 / {B_SHIFT:.1f}. 판단: 한 조건 ≥70% → 그 요소 중심, T2-4 만 → 조합, 모두 이동 < +2 → 시뮬레이션이 iPhone 을 못 흉내 냄)")


if __name__ == "__main__":
    main()
