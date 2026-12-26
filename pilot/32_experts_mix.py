"""흔적별 전문가 3종 + LLR 보정·합산 — Negroni 외 2026 (arXiv 2607.21127) 방식을 S1 에 재현 (맥 analysis 환경, torch 필요)
  cd ~/webrtc_flutter && conda activate analysis
  python pilot/32_experts.py train            # 전문가 3종 학습 (S1 진짜만 사용, 생성기 음성 없음)
  python pilot/32_experts.py eval             # 보정(S1 dev: 진짜 + 학습 생성기 3종 공용) → 고정 평가 200문장 × 5개 생성기
  python pilot/32_experts.py eval --snr clean,30,20   # 잡음 대조: 진짜·가짜 모두 같은 1/f 잡음 (보정은 깨끗한 음성으로 고정)
  python pilot/32_experts.py train --quick    # 동작 확인
  python pilot/32_experts.py train --aug      # 채널 증강판: 진짜·유사 가짜 쌍에 '같은' 채널(잡음·EQ)을 덧씌워 학습 → data/models/experts_aug/
  python pilot/32_experts.py eval --aug --snr clean,30,20
  python pilot/32_experts.py eval --mix --cal-aug --snr clean,30,20   # 혼합 구성 + 채널 보정 (재학습 불필요)

원칙 (논문 2.2절): 가짜 음성으로 학습하지 않는다. 진짜 음성에 흔적 하나만 흉내 낸 조작을 가해 '유사 가짜'를 만들고,
                  그 흔적이 유일한 차이가 되게 해서 각 전문가가 정의된 흔적만 계산하게 한다.
전문가 (논문 표 1 중 3종)
  oversmooth : 과평활. 16차 LPC → LSF (25ms 창, 10ms 간격, 발화 프레임만). 조작 = LSF 를 시간축 가우시안 평활(σ=2 프레임) 후 정렬.
               입력 = LSF 궤적 요약 13개 (변동성·1/2차 변화량·간격). MLP 13-32-16-1
  phase      : 위상 열화. 조작 = STFT 크기만 남기고 최소위상(켑스트럼 접기)으로 재구성 후 역STFT.
               입력 = 프레임별 주파수축 펼친 위상에서 직선 성분(프레임 지연)을 뺀 것 (257 × 프레임). 작은 LCNN
  tonal      : 음색성 흔적. 조작 = 파형 ×0.05 + 고Q 대역통과(1~8kHz, Q 30~80, 이득 2~5) 1~2개 → tanh 대비 강화 → 정규화.
               입력 = 장구간 평균 로그 스펙트럼(225 bin) − 중앙값 평활 기저 (스펙트럼 지문). MLP 225-128-32-1
학습: AdamW 1e-3, BCE, 최대 100 에폭, 검증 손실 20 에폭 정체 시 멈춤, 배치 128 (논문 4.2절). 검증 = S1 dev 진짜의 유사 가짜
보정: CMLG (공유 분산 가우시안 → LLR = a·s + b). 보정 세트 = S1 dev 진짜 vs 학습 생성기 3종 가짜를 모은 공용 세트 (논문 5.2절 최선 조건)
      ※ 논문은 σ 를 0.5 로 고정, 여기서는 보정 세트에서 최우도 추정
결합: LLR 합 (논문 표 3 최선). 미리 고정한 규칙도 함께 보고 — 존재만(음수 LLR → 0), AASIST ±3 상한. AASIST(--aasist, 기본 E2)도 '정의하지 않은 흔적' 전문가로 같은 방식 보정 후 합에 넣은 결과를 따로 보고
채널 증강판 (--aug, 논문에 없는 우리 보강):
  흔적은 생성 단계에서 생기고 채널은 그 뒤에 덧씌워진다 → 깨끗한 진짜 x 에 조작 M 을 먼저 가하고, 같은 채널 c 를 양쪽에 똑같이 적용
  z0 = F(c(x)), z1 = F(c(M(x))). c = 1/f 잡음(SNR 15~45dB, 확률 0.8) + 고역통과(60~250Hz, 0.5) + 저역통과(6~7.8kHz, 0.3) + 피킹 EQ 0~2개(±4dB)
  비선형 왜곡은 넣지 않음 (S1 설명 분석: 유성음 미세 구조를 지움). 같은 쌍은 같은 잡음 실현값을 씀 → 쌍의 차이 = 흔적뿐
  과평활 조작은 신호 영역으로 바꿈: 프레임별 LPC 분석 → LSF 시간축 평활(σ=20ms) → 그 LPC 로 잔차를 다시 합성 (조작 없으면 원 신호 그대로)
출력: data/models/experts/{oversmooth,phase,tonal}.pt (--aug 면 experts_aug/), data/stats/experts_llr[_aug][_snrNN].csv(파일별), experts_summary…csv, 그림 21_expert_llr…png
"""
import argparse, csv, importlib.util, json, sys, time, zlib
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft, welch, butter, sosfilt, medfilt, lfilter
from scipy.ndimage import gaussian_filter1d
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
TRAIN_GENS = ["melo", "gptsovits", "xtts"]
GENS = TRAIN_GENS + ["qwen3", "cosyvoice3"]
OUT = ROOT / "data/models/experts"


def load(p):
    sr, x = wavfile.read(p); assert sr == SR, p; return x.astype(np.float64) / 32768


def s1_real(split, limit=None):
    rows = [r for r in csv.DictReader(open(ROOT / "pilot/s1_real.csv", encoding="utf-8")) if r["subset"] == split][:limit]
    d = ROOT / "data/proc/s1" / ("real_train" if split == "s1_train" else "real_dev")
    return [d / (Path(r["file"]).stem + ".wav") for r in rows], rows


# ---------------------------------------------------------------- 특징·조작
def speech_frames(x, win=400, hop=160):
    n = 1 + (len(x) - win) // hop if len(x) >= win else 0
    if n <= 0:
        return np.zeros((0, win)), np.zeros(0, bool)
    fr = np.stack([x[i * hop:i * hop + win] for i in range(n)])
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    return fr, e > e.max() - 35


def lpc(frame, order=16):
    r = np.correlate(frame, frame, "full")[len(frame) - 1: len(frame) + order]
    if r[0] <= 0:
        return None
    a, err = np.zeros(order + 1), r[0]; a[0] = 1
    for i in range(1, order + 1):
        k = -(r[i] + a[1:i] @ r[i - 1:0:-1]) / err
        a[1:i] = a[1:i] + k * a[i - 1:0:-1]; a[i] = k; err *= 1 - k * k
        if err <= 0:
            return None
    return a


def lsf(a):
    p = np.r_[a, 0] + np.r_[0, a[::-1]]; q = np.r_[a, 0] - np.r_[0, a[::-1]]
    ang = np.sort(np.concatenate([np.angle(np.roots(p)), np.angle(np.roots(q))]))
    w = ang[(ang > 1e-4) & (ang < np.pi - 1e-4)]
    return w if len(w) == len(a) - 1 else None


def lsf_track(x):
    fr, sp = speech_frames(np.r_[x[0], x[1:] - 0.97 * x[:-1]])
    out = []
    for f in fr[sp]:
        a = lpc(f * np.hanning(len(f)))
        w = lsf(a) if a is not None else None
        if w is not None:
            out.append(w)
    return np.array(out)


def smooth_lsf(L):
    return np.sort(gaussian_filter1d(L, 2.0, axis=0), axis=1)


def lsf_desc(L):
    """LSF 궤적 요약 13개"""
    if len(L) < 5:
        return None
    d1, d2 = np.diff(L, axis=0), np.diff(L, 2, axis=0); sp = np.diff(L, axis=1)
    ac = np.mean([np.corrcoef(L[:-1, i], L[1:, i])[0, 1] for i in range(L.shape[1]) if L[:, i].std() > 0])
    ad = np.abs(d1)
    return np.array([L.std(0).mean(), ad.mean(), np.abs(d2).mean(), ad[:, :5].mean(), ad[:, 5:10].mean(), ad[:, 10:].mean(),
                     sp.mean(), sp.mean(1).std(), sp.min(1).mean(), sp.std(0).mean(), ac, ad.mean() / (L.std(0).mean() + 1e-9),
                     (ad < 0.005).mean()], np.float32)


STFT_KW = dict(fs=SR, nperseg=512, noverlap=384, nfft=512)


def minphase(x):
    _, _, Z = stft(x, **STFT_KW)
    mag = np.abs(Z) + 1e-9; n = 512
    c = np.fft.irfft(np.log(mag), n=n, axis=0)
    fold = np.zeros_like(c); fold[0] = c[0]; fold[1:n // 2] = 2 * c[1:n // 2]; fold[n // 2] = c[n // 2]
    Zm = np.exp(np.fft.rfft(fold, n=n, axis=0))
    return istft(Zm, **STFT_KW)[1][: len(x)]


def roundtrip(x):
    _, _, Z = stft(x, **STFT_KW); return istft(Z, **STFT_KW)[1][: len(x)]


def phase_feat(x):
    """(257, T) 주파수축 펼친 위상 − 프레임별 직선 성분, 발화 프레임만"""
    _, _, Z = stft(x, **STFT_KW)
    ph = np.unwrap(np.angle(Z), axis=0); k = np.arange(ph.shape[0])[:, None]
    slope = ((k - k.mean()) * (ph - ph.mean(0))).sum(0) / ((k - k.mean()) ** 2).sum()
    res = ph - ph.mean(0) - slope * (k - k.mean())
    e = 10 * np.log10((np.abs(Z) ** 2).sum(0) + 1e-12)
    res = res[:, e > e.max() - 35]
    return (np.clip(res, -20, 20) / 5).astype(np.float32)


def tonal_manip(x, rng):
    y = 0.05 * x
    for _ in range(rng.integers(1, 3)):
        f0, q = rng.uniform(1000, 7800), rng.uniform(30, 80); bw = f0 / q
        sos = butter(2, [max(f0 - bw / 2, 20), min(f0 + bw / 2, 7990)], "bandpass", fs=SR, output="sos")
        y = y + rng.uniform(2, 5) * sosfilt(sos, x)
    y = np.tanh(3 * y / (np.abs(y).max() + 1e-9))
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * np.sqrt(np.mean(x ** 2))


def tonal_feat(x):
    f, P = welch(x, SR, nperseg=448, noverlap=336); lp = 10 * np.log10(P + 1e-20)
    r = lp - medfilt(lp, 15)
    return ((r - r.mean()) / (r.std() + 1e-9)).astype(np.float32)


# ---------------------------------------------------------------- 채널 증강 (--aug)
def peaking(x, f0, gain_db, q):
    A_, w = 10 ** (gain_db / 40), 2 * np.pi * f0 / SR; al = np.sin(w) / (2 * q)
    b = np.array([1 + al * A_, -2 * np.cos(w), 1 - al * A_]); a = np.array([1 + al / A_, -2 * np.cos(w), 1 - al / A_])
    return lfilter(b / a[0], a / a[0], x)


def chan_params(r):
    return {"snr": r.uniform(15, 45) if r.random() < 0.8 else None, "beta": r.uniform(0.5, 2.0),
            "hp": r.uniform(60, 250) if r.random() < 0.5 else None, "lp": r.uniform(6000, 7800) if r.random() < 0.3 else None,
            "eq": [(r.uniform(300, 6000), r.uniform(-4, 4), r.uniform(0.7, 2.0)) for _ in range(r.integers(0, 3))],
            "seed": int(r.integers(2 ** 31))}


def apply_chan(y, p, ref_rms):
    """같은 p 면 같은 필터·같은 잡음 실현값. 잡음 크기는 원본(조작 전) RMS 기준 → 쌍 양쪽에 똑같은 잡음"""
    if p is None:
        return y
    if p["hp"]:
        y = sosfilt(butter(2, p["hp"], "highpass", fs=SR, output="sos"), y)
    if p["lp"]:
        y = sosfilt(butter(4, p["lp"], "lowpass", fs=SR, output="sos"), y)
    for f0, g, q in p["eq"]:
        y = peaking(y, f0, g, q)
    if p["snr"] is not None:
        rg = np.random.default_rng(p["seed"]); f = np.fft.rfftfreq(len(y), 1 / SR); f[0] = f[1]
        n = np.fft.irfft((rg.normal(size=len(f)) + 1j * rg.normal(size=len(f))) / f ** (p["beta"] / 2), len(y))
        y = y + n / (np.sqrt(np.mean(n ** 2)) + 1e-12) * ref_rms / 10 ** (p["snr"] / 20)
    return y


def lsf2lpc(w):
    """정렬된 LSF → LPC. 0 다음 첫 근은 P(z)(z=−1 근 포함), 다음은 Q(z) 로 번갈아"""
    P, Q = np.array([1.0, 1.0]), np.array([1.0, -1.0])
    for i, wi in enumerate(w):
        c = np.array([1.0, -2 * np.cos(wi), 1.0])
        if i % 2 == 0:
            P = np.convolve(P, c)
        else:
            Q = np.convolve(Q, c)
    return (0.5 * (P + Q))[: len(w) + 1]


def smooth_resynth(x, sigma=1.0, N=400, H=200):
    """신호 영역 과평활: 프레임 LPC → LSF 시간축 평활 → 잔차를 평활된 LPC 로 재합성 (주기 Hann, 50% 겹침 = 조작 없으면 항등)"""
    win = np.hanning(N + 1)[:N]; xp = np.r_[x, np.zeros(N)]; n = 1 + (len(x) - 1) // H
    segs, A, W = [], [], []
    for i in range(n):
        seg = xp[i * H:i * H + N] * win; a = lpc(seg) if np.any(seg) else None; w = lsf(a) if a is not None else None
        segs.append(seg); A.append(a); W.append(w)
    ok = np.array([w is not None for w in W]); Ws = [None] * n
    for s0, s1 in zip(*[np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]) == d) for d in (1, -1)]):
        sm = gaussian_filter1d(np.array(W[s0:s1]), sigma, axis=0, mode="nearest") if s1 - s0 > 1 else np.array(W[s0:s1])
        for k in range(s0, s1):
            v = np.sort(sm[k - s0])
            for j in range(1, len(v)):
                v[j] = max(v[j], v[j - 1] + 0.01)
            Ws[k] = np.clip(v, 0.01, np.pi - 0.01)
    y = np.zeros(len(xp))
    for i in range(n):
        seg = segs[i]
        if Ws[i] is not None:
            seg = lfilter([1.0], lsf2lpc(Ws[i]), lfilter(A[i], [1.0], seg))
        y[i * H:i * H + N] += seg
    return y[: len(x)]


# ---------------------------------------------------------------- 모델
class MLP(nn.Module):
    def __init__(self, sizes):
        super().__init__(); L = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            L += [nn.Linear(a, b), nn.ReLU()]
        self.net = nn.Sequential(*L[:-1]); self.register_buffer("mu", torch.zeros(sizes[0])); self.register_buffer("sd", torch.ones(sizes[0]))

    def forward(self, z):
        return self.net((z - self.mu) / self.sd).squeeze(-1)


class MFM(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, 1); return torch.max(a, b)


class LCNN(nn.Module):
    """작은 Light CNN (MFM 활성). 입력 (B, 1, 257, T) → 점수"""
    def __init__(self):
        super().__init__()
        def blk(i, o, k):
            return nn.Sequential(nn.Conv2d(i, 2 * o, k, padding=k // 2), MFM(), nn.BatchNorm2d(o))
        self.f = nn.Sequential(blk(1, 16, 5), nn.MaxPool2d(2), blk(16, 24, 3), nn.MaxPool2d(2), blk(24, 32, 3), nn.MaxPool2d(2), blk(32, 32, 3))
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        return self.fc(self.f(x).mean((2, 3))).squeeze(-1)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------- 학습
def fit(model, make_batch, n_train, val, dev, epochs, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10)
    best, bad, state = 1e9, 0, None
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); L = []
        for z, y in make_batch(n_train):
            loss = F.binary_cross_entropy_with_logits(model(z.to(dev)), y.to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); L.append(loss.item())
        model.eval()
        with torch.no_grad():
            vs = [(model(z.to(dev)).cpu(), y) for z, y in val]
        s = torch.cat([a for a, _ in vs]); y = torch.cat([b for _, b in vs])
        vl = F.binary_cross_entropy_with_logits(s, y).item(); sch.step(vl)
        auc = auc_(s.numpy()[y.numpy() == 1], s.numpy()[y.numpy() == 0])
        mark = ""
        if vl < best:
            best, bad, state, mark = vl, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, " *"
        else:
            bad += 1
        print(f"  [{tag} {ep:3d}] train {np.mean(L):.4f} | val {vl:.4f} AUC {auc*100:.1f}% | {time.time()-t0:.0f}s{mark}", flush=True)
        if bad >= 20:
            break
    model.load_state_dict(state); return model, best


def auc_(f, r):
    from scipy.stats import rankdata
    rr = rankdata(np.r_[f, r]); return float((rr[:len(f)].sum() - len(f) * (len(f) + 1) / 2) / (len(f) * len(r)))


def batches_from_arrays(Z, Y, bs, rng):
    def gen(_):
        idx = rng.permutation(len(Z))
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]; yield torch.from_numpy(Z[j]), torch.from_numpy(Y[j])
    return gen


def train(a):
    OUT.mkdir(parents=True, exist_ok=True); dev = device(); rng = np.random.default_rng(20261009)
    print(f"출력 {OUT} | 채널 증강 {'켬' if a.aug else '끔'}")
    lim = (60, 20) if a.quick else (None, None); epochs = 2 if a.quick else 100
    tr, _ = s1_real("s1_train", lim[0]); va, _ = s1_real("s1_dev", lim[1])
    print(f"S1 진짜 train {len(tr)}개, dev {len(va)}개 | {dev}")
    Xtr, Xva = [load(p) for p in tr], [load(p) for p in va]

    if "oversmooth" in a.experts:
        t0 = time.time()
        if a.aug:                                   # 신호 영역 조작 + 같은 채널 → 특징
            def pairs(X, seed):
                r = np.random.default_rng(seed); Z, Y = [], []
                for x in X:
                    p, ref = chan_params(r), np.sqrt(np.mean(x ** 2))
                    d0, d1 = lsf_desc(lsf_track(apply_chan(x, p, ref))), lsf_desc(lsf_track(apply_chan(smooth_resynth(x), p, ref)))
                    if d0 is not None and d1 is not None:
                        Z += [d0, d1]; Y += [0., 1.]
                return np.array(Z, np.float32), np.array(Y, np.float32)
            Ztr, Ytr = pairs(Xtr, 11); Zva, Yva = pairs(Xva, 12)
        else:                                       # 논문 재현판: 특징 영역에서 LSF 평활
            Ls = {k: [lsf_track(x) for x in X] for k, X in (("tr", Xtr), ("va", Xva))}
            def pairs(LL):
                Z, Y = [], []
                for L in LL:
                    d0, d1 = lsf_desc(L), lsf_desc(smooth_lsf(L)) if len(L) >= 5 else None
                    if d0 is not None and d1 is not None:
                        Z += [d0, d1]; Y += [0., 1.]
                return np.array(Z, np.float32), np.array(Y, np.float32)
            Ztr, Ytr = pairs(Ls["tr"]); Zva, Yva = pairs(Ls["va"])
        print(f"[oversmooth] 특징 {len(Ztr)}+{len(Zva)}개 {time.time()-t0:.0f}s")
        m = MLP([13, 32, 16, 1]); m.mu.copy_(torch.from_numpy(Ztr.mean(0))); m.sd.copy_(torch.from_numpy(Ztr.std(0) + 1e-6)); m.to(dev)
        m, b = fit(m, batches_from_arrays(Ztr, Ytr, 128, rng), None, [(torch.from_numpy(Zva), torch.from_numpy(Yva))], dev, epochs, "oversmooth")
        torch.save({"state": m.state_dict(), "val_loss": b}, OUT / "oversmooth.pt")

    if "tonal" in a.experts:
        def pairs(X, seed):
            r = np.random.default_rng(seed); Z, Y = [], []
            for x in X:
                p, ref = (chan_params(r) if a.aug else None), np.sqrt(np.mean(x ** 2))
                Z += [tonal_feat(apply_chan(x, p, ref)), tonal_feat(apply_chan(tonal_manip(x, r), p, ref))]; Y += [0., 1.]
            return np.array(Z, np.float32), np.array(Y, np.float32)
        Ztr, Ytr = pairs(Xtr, 1); Zva, Yva = pairs(Xva, 2)
        m = MLP([225, 128, 32, 1]); m.mu.copy_(torch.from_numpy(Ztr.mean(0))); m.sd.copy_(torch.from_numpy(Ztr.std(0) + 1e-6)); m.to(dev)
        m, b = fit(m, batches_from_arrays(Ztr, Ytr, 128, rng), None, [(torch.from_numpy(Zva), torch.from_numpy(Yva))], dev, epochs, "tonal")
        torch.save({"state": m.state_dict(), "val_loss": b}, OUT / "tonal.pt")

    if "phase" in a.experts:
        CROP, FR = int(2.2 * SR), 200
        def sample_pair(x, r):
            """같은 구간·같은 채널로 (진짜, 최소위상) 한 쌍"""
            if len(x) < CROP:
                x = np.tile(x, CROP // len(x) + 1)
            s = r.integers(0, len(x) - CROP + 1); c = x[s:s + CROP]
            p, ref = (chan_params(r) if a.aug else None), np.sqrt(np.mean(c ** 2))
            fs = [phase_feat(apply_chan(y, p, ref)) for y in (roundtrip(c), minphase(c))]
            T_ = min(f.shape[1] for f in fs)
            fs = [np.pad(f[:, :T_], ((0, 0), (0, max(0, FR - T_))), mode="wrap") for f in fs]
            o = r.integers(0, fs[0].shape[1] - FR + 1); return [f[:, o:o + FR] for f in fs]
        def gen(_):
            for i in range(0, len(Xtr), 32):
                idx = rng.permutation(len(Xtr))[:32]
                Z = [f for j in idx for f in sample_pair(Xtr[j], rng)]
                Y = [float(m_) for j in idx for m_ in (0, 1)]
                yield torch.from_numpy(np.stack(Z)[:, None]), torch.tensor(Y)
        rv = np.random.default_rng(3)
        Zv = [f for x in Xva for f in sample_pair(x, rv)]; Yv = [float(m_) for x in Xva for m_ in (0, 1)]
        val = [(torch.from_numpy(np.stack(Zv[i:i + 64])[:, None]), torch.tensor(Yv[i:i + 64])) for i in range(0, len(Zv), 64)]
        m = LCNN().to(dev)
        m, b = fit(m, gen, None, val, dev, 2 if a.quick else 40, "phase")
        torch.save({"state": m.state_dict(), "val_loss": b}, OUT / "phase.pt")


# ---------------------------------------------------------------- 채점·보정·평가
class Experts:
    def __init__(self, dev, names, dirs=None):
        """dirs: 전문가별 모델 폴더 (혼합 구성용). 없으면 OUT"""
        self.dev, self.m = dev, {}
        for n in names:
            p = (dirs or {}).get(n, OUT) / f"{n}.pt"
            print(f"  {n}: {p.parent.name}/{p.name}")
            if not p.exists():
                print(f"  {n}: 학습된 모델 없음 → 건너뜀"); continue
            m = {"oversmooth": lambda: MLP([13, 32, 16, 1]), "tonal": lambda: MLP([225, 128, 32, 1]), "phase": LCNN}[n]()
            m.load_state_dict(torch.load(p, map_location="cpu")["state"]); self.m[n] = m.to(dev).eval()

    @torch.no_grad()
    def score(self, x):
        out = {}
        for n, m in self.m.items():
            if n == "oversmooth":
                d = lsf_desc(lsf_track(x)); out[n] = np.nan if d is None else float(m(torch.from_numpy(d)[None].to(self.dev)))
            elif n == "tonal":
                out[n] = float(m(torch.from_numpy(tonal_feat(x))[None].to(self.dev)))
            else:
                f = phase_feat(roundtrip(x))
                out[n] = np.nan if f.shape[1] < 16 else float(m(torch.from_numpy(f)[None, None].to(self.dev)))
        return out


def cmlg(s_real, s_fake):
    """공유 분산 가우시안 보정 → (a, b): LLR = a·s + b"""
    r, f = np.asarray(s_real, float), np.asarray(s_fake, float); r, f = r[np.isfinite(r)], f[np.isfinite(f)]
    mr, mf = r.mean(), f.mean(); var = (((r - mr) ** 2).sum() + ((f - mf) ** 2).sum()) / (len(r) + len(f))
    var = max(var, 0.25)                      # σ ≥ 0.5 (논문의 고정값을 하한으로) — 분산이 아주 작을 때 LLR 폭주 방지
    a = (mf - mr) / var; return float(a), float(-a * (mf + mr) / 2)


def eer(y, s):
    """동률(같은 점수)을 한 번에 처리하는 EER — 상한(±3) 처럼 점수가 몰려도 순서 임의성에 휘둘리지 않게"""
    y, s = np.asarray(y), np.asarray(s, float); ok = np.isfinite(s); y, s = y[ok], s[ok]
    th = np.r_[np.inf, np.unique(s)[::-1]]
    fpr = np.array([((s >= t) & (y == 0)).sum() for t in th]) / max((y == 0).sum(), 1)
    tpr = np.array([((s >= t) & (y == 1)).sum() for t in th]) / max((y == 1).sum(), 1)
    i = np.argmin(np.abs((1 - tpr) - fpr)); return float(((1 - tpr[i]) + fpr[i]) / 2)


def cllr(llr_real, llr_fake):
    r, f = np.asarray(llr_real), np.asarray(llr_fake)
    return float(0.5 * (np.mean(np.log2(1 + np.exp(-f))) + np.mean(np.log2(1 + np.exp(r)))))


MIX = {"oversmooth": ROOT / "data/models/experts_aug", "phase": ROOT / "data/models/experts_aug", "tonal": ROOT / "data/models/experts"}


def evaluate(a):
    dev = device(); E = Experts(dev, a.experts, MIX if a.mix else None); names = list(E.m)
    aas = None
    if a.aasist:
        spec = importlib.util.spec_from_file_location("t29", ROOT / "pilot/29_train_aasist.py"); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
        ck = None if a.aasist == "E0" else ROOT / f"data/models/s1_{a.aasist}/best.pth"
        if ck is None or ck.exists():
            model, oc = T.build(dev, "ce", ck); model.eval()
            aas = lambda x: (lambda v: float(v.mean()) if v.size else np.nan)(T.score_chunks(model, None, dev, x.astype(np.float32)))
            names = names + ["aasist"]
    def sc(x):
        o = E.score(x)
        if aas:
            o["aasist"] = aas(x)
        return o
    lim = 20 if a.quick else None
    # 보정 세트: S1 dev 진짜 vs 학습 생성기 3종 (공용). 기본은 깨끗한 음성만
    # --cal-aug: 같은 파일에 학습 때와 같은 채널 분포를 2번 더 덧씌워 함께 보정 (깨끗 1 + 채널 2). 진짜·가짜에 같은 규칙, 생성기는 학습 3종만
    _, rows = s1_real("s1_dev", lim); t0 = time.time(); cal = {"real": [], "fake": []}; rc = np.random.default_rng(777)
    for r in rows:
        st = Path(r["file"]).stem
        for side, p in (("real", ROOT / "data/proc/s1/real_dev" / f"{st}.wav"), ("fake", ROOT / "data/proc/gen" / r["gen"] / "s1_dev" / f"{st}.wav")):
            x = load(p); ref = np.sqrt(np.mean(x ** 2))
            for cp in [None] + ([chan_params(rc) for _ in range(2)] if a.cal_aug else []):
                cal[side].append(sc(apply_chan(x, cp, ref)))
    C = {n: cmlg([c[n] for c in cal["real"]], [c[n] for c in cal["fake"]]) for n in names}
    print(f"보정 ({'깨끗 + 채널 2회' if a.cal_aug else '깨끗'}: 진짜 {len(cal['real'])} vs 학습 생성기 가짜 {len(cal['fake'])}, {time.time()-t0:.0f}s): " + ", ".join(f"{n} a={C[n][0]:.2f} b={C[n][1]:.2f}" for n in names))
    json.dump({n: C[n] for n in names}, open(OUT / f"calibration{run_tag(a)}.json", "w"), indent=2)
    for cond in a.snr.split(","):
        run_eval(a, sc, C, names, cond.strip())


def run_tag(a):
    return ("_aug" if a.aug else "") + ("_mix" if a.mix else "") + ("_calaug" if a.cal_aug else "")


def add_noise(x, snr, key):
    """1/f 잡음을 발화 RMS 기준 SNR 로. 같은 파일·같은 조건이면 같은 잡음"""
    rng = np.random.default_rng(zlib.crc32(f"{key}|{snr}".encode()))
    f = np.fft.rfftfreq(len(x), 1 / SR); f[0] = f[1]
    n = np.fft.irfft((rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) / np.sqrt(f), len(x))
    return x + n / (np.sqrt(np.mean(n ** 2)) + 1e-12) * np.sqrt(np.mean(x ** 2)) / 10 ** (snr / 20)


def run_eval(a, sc, C, names, cond):
    """cond = clean 또는 SNR(dB). 진짜·가짜 모두 같은 규칙으로 잡음을 섞는다 (대조 실험)"""
    snr = None if cond == "clean" else float(cond); tag = run_tag(a) + ("" if snr is None else f"_snr{int(snr)}")
    t0 = time.time(); rows, seen = [], set()
    for g in GENS:
        for sub in ("eval_clean", "eval_other"):
            for f in sorted((ROOT / "data/proc/gen" / g / sub).glob("*.wav"))[: (3 if a.quick else None)]:
                rp = ROOT / "data/proc/real_eval" / f"{f.stem}.wav"
                if not rp.exists():
                    continue
                for src, p in ([("real", rp)] if f.stem not in seen else []) + [(g, f)]:
                    x = load(p); x = x if snr is None else add_noise(x, snr, f"{src}|{f.stem}")
                    s = sc(x)
                    rows.append({"src": src, "stem": f.stem, **{f"s_{n}": s[n] for n in names}, **{f"llr_{n}": C[n][0] * s[n] + C[n][1] for n in names}})
                seen.add(f.stem)
    print(f"\n[{cond}] 평가 {len(rows)}개 파일 {time.time()-t0:.0f}s")
    core = [n for n in names if n != "aasist"]
    for r in rows:
        v = np.array([r[f"llr_{n}"] for n in core], float)
        r["llr_sum3"] = float(np.nansum(v))
        r["llr_sum3_pos"] = float(np.nansum(np.maximum(v, 0)))                     # 규칙 1: 전문가는 흔적의 '존재'만 → 음수는 0
        if "aasist" in names:
            aa = 0.0 if np.isnan(r["llr_aasist"]) else r["llr_aasist"]
            r["llr_sum_all"] = r["llr_sum3"] + aa
            r["llr_sum_rule"] = r["llr_sum3_pos"] + float(np.clip(aa, -3, 3))       # 규칙 2: AASIST 는 ±3 (log 20) 안에서만
    keys = [f"llr_{n}" for n in names] + ["llr_sum3", "llr_sum3_pos"] + (["llr_sum_all", "llr_sum_rule"] if "aasist" in names else [])
    summ = []
    print("평균 LLR (+ 는 가짜 쪽 증거, 0 = 중립)  /  생성기별 EER % (진짜 대비)  /  Cllr")
    print(f"{'':14}{'real':>8}" + "".join(f"{s[:10]:>20}" for s in GENS))
    for k in keys:
        R = np.array([r[k] for r in rows if r["src"] == "real"], float)
        line = f"{k[4:]:14}{np.nanmean(R):+8.2f}"; rec = {"cond": cond, "score": k, "real_mean_llr": np.nanmean(R)}
        for g in GENS:
            G = np.array([r[k] for r in rows if r["src"] == g], float); st = {r["stem"] for r in rows if r["src"] == g}
            Rg = np.array([r[k] for r in rows if r["src"] == "real" and r["stem"] in st], float)
            ok_r, ok_g = Rg[np.isfinite(Rg)], G[np.isfinite(G)]
            e = eer([0] * len(ok_r) + [1] * len(ok_g), np.r_[ok_r, ok_g])
            with np.errstate(over="ignore"):
                c = cllr(ok_r, ok_g)
            rec |= {f"{g}_mean_llr": np.nanmean(G), f"{g}_eer": e, f"{g}_cllr": c}
            line += f"  {np.nanmean(G):+6.2f}/{e*100:4.1f}/{c:5.2f}"
        summ.append(rec); print(line)
    for name, data in [(f"experts_llr{tag}.csv", rows), (f"experts_summary{tag}.csv", summ)]:
        out = ROOT / "data/stats" / name; out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
        print("->", out)
    figure(summ, names, tag, cond)


def figure(summ, names, tag="", cond="clean"):
    try:
        src15 = (ROOT / "pilot/15_presentation_figs.py").read_text(encoding="utf-8").split("# ---------- 1~3. AASIST")[0]
        ns = {"__file__": str(ROOT / "pilot/15_presentation_figs.py")}; exec(src15, ns)
    except Exception as e:
        print("그림 건너뜀:", e); return
    plt, LABEL, save = ns["plt"], ns["LABEL"], ns["save"]
    K = {"llr_oversmooth": "과평활", "llr_phase": "위상 열화", "llr_tonal": "음색성", "llr_aasist": "AASIST", "llr_sum3": "합 (전문가 3)",
         "llr_sum3_pos": "합 (존재만)", "llr_sum_all": "합 (+AASIST)", "llr_sum_rule": "합 (규칙)"}
    S = [s for s in summ if s["score"] in K]; cols = ["real"] + GENS
    M = np.array([[s["real_mean_llr"]] + [s[f"{g}_mean_llr"] for g in GENS] for s in S])
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(S) + 1.8)); v = min(np.nanmax(np.abs(M)) or 1, 3)                 # AASIST 큰 값이 색을 독차지하지 않게 ±3 에서 포화
    im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=10, color="#222")
    ax.set_xticks(range(len(cols)), [LABEL[c] for c in cols]); ax.set_yticks(range(len(S)), [K[s["score"]] for s in S])
    ax.set_title("흔적별 전문가 평균 LLR" + (" (혼합: 과평활·위상 증강판 + 음색성 기존판)" if "_mix" in tag else " (채널 증강 학습)" if "_aug" in tag else "") + (" · 채널 보정" if "_calaug" in tag else "") + " — 빨강 = 가짜 쪽 증거" + ("" if cond == "clean" else f" (잡음 SNR {cond}dB)")); fig.colorbar(im, ax=ax, fraction=0.03)
    save(fig, f"21_expert_llr{tag}.png", ("" if cond == "clean" else f"진짜·가짜 모두 1/f 잡음 SNR {cond}dB · ") + "eval 200문장 · 전문가는 진짜 + 유사 가짜로만 학습 · 보정 = S1 dev 진짜 vs 학습 생성기 3종 (CMLG) · Negroni 외 2026 방식")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"]); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--experts", default="oversmooth,phase,tonal"); ap.add_argument("--aasist", default="E2", help="E0/E1/E2…, 빈 문자열이면 제외")
    ap.add_argument("--snr", default="clean", help="평가 조건, 쉼표로 여러 개: clean,30,20 (진짜·가짜 모두 같은 잡음)")
    ap.add_argument("--aug", action="store_true", help="채널 증강판 전문가 (학습·평가 모두 같은 옵션)")
    ap.add_argument("--mix", action="store_true", help="평가: 과평활·위상 = experts_aug, 음색성 = experts (학습 생성기 결과로 정한 혼합)")
    ap.add_argument("--cal-aug", dest="cal_aug", action="store_true", help="평가: 보정 세트에 학습과 같은 채널 분포를 2회 더해 보정")
    a = ap.parse_args(); a.experts = a.experts.split(",")
    if a.aug:
        OUT = ROOT / "data/models/experts_aug"
    train(a) if a.cmd == "train" else evaluate(a)
