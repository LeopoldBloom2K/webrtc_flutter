"""학습 중 실시간 증강 — 우리 앱 경로(폰 마이크 → 폰·WebRTC 음성 처리 → 16kHz PCM → 서버)를 흉내 낸다
numpy·scipy 만 사용 (맥·Colab DataLoader 작업자에서 그대로 동작). 입력·출력: float 16kHz 모노 1차원 배열
원칙: 진짜·가짜에 같은 확률로 같은 증강을 건다 (한쪽에만 걸면 그 자체가 지름길)

  aug = Augmenter(seed)            # 작업자마다 다른 seed
  y = aug(x)                       # 확률에 따라 몇 개를 골라 순서대로 적용, 끝에 음량 정리
  y = aug.only("mic_eq", x)        # 하나만 (청취 확인용)

단계 (순서 고정, 확률은 B파트 학습 권고 초안)
  background 0.9  배경 잡음 섞기 (SNR 15~40dB, 색잡음) — 쉼 구간의 디지털 무음 지름길 제거
  room       (기본 끔) 방 울림: 직접음 대 잔향 비(DRR) 5~25dB, RT60 0.2~0.5s — 폰을 들고 말할 때의 약한 울림 (E8, 12/11 sim_path 근거)
  mic_eq     0.6  고역통과 80~300Hz + 저역통과 6~7.8kHz + 무작위 피킹 EQ 2개 (±6dB) — 마이크 음색, 대역 끝 단서 제거
  phone_proc 0.4  잡음 게이트(조용한 구간 10~30dB 감쇠) + 느린 자동 음량(AGC) — 폰 소음 제거·AGC
  replay     0.3  스피커 대역(250~7k) + 약한 포화 + 짧은 잔향(RT60 0.1~0.4s) + 마이크 잡음 — 다른 폰 스피커로 틀어 주는 공격
  rawboost   0.5  RawBoost 계열 간소화: 무작위 FIR 왜곡(선형+비선형) + 충격성 잡음 + 정상 색잡음 (원 논문 LA/DF 설정을 단순화한 것)
  opus       0.2  ffmpeg 로 Opus 왕복 (8~32kbps). ffmpeg 가 없으면 건너뜀
끝: RMS −26dBFS 로 다시 맞춘 뒤 ±6dB 무작위 음량, 피크 0.99 제한
"""
from __future__ import annotations

import shutil, subprocess
import numpy as np
from scipy.signal import butter, sosfilt, lfilter, fftconvolve

SR = 16000
PROBS = {"background": 0.9, "mic_eq": 0.6, "phone_proc": 0.4, "replay": 0.3, "rawboost": 0.5, "opus": 0.2}
ORDER = ["background", "room", "mic_eq", "phone_proc", "replay", "rawboost", "opus"]   # 적용 순서 (방 → 마이크 → 폰 처리 …)
ROOM_DRR = (5.0, 25.0)       # dB. 12/11 sim_path: iPhone 생목소리(B) 이동은 DRR 약 12~13dB 에서 재현, −19dB(T2-2)는 판단 근거를 묻음
FFMPEG = shutil.which("ffmpeg")


def rms(x): return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def colored_noise(n, beta, rng):
    """1/f^beta 잡음, RMS 1"""
    f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1]
    spec = (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) / f ** (beta / 2)
    y = np.fft.irfft(spec, n); return y / rms(y)


def peaking(x, f0, gain_db, q):
    """RBJ 피킹 EQ 1개"""
    A, w = 10 ** (gain_db / 40), 2 * np.pi * f0 / SR
    al = np.sin(w) / (2 * q)
    b = np.array([1 + al * A, -2 * np.cos(w), 1 - al * A]); a = np.array([1 + al / A, -2 * np.cos(w), 1 - al / A])
    return lfilter(b / a[0], a / a[0], x)


def frame_env(x, win=320):
    n = len(x) // win
    e = np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(1) + 1e-12)
    return np.interp(np.arange(len(x)), np.arange(n) * win + win / 2, e) if n > 1 else np.full(len(x), rms(x))


class Augmenter:
    def __init__(self, seed: int | None = None, probs: dict | None = None):
        self.rng = np.random.default_rng(seed); self.probs = {**PROBS, **(probs or {})}

    def __call__(self, x):
        x = np.asarray(x, np.float64)
        for k in ORDER:                       # probs 에 없는 단계는 난수를 뽑지 않음 → room 이 없는 기존 실험(E2~E7)의 난수 흐름 그대로
            if k in self.probs and self.rng.random() < self.probs[k]:
                x = getattr(self, k)(x)
        return self.level(x)

    def only(self, name, x):
        return self.level(getattr(self, name)(np.asarray(x, np.float64)))

    # ---------- 단계 ----------
    def background(self, x):
        n = colored_noise(len(x), self.rng.uniform(0.5, 2.0), self.rng)
        return x + n * rms(x) / 10 ** (self.rng.uniform(15, 40) / 20)

    def room(self, x):
        """직접음 에너지 1 + 지수 감쇠 잔향(2ms 뒤부터), 잔향 에너지 = 직접음 / 10^(DRR/10). 선형 (포화·대역 제한 없음)"""
        r = self.rng
        n = int(r.uniform(0.2, 0.5) * SR); t = np.arange(n) / SR
        h = r.normal(size=n) * np.exp(-6.9 * t / t[-1]); h[: int(0.002 * SR)] = 0
        h *= np.sqrt(1.0 / (np.sum(h ** 2) * 10 ** (r.uniform(*ROOM_DRR) / 10)))
        h[0] = 1.0
        return fftconvolve(x, h)[: len(x)]

    def mic_eq(self, x):
        r = self.rng
        x = sosfilt(butter(2, r.uniform(80, 300), "highpass", fs=SR, output="sos"), x)
        if r.random() < 0.7:
            x = sosfilt(butter(4, r.uniform(6000, 7800), "lowpass", fs=SR, output="sos"), x)
        for _ in range(2):
            x = peaking(x, r.uniform(300, 6000), r.uniform(-6, 6), r.uniform(0.7, 2.0))
        return x

    def phone_proc(self, x):
        r = self.rng; env = frame_env(x)
        thr = np.percentile(env, r.uniform(20, 40))                 # 하위 20~40% 에너지 = 조용한 구간
        g = np.where(env < thr, 10 ** (-r.uniform(10, 30) / 20), 1.0)
        a = np.exp(-1 / (0.01 * SR)); g = lfilter([1 - a], [1, -a], g)   # 게이트를 10ms 로 부드럽게
        x = x * g
        env = frame_env(x, 1600)                                     # 100ms 창의 느린 AGC
        agc = (rms(x) / np.maximum(env, rms(x) * 0.1)) ** r.uniform(0.2, 0.6)
        return x * np.clip(agc, 0.25, 4.0)

    def replay(self, x):
        r = self.rng
        x = sosfilt(butter(2, [r.uniform(200, 400), r.uniform(5500, 7500)], "bandpass", fs=SR, output="sos"), x)
        d = r.uniform(1, 4); x = np.tanh(d * x / (np.abs(x).max() + 1e-9)) / np.tanh(d)
        t = np.arange(int(r.uniform(0.1, 0.4) * SR)) / SR
        rir = r.normal(size=len(t)) * np.exp(-6.9 * t / t[-1]); rir[0] = 1 / r.uniform(0.3, 0.8)
        x = fftconvolve(x, rir / np.abs(rir).max())[: len(x)]
        return x + colored_noise(len(x), 1.0, r) * rms(x) / 10 ** (r.uniform(25, 40) / 20)

    def rawboost(self, x):
        r = self.rng
        if r.random() < 0.7:                                         # (i) 선형·비선형 합성곱 잡음
            y = np.zeros_like(x)
            for k in range(1, r.integers(2, 5)):
                h = r.normal(size=r.integers(8, 32)); h[0] += 1; h /= np.abs(h).sum()
                y += lfilter(h, [1], x ** k) * (1 if k == 1 else r.uniform(0.05, 0.3))
            x = y
        if r.random() < 0.5:                                         # (ii) 충격성 잡음
            idx = r.choice(len(x), max(1, int(len(x) * r.uniform(0.001, 0.01))), replace=False)
            x = x.copy(); x[idx] += r.uniform(-1, 1, len(idx)) * np.abs(x).max() * r.uniform(0.1, 0.5)
        if r.random() < 0.5:                                         # (iii) 정상 색잡음
            x = x + colored_noise(len(x), r.uniform(0, 2), r) * rms(x) / 10 ** (r.uniform(10, 40) / 20)
        return x

    def opus(self, x):
        if FFMPEG is None:
            return x
        br = f"{int(self.rng.choice([8, 12, 16, 24, 32]))}k"
        pcm = (np.clip(x / (np.abs(x).max() + 1e-9) * 0.9, -1, 1) * 32767).astype("<i2").tobytes()
        enc = subprocess.run([FFMPEG, "-loglevel", "quiet", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
                              "-c:a", "libopus", "-b:a", br, "-f", "ogg", "pipe:1"], input=pcm, capture_output=True).stdout
        dec = subprocess.run([FFMPEG, "-loglevel", "quiet", "-i", "pipe:0", "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"],
                             input=enc, capture_output=True).stdout
        y = np.frombuffer(dec, "<i2").astype(np.float64) / 32768
        if len(y) < len(x) // 2:                                     # 인코더 실패 → 원본
            return x
        y = y[: len(x)]; return np.pad(y, (0, len(x) - len(y)))

    def level(self, x):
        x = x * 10 ** ((-26 + self.rng.uniform(-6, 6)) / 20) / rms(x)
        pk = np.abs(x).max()
        return (x * (0.99 / pk) if pk > 0.99 else x).astype(np.float32)
