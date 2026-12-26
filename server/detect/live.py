"""통화 중계 경로의 실시간 탐지 — 화자별 1초 청크를 E5b + E6m 으로 채점한다.

pilot 실험(29·35·37)에서 정한 그대로 옮긴다
  - 입력: 1초(16,000 샘플) 원음. 4초로 반복(tile)하지 않는다 (파일럿: 1초 그대로가 더 정확)
  - E6m: AASIST(sinc 앞단) 파인튜닝 / E5b: 고정 XLS-R 300M + 층 가중합 + AASIST 뒷단
  - 점수 = logit_가짜 − logit_진짜. 모델마다 선형 보정(LLR = a·s + b) 후 합 → LLR > 0 이면 가짜 쪽
  - 보정값: data/models/fuse_E5b_E6m_br.json 의 '공통' (원본 + Opus + 잡음 사본으로 만든 값)

학습 조건과 다른 점 (실제 통화 데이터로 확인해야 함)
  - 학습 음성은 파일마다 RMS −26dBFS 로 맞췄다. 여기서는 1초 청크마다 맞춘다
  - 무음·잡음뿐인 청크는 채점하지 않는다 (파일럿: 잡음 1초도 가짜로 봄). 에너지 기준 VAD

판정 (LiveTrack)
  - 발화 청크만 센다. 최근 5개(≈5초) 평균 LLR > 0 → ai_suspected, 아니면 human
  - 최근 15개(≈15초) 평균 LLR > 0 → ai_detected (확정은 되돌리지 않음)
  - risk_level = round(10 · sigmoid(최근 5개 평균 LLR)), 5개가 차기 전엔 None
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from session import AI_DETECTED, AI_SUSPECTED, ANALYZING, HUMAN

SR = 16000
CHUNK = SR                 # 1초
FRAME = 320                # 20ms
TARGET_DBFS = -26.0        # 학습 전처리(pilot/preprocess.py)와 같은 목표
PEAK_LIMIT = 0.99
VAD_DBFS = -45.0           # 20ms 프레임 RMS 가 이보다 크면 '소리 있음'
VAD_MIN_ACTIVE = 0.3       # 1초 중 소리 있는 프레임이 이 비율보다 적으면 채점하지 않음
SUSPECT_N = 5
CONFIRM_N = 15
# 판정 기준점 (LLR). 기본 0 = 보정된 LLR 그대로. 실험용: VOICEGUARD_THRESH=-1 이면 최근 평균이 -1 을 넘을 때 의심·확정
#   (12/16 E10: 디지털 long 에서 -1.5 까지 진짜 통화 확정 0%, Qwen3 확정 56.5 → 76.8%. iPhone 실통화로 여유 확인 후 결정)
DECIDE_THRESH = float(os.environ.get("VOICEGUARD_THRESH", "0") or 0)

MODELS_DIR = Path(__file__).resolve().parents[2] / "data" / "models"
AASIST_DIR = Path(__file__).with_name("aasist")
DETECTOR = Path(__file__).resolve().parents[1] / "models" / "detector.pth"     # 최종 모델. 보정값은 같은 폴더의 detector.json


def _dbfs(x: np.ndarray) -> float:
    return 20.0 * math.log10(float(np.sqrt(np.mean(x ** 2))) + 1e-12)


def activity(x: np.ndarray) -> float:
    """20ms 프레임 중 RMS 가 VAD_DBFS 를 넘는 비율"""
    n = len(x) // FRAME
    if n == 0:
        return 0.0
    e = np.sqrt((x[: n * FRAME].reshape(n, FRAME) ** 2).mean(1)) + 1e-12
    return float(np.mean(20 * np.log10(e) > VAD_DBFS))


def normalize(x: np.ndarray) -> np.ndarray:
    """RMS 를 −26dBFS 로, 피크가 넘치면 피크 기준으로 (pilot/preprocess.normalize 와 같음)"""
    rms = float(np.sqrt(np.mean(x ** 2))) + 1e-12
    g = 10 ** (TARGET_DBFS / 20) / rms
    peak = float(np.abs(x).max())
    if peak * g > PEAK_LIMIT:
        g = PEAK_LIMIT / peak
    return (x * g).astype(np.float32)


class _Base:
    name = "base"

    def _raw(self, x: np.ndarray) -> tuple[float, float]:
        raise NotImplementedError

    def llr_of(self, s_e5b: float, s_e6m: float) -> float:
        raise NotImplementedError

    def score(self, chunk: np.ndarray) -> dict:
        """chunk: float32 [-1, 1], 16kHz, 1초. 무음이면 voiced=False 로 채점하지 않는다."""
        t0 = time.perf_counter()
        x = np.asarray(chunk, dtype=np.float64)
        act, level = activity(x), _dbfs(x)
        out = {"voiced": act >= VAD_MIN_ACTIVE, "active": round(act, 3), "rms_dbfs": round(level, 1),
               "s_e5b": None, "s_e6m": None, "llr": None}
        if out["voiced"]:
            s5, s6 = self._raw(normalize(x))
            out.update(s_e5b=round(s5, 4), s_e6m=round(s6, 4), llr=round(self.llr_of(s5, s6), 4))
        out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out


def _pick_device(torch, device: str):
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(device)


def _load_aasist():
    spec = importlib.util.spec_from_file_location("live_aasist_model", AASIST_DIR / "model.py")
    AM = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(AM)
    cfg = json.loads((AASIST_DIR / "AASIST.conf").read_text(encoding="utf-8"))["model_config"]
    return AM, cfg


def _build_sslaasist(torch, AM, cfg):
    nn = torch.nn

    class _MapIn(nn.Module):
        def forward(self, x, mask=False):
            return x.squeeze(1)

    class SSLAASIST(nn.Module):
        """pilot/29_train_aasist.SSLAASIST 와 같은 구조 (best.pth 를 그대로 읽기 위해)"""

        def __init__(self):
            super().__init__()
            from transformers import Wav2Vec2Model
            ssl = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")
            ssl.eval()
            for p in ssl.parameters():
                p.requires_grad_(False)
            self._ssl = [ssl]
            self.layer_w = nn.Parameter(torch.zeros(ssl.config.num_hidden_layers + 1))
            self.LL = nn.Linear(ssl.config.hidden_size, 70)
            self.back = AM.Model(cfg)
            self.back.conv_time = _MapIn()
            for blk in self.back.encoder:
                blk[0].mp = nn.Identity()

        def move(self, dev):
            self._ssl[0].to(dev)
            return self.to(dev)

        def forward(self, x):
            with torch.no_grad():
                xn = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
                if x.device.type in ("mps", "cuda"):
                    with torch.autocast(device_type=x.device.type, dtype=torch.float16):
                        hs = self._ssl[0](xn, output_hidden_states=True).hidden_states
                else:
                    hs = self._ssl[0](xn, output_hidden_states=True).hidden_states
                H = torch.stack(hs, 0).float()
            feat = (torch.softmax(self.layer_w, 0)[:, None, None, None] * H).sum(0)
            return self.back(self.LL(feat).transpose(1, 2))

    return SSLAASIST()


class FinalScorer(_Base):
    """최종 모델 하나로 채점한다 (VOICEGUARD_DETECT=on). XLS-R 300M 고정 + 층 가중합 + AASIST 뒷단."""

    name = "xlsr-aasist-E11"

    def __init__(self, device: str = "auto", threads: int = 2) -> None:
        meta = json.loads(DETECTOR.with_suffix(".json").read_text(encoding="utf-8"))
        if not DETECTOR.exists():
            raise FileNotFoundError(f"탐지 모델이 없습니다: {DETECTOR} (팀에서 받은 detector.pth 를 여기에 두세요)")
        if hashlib.sha256(DETECTOR.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"{DETECTOR} 가 detector.json 의 보정값과 맞는 모델이 아닙니다 (sha256 불일치)")
        import torch

        self._torch = torch
        torch.set_num_threads(max(1, threads))     # VocalCrypt 와 CPU 를 나눠 쓰도록 제한
        self.device = _pick_device(torch, device)
        AM, cfg = _load_aasist()
        self.model = _build_sslaasist(torch, AM, cfg)
        self.model.load_state_dict(torch.load(DETECTOR, map_location="cpu")["model"])
        self.model.move(self.device).eval()
        self.a, self.b = meta["calibration"]
        self._raw(np.zeros(CHUNK, np.float32) + 1e-3)           # 예열 (첫 통화 지연 방지)

    def _raw(self, x: np.ndarray) -> tuple[float, float]:
        torch = self._torch
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None].to(self.device)
        with torch.inference_mode():
            _, o = self.model(t)
        return float((o[0, 0] - o[0, 1]).float().cpu()), math.nan      # 둘째 모델은 없음

    def llr_of(self, s_e5b: float, s_e6m: float) -> float:
        return self.a * s_e5b + self.b


class FusionScorer(_Base):
    """(실험용) E5b + E6m, 공통 보정, 합. torch·transformers 는 이 클래스를 만들 때만 불러온다."""

    name = "fusion-E5b+E6m"

    def __init__(self, models_dir: Path | None = None, device: str = "auto", threads: int = 2) -> None:
        import torch

        d = Path(models_dir) if models_dir else MODELS_DIR
        self._torch = torch
        torch.set_num_threads(max(1, threads))     # VocalCrypt 와 CPU 를 나눠 쓰도록 제한
        self.device = _pick_device(torch, device)
        AM, cfg = _load_aasist()

        def ckpt(name):
            return torch.load(d / f"s1_{name}" / "best.pth", map_location="cpu")

        self.e6m = AM.Model(cfg)
        import os
        self.e6m_name = os.environ.get("VOICEGUARD_E6M", "E6m")      # 실험용: VOICEGUARD_E6M=E8m
        self.e6m.load_state_dict(ckpt(self.e6m_name)["model"])
        self.e6m.to(self.device).eval()
        self.e5b = _build_sslaasist(torch, AM, cfg)
        import os
        self.e5b_name = os.environ.get("VOICEGUARD_E5B", "E5b")      # 실험용: VOICEGUARD_E5B=E8 이면 s1_E8/best.pth 를 E5b 자리에
        self.e5b.load_state_dict(ckpt(self.e5b_name)["model"])
        self.e5b.move(self.device).eval()

        # 실험용 보정 바꿔 끼우기 (기본값은 지금 서버 그대로: fuse_E5b_E6m_br.json 의 '공통')
        #   VOICEGUARD_FUSE=fuse_E8_E8m_mic.json  VOICEGUARD_FUSE_MODE=원본|마이크  → json 의 models[0]·[1] 보정값을 두 자리에
        #   VOICEGUARD_SINGLE=1 → 첫째 자리(E5b 자리) 모델 하나만으로 LLR (둘째 모델 점수는 기록만)
        fj = os.environ.get("VOICEGUARD_FUSE")
        mode = os.environ.get("VOICEGUARD_FUSE_MODE", "공통")
        self.single = os.environ.get("VOICEGUARD_SINGLE") == "1"
        if fj:
            J = json.loads((d / fj).read_text(encoding="utf-8")); cal = J[mode]["cal"]; ms = J["models"]
            if ms[0] != self.e5b_name or (not self.single and ms[1] != self.e6m_name):
                raise SystemExit(f"{fj} 의 모델 {ms} 와 불러온 모델({self.e5b_name}, {self.e6m_name})이 다릅니다")
            self.cal = {"E5b": tuple(cal[ms[0]]), "E6m": tuple(cal[ms[1]]) if len(ms) > 1 else (0.0, 0.0)}
        else:
            cal = json.loads((d / "fuse_E5b_E6m_br.json").read_text(encoding="utf-8"))["공통"]["cal"]
            self.cal = {"E5b": tuple(cal["E5b"]), "E6m": tuple(cal["E6m"])}
        self.tag = (self.e5b_name if self.single else f"{self.e5b_name}+{self.e6m_name}") + (f"[{mode}]" if fj else "")
        self._raw(np.zeros(CHUNK, np.float32) + 1e-3)           # 예열 (첫 통화 지연 방지)
        print(f"[detect] 탐지 모델: {self.tag}  (보정 {fj or 'fuse_E5b_E6m_br.json'} · {mode if fj else '공통'}) · 판정 기준 LLR {DECIDE_THRESH:+g}", flush=True)

    def _raw(self, x: np.ndarray) -> tuple[float, float]:
        torch = self._torch
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None].to(self.device)
        with torch.inference_mode():
            _, o5 = self.e5b(t)
            _, o6 = self.e6m(t)
        s5 = float((o5[0, 0] - o5[0, 1]).float().cpu())
        s6 = float((o6[0, 0] - o6[0, 1]).float().cpu())
        return s5, s6

    def llr_of(self, s_e5b: float, s_e6m: float) -> float:
        a5, b5 = self.cal["E5b"]
        a6, b6 = self.cal["E6m"]
        if self.single:
            return a5 * s_e5b + b5
        return a5 * s_e5b + b5 + a6 * s_e6m + b6


class FakeScorer(_Base):
    """동작 확인용. 모델 없이 발화 청크마다 정해진 LLR 을 낸다 (VOICEGUARD_DETECT=fake)."""

    name = "fake (동작 확인용, 모델 아님)"

    def __init__(self, llr: float = 1.0) -> None:
        self.value = llr

    def _raw(self, x: np.ndarray) -> tuple[float, float]:
        return 0.0, 0.0

    def llr_of(self, s_e5b: float, s_e6m: float) -> float:
        return self.value


def make_scorer(kind: str, models_dir: str = "", device: str = "auto", threads: int = 2):
    if kind == "fake":
        return FakeScorer()
    if kind == "on":
        return FinalScorer(device=device, threads=threads)
    return FusionScorer(Path(models_dir) if models_dir else None, device=device, threads=threads)


@dataclass
class LiveTrack:
    """한 화자의 누적 판정. 발화 청크의 LLR 만 쌓는다."""

    llrs: list = field(default_factory=list)
    state: str = ANALYZING

    def push(self, llr: float) -> str:
        self.llrs.append(float(llr))
        n = len(self.llrs)
        if self.state == AI_DETECTED:
            return self.state
        if n >= CONFIRM_N and np.mean(self.llrs[-CONFIRM_N:]) > DECIDE_THRESH:
            self.state = AI_DETECTED
        elif n >= SUSPECT_N:
            self.state = AI_SUSPECTED if np.mean(self.llrs[-SUSPECT_N:]) > DECIDE_THRESH else HUMAN
        return self.state

    @property
    def mean5(self) -> float | None:
        return float(np.mean(self.llrs[-SUSPECT_N:])) if len(self.llrs) >= SUSPECT_N else None

    @property
    def risk_level(self) -> int | None:
        m = self.mean5
        return None if m is None else int(round(10 / (1 + math.exp(-(m - DECIDE_THRESH)))))

    @property
    def is_ai(self) -> bool:
        return self.state == AI_DETECTED
