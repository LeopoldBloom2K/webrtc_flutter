"""AASIST 기반 Scorer — clovaai/aasist 공개 가중치(ASVspoof2019 LA)로 채점한다.

scorer.Scorer 인터페이스를 그대로 따르므로 /detect·session·calibrate 는 바뀌지 않는다.

원본 구현과 맞춘 두 가지 (어기면 결과가 조용히 틀어진다)
  1) 클래스 인덱스: 원본은 bonafide=1, spoof=0 (data_utils.genSpoof_list).
     그래서 p_spoof = softmax[0].
  2) 길이: 원본은 64600 샘플(약 4초)에 맞추고, 짧으면 0 채움이 아니라
     **반복(tile)** 해서 늘린다 (data_utils.pad). 1초 청크는 4번 반복된 입력이 된다.
     학습 조건과 다르므로 짧은 청크의 성능 저하는 측정해서 확인해야 한다.

calibrated=False: 영어(ASVspoof2019 LA)로만 학습된 가중치이고, 한국어 통화
데이터로 임계값을 잡기 전까지 p_spoof 의 절대값은 신뢰하지 않는다.
"""
from __future__ import annotations

import json
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

MODEL_DIR = Path(__file__).with_name("aasist")
SR = 16000
NB_SAMP = 64600


def _tile(x: np.ndarray, n: int = NB_SAMP) -> np.ndarray:
    """원본 data_utils.pad 와 같은 동작: 길면 자르고, 짧으면 반복."""
    if x.size >= n:
        return x[:n]
    reps = n // x.size + 1
    return np.tile(x, reps)[:n]


class AASISTScorer:
    name = "aasist-asv19la"
    calibrated = False

    def __init__(self, weights: Path = MODEL_DIR / "AASIST.pth",
                 conf: Path = MODEL_DIR / "AASIST.conf",
                 device: str | None = None) -> None:
        import torch                     # torch 없는 환경에서도 detect 패키지는 import 되게
        from .aasist.model import Model

        self._torch = torch
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)

        cfg = json.loads(Path(conf).read_text(encoding="utf-8"))["model_config"]
        self.model = Model(cfg)
        state = torch.load(weights, map_location="cpu")
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def score(self, audio: np.ndarray, sr: int) -> tuple[float, dict[str, float]]:
        x = np.asarray(audio, dtype=np.float64)
        if sr != SR:
            g = gcd(SR, sr)
            x = resample_poly(x, SR // g, sr // g)

        rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
        feats = {"rms": rms, "dur_s": x.size / SR}

        # SignalScorer 와 같은 규칙: 거의 무음이면 판단하지 않고 중립값
        if x.size == 0 or rms < 1e-3:
            feats["_skipped"] = 1.0
            return 0.5, feats

        torch = self._torch
        inp = torch.from_numpy(_tile(x).astype(np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, out = self.model(inp)
            prob = torch.softmax(out, dim=1)[0].cpu().numpy()

        feats.update({"logit_spoof": float(out[0, 0]), "logit_bona": float(out[0, 1]),
                      "_skipped": 0.0})
        return float(prob[0]), feats
