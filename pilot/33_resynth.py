"""처리 방식별 재합성 — S1 진짜 음성을 공개 보코더·코덱으로 다시 합성해 '파형 생성 계열' 학습 데이터를 만든다 (맥 resynth 환경)
  cd ~/webrtc_flutter && conda activate resynth
  python pilot/33_resynth.py --quick                 # 계열마다 2문장씩 동작 확인
  python pilot/33_resynth.py                         # 전체 (끊겨도 다시 실행하면 이어서)
  python pilot/33_resynth.py --families vocos,dac16  # 일부 계열만

근거: B파트-생성방식-일반화설계.md (Wang & Yamagishi ICASSP 2023 보코더 재합성, CodecFake+ 코덱 재합성).
      학습 생성기 3종이 모두 HiFi-GAN 계열이라 처음 보는 계열(NSF·iSTFT·코덱 디코더)에 일반화가 안 됨 → 계열을 채운다.
계열 (모두 공개 가중치. Qwen 토크나이저·CosyVoice HiFT 가중치는 쓰지 않음)
  vocos    : iSTFT 보코더            charactr/vocos-mel-24khz     (24kHz, 멜 → 보코더)
  bigvgan  : 대형 GAN 보코더 (앤티에일리어싱) nvidia/bigvgan_v2_24khz_100band_256x (24kHz, 멜 → 보코더)
  dac16    : RVQ 코덱 (시간 영역)     descript-audio-codec 16kHz   (재샘플링 없음)
  encodec  : RVQ 코덱 (시간 영역)     facebook/encodec_24khz       (비트레이트 3/6/12kbps 중 무작위)
  snac     : 다중 해상도 RVQ 코덱     hubertsiuzdak/snac_24khz
  mimi     : 의미 지도 + 다중 코드북 12.5Hz  kyutai/mimi (코드북 8개 = Moshi 설정)
             ※ Qwen3 12Hz 토크나이저가 Mimi 설계를 따름 → Mimi 를 학습에 넣으면 Qwen3 는 '같은 계열, 처음 보는 모델'로 보고. 학습 때 넣고 뺀 결과를 둘 다 보고
  (NSF + iSTFT 계열 HiFTNet 은 저장소 코드 확인 뒤 추가 예정)
배정: dev(280) = 모든 계열 (계열별 평가용) / train(2423) = 문장마다 계열 하나를 돌아가며 (SEED 고정)
처리: 16kHz 전처리된 진짜 → (필요하면 24kHz 로 올림) → 재합성 → 16kHz 로 내림 → 원 길이에 맞춤 → preprocess.process (파일럿과 같은 trim·정규화)
      ※ 24kHz 계열은 16→24→16 재샘플링이 들어감. 학습 때 진짜에도 같은 왕복을 확률적으로 걸어 재샘플링 자체가 지름길이 되지 않게 할 것 (29 에 옵션 추가 예정)
출력: data/proc/resynth/<계열>/<s1_train|s1_dev>/<문장>.wav, 기록 data/stats/resynth.csv
"""
import argparse, csv, os, random, sys, time
from math import gcd
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pilot"))
import preprocess as P

SR = 16000
SEED = 20261009
FAMILIES = ["vocos", "bigvgan", "dac16", "encodec", "snac", "mimi"]
BIGVGAN_DIR = Path(os.environ.get("BIGVGAN_DIR", Path.home() / "tts/bigvgan_v2_24khz_100band_256x"))
LOG = ROOT / "data/stats/resynth.csv"


def rs(x, a, b):
    if a == b:
        return x
    g = gcd(a, b); return resample_poly(x, b // g, a // g)


def fit_len(y, n):
    y = np.asarray(y, np.float64).ravel()[:n]; return np.pad(y, (0, n - len(y)))


def device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------- 계열별 재합성기: 16kHz float → 16kHz float (같은 길이)
class Vocos_:
    def __init__(self, dev):
        from vocos import Vocos
        self.m, self.dev = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval(), dev

    @torch.inference_mode()
    def __call__(self, x, rng):
        y = torch.tensor(rs(x, SR, 24000), dtype=torch.float32, device=self.dev)[None]
        out = self.m.decode(self.m.feature_extractor(y)).squeeze().float().cpu().numpy()
        return fit_len(rs(out, 24000, SR), len(x)), ""


class BigVGAN_:
    def __init__(self, dev):
        sys.path.insert(0, str(BIGVGAN_DIR))
        import bigvgan
        from meldataset import get_mel_spectrogram
        m = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_24khz_100band_256x", use_cuda_kernel=False)
        m.remove_weight_norm(); self.m, self.mel, self.dev = m.eval().to(dev), get_mel_spectrogram, dev

    @torch.inference_mode()
    def __call__(self, x, rng):
        y = torch.tensor(rs(x, SR, self.m.h.sampling_rate), dtype=torch.float32)[None]
        out = self.m(self.mel(y, self.m.h).to(self.dev)).squeeze().float().cpu().numpy()
        return fit_len(rs(out, self.m.h.sampling_rate, SR), len(x)), ""


class DAC16:
    def __init__(self, dev):
        import dac
        self.m, self.dev = dac.DAC.load(dac.utils.download(model_type="16khz")).to(dev).eval(), dev

    @torch.inference_mode()
    def __call__(self, x, rng):
        t = torch.tensor(x, dtype=torch.float32, device=self.dev)[None, None]
        z = self.m.encode(self.m.preprocess(t, SR))[0]
        return fit_len(self.m.decode(z).squeeze().float().cpu().numpy(), len(x)), ""


class EnCodec_:
    def __init__(self, dev):
        from transformers import EncodecModel
        self.m, self.dev = EncodecModel.from_pretrained("facebook/encodec_24khz").to(dev).eval(), dev

    @torch.inference_mode()
    def __call__(self, x, rng):
        bw = float(rng.choice([3.0, 6.0, 12.0]))
        t = torch.tensor(rs(x, SR, 24000), dtype=torch.float32, device=self.dev)[None, None]
        enc = self.m.encode(t, bandwidth=bw)
        out = self.m.decode(enc.audio_codes, enc.audio_scales)[0].squeeze().float().cpu().numpy()
        return fit_len(rs(out, 24000, SR), len(x)), f"bandwidth={bw:g}"


class SNAC_:
    def __init__(self, dev):
        from snac import SNAC
        self.m, self.dev = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(dev).eval(), dev

    @torch.inference_mode()
    def __call__(self, x, rng):
        t = torch.tensor(rs(x, SR, 24000), dtype=torch.float32, device=self.dev)[None, None]
        out = self.m(t)[0].squeeze().float().cpu().numpy()
        return fit_len(rs(out, 24000, SR), len(x)), ""


class Mimi_:
    NQ = 8

    def __init__(self, dev):
        from transformers import MimiModel, AutoFeatureExtractor
        self.m, self.dev = MimiModel.from_pretrained("kyutai/mimi").to(dev).eval(), dev
        self.sr = AutoFeatureExtractor.from_pretrained("kyutai/mimi").sampling_rate

    @torch.inference_mode()
    def __call__(self, x, rng):
        t = torch.tensor(rs(x, SR, self.sr), dtype=torch.float32, device=self.dev)[None, None]
        codes = self.m.encode(t, num_quantizers=self.NQ).audio_codes
        out = self.m.decode(codes)[0].squeeze().float().cpu().numpy()
        return fit_len(rs(out, self.sr, SR), len(x)), f"num_quantizers={self.NQ}"


MAKERS = {"vocos": Vocos_, "bigvgan": BigVGAN_, "dac16": DAC16, "encodec": EnCodec_, "snac": SNAC_, "mimi": Mimi_}


def plan(fams, quick):
    """(계열, split, 문장) 목록. dev = 모든 계열, train = 문장마다 계열 하나 (전체 계열 목록 기준으로 고정 배정)"""
    rows = list(csv.DictReader(open(ROOT / "pilot/s1_real.csv", encoding="utf-8")))
    tr = [r for r in rows if r["subset"] == "s1_train"]; dv = [r for r in rows if r["subset"] == "s1_dev"]
    random.Random(SEED).shuffle(tr)
    jobs = [(FAMILIES[i % len(FAMILIES)], "s1_train", Path(r["file"]).stem) for i, r in enumerate(tr)]
    jobs += [(f, "s1_dev", Path(r["file"]).stem) for r in dv for f in FAMILIES]
    jobs = [j for j in jobs if j[0] in fams]
    if quick:
        seen, q = {}, []
        for j in jobs:
            if seen.get((j[0], j[1]), 0) < 1:
                q.append(j); seen[(j[0], j[1])] = seen.get((j[0], j[1]), 0) + 1
        jobs = q
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default=",".join(FAMILIES)); ap.add_argument("--device", default="auto"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); fams = [f for f in a.families.split(",") if f]
    dev = device(a.device); jobs = plan(fams, a.quick); rng = np.random.default_rng(SEED)
    LOG.parent.mkdir(parents=True, exist_ok=True); new = not LOG.exists()
    print(f"작업 {len(jobs)}개 | 계열 {fams} | {dev}")
    with open(LOG, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["family", "subset", "stem", "params", "dur_s", "sec", "device"])
        if new:
            w.writeheader()
        for fam in fams:
            todo = [j for j in jobs if j[0] == fam and not (ROOT / "data/proc/resynth" / fam / j[1] / f"{j[2]}.wav").exists()]
            if not todo:
                print(f"[{fam}] 남은 작업 없음"); continue
            t0 = time.time()
            try:
                model = MAKERS[fam](dev)
            except Exception as e:
                print(f"[{fam}] {dev} 에서 불러오기 실패 → cpu 로 다시: {repr(e)[:200]}"); model = MAKERS[fam](torch.device("cpu"))
            print(f"[{fam}] 모델 준비 {time.time()-t0:.0f}s, {len(todo)}개")
            fails = 0
            for i, (_, sub, st) in enumerate(todo, 1):
                src = ROOT / "data/proc/s1" / ("real_train" if sub == "s1_train" else "real_dev") / f"{st}.wav"
                _, x = wavfile.read(src); x = x.astype(np.float64) / 32768
                t1 = time.time()
                try:
                    y, prm = model(x, rng)
                except Exception as e:
                    fails += 1; print(f"  실패 {st}: {repr(e)[:200]}"); continue
                out = ROOT / "data/proc/resynth" / fam / sub / f"{st}.wav"; tmp = out.with_suffix(".tmp.wav")
                y16 = P.normalize(P.trim(y))[0]                     # 이미 16kHz → 파일럿과 같은 trim·정규화
                P.save(y16, tmp); tmp.replace(out)
                w.writerow({"family": fam, "subset": sub, "stem": st, "params": prm, "dur_s": round(len(y16) / SR, 3),
                            "sec": round(time.time() - t1, 3), "device": str(dev)}); fh.flush()
                if i % 100 == 0:
                    print(f"  {i}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
            print(f"[{fam}] 끝 {time.time()-t0:.0f}s, 실패 {fails}")
            del model
            if dev.type == "mps":
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
