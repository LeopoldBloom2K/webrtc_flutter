"""환경별 기능 검사 — 모델 가중치는 내려받지 않고 import·핵심 의존성만 확인 (setup_envs.sh 가 호출).
사용: python check_env.py <환경> <프로젝트 루트> <결과 json>
"""
import json, os, platform, shutil, sys, traceback
from pathlib import Path

env, root, out = sys.argv[1], Path(sys.argv[2]), str(Path(sys.argv[3]).resolve())   # gptsovits 검사가 chdir 하므로 먼저 절대 경로로
res = {"env": env, "python": platform.python_version(), "checks": {}}


def check(name, fn):
    try:
        v = fn()
        res["checks"][name] = {"ok": True, "value": v if isinstance(v, (str, int, float, bool, type(None))) else str(v)}
    except Exception as e:
        res["checks"][name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:500],
                               "trace": traceback.format_exc()[-1500:]}


def torch_info():
    import torch
    return f"{torch.__version__} mps={torch.backends.mps.is_available()}"


check("python_3_11", lambda: platform.python_version().startswith("3.11") or (_ for _ in ()).throw(RuntimeError(platform.python_version())))
check("torch", torch_info)
check("numpy_scipy", lambda: (lambda np, sp: f"numpy {np.__version__} scipy {sp.__version__}")(__import__("numpy"), __import__("scipy")))
sample = next((root / "data/proc/real_eval").glob("*.wav"), None)

if env == "analysis":
    def aasist():
        sys.path[:0] = [str(root / "server"), str(root / "pilot")]
        import numpy as np
        from detect.aasist_scorer import AASISTScorer
        import preprocess  # noqa: F401
        p, f = AASISTScorer().score(np.random.default_rng(0).normal(0, .05, 16000), 16000)
        return f"p_spoof={p:.3f} device={f}"
    check("matplotlib", lambda: __import__("matplotlib").__version__)
    check("aasist_scorer", aasist)
    def ecapa_import():
        import torchaudio
        from speechbrain.inference.speaker import EncoderClassifier
        return f"torchaudio {torchaudio.__version__} speechbrain {__import__('speechbrain').__version__} {EncoderClassifier.__name__}"
    check("speechbrain_ecapa", ecapa_import)
    check("transformers_wav2vec2", lambda: (lambda t: f"{t.__version__} {t.Wav2Vec2Model.__name__}")(__import__("transformers")))

elif env == "melotts":
    def mecab():
        import mecab
        return str(mecab.MeCab().pos("학교에 갔어요"))
    def g2p():
        from g2pkk import G2p
        g = G2p()
        if g.mecab is None:
            raise RuntimeError("g2pkk 가 MeCab 을 못 불러옴 (mecab=None)")
        return g("학교에 갔어요")
    def mecab_family():
        import importlib.metadata as m
        names = [d.metadata["Name"].lower() for d in m.distributions()]
        fam = [n for n in names if "mecab" in n and "dic" not in n]
        if len(fam) > 1:
            raise RuntimeError(f"MeCab 계열이 둘 이상: {fam}")
        return fam
    check("mecab", mecab); check("g2pkk", g2p); check("mecab_family_single", mecab_family)
    check("melo_api_import", lambda: __import__("melo.api", fromlist=["TTS"]).TTS.__name__)
    check("pkg_resources", lambda: __import__("pkg_resources").__name__)

elif env == "xtts":
    def decode():
        from torchcodec.decoders import AudioDecoder
        s = AudioDecoder(str(sample)).get_all_samples()
        return f"{tuple(s.data.shape)} sr={s.sample_rate}"
    check("ffmpeg_bin", lambda: shutil.which("ffmpeg") or (_ for _ in ()).throw(RuntimeError("ffmpeg 없음")))
    check("torchcodec_decode_wav", decode)
    check("coqui_tts_import", lambda: __import__("TTS.api", fromlist=["TTS"]).TTS.__name__)
    check("transformers", lambda: __import__("transformers").__version__)

elif env == "qwen3tts":
    check("sox_bin", lambda: shutil.which("sox") or (_ for _ in ()).throw(RuntimeError("sox 없음")))
    check("qwen_tts_import", lambda: __import__("qwen_tts", fromlist=["Qwen3TTSModel"]).Qwen3TTSModel.__name__)
    check("transformers", lambda: __import__("transformers").__version__)

elif env == "gptsovits":
    gsv = Path(os.environ.get("GSV_DIR", Path.home() / "tts/GPT-SoVITS"))
    def gsv_import():
        os.chdir(gsv); sys.path[:0] = [str(gsv), str(gsv / "GPT_SoVITS")]
        from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config  # noqa: F401
        return "ok"
    check("repo", lambda: str(gsv) if gsv.is_dir() else (_ for _ in ()).throw(RuntimeError(f"{gsv} 없음")))
    check("pretrained_models", lambda: len(list((gsv / "GPT_SoVITS/pretrained_models").glob("*"))) or (_ for _ in ()).throw(RuntimeError("가중치 없음")))
    check("tts_pipeline_import", gsv_import)

elif env == "cosyvoice3":
    cosy = Path(os.environ.get("COSY_DIR", Path.home() / "tts/CosyVoice"))
    def cosy_import():
        sys.path[:0] = [str(cosy), str(cosy / "third_party/Matcha-TTS")]
        from cosyvoice.cli.cosyvoice import AutoModel  # noqa: F401
        return "ok"
    def ta_load_fbank():          # 프론트엔드가 쓰는 torchaudio.load(torchcodec) + kaldi fbank
        import torchaudio
        x, sr = torchaudio.load(str(sample))
        f = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, sample_frequency=sr)
        return f"{tuple(x.shape)} sr={sr} fbank={tuple(f.shape)}"
    check("ffmpeg_bin", lambda: shutil.which("ffmpeg") or (_ for _ in ()).throw(RuntimeError("ffmpeg 없음")))
    check("repo", lambda: str(cosy) if (cosy / "third_party/Matcha-TTS").is_dir() and any((cosy / "third_party/Matcha-TTS").iterdir()) else (_ for _ in ()).throw(RuntimeError(f"{cosy} 없음 또는 --recursive 누락")))
    check("torchaudio_load_fbank", ta_load_fbank)
    check("wetext", lambda: __import__("wetext").__name__)
    check("cosyvoice_import", cosy_import)
    check("transformers", lambda: __import__("transformers").__version__)

elif env == "resynth":
    bv = Path(os.environ.get("BIGVGAN_DIR", Path.home() / "tts/bigvgan_v2_24khz_100band_256x"))
    def bigvgan_import():
        sys.path.insert(0, str(bv)); import bigvgan  # noqa: F401
        from meldataset import get_mel_spectrogram  # noqa: F401
        return str(bv)
    check("vocos", lambda: __import__("vocos").Vocos.__name__)
    check("dac", lambda: __import__("dac").DAC.__name__)
    check("snac", lambda: __import__("snac").SNAC.__name__)
    check("transformers_mimi_encodec", lambda: (lambda t: f"{t.__version__} {t.MimiModel.__name__} {t.EncodecModel.__name__}")(__import__("transformers")))
    check("bigvgan_code", bigvgan_import)

failed = [k for k, v in res["checks"].items() if not v["ok"]]
res["ok"], res["failed"] = not failed, ",".join(failed)
for k, v in res["checks"].items():
    print(("OK  " if v["ok"] else "FAIL"), k, v.get("value", v.get("error")))
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
