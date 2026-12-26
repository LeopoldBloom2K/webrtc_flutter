"""Qwen3 를 학습 생성기와 같은 방식으로 S1 에 추가 (E12 용).

MeloTTS·GPT-SoVITS·XTTS 는 S1 문장마다 하나씩 배정돼 생성기당 train 약 808 / dev 약 93 문장.
Qwen3 도 같은 규모로: S1 문장 중 crc32(stem) % 3 == 0 인 문장(train 약 808, dev 약 93)을 Qwen3 로 생성.
참조 = 그 문장의 진짜 발화 자신 (XTTS·GPT-SoVITS 와 같은 규칙, gen_common.ref_clip 10초, 안 잘리면 ICL = 참조 문장 포함).
→ 이후 Qwen3 eval 200 + long 150 전체가 '학습에 안 쓴 문장' 시험이 됨 (E10·E11 의 절반 나누기 불필요).

  conda activate qwen3tts && python pilot/40_qwen3_s1.py gen        # data/tts/qwen3/s1_{train,dev}/ (끊겨도 이어서)
  conda activate analysis && python pilot/40_qwen3_s1.py prep       # data/proc/gen/qwen3/s1_{train,dev}/ (16k·trim·−26dBFS)
"""
import os, sys, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pilot"))


def rows():
    import gen_common as G
    return [r for r in G.load_rows("s1") if zlib.crc32(G.stem(r).encode()) % 3 == 0]


def gen():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import numpy as np, torch
    import gen_common as G
    from qwen_tts import Qwen3TTSModel
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map=dev, dtype=torch.float32, attn_implementation="sdpa")

    def synth(row, ref, clipped):          # 08c 와 같음
        torch.manual_seed(20261009)
        kw = dict(text=row["text_tts"], language="Korean", ref_audio=str(ref))
        if clipped:
            kw["x_vector_only_mode"] = True
        else:
            kw["ref_text"] = row["text_tts"]
        wavs, sr = model.generate_voice_clone(**kw)
        return np.asarray(wavs[0], dtype=np.float32), sr

    R = rows()
    print(f"Qwen3 S1: train {sum(r['subset'] == 's1_train' for r in R)}, dev {sum(r['subset'] == 's1_dev' for r in R)} 문장 | {dev}")
    G.run("qwen3", R, synth, dev, ref_max_s=10.0, progress=50)


def prep():
    import preprocess as P
    import gen_common as G
    n = {"완료": 0, "새로": 0, "원본 없음": 0}
    for r in rows():
        src = ROOT / "data/tts/qwen3" / r["subset"] / f"{G.stem(r)}.wav"
        out = ROOT / "data/proc/gen/qwen3" / r["subset"] / f"{G.stem(r)}.wav"
        if out.exists():
            n["완료"] += 1; continue
        if not src.exists():
            n["원본 없음"] += 1; continue
        out.parent.mkdir(parents=True, exist_ok=True)
        x, _ = P.process(src); P.save(x, out); n["완료"] += 1; n["새로"] += 1
    print(n)


if __name__ == "__main__":
    {"gen": gen, "prep": prep}[sys.argv[1]]()
