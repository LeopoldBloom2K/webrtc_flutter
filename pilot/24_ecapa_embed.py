"""통화 안 화자 일관성 감시 실험 1단계 — 3초 구간마다 ECAPA 화자 임베딩을 뽑아 저장 (맥 analysis 환경, torch 필요)
  cd ~/webrtc_flutter && conda activate analysis && python pilot/24_ecapa_embed.py
등록(enrollment) 없음: 사용자 목소리를 저장하지 않고, 한 통화(파일) 안에서 구간끼리만 비교한다.
모델: speechbrain/spkrec-ecapa-voxceleb (공개 사전학습 그대로, 미세조정 없음). 가중치는 ~/.cache/ecapa-voxceleb 에 받음 (프로젝트 폴더 밖)
입력: long 세트 150문장 × (진짜 + 5개 생성기), 16kHz 전처리 음성 — 09·16 과 같은 파일
구간: 3초 창, 1.5초 간격 (남는 꼬리 버림) + 파일 전체 임베딩 1개
출력: data/stats/ecapa_segments.npz  (분석·그림은 25_ecapa_consistency.py, numpy 만 필요)
소요: CPU 수 분 예상
"""
import time
from pathlib import Path
import numpy as np
from scipy.io import wavfile
import torch
from speechbrain.inference.speaker import EncoderClassifier

ROOT = Path(__file__).resolve().parents[1]
GENS = ["melo", "gptsovits", "xtts", "qwen3", "cosyvoice3"]
SR, WIN, HOP = 16000, 3.0, 1.5
OUT = ROOT / "data/stats/ecapa_segments.npz"

model = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                       savedir=str(Path.home() / ".cache/ecapa-voxceleb"), run_opts={"device": "cpu"})
model.eval()

def path(src, stem):
    return ROOT / "data/proc/real_long" / f"{stem}.wav" if src == "real" else ROOT / "data/proc/gen" / src / "long" / f"{stem}.wav"

def load(p):
    sr, x = wavfile.read(p); assert sr == SR, p; return x.astype(np.float32) / 32768

@torch.no_grad()
def embed(batch):
    return model.encode_batch(torch.from_numpy(np.stack(batch))).squeeze(1).numpy().astype(np.float32)

stems = sorted(p.stem for p in (ROOT / "data/proc/gen/cosyvoice3/long").glob("*.wav"))
seg = {k: [] for k in ["emb", "src", "stem", "t0"]}; fil = {k: [] for k in ["emb", "src", "stem", "dur"]}
w, h, t_start = int(WIN * SR), int(HOP * SR), time.time()
for i, st in enumerate(stems):
    for src in ["real"] + GENS:
        p = path(src, st)
        if not p.exists(): continue
        x = load(p); starts = list(range(0, len(x) - w + 1, h))
        if starts:
            seg["emb"].append(embed([x[s:s + w] for s in starts]))
            seg["src"] += [src] * len(starts); seg["stem"] += [st] * len(starts); seg["t0"] += [s / SR for s in starts]
        fil["emb"].append(embed([x])); fil["src"].append(src); fil["stem"].append(st); fil["dur"].append(len(x) / SR)
    if (i + 1) % 10 == 0: print(f"{i + 1}/{len(stems)} 문장, {time.time() - t_start:.0f}s")

np.savez_compressed(OUT, seg_emb=np.concatenate(seg["emb"]), seg_src=np.array(seg["src"]), seg_stem=np.array(seg["stem"]),
                    seg_t0=np.array(seg["t0"], np.float32), file_emb=np.concatenate(fil["emb"]), file_src=np.array(fil["src"]),
                    file_stem=np.array(fil["stem"]), file_dur=np.array(fil["dur"], np.float32), win=WIN, hop=HOP)
print("->", OUT, f"구간 {sum(len(e) for e in seg['emb'])}개, 파일 {len(fil['src'])}개, {time.time() - t_start:.0f}s")
