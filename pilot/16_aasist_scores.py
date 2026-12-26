"""공개 AASIST 점수를 청크 단위로 저장 + 대역 가림 시험 — 맥 capstone 환경에서 실행 (torch·MPS 필요)
  cd ~/webrtc_flutter && conda activate capstone && python pilot/16_aasist_scores.py
채점 기준은 09 와 같다: 16kHz 전처리 음성, 겹치지 않는 1초 raw 청크(남는 꼬리 버림), 점수 = logit_spoof − logit_bona (클수록 가짜)
출력
  data/stats/aasist_chunk_scores.csv   : src,set,subset,stem,chunk,score            (진짜 + 5개 생성기, eval 200 + long 150)
  data/stats/aasist_band_occlusion.csv : band,src,subset,stem,n_chunks,score_mean  (eval 200 쌍, 대역 하나씩 지운 조건 10개)
대역 가림: STFT(512, hop 128)에서 해당 대역 bin 을 0 으로 만든 뒤 되돌림. 진짜·가짜 모두 같은 처리 → 그 대역을 지웠을 때 EER 이 얼마나 오르는지
소요: MPS 기준 수십 분 예상 (진행 상황 출력). 이미 만든 csv 는 지우지 않으면 건너뜀 (--force 로 다시)
"""
import sys, csv, time
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import torch
from detect.aasist_scorer import AASISTScorer, SR

GENS = sorted(p.name for p in (ROOT / "data/proc/gen").iterdir() if p.is_dir() and not p.name.startswith("_"))
SETS = {"eval": ("eval_clean", "eval_other"), "long": ("long",)}
BANDS = [None, (0, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 6000), (6000, 7000), (7000, 8000)]
FORCE = "--force" in sys.argv

scorer = AASISTScorer(); model, dev = scorer.model, scorer.device
print("생성기:", GENS, "| device", dev)

def load(p):
    sr, x = wavfile.read(p); assert sr == SR; return x.astype(np.float32) / 32768

def real_path(s, stem):
    return ROOT / "data/proc" / ("real_long" if s == "long" else "real_eval") / f"{stem}.wav"

def items(s):
    """(src, subset, stem, path) — 09 와 같이 생성기 폴더 기준 문장, 진짜는 한 번만"""
    out, seen = [], set()
    for g in GENS:
        for sub in SETS[s]:
            for f in sorted((ROOT / "data/proc/gen" / g / sub).glob("*.wav")):
                rp = real_path(s, f.stem)
                if not rp.exists(): continue
                out.append((g, sub, f.stem, f))
                if (sub, f.stem) not in seen:
                    seen.add((sub, f.stem)); out.append(("real", sub, f.stem, rp))
    return out

@torch.no_grad()
def score_1s(x):
    ch = [x[i:i + SR] for i in range(0, len(x) - SR + 1, SR)]
    if not ch: return np.array([])
    out = []
    for i in range(0, len(ch), 64):
        _, o = model(torch.from_numpy(np.stack(ch[i:i + 64])).to(dev)); o = o.float().cpu().numpy()
        out.extend(o[:, 0] - o[:, 1])
    return np.asarray(out)

def bandstop(x, band):
    if band is None: return x
    f, _, Z = stft(x, SR, nperseg=512, noverlap=384)
    Z[(f >= band[0]) & (f < band[1])] = 0
    _, y = istft(Z, SR, nperseg=512, noverlap=384)
    return y[:len(x)].astype(np.float32)

# ---- 1. 청크 점수
out1 = ROOT / "data/stats/aasist_chunk_scores.csv"
if FORCE or not out1.exists():
    t0 = time.time(); rows = []
    for s in SETS:
        its = items(s)
        for k, (src, sub, stem, p) in enumerate(its):
            for j, v in enumerate(score_1s(load(p))):
                rows.append({"src": src, "set": s, "subset": sub, "stem": stem, "chunk": j, "score": f"{v:.5f}"})
            if k % 200 == 0: print(f"[점수] {s} {k}/{len(its)}  {time.time()-t0:.0f}s", flush=True)
    with open(out1, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("->", out1, len(rows), "청크")
else:
    print("건너뜀 (이미 있음):", out1)

# ---- 2. 대역 가림 (eval)
out2 = ROOT / "data/stats/aasist_band_occlusion.csv"
if FORCE or not out2.exists():
    t0 = time.time(); rows = []; its = items("eval"); cache = {}
    for b in BANDS:
        name = "없음" if b is None else f"{b[0]}-{b[1]}"
        for src, sub, stem, p in its:
            if p not in cache: cache[p] = load(p)
            v = score_1s(bandstop(cache[p], b))
            if v.size: rows.append({"band": name, "src": src, "subset": sub, "stem": stem, "n_chunks": v.size, "score_mean": f"{v.mean():.5f}"})
        print(f"[대역 가림] {name} 완료  {time.time()-t0:.0f}s", flush=True)
    with open(out2, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("->", out2)
else:
    print("건너뜀 (이미 있음):", out2)
