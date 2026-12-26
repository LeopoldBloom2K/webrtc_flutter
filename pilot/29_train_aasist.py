"""S1 AASIST 파인튜닝 + 고정 평가 — 맥(MPS)·Colab(CUDA) 공용. analysis 환경
  cd ~/webrtc_flutter && conda activate analysis
  python pilot/29_train_aasist.py --exp E1                 # 학습 → dev 로 최고 에폭 선택 → 고정 평가
  python pilot/29_train_aasist.py --exp E1 --eval-only     # 저장된 best.pth 로 평가만
  python pilot/29_train_aasist.py --exp E1 --quick         # 동작 확인용 (에폭 1, 파일 일부)

실험 (B파트-탐지모델-설계안.md 5절, 한 번에 하나씩 추가)
  E1 증강 없음 + 가중 CE  |  E2 E1 + RawBoost  |  E3 E2 + 앱 경로 증강(augment.py 전체)  |  E4 E3 + OC-Softmax
  E6 E2 + 처리 방식별 재합성 6계열(33_resynth.py) + 진짜 재샘플링 왕복(0.5) + 계열 균형 표본  |  E6m E6 에서 Mimi 제외
  E7 E6m + 양쪽 배경 잡음(0.5) + Opus 왕복(0.3)  |  E5 E6m 과 같은 데이터·증강 + 앞단만 고정 XLS-R 300M (transformers 필요)
  E8 E5b + 양쪽 방 울림(0.5, DRR 5~25dB) + 마이크 음색(0.5) — 실기기 마이크 경로 오탐 대응  |  E8m E6m + 같은 증강
공통
  - 시작: 공개 AASIST(ASVspoof2019 LA) 가중치. 라벨은 원본과 같이 진짜=1, 가짜=0, 점수 = logit_가짜 − logit_진짜 (클수록 가짜)
  - 입력: 1초 raw (16000 샘플). 파일마다 에폭당 1번 뽑음 → 진짜:가짜 = 1:1, 생성기끼리도 같은 비중 (XTTS 가 길어도 주도하지 않음)
    뽑는 법: 파일에서 무작위 2초 → (증강) → 그 안에서 무작위 1초. 2초보다 짧은 파일은 반복해서 늘림 (원본 AASIST pad 와 같음)
  - 최적화: Adam 1e-4, weight decay 1e-4, 스텝 단위 cosine → 5e-6 (AASIST.conf 와 같음)
  - 모델 선택: S1 dev(학습 생성기 3종)의 1초 청크 EER 로만. Qwen3·CosyVoice3 는 마지막 고정 평가에서만 처음 본다
  - 고정 평가: 09 와 같은 기준 — 생성기별 같은 문장 쌍, 겹치지 않는 1초 청크(꼬리 버림),
    eval 1초 EER / eval 파일 평균 EER / long 1초 EER / long 20초 창(앞 20청크 평균) EER
출력: data/models/s1_<exp>/  config.json, log.csv(에폭별), best.pth, last.pth, eval_chunk_scores.csv, eval_summary.csv
"""
import argparse, csv, importlib.util, json, math, os, sys, time, zlib
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
from scipy.io import wavfile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pilot"))
import augment as A

spec = importlib.util.spec_from_file_location("aasist_model", ROOT / "server/detect/aasist/model.py")
AM = importlib.util.module_from_spec(spec); spec.loader.exec_module(AM)

SR, CHUNK, CROP = 16000, 16000, 32000
TRAIN_GENS = ["melo", "gptsovits", "xtts"]
EVAL_GENS = TRAIN_GENS + ["qwen3", "cosyvoice3"]          # 뒤 둘은 검증 전용
EVAL_SETS = {"eval": ("eval_clean", "eval_other"), "long": ("long",)}
EXPS = {
    "E1": {"aug": None, "loss": "ce"},
    "E2": {"aug": {**{k: 0.0 for k in A.PROBS}, "rawboost": 0.5}, "loss": "ce"},
    "E3": {"aug": dict(A.PROBS), "loss": "ce"},
    "E4": {"aug": dict(A.PROBS), "loss": "oc"},
    # 처리 방식별 재합성 데이터 (33_resynth.py) 추가. E2 설정(RawBoost)을 바탕으로 함 — S1 채널 변형 평가에서 학습 생성기 견고성이 가장 좋았음
    #   real_rs: 진짜에 16→24→16kHz 재샘플링 왕복을 거는 확률 (24kHz 재합성 계열·TTS 출력은 모두 재샘플링을 거치므로, 재샘플링 자체가 지름길이 되지 않게)
    "E6": {"aug": {**{k: 0.0 for k in A.PROBS}, "rawboost": 0.5}, "loss": "ce",
           "resynth": ["vocos", "bigvgan", "dac16", "encodec", "snac", "mimi"], "real_rs": 0.5},
    "E6m": {"aug": {**{k: 0.0 for k in A.PROBS}, "rawboost": 0.5}, "loss": "ce",          # Mimi 제외 (Qwen3 토크나이저와 같은 설계)
            "resynth": ["vocos", "bigvgan", "dac16", "encodec", "snac"], "real_rs": 0.5},
    # E6m + 진짜·가짜 양쪽 배경 잡음(0.5)·Opus 왕복(0.3, 8~32kbps). 진짜도 '코덱을 거친 진짜'로 배워 "코덱 흔적 = 가짜" 지름길을 끊음
    #   (E6m 채널 평가: Opus 16kbps·잡음 20dB 에서 학습 생성기 탐지율이 E2 보다 크게 낮았음). 비선형 증강(재녹음·폰 처리)은 계속 끔
    "E7": {"aug": {**{k: 0.0 for k in A.PROBS}, "background": 0.5, "rawboost": 0.5, "opus": 0.3}, "loss": "ce",
           "resynth": ["vocos", "bigvgan", "dac16", "encodec", "snac"], "real_rs": 0.5},
    # 앞단 교체: E6m 과 데이터·증강·표본이 완전히 같고 앞단만 다름 → 앞단 효과만 분리 (설계안 모델 B)
    #   고정(frozen) XLS-R 300M(facebook/wav2vec2-xls-r-300m, Apache 2.0, 한국어 포함 128개 언어) → 층 가중합(학습) → 선형 1024→70
    #   → AASIST 뒷단(처음부터 학습). 근거: Tak 외 2022(SSL+AASIST+RawBoost), Scalable AASIST 2025(고정 XLS-R 만으로 ASVspoof5 27.6→8.8%)
    "E5": {"aug": {**{k: 0.0 for k in A.PROBS}, "rawboost": 0.5}, "loss": "ce",
           "resynth": ["vocos", "bigvgan", "dac16", "encodec", "snac"], "real_rs": 0.5, "frontend": "xlsr"},
    # E5b = E5 + 층 가중치(layer_w)만 학습률 1e-2, weight decay 0.
    #   E5 는 25개 층 가중치가 3.8~4.3% 로 거의 균등 → 1e-4 로는 softmax 로짓이 사실상 움직이지 않아 '층 고르기'가 일어나지 않았음
    #   근거: SSL 표현의 탐지 단서가 앞·중간 층에 몰린다는 보고 (층별 분석 연구들) → 모델이 dev 로 스스로 고르게 함. 선택은 S1 dev 1초 EER (기존과 같음)
    "E5b": {"aug": {**{k: 0.0 for k in A.PROBS}, "rawboost": 0.5}, "loss": "ce",
            "resynth": ["vocos", "bigvgan", "dac16", "encodec", "snac"], "real_rs": 0.5, "frontend": "xlsr", "layer_lr": 1e-2},
    # E8 = E5b + 진짜·가짜 양쪽 선형 채널 증강: 방 울림(room, DRR 5~25dB) 0.5 + 마이크 음색(mic_eq) 0.5. 잡음은 넣지 않음(E7 교훈)
    #   근거: 12/11 실기기 오탐 분석 — iPhone 생목소리가 디지털 진짜보다 +6.4 가짜 쪽. sim_path 로 분해하면 울림이 주원인
    #   (DRR 12~13dB 에서 재현, 진짜가 가짜보다 2~3배 더 움직임), mic_eq 는 +2.7(진짜만). 25% 는 원본 그대로 남음
    "E8": {"aug": {**{k: 0.0 for k in A.PROBS}, "rawboost": 0.5, "room": 0.5, "mic_eq": 0.5}, "loss": "ce",
           "resynth": ["vocos", "bigvgan", "dac16", "encodec", "snac"], "real_rs": 0.5, "frontend": "xlsr", "layer_lr": 1e-2},
    # E8m = E6m + E8 과 같은 증강 (room 0.5, mic_eq 0.5). 12/12 E8 결과: E8 은 DRR10·15·mic_eq 에서 진짜 이동 ≤ +0.3 으로 줄었고,
    #   결합 점수에 남은 이동(+2.5)은 E6m 몫 → 결합의 다른 한쪽에도 같은 증강
    "E8m": {"aug": {**{k: 0.0 for k in A.PROBS}, "rawboost": 0.5, "room": 0.5, "mic_eq": 0.5}, "loss": "ce",
            "resynth": ["vocos", "bigvgan", "dac16", "encodec", "snac"], "real_rs": 0.5},
    # E9 = E8 에서 이어 학습(미세조정) + 실제 iPhone 마이크로 들어온 사람 목소리를 Real 로 (pilot/38_iphone_real.py).
    #   근거: 12/15 실통화 — E8 도 또렷한 말소리 1초(VAD 활성 ≥ 0.7)의 약 90% 를 가짜로 판정. 시뮬레이션 울림·음색만으로는 실제 마이크 경로를 못 덮음.
    #   실제 공격은 디지털 주입(스피커 재생 공격은 future work)이라 '마이크를 거친 사람 목소리 = Real' 은 위협 모델과 맞음.
    #   iphone_share: 에폭마다 Real 중 iPhone 구간 비율 (양이 적어 반복). --holdout 화자는 학습에서 빼고 그 화자로 오탐을 잼.
    #   선택: 마지막 에폭 (dev 가 디지털뿐이라 dev EER 로 고르면 적응 전 에폭이 뽑힐 수 있음)
    "E9": {"aug": {**{k: 0.0 for k in A.PROBS}, "rawboost": 0.5, "room": 0.5, "mic_eq": 0.5}, "loss": "ce",
           "resynth": ["vocos", "bigvgan", "dac16", "encodec", "snac"], "real_rs": 0.5, "frontend": "xlsr", "layer_lr": 1e-2,
           "init": "E8", "iphone_share": 0.25, "epochs": 8, "lr": 3e-5, "select": "last"},
    # E10 = E9_all 에서 이어 학습 + Qwen3 생성 음성 '절반'을 가짜로 추가 (검증 생성기 하나를 '알려진 생성기'로 전환).
    #   근거: 12/15 E9 서버 디지털 주입에서 Qwen3 가 human 으로 통과 (E8·E9 모두 long 150개 중 LLR>0 0개).
    #   선행 사례: Qwen3-TTS 는 공개 탐지기들이 우연 수준(VoxENES 2026, 2612.14852 'Beyond Silence': EER 51~65%) —
    #   처음 보는 상태로 잡은 사례는 없고, 일반화 처방(SSL 앞단·코덱 재합성 = 우리 E5b·E6m)은 이미 적용함.
    #   실서비스 방식대로 '새로 퍼진 생성기의 표본을 학습에 넣는' 갱신을 재현. 문장 ID crc32 짝수 = 학습, 홀수 = 시험 (eval·long 각각).
    #   CosyVoice3 는 계속 검증 전용(처음 보는 생성기)으로 남김.
    "E10": {"aug": {**{k: 0.0 for k in A.PROBS}, "rawboost": 0.5, "room": 0.5, "mic_eq": 0.5}, "loss": "ce",
            "resynth": ["vocos", "bigvgan", "dac16", "encodec", "snac"], "real_rs": 0.5, "frontend": "xlsr", "layer_lr": 1e-2,
            "init": "E9_all", "iphone_share": 0.25, "epochs": 8, "lr": 3e-5, "select": "last", "half_gens": ["qwen3"]},
}
# E11 = E8 에서 이어 학습 + iPhone Real + Qwen3 절반 + 팀원 iPhone 녹음을 참조로 만든 클론(XTTS·Qwen3)을 가짜로 (pilot/39_clone_test.py gen --set train → prep).
    #   근거: 12/16 클론 시험 — E8·포스터 모델은 클론 18통화 모두 확정, E10 은 Qwen3 1/6·CosyVoice3 5/6 (iPhone 경로 = Real 지름길).
    #   같은 화자·같은 녹음 경로의 진짜와 가짜를 함께 보여 줘 '경로'가 아니라 '생성 흔적'으로 가르게 함 (같은 화자·문장 쌍 원칙).
    #   CosyVoice3 클론은 학습에 넣지 않음 → 처음 보는 생성기로 계속 시험. --holdout 화자는 그 사람의 진짜·클론 모두 학습에서 뺌.
#   E8 에서 시작해 iPhone Real + Qwen3 절반 + 클론을 한 번에 학습 → --holdout 화자는 진짜·클론 모두 한 번도 본 적 없음 (E10_all 에서 시작하면 진짜 쪽이 새어 들어감)
EXPS["E11"] = {**EXPS["E10"], "init": "E8", "clones": ["xtts", "qwen3"]}
# E12 = E11 과 같되 Qwen3 를 다른 학습 생성기와 같은 방식으로: S1 문장 약 1/3(train 819, dev 88)을 Qwen3 로 생성(pilot/40_qwen3_s1.py).
#   eval·long 절반 나누기를 없애 Qwen3 eval 200 + long 150 전체를 '학습에 안 쓴 문장'으로 시험 (MeloTTS·GPT-SoVITS·XTTS 와 같은 조건)
EXPS["E12"] = {**EXPS["E11"], "half_gens": [], "s1_extra_gens": ["qwen3"]}
EXTRA_GENS = []         # main 에서 채움. S1 에 추가로 넣은 학습 생성기 (고정 평가에서 '학습'으로 표시)
HALF_GENS = []          # main 에서 채움. 이 생성기는 짝수 문장을 학습에 쓰고, 고정 평가는 홀수 문장만


def train_half(stem):
    return zlib.crc32(stem.encode()) % 2 == 0
SPK_ID = {"B": "spkB", "A": "spkA", "C": "spkC"}      # 출력 폴더 이름용 (한글 경로 피함)


def load(p):
    sr, x = wavfile.read(p); assert sr == SR, p; return x.astype(np.float32) / 32768


def s1_items(split, limit=None, resynth=None):
    """[(경로, 라벨 1=진짜/0=가짜, 출처)]. resynth = 재합성 계열 목록 (그 split 에 만들어진 파일만)"""
    rows = [r for r in csv.DictReader(open(ROOT / "pilot/s1_real.csv", encoding="utf-8")) if r["subset"] == split]
    rows = rows[:limit] if limit else rows
    real_dir = ROOT / "data/proc/s1" / ("real_train" if split == "s1_train" else "real_dev")
    out = []
    for r in rows:
        st = Path(r["file"]).stem
        out += [(real_dir / f"{st}.wav", 1, "real"), (ROOT / "data/proc/gen" / r["gen"] / split / f"{st}.wav", 0, r["gen"])]
    miss = [p for p, *_ in out if not p.exists()]
    if miss:
        raise SystemExit(f"{split}: 파일 {len(miss)}개 없음 (예: {miss[0]}) — 26·27 을 먼저 실행")
    for fam in resynth or []:
        fs = [(ROOT / "data/proc/resynth" / fam / split / f"{Path(r['file']).stem}.wav") for r in rows]
        got = [(f, 0, fam) for f in fs if f.exists()]
        if not got:
            raise SystemExit(f"{split}: 재합성 {fam} 파일 없음 — 33_resynth.py 를 먼저 실행")
        out += got
    return out


def iphone_items(holdout=None):
    """38_iphone_real.py 구간. 반환: 학습용 [(경로, 1, 'iphone')], 학습 화자 목록, 빠진 화자 구간 [경로]"""
    m = ROOT / "data/proc/iphone_real/manifest.csv"
    if not m.exists():
        raise SystemExit("data/proc/iphone_real 없음 — python pilot/38_iphone_real.py 를 먼저 실행")
    rows = list(csv.DictReader(open(m, encoding="utf-8")))
    spks = sorted({r["spk"] for r in rows})
    if holdout and holdout not in spks:
        raise SystemExit(f"--holdout {holdout}: 화자는 {spks} 중 하나")
    tr = [(ROOT / r["path"], 1, "iphone") for r in rows if r["spk"] != holdout]
    return tr, [x for x in spks if x != holdout], [ROOT / r["path"] for r in rows if r["spk"] == holdout]


MAC30 = ROOT / "data/eval_micpath/mac30"
CLONE = ROOT / "data/proc/clone/manifest.csv"


def clone_items(gens, holdout=None, st="train"):
    """39 prep 의 클론. st=train: 학습 가짜 [(경로, 0, 'clone_<생성기>')] (빠진 화자 제외).
    st=test: 시험 묶음 {묶음: [경로]} (빠진 화자만, 빠진 화자가 없으면 전원)"""
    if not CLONE.exists():
        raise SystemExit("data/proc/clone 없음 — pilot/39_clone_test.py gen --set train 후 prep 실행")
    rows = list(csv.DictReader(open(CLONE, encoding="utf-8")))
    ho = SPK_ID.get(holdout, holdout) if holdout else None
    if st == "train":
        return [(ROOT / r["path"], 0, f"clone_{r['gen']}") for r in rows if r["set"] == "train" and r["gen"] in gens and r["spk"] != ho]
    g = {}
    for r in rows:
        if r["set"] == "test" and (ho is None or r["spk"] == ho):
            g.setdefault(r["group"], []).append(ROOT / r["path"])
    return {k: sorted(v) for k, v in g.items()}


@torch.no_grad()
def iphone_check(model, device, dv, held, mac30=False, clones=None):
    """실기기 오탐 점검. 기준점 thr = dev(진짜 vs TTS 3종) 1초 EER 지점 — 보정 후 LLR 0 근처에 해당.
    같은 thr 에서: dev 가짜 탐지율·진짜 오탐률, 학습에서 뺀 화자의 iPhone Real 오탐률,
    mac30(스피커 재생→iPhone 마이크) 진짜 오탐률·생성기별 탐지율 = '마이크 경로 = 진짜' 지름길 점검"""
    model.eval()
    re_, fk = [], []
    for p, lab, src in dv:
        if lab == 1 or src in TRAIN_GENS:
            v = score_chunks(model, None, device, load(p)); (re_ if lab == 1 else fk).extend(v)
    re_, fk = np.asarray(re_), np.asarray(fk)
    cand = np.quantile(np.r_[re_, fk], np.linspace(0, 1, 2001))
    thr = float(cand[np.argmin([abs((re_ > t).mean() - (fk <= t).mean()) for t in cand])])
    r = {"thr": thr, "dev_recall": float((fk > thr).mean()), "dev_fpr": float((re_ > thr).mean())}
    if held:
        h = np.concatenate([score_chunks(model, None, device, load(p)) for p in held])
        r.update(held_fpr=float((h > thr).mean()), held_n=int(h.size), held_med=float(np.median(h) - thr))
    if mac30 and MAC30.exists():
        for d in sorted(MAC30.iterdir()):
            fs = sorted(d.glob("*.wav"))
            if fs:
                v = np.concatenate([score_chunks(model, None, device, load(p)) for p in fs])
                r[f"mac30_{d.name}"] = float((v > thr).mean())       # real 이면 오탐률, 나머지는 탐지율
    by = {}
    for grp, ps in (clones or {}).items():          # 클론 시험: 묶음(같은 참조 10문장) = 한 통화, 15청크 평균 > thr 이면 확정
        v = np.concatenate([score_chunks(model, None, device, load(p)) for p in ps])
        m15 = np.convolve(v, np.ones(15) / 15, "valid") if len(v) >= 15 else v[:1]
        by.setdefault(grp.split("_")[0], []).append((float((v > thr).mean()), bool((m15 > thr).any())))
    for g, xs in by.items():
        r[f"clone_{g}_chunk"] = float(np.mean([x[0] for x in xs])); r[f"clone_{g}_calls"] = f"{sum(x[1] for x in xs)}/{len(xs)}"
    return r


def show_iphone(r, held_name):
    out = (f"     iPhone 점검 | 기준점 {r['thr']:+.2f} | dev 가짜 탐지 {r['dev_recall']*100:5.1f}% 진짜 오탐 {r['dev_fpr']*100:4.1f}%")
    if "held_fpr" in r:
        out += f" | 빠진 화자({held_name}) Real 오탐 {r['held_fpr']*100:5.1f}% (n={r['held_n']}, 중앙값 {r['held_med']:+.2f})"
    print(out)
    c = sorted({k.split("_")[1] for k in r if k.startswith("clone_")})
    if c:
        print("     클론 시험(팀원 iPhone 참조) | " + " | ".join(f"{g} 1초 {r[f'clone_{g}_chunk']*100:.0f}% 통화 확정 {r[f'clone_{g}_calls']}" for g in c))
    m = {k[6:]: v for k, v in r.items() if k.startswith("mac30_")}
    if m:
        print("     mac30(스피커→iPhone) | Real 오탐 " + f"{m.pop('real', float('nan'))*100:.1f}% | 탐지 "
              + " ".join(f"{g} {v*100:.1f}%" for g, v in m.items()))


class GroupSampler(Sampler):
    """에폭마다 진짜 전부 + 같은 수의 가짜를 출처(TTS 3종 + 재합성 계열)별로 똑같이 나눠 뽑음 → 진짜:가짜 1:1, 계열 균형 (CodecFake+ 권고)"""
    def __init__(self, items, seed):
        self.real = [i for i, (_, l, _) in enumerate(items) if l == 1]
        self.groups = {}
        for i, (_, l, src) in enumerate(items):
            if l == 0:
                self.groups.setdefault(src, []).append(i)
        self.rng, self.n = np.random.default_rng(seed), len(self.real)

    def __len__(self):
        return 2 * self.n

    def __iter__(self):
        G = list(self.groups.values()); k = self.n // len(G); extra = self.n - k * len(G); fake = []
        for j, g in enumerate(G):
            m = k + (1 if j < extra else 0)
            fake += list(self.rng.choice(g, m, replace=m > len(g)))
        idx = np.array(self.real + fake); self.rng.shuffle(idx); return iter(idx.tolist())


class TrainSet(Dataset):
    def __init__(self, items, aug_probs, seed, real_rs=0.0):
        self.items, self.aug_probs, self.seed, self.rng, self.aug, self.real_rs = items, aug_probs, seed, None, None, real_rs

    def __len__(self):
        return len(self.items)

    def _init(self):          # 작업자(worker)마다 다른 난수
        wi = torch.utils.data.get_worker_info()
        s = self.seed * 1000 + (wi.id if wi else 0) + int(torch.initial_seed() % 100000) * 7
        self.rng = np.random.default_rng(s)
        self.aug = A.Augmenter(seed=s + 1, probs=self.aug_probs) if self.aug_probs is not None else None

    def __getitem__(self, i):
        if self.rng is None:
            self._init()
        p, lab, _ = self.items[i]
        x = load(p)
        if len(x) < CROP:
            x = np.tile(x, CROP // max(len(x), 1) + 1)
        a = self.rng.integers(0, len(x) - CROP + 1); x = x[a:a + CROP]
        if lab == 1 and self.real_rs and self.rng.random() < self.real_rs:      # 진짜에 16→24→16kHz 왕복
            x = resample_poly(resample_poly(x, 3, 2), 2, 3)[:CROP].astype(np.float32)
        if self.aug is not None:
            x = self.aug(x)
        b = self.rng.integers(0, CROP - CHUNK + 1)
        return torch.from_numpy(np.ascontiguousarray(x[b:b + CHUNK], dtype=np.float32)), lab


class OCSoftmax(nn.Module):
    """Zhang 외 2021. 진짜를 중심 방향으로 좁게(cos ≥ m_real), 가짜는 멀리(cos ≤ m_fake). 점수 = −cos (클수록 가짜)"""
    def __init__(self, dim, m_real=0.9, m_fake=0.2, alpha=20.0):
        super().__init__()
        self.center = nn.Parameter(torch.randn(1, dim)); self.m_real, self.m_fake, self.alpha = m_real, m_fake, alpha

    def cos(self, emb):
        return (F.normalize(emb, dim=1) @ F.normalize(self.center, dim=1).T).squeeze(1)

    def forward(self, emb, lab):
        c = self.cos(emb)
        m = torch.where(lab == 1, self.m_real - c, c - self.m_fake)
        return F.softplus(self.alpha * m).mean(), -c


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


XLSR = os.environ.get("XLSR_NAME", "facebook/wav2vec2-xls-r-300m")


class _MapIn(nn.Module):
    """AASIST 의 sinc 앞단 자리에 끼워, 이미 만든 (B, 70, T) 특징 지도를 그대로 넘김"""
    def forward(self, x, mask=False):
        return x.squeeze(1)


class SSLAASIST(nn.Module):
    """고정 XLS-R → 층 가중합 → 선형 1024→70 → AASIST 뒷단 (원본 forward 를 그대로 재사용).
    스펙트럼 노드 수(pos_S=23)를 유지하려고 70 채널로 투영 (70 → max_pool 3 → 23, sinc 앞단과 같음).
    50Hz 프레임이라 1초 = 49 프레임 → 인코더의 시간축 최대 풀링(1,3)×6 을 끔 (켜면 시간 노드가 0 이 됨).
    XLS-R 은 등록하지 않은 속성(_ssl)으로 들고 있어 state_dict·옵티마이저·train() 에 포함되지 않음 (고정, 저장 용량 절약)."""
    def __init__(self, cfg):
        super().__init__()
        from transformers import Wav2Vec2Model, Wav2Vec2Config
        if XLSR == "tiny-random-test":                       # 동작 시험용 (가중치 내려받기 없음)
            ssl = Wav2Vec2Model(Wav2Vec2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128))
        else:
            ssl = Wav2Vec2Model.from_pretrained(XLSR)
        ssl.eval()
        for p in ssl.parameters():
            p.requires_grad_(False)
        self._ssl = [ssl]
        self.layer_w = nn.Parameter(torch.zeros(ssl.config.num_hidden_layers + 1))
        self.LL = nn.Linear(ssl.config.hidden_size, 70)
        self.back = AM.Model(cfg); self.back.conv_time = _MapIn()
        for blk in self.back.encoder:
            blk[0].mp = nn.Identity()

    def move(self, device):
        self._ssl[0].to(device); return self.to(device)

    def forward(self, x, Freq_aug=False):
        with torch.no_grad():
            xn = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)     # XLS-R 입력 정규화 (feature extractor 와 같음)
            if x.device.type in ("mps", "cuda"):
                with torch.autocast(device_type=x.device.type, dtype=torch.float16):
                    hs = self._ssl[0](xn, output_hidden_states=True).hidden_states
            else:
                hs = self._ssl[0](xn, output_hidden_states=True).hidden_states
            H = torch.stack(hs, 0).float()                                           # (층, B, T, 1024)
        feat = (torch.softmax(self.layer_w, 0)[:, None, None, None] * H).sum(0)
        z = self.LL(feat).transpose(1, 2)                                            # (B, 70, T)
        return self.back(z, Freq_aug)


def build(device, loss, ckpt=None, frontend=None):
    cfg = json.loads((ROOT / "server/detect/aasist/AASIST.conf").read_text(encoding="utf-8"))["model_config"]
    st = torch.load(ckpt, map_location="cpu") if ckpt is not None else None
    frontend = frontend or (st or {}).get("frontend")
    if frontend == "xlsr":
        model = SSLAASIST(cfg)
        oc = None
        if loss == "oc":
            raise SystemExit("xlsr 앞단은 지금 ce 손실만 지원")
        if st is not None:
            model.load_state_dict(st["model"])
        return model.move(device), oc
    model = AM.Model(cfg)
    oc = None
    if ckpt is None:
        model.load_state_dict(torch.load(ROOT / "server/detect/aasist/AASIST.pth", map_location="cpu"))
    if loss == "oc":
        with torch.no_grad():
            dim = model(torch.zeros(2, CHUNK))[0].shape[1]
        oc = OCSoftmax(dim)
    if ckpt is not None:
        model.load_state_dict(st["model"])
        if oc is not None:
            oc.load_state_dict(st["oc"])
    model.to(device); oc = oc.to(device) if oc is not None else None
    return model, oc


@torch.no_grad()
def score_chunks(model, oc, device, x, bs=64):
    ch = [x[i:i + CHUNK] for i in range(0, len(x) - CHUNK + 1, CHUNK)]
    out = []
    for i in range(0, len(ch), bs):
        emb, o = model(torch.from_numpy(np.stack(ch[i:i + bs])).to(device))
        out.extend((oc.cos(emb) * -1 if oc is not None else o[:, 0] - o[:, 1]).float().cpu().numpy())
    return np.asarray(out)


def eer(y, s):
    """09 와 같은 정의. y=1 가짜, s 클수록 가짜"""
    y, s = np.asarray(y), np.asarray(s, float); o = np.argsort(-s, kind="mergesort"); y = y[o]
    fpr = np.r_[0, np.cumsum(1 - y) / (1 - y).sum()]; tpr = np.r_[0, np.cumsum(y) / y.sum()]
    i = np.argmin(np.abs((1 - tpr) - fpr)); return float(((1 - tpr[i]) + fpr[i]) / 2)


def evaluate_dev(model, oc, device, items):
    model.eval()
    y, s, fy, fs, by = [], [], [], [], {}
    for p, lab, src in items:
        v = score_chunks(model, oc, device, load(p))
        if not v.size:
            continue
        y += [1 - lab] * len(v); s += list(v); fy.append(1 - lab); fs.append(v.mean())
        by.setdefault(src, []).append(v.mean())
    res = {"dev_chunk_eer": eer(y, s), "dev_file_eer": eer(fy, fs)}
    for g in by:
        if g != "real":
            res[f"dev_{g}_file_eer"] = eer([0] * len(by["real"]) + [1] * len(by[g]), by["real"] + by[g])
    return res


def fixed_eval(model, oc, device, out_dir):
    """09 와 같은 평가: 생성기별 (진짜, 가짜) 같은 문장 쌍"""
    model.eval(); cache, rows, summ = {}, [], []
    def sc(src, s, sub, stem, p):
        k = (src, sub, stem)
        if k not in cache:
            cache[k] = score_chunks(model, oc, device, load(p))
            rows.extend({"src": src, "set": s, "subset": sub, "stem": stem, "chunk": j, "score": f"{v:.5f}"} for j, v in enumerate(cache[k]))
        return cache[k]
    print(f"{'생성기':11}{'eval 1초':>9}{'eval 파일':>10}{'long 1초':>9}{'long 20초창':>11}")
    for g in EVAL_GENS:
        r = {"generator": g, "role": "학습" if g in TRAIN_GENS + EXTRA_GENS else ("절반학습(홀수 문장만 평가)" if g in HALF_GENS else "검증전용")}
        for s, subs in EVAL_SETS.items():
            y, v_, fy, fs, wy, ws = [], [], [], [], [], []
            for sub in subs:
                for f in sorted((ROOT / "data/proc/gen" / g / sub).glob("*.wav")):
                    if g in HALF_GENS and train_half(f.stem):
                        continue
                    rp = ROOT / "data/proc" / ("real_long" if sub == "long" else "real_eval") / f"{f.stem}.wav"
                    if not rp.exists():
                        continue
                    for lab, src, p in ((0, "real", rp), (1, g, f)):
                        v = sc(src, s, sub, f.stem, p)
                        if not v.size:
                            continue
                        y += [lab] * len(v); v_ += list(v); fy.append(lab); fs.append(v.mean())
                        if len(v) >= 20:
                            wy.append(lab); ws.append(v[:20].mean())
            if y:
                r[f"{s}_chunk_eer"], r[f"{s}_file_eer"] = eer(y, v_), eer(fy, fs)
            if len(set(wy)) == 2:
                r[f"{s}_win20_eer"] = eer(wy, ws)
        summ.append(r)
        f_ = lambda k: f"{r[k]*100:8.1f}%" if k in r else f"{'-':>9}"
        print(f"{g:11}{f_('eval_chunk_eer')}{f_('eval_file_eer'):>10}{f_('long_chunk_eer')}{f_('long_win20_eer'):>11}  ({r['role']})")
    for role in ["학습", "검증전용"]:
        R = [r for r in summ if r["role"] == role]
        print(f"{'평균 ' + role:11}" + "".join(f"{np.mean([r[k] for r in R if k in r])*100:9.1f}%"
                                              for k in ["eval_chunk_eer", "eval_file_eer", "long_chunk_eer", "long_win20_eer"]))
    for name, data in [("eval_chunk_scores.csv", rows), ("eval_summary.csv", summ)]:
        keys = list(dict.fromkeys(k for d in data for k in d))
        with open(out_dir / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(data)
    print("->", out_dir / "eval_summary.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPS))
    ap.add_argument("--epochs", type=int, default=None, help="기본 30 (실험에 epochs 가 있으면 그 값)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="기본 1e-4 (실험에 lr 이 있으면 그 값)")
    ap.add_argument("--holdout", default=None, help="E9: 학습에서 뺄 iPhone 화자 (A·B·C). 안 주면 전원 학습 → s1_E9_all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8, help="dev 1초 EER 이 이만큼 에폭 동안 안 좋아지면 멈춤")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=20261009)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="동작 확인: 에폭 1, train 60문장, dev 20문장")
    a = ap.parse_args()
    E = EXPS[a.exp]; dev = pick_device(a.device)
    a.epochs = a.epochs or E.get("epochs", 30); a.lr = a.lr or E.get("lr", 1e-4)
    IP = "iphone_share" in E
    if a.holdout and not IP:
        raise SystemExit("--holdout 은 iPhone Real 을 쓰는 실험(E9)에서만")
    name = a.exp + ((f"_ho{SPK_ID.get(a.holdout, a.holdout)}" if a.holdout else "_all") if IP else "")
    out = ROOT / "data/models" / (f"s1_{name}" + ("_quick" if a.quick else "")); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    RS = E.get("resynth")
    held = []
    if IP:
        _, ip_spks, held = iphone_items(a.holdout)
    ctest = clone_items([], a.holdout, "test") if E.get("clones") else None      # 클론 시험 묶음 (빠진 화자 것만, 없으면 전원)
    HALF_GENS[:] = E.get("half_gens", [])
    EXTRA_GENS[:] = E.get("s1_extra_gens", [])
    if a.eval_only:
        model, oc = build(dev, E["loss"], out / "best.pth"); fixed_eval(model, oc, dev, out)
        if IP:
            r = iphone_check(model, dev, s1_items("s1_dev", None, RS), held, mac30=True, clones=ctest); show_iphone(r, a.holdout)
            json.dump(r, open(out / "iphone_check.json", "w"), ensure_ascii=False, indent=2)
        return

    tr, dv = s1_items("s1_train", 60 if a.quick else None, RS), s1_items("s1_dev", 20 if a.quick else None, RS)
    if E.get("clones"):
        ct = clone_items(E["clones"], a.holdout)
        tr += ct[:20] if a.quick else ct
        print(f"클론 가짜: {E['clones']} {len(ct)}개 (빠진 화자 {a.holdout or '없음'} 제외)")
    HALF_GENS[:] = E.get("half_gens", [])
    EXTRA_GENS[:] = E.get("s1_extra_gens", [])
    for g in EXTRA_GENS:            # S1 문장 중 그 생성기로 만든 것 (40번). dev 에도 넣어 dev EER·기준점에 반영되지는 않음(iphone_check 는 TRAIN_GENS 만)
        for split, lst in (("s1_train", tr), ("s1_dev", dv)):
            fs = sorted((ROOT / "data/proc/gen" / g / split).glob("*.wav"))
            if not fs:
                raise SystemExit(f"data/proc/gen/{g}/{split} 없음 — pilot/40_qwen3_s1.py gen → prep 먼저")
            lst += [(f, 0, g) for f in (fs[:20] if a.quick else fs)]
        print(f"{g}: S1 train {sum(1 for _, _, s_ in tr if s_ == g)} / dev {sum(1 for _, _, s_ in dv if s_ == g)} 문장을 학습 생성기로 추가")
    for g in HALF_GENS:
        hf = [(f, 0, g) for sub in ("eval_clean", "eval_other", "long")
              for f in sorted((ROOT / "data/proc/gen" / g / sub).glob("*.wav")) if train_half(f.stem)]
        tr += hf[:20] if a.quick else hf
        print(f"{g}: 짝수 문장 {len(hf)}개를 가짜로 학습에 추가 (홀수 문장은 시험 전용)")
    if IP:
        ip, _, _ = iphone_items(a.holdout)
        n_real = sum(1 for _, l, _ in tr if l == 1)
        k = max(len(ip), int(round(E["iphone_share"] / (1 - E["iphone_share"]) * n_real)))
        tr = tr + [ip[i % len(ip)] for i in range(k)]
        print(f"iPhone Real: 학습 화자 {ip_spks} 구간 {len(ip)}개 → 에폭마다 {k}개 (Real 의 {k/(k+n_real)*100:.0f}%)"
              + (f" | 빠진 화자 {a.holdout} {len(held)}구간 (평가 전용)" if a.holdout else " | 빠진 화자 없음 (최종 모델)"))
    epochs = 1 if a.quick else a.epochs
    json.dump({**vars(a), **E, "device": str(dev), "n_train": len(tr), "n_dev": len(dv), "torch": torch.__version__},
              open(out / "config.json", "w"), ensure_ascii=False, indent=2)
    print(f"{a.exp} | {dev} | train {len(tr)} 파일, dev {len(dv)} 파일 | 증강 {E['aug']} | 손실 {E['loss']}")

    init = ROOT / "data/models" / f"s1_{E['init']}" / "best.pth" if E.get("init") else None
    if init is not None:
        print(f"이어 학습: {init.relative_to(ROOT)} 에서 시작, lr {a.lr:g}, {a.epochs} 에폭")
    model, oc = build(dev, E["loss"], init, frontend=E.get("frontend"))
    params = list(model.parameters()) + (list(oc.parameters()) if oc is not None else [])
    if E.get("layer_lr"):       # 층 가중치만 따로 (학습률 ↑, weight decay 0 — 0 으로 끌어당기면 균등으로 되돌아감). cosine 비율은 같이 적용
        lw = [model.layer_w]; params = [{"params": [q for q in params if q is not model.layer_w]},
                                       {"params": lw, "lr": E["layer_lr"], "weight_decay": 0.0}]
    opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    ds = TrainSet(tr, E["aug"], a.seed, E.get("real_rs", 0.0))
    if RS:      # 계열 균형 표본
        dl = DataLoader(ds, batch_size=a.bs, sampler=GroupSampler(tr, a.seed), drop_last=True, num_workers=a.workers, persistent_workers=a.workers > 0)
    else:       # E1~E4: 기존과 같게 (재현성)
        dl = DataLoader(ds, batch_size=a.bs, shuffle=True, drop_last=True, num_workers=a.workers, persistent_workers=a.workers > 0)
    total = epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (5e-6 + (a.lr - 5e-6) * 0.5 * (1 + math.cos(math.pi * t / total))) / a.lr)
    n_real = sum(l for _, l, _ in tr); w = torch.tensor([len(tr) / (2 * (len(tr) - n_real)), len(tr) / (2 * n_real)], device=dev)  # [가짜, 진짜]
    if RS:
        w = torch.ones(2, device=dev)          # 표본기가 이미 1:1

    base = evaluate_dev(model, oc, dev, dv) if oc is None else {}
    if base:
        print(f"[0 에폭 = {'시작 가중치 ' + E['init'] if init is not None else '공개 가중치'}] dev 1초 EER {base['dev_chunk_eer']*100:.1f}%, 파일 EER {base['dev_file_eer']*100:.1f}%")
    if IP:
        r0 = iphone_check(model, dev, dv, held, mac30=not a.quick, clones=ctest); show_iphone(r0, a.holdout)
        json.dump(r0, open(out / "iphone_check_start.json", "w"), ensure_ascii=False, indent=2)
    best, bad, log = 1.0, 0, []
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); losses = []
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            emb, o = model(x)
            loss = oc(emb, y)[0] if oc is not None else F.cross_entropy(o, y, weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); losses.append(loss.item())
        r = {"epoch": ep, "train_loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 1),
             **evaluate_dev(model, oc, dev, dv)}
        if IP:
            r.update({f"ip_{k}": v for k, v in iphone_check(model, dev, dv, held, clones=ctest).items()})
        log.append(r)
        state = {"model": model.state_dict(), "oc": oc.state_dict() if oc is not None else None, "epoch": ep, "exp": a.exp,
                 "frontend": E.get("frontend")}
        torch.save(state, out / "last.pth")
        mark = ""
        if E.get("select") == "last" or r["dev_chunk_eer"] < best:        # select=last: 마지막 에폭을 씀
            best, bad, mark = min(best, r["dev_chunk_eer"]), 0, " *"; torch.save(state, out / "best.pth")
        else:
            bad += 1
        if hasattr(model, "layer_w"):      # 층 가중치 상위 3개 (0 = CNN 출력, 1~24 = 트랜스포머 층)
            pw = torch.softmax(model.layer_w.detach().float().cpu(), 0).numpy(); top = np.argsort(-pw)[:3]
            print("     층 가중치 상위: " + ", ".join(f"{i}층 {pw[i]*100:.1f}%" for i in top) + f" (균등 {100/len(pw):.1f}%)")
        print(f"[{ep:2d}] loss {r['train_loss']:.4f} | dev 1초 {r['dev_chunk_eer']*100:5.1f}% 파일 {r['dev_file_eer']*100:5.1f}% | "
              + " ".join(f"{g} {r.get(f'dev_{g}_file_eer', np.nan)*100:.1f}" for g in TRAIN_GENS)
              + (f" | 재합성 평균 {np.mean([r[f'dev_{f}_file_eer'] for f in RS if f'dev_{f}_file_eer' in r])*100:.1f}" if RS else "") + f" | {r['sec']:.0f}s{mark}", flush=True)
        if IP:
            show_iphone({k[3:]: v for k, v in r.items() if k.startswith("ip_")}, a.holdout)
        with open(out / "log.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(log[0])); wr.writeheader(); wr.writerows(log)
        if bad >= a.patience:
            print(f"dev 가 {a.patience} 에폭 동안 안 좋아져서 멈춤"); break

    print(f"\n{'마지막 에폭' if E.get('select') == 'last' else f'최고 dev 1초 EER {best*100:.1f}%'} → best.pth 로 고정 평가 (Qwen3·CosyVoice3 는 여기서 처음 채점)")
    model, oc = build(dev, E["loss"], out / "best.pth"); fixed_eval(model, oc, dev, out)
    if IP:
        print("\n[시작 E8 → 끝] 실기기 점검")
        show_iphone(r0, a.holdout)
        r = iphone_check(model, dev, dv, held, mac30=not a.quick, clones=ctest); show_iphone(r, a.holdout)
        json.dump(r, open(out / "iphone_check.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
