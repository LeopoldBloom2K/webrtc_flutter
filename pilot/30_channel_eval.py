"""채널 변형 평가 — 같은 평가 음성에 채널 변형을 똑같이 걸고 E0~E3 모델을 같은 기준으로 채점 (맥 analysis 환경, torch 필요)
  cd ~/webrtc_flutter && conda activate analysis && python pilot/30_channel_eval.py [E1,E2,E6,E6m]   # 모델 목록 생략 시 있는 것 모두
질문: E1 이 처음 보는 생성기에서 얻은 성능이 '채널 단서'(7.6~8kHz 대역 끝, 잡음 바닥 등)에서 왔는가?
      → 그 단서를 지우는 변형에서 E1 이 무너지고 E3 가 버티면, E1 의 이득은 통화 경로에서 사라질 수 있는 지름길
변형 (진짜·가짜 모두 같은 처리, 끝에 RMS −26dBFS 로 다시 맞춤, 파일마다 고정 난수)
  원본 | 저역통과 7kHz (8차 버터워스) | 7~8kHz 제거 (16 의 대역 가림과 같은 STFT 방식) | Opus 16kbps 왕복 (ffmpeg 없으면 건너뜀) | 잡음 SNR 20dB (1/f)
평가 음성: 파일럿 eval 200문장 (eval_clean·eval_other), 5개 생성기 — 09·29 와 같은 쌍·같은 1초 청크
지표: 파일 평균 EER, 1초 청크 EER, 오경보 1% 탐지율 (임계값 = 그 변형에서 진짜 청크 상위 1%)
출력: data/stats/channel_eval.csv
※ 이 결과는 '진단'용이다. Qwen3·CosyVoice3 숫자를 보고 증강을 고르면 검증 의미가 사라지므로,
  판단 기준은 '학습 생성기가 채널 변형에서 얼마나 버티는가' + 앱 실제 녹음 평가로 둔다
"""
import csv, importlib.util, shutil, subprocess, sys, time, zlib
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, stft, istft
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t29", ROOT / "pilot/29_train_aasist.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
A = T.A
SR, FF = 16000, shutil.which("ffmpeg")
GENS = T.EVAL_GENS


def renorm(x):
    return (x * 10 ** (-26 / 20) / (np.sqrt(np.mean(x ** 2)) + 1e-12)).clip(-0.99, 0.99).astype(np.float32)


def lpf7(x, rng):
    return sosfiltfilt(butter(8, 7000, "lowpass", fs=SR, output="sos"), x)


def stop78(x, rng):
    f, _, Z = stft(x, SR, nperseg=512, noverlap=384); Z[(f >= 7000) & (f < 8000)] = 0
    return istft(Z, SR, nperseg=512, noverlap=384)[1][: len(x)]


def opus16(x, rng):
    pcm = (np.clip(x / (np.abs(x).max() + 1e-9) * 0.9, -1, 1) * 32767).astype("<i2").tobytes()
    enc = subprocess.run([FF, "-loglevel", "quiet", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
                          "-c:a", "libopus", "-b:a", "16k", "-f", "ogg", "pipe:1"], input=pcm, capture_output=True).stdout
    dec = subprocess.run([FF, "-loglevel", "quiet", "-i", "pipe:0", "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"],
                         input=enc, capture_output=True).stdout
    y = np.frombuffer(dec, "<i2").astype(np.float64)[: len(x)] / 32768
    return np.pad(y, (0, len(x) - len(y)))


def noise20(x, rng):
    return x + A.colored_noise(len(x), 1.0, rng) * np.sqrt(np.mean(x ** 2)) / 10


CONDS = {"원본": None, "저역통과 7kHz": lpf7, "7~8kHz 제거": stop78, "Opus 16kbps": opus16, "잡음 SNR 20dB": noise20}


def items():
    """(출처, 문장, 경로) — 생성기별 eval 쌍, 진짜는 한 번만"""
    out, seen = [], set()
    for g in GENS:
        for sub in ("eval_clean", "eval_other"):
            for f in sorted((ROOT / "data/proc/gen" / g / sub).glob("*.wav")):
                rp = ROOT / "data/proc/real_eval" / f"{f.stem}.wav"
                if not rp.exists():
                    continue
                out.append((g, f.stem, f))
                if f.stem not in seen:
                    seen.add(f.stem); out.append(("real", f.stem, rp))
    return out


def main():
    dev = T.pick_device("auto")
    models = {"E0": T.build(dev, "ce")}
    import sys as _s
    want = [m for m in (_s.argv[1].split(",") if len(_s.argv) > 1 else ["E1", "E2", "E3", "E4", "E5", "E6", "E6m", "E7"]) if m != "E0"]
    for e in want:
        ck = ROOT / "data/models" / f"s1_{e}" / "best.pth"
        if ck.exists():
            models[e] = T.build(dev, T.EXPS[e]["loss"], ck)
    for m, oc in models.values():
        m.eval()
    its = items(); raw = {(s, st): T.load(p) for s, st, p in its}
    print(f"모델 {list(models)} | 장치 {dev} | 음성 {len(raw)}개 | ffmpeg {FF}")
    rows = []
    for cname, fn in CONDS.items():
        if fn is opus16 and FF is None:
            print("ffmpeg 없음 → Opus 건너뜀"); continue
        t0 = time.time(); X = {}
        for (s, st), x in raw.items():
            rng = np.random.default_rng(zlib.crc32(f"{s}|{st}|{cname}".encode()))
            X[(s, st)] = x if fn is None else renorm(fn(x.astype(np.float64), rng))
        for mname, (m, oc) in models.items():
            S = {k: T.score_chunks(m, oc, dev, x) for k, x in X.items()}
            real_ch = np.concatenate([v for (s, _), v in S.items() if s == "real" and v.size])
            thr = np.percentile(real_ch, 99)
            line = f"{cname:12} {mname}"
            for g in GENS:
                stems = [st for s, st in S if s == g]
                fy, fs, y, sc, det = [], [], [], [], []
                for st in stems:
                    for lab, v in ((0, S[("real", st)]), (1, S[(g, st)])):
                        if not v.size:
                            continue
                        fy.append(lab); fs.append(v.mean()); y += [lab] * len(v); sc += list(v)
                        if lab:
                            det += list(v > thr)
                r = {"cond": cname, "model": mname, "generator": g, "role": "학습" if g in T.TRAIN_GENS else "검증전용",
                     "file_eer": T.eer(fy, fs), "chunk_eer": T.eer(y, sc), "det_far1": float(np.mean(det))}
                rows.append(r); line += f" | {g[:5]} {r['file_eer']*100:4.1f}/{r['det_far1']*100:5.1f}"
            print(line, flush=True)
        print(f"  ({time.time() - t0:.0f}s)")
    out = ROOT / "data/stats/channel_eval.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("칸 = 생성기 앞 5글자  파일 EER % / 오경보 1% 탐지율 %")
    print("->", out)


if __name__ == "__main__":
    main()
