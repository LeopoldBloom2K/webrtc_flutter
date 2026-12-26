"""[36] 협대역(8kHz) 전화망 평가 — 30 과 같은 평가 음성·같은 1초 청크, E5b·E6m 과 결합(35_fuse_br 의 '공통' 보정) 채점
  cd ~/webrtc_flutter && conda activate analysis && python pilot/36_narrowband_eval.py
질문: 현재 탐지기는 16kHz Opus(mVoIP)를 가정한다. 협대역 전화망(8kHz)으로 오면 무엇이 남는가?
변형 (진짜·가짜 모두 같은 처리, 끝에 RMS −26dBFS)
  원본 | 8kHz 왕복 (16k→8k→16k, 대역만 3.6kHz 근처로 잘림) | G.711 전화망 (300~3400Hz 대역통과 + 8kHz + μ-law 8비트)
모델: E5b, E6m, E5b-8층(층 가중치 9~24층을 0으로 두고 재정규화, 다시 학습하지 않음 — XLS-R 앞 8층만 계산해도 되는지 보는 탐색용)
결합: fuse_E5b_E6m_br.json 의 '공통' 보정·LR (앱이 협대역 채널을 모르는 상황. 협대역 사본은 보정에 쓰지 않았음)
지표: 파일 EER, 1초 오경보 1% 탐지율, (결합) 보정 판정 LLR>0 의 파일 Recall·오경보율
출력: data/stats/narrowband_eval.csv
※ 진단용. Qwen3·CosyVoice3 숫자로 무엇을 고르지 않는다
"""
import csv, importlib.util, json, time, zlib
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly
import torch

ROOT = Path(__file__).resolve().parents[1]
def _mod(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "pilot" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
T = _mod("t29", "29_train_aasist.py")
C30 = _mod("c30", "30_channel_eval.py")
GENS = T.EVAL_GENS


def nb8k(x, rng):
    return resample_poly(resample_poly(x, 1, 2), 2, 1)[: len(x)]


def g711(x, rng):
    y = resample_poly(x, 1, 2)
    y = sosfiltfilt(butter(4, [300, 3400], "bandpass", fs=8000, output="sos"), y)
    y = y / (np.abs(y).max() + 1e-9) * 0.9
    mu = 255.0
    q = np.round(np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu) * 127) / 127      # μ-law 8비트 양자화
    y = np.sign(q) * np.expm1(np.abs(q) * np.log1p(mu)) / mu
    return resample_poly(y, 2, 1)[: len(x)]


CONDS = {"원본": None, "8kHz 왕복": nb8k, "G.711 전화망": g711}


def main():
    dev = T.pick_device("auto")
    models = {}
    for e in ["E5b", "E6m"]:
        models[e] = T.build(dev, T.EXPS[e]["loss"], ROOT / "data/models" / f"s1_{e}" / "best.pth")
    m8, oc8 = T.build(dev, "ce", ROOT / "data/models/s1_E5b/best.pth")
    with torch.no_grad():
        m8.layer_w[9:] = -1e4
    models["E5b-8층"] = (m8, oc8)
    for m, oc in models.values():
        m.eval()
    fz = json.loads((ROOT / "data/models/fuse_E5b_E6m_br.json").read_text())["공통"]
    cal, w = fz["cal"], np.asarray(fz["lr"])
    its = C30.items(); raw = {(s, st): T.load(p) for s, st, p in its}
    print(f"모델 {list(models)} + 결합 | 장치 {dev} | 음성 {len(raw)}개")
    rows = []
    for cname, fn in CONDS.items():
        t0 = time.time(); X = {}
        for (s, st), x in raw.items():
            rng = np.random.default_rng(zlib.crc32(f"{s}|{st}|{cname}".encode()))
            X[(s, st)] = x if fn is None else C30.renorm(fn(x.astype(np.float64), rng))
        S = {n: {k: T.score_chunks(m, oc, dev, x) for k, x in X.items()} for n, (m, oc) in models.items()}
        S["결합"] = {k: np.c_[np.stack([cal[n][0] * S[n][k] + cal[n][1] for n in ["E5b", "E6m"]], 1),
                              np.ones(len(S["E5b"][k]))] @ w for k in X}
        for mname, Sm in S.items():
            real_ch = np.concatenate([v for (s, _), v in Sm.items() if s == "real" and v.size])
            thr = np.percentile(real_ch, 99)
            real_files = np.array([v.mean() for (s, _), v in Sm.items() if s == "real" and v.size])
            line = f"{cname:10} {mname:7}"
            for g in GENS:
                fy, fs, det = [], [], []
                for st in [st for s, st in Sm if s == g]:
                    for lab, v in ((0, Sm[("real", st)]), (1, Sm[(g, st)])):
                        if v.size:
                            fy.append(lab); fs.append(v.mean())
                            if lab:
                                det += list(v > thr)
                fy, fs = np.array(fy), np.array(fs)
                r = {"cond": cname, "model": mname, "generator": g, "role": "학습" if g in T.TRAIN_GENS else "검증전용",
                     "file_eer": T.eer(fy, fs), "det_far1": float(np.mean(det)),
                     "recall_llr0": float(np.mean(fs[fy == 1] > 0)) if mname == "결합" else "",
                     "fpr_llr0": float(np.mean(real_files > 0)) if mname == "결합" else ""}
                rows.append(r); line += f" | {g[:5]} {r['file_eer']*100:4.1f}/{r['det_far1']*100:5.1f}"
                if mname == "결합":
                    line += f"/R{r['recall_llr0']*100:3.0f}"
            if mname == "결합":
                line += f" | 진짜 오경보(LLR>0) {np.mean(real_files > 0)*100:.1f}%"
            print(line, flush=True)
        print(f"  ({time.time() - t0:.0f}s)")
    out = ROOT / "data/stats/narrowband_eval.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("칸 = 생성기 앞 5글자  파일 EER % / 오경보 1% 탐지율 % (/결합은 LLR>0 파일 Recall %)")
    print("->", out)


if __name__ == "__main__":
    main()
