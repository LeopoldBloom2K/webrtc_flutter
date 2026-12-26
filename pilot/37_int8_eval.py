"""[37] E5b 동적 INT8 전후 비교 — 바꿔도 되는지(비열등) 확인
  cd ~/webrtc_flutter && conda activate analysis && python pilot/37_int8_eval.py            # 전체
  python pilot/37_int8_eval.py --quick                                                            # 동작 확인 (문장 20개)
바꾸는 것: E5b 의 고정 XLS-R(300M) 안의 nn.Linear 만 동적 INT8 (가중치 int8, 활성값은 실행 중 양자화)
  AASIST 뒷단·선형 1024→70·E6m 은 fp32 그대로 (작아서 이득이 없음)
공정 비교
  - 양쪽 모두 CPU fp32 에서 다시 채점한다. 기존 점수(eval_chunk_scores.csv)는 MPS fp16 이라 기준으로 쓰지 않는다
  - 보정은 배포값(fuse_E5b_E6m_br.json '공통')을 그대로 쓴다. INT8 로 다시 보정하지 않는다
    → 다시 보정하지 않고도 기준을 통과하면 '배포 모델을 그대로 교체 가능'
  - 결합 = 합(배포 방식). 36 번의 '결합'은 LR 이었다
조건: 원본(앱 경로 = 무압축 PCM 16kHz) / 잡음 SNR 20dB(참고, 30 과 같은 난수)
판정 기준 (결과를 보기 전에 고정. 원본 조건·학습 생성기만 사용)
  1) 결합 1초 오경보1% 탐지율: 생성기마다 INT8 ≥ fp32 − 1.0점
  2) 결합 보정 판정(LLR>0) 진짜 파일 오경보율: INT8 ≤ fp32 + 0.5점
  3) 결합 파일 판정(LLR>0)이 fp32 와 달라진 파일 비율 ≤ 1% (진짜+가짜 전체)
  Qwen3·CosyVoice3 는 참고로만 적는다
출력: data/stats/int8_eval.csv(성능), int8_agree.csv(점수 일치), int8_scores.npz(청크 점수), 화면에 크기·지연·판정
"""
import argparse, csv, importlib.util, io, json, platform, time, zlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]


def _mod(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "pilot" / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


T = _mod("t29", "29_train_aasist.py")
C30 = _mod("c30", "30_channel_eval.py")
GENS = T.EVAL_GENS
CONDS = {"원본": None, "잡음 SNR 20dB": C30.noise20}


def int8_xlsr(model):
    """XLS-R 은 등록하지 않은 속성(_ssl)이라 model 전체에 quantize_dynamic 을 걸면 바뀌지 않는다 → 직접 교체"""
    if platform.machine() in ("arm64", "aarch64") and "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
    model._ssl[0] = torch.ao.quantization.quantize_dynamic(model._ssl[0], {nn.Linear}, dtype=torch.qint8)
    return model


def size_mb(m):
    b = io.BytesIO(); torch.save(m.state_dict(), b); return b.tell() / 1e6


def latency_ms(model, threads, runs=20):
    torch.set_num_threads(threads); x = torch.randn(1, T.CHUNK); t = []
    with torch.inference_mode():
        for _ in range(3):
            model(x)
        for _ in range(runs):
            t0 = time.perf_counter(); model(x); t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true", help="문장 20개만 (동작 확인)")
    a = ap.parse_args()
    dev = torch.device("cpu"); nth = torch.get_num_threads()
    M = {"E6m": T.build(dev, "ce", ROOT / "data/models/s1_E6m/best.pth"),
         "E5b": T.build(dev, "ce", ROOT / "data/models/s1_E5b/best.pth")}
    q, qoc = T.build(dev, "ce", ROOT / "data/models/s1_E5b/best.pth")
    M["E5b-INT8"] = (int8_xlsr(q), qoc)
    for m, _ in M.values():
        m.eval()
    print(f"양자화 엔진 {torch.backends.quantized.engine} | torch {torch.__version__} | CPU 스레드 {nth}")
    print(f"XLS-R 크기: fp32 {size_mb(M['E5b'][0]._ssl[0]):.0f} MB → INT8 {size_mb(q._ssl[0]):.0f} MB")
    for th in sorted({1, nth}):
        line = f"지연(1초, 배치1, {th}스레드, 중앙값/p95 ms):"
        for n in ["E5b", "E5b-INT8", "E6m"]:
            med, p95 = latency_ms(M[n][0], th); line += f"  {n} {med:.0f}/{p95:.0f}"
        print(line, flush=True)
    torch.set_num_threads(nth)

    cal = json.loads((ROOT / "data/models/fuse_E5b_E6m_br.json").read_text())["공통"]["cal"]
    llr = lambda name, s: cal[name][0] * s + cal[name][1]
    its = C30.items()
    if a.quick:
        keep = set(sorted({st for _, st, _ in its})[:20]); its = [i for i in its if i[1] in keep]
    raw = {(s, st): T.load(p) for s, st, p in its}
    print(f"음성 {len(raw)}개 | 보정 = '공통' 재사용 | 결합 = 합")

    perf, agree, npz, verdict = [], [], {}, {}
    for cname, fn in CONDS.items():
        t0 = time.time(); X = {}
        for (s, st), x in raw.items():
            rng = np.random.default_rng(zlib.crc32(f"{s}|{st}|{cname}".encode()))
            X[(s, st)] = x if fn is None else C30.renorm(fn(x.astype(np.float64), rng))
        with torch.inference_mode():
            S = {n: {k: T.score_chunks(m, oc, dev, x) for k, x in X.items()} for n, (m, oc) in M.items()}
        keys = [k for k in X if S["E5b"][k].size]
        F = {"결합 fp32": {k: llr("E5b", S["E5b"][k]) + llr("E6m", S["E6m"][k]) for k in keys},
             "결합 INT8": {k: llr("E5b", S["E5b-INT8"][k]) + llr("E6m", S["E6m"][k]) for k in keys}}
        for n in S:
            for k in keys:
                npz[f"{cname}|{n}|{k[0]}|{k[1]}"] = S[n][k]

        # ── 점수 일치 (같은 청크의 fp32 vs INT8)
        a32 = np.concatenate([S["E5b"][k] for k in keys]); a8 = np.concatenate([S["E5b-INT8"][k] for k in keys])
        f32 = np.concatenate([F["결합 fp32"][k] for k in keys]); f8 = np.concatenate([F["결합 INT8"][k] for k in keys])
        file32 = np.array([F["결합 fp32"][k].mean() for k in keys]); file8 = np.array([F["결합 INT8"][k].mean() for k in keys])
        ag = {"cond": cname, "n_chunks": len(a32), "n_files": len(keys),
              "pearson_E5b": float(pearsonr(a32, a8)[0]), "spearman_E5b": float(spearmanr(a32, a8)[0]),
              "mae_E5b_score": float(np.mean(np.abs(a8 - a32))),
              "llr_shift_mean": float(np.mean(f8 - f32)), "llr_shift_sd": float(np.std(f8 - f32)),
              "flip_chunk": float(np.mean((f32 > 0) != (f8 > 0))), "flip_file": float(np.mean((file32 > 0) != (file8 > 0)))}
        agree.append(ag)
        print(f"\n[{cname}] 점수 일치 E5b fp32↔INT8: Pearson {ag['pearson_E5b']:.4f}, Spearman {ag['spearman_E5b']:.4f}, "
              f"|Δ점수| 평균 {ag['mae_E5b_score']:.3f} | 결합 LLR 이동 {ag['llr_shift_mean']:+.3f}±{ag['llr_shift_sd']:.3f} | "
              f"판정 바뀜: 청크 {ag['flip_chunk']*100:.2f}%, 파일 {ag['flip_file']*100:.2f}%")

        # ── 성능 (36 과 같은 정의)
        for mname, Sm in {"E5b fp32": S["E5b"], "E5b INT8": S["E5b-INT8"], **F}.items():
            fused = mname.startswith("결합")
            Sm = {k: Sm[k] for k in keys}
            real_ch = np.concatenate([v for (s, _), v in Sm.items() if s == "real"])
            thr = np.percentile(real_ch, 99)
            real_files = np.array([v.mean() for (s, _), v in Sm.items() if s == "real"])
            line = f"  {mname:9}"
            for g in GENS:
                fy, fs, det = [], [], []
                for st in [st for s, st in Sm if s == g]:
                    if ("real", st) not in Sm:
                        continue
                    for lab, v in ((0, Sm[("real", st)]), (1, Sm[(g, st)])):
                        fy.append(lab); fs.append(v.mean())
                        if lab:
                            det += list(v > thr)
                fy, fs = np.array(fy), np.array(fs)
                r = {"cond": cname, "model": mname, "generator": g, "role": "학습" if g in T.TRAIN_GENS else "검증전용",
                     "file_eer": T.eer(fy, fs), "det_far1": float(np.mean(det)),
                     "recall_llr0": float(np.mean(fs[fy == 1] > 0)) if fused else "",
                     "fpr_llr0": float(np.mean(real_files > 0)) if fused else ""}
                perf.append(r); line += f" | {g[:5]} {r['file_eer']*100:4.1f}/{r['det_far1']*100:5.1f}"
                if fused:
                    line += f"/R{r['recall_llr0']*100:3.0f}"
            if fused:
                line += f" | 진짜 오경보(LLR>0) {np.mean(real_files > 0)*100:.1f}%"
            print(line, flush=True)
        print(f"  ({time.time() - t0:.0f}s)")

    # ── 판정 (원본, 학습 생성기)
    P = {(r["model"], r["generator"]): r for r in perf if r["cond"] == "원본"}
    ag0 = next(x for x in agree if x["cond"] == "원본")
    c1 = all(P[("결합 INT8", g)]["det_far1"] >= P[("결합 fp32", g)]["det_far1"] - 0.010 for g in T.TRAIN_GENS)
    c2 = P[("결합 INT8", "melo")]["fpr_llr0"] <= P[("결합 fp32", "melo")]["fpr_llr0"] + 0.005
    c3 = ag0["flip_file"] <= 0.01
    print("\n판정 (원본·학습 생성기, 보정 재사용)")
    print("  1) 탐지율 INT8 ≥ fp32 − 1점 :", "통과" if c1 else "불통과",
          " ".join(f"{g} {P[('결합 fp32', g)]['det_far1']*100:.1f}→{P[('결합 INT8', g)]['det_far1']*100:.1f}" for g in T.TRAIN_GENS))
    print("  2) 진짜 오경보 INT8 ≤ fp32 + 0.5점:", "통과" if c2 else "불통과",
          f"{P[('결합 fp32', 'melo')]['fpr_llr0']*100:.1f}% → {P[('결합 INT8', 'melo')]['fpr_llr0']*100:.1f}%")
    print("  3) 파일 판정 바뀜 ≤ 1%      :", "통과" if c3 else "불통과", f"{ag0['flip_file']*100:.2f}%")
    print("  →", "INT8 로 교체 가능 (보정 그대로)" if (c1 and c2 and c3) else "교체 보류 — 불통과 항목 확인")
    if a.quick:
        print("  (--quick: 문장 20개라 판정은 참고용)")

    out = ROOT / "data/stats" / ("int8_eval_quick.csv" if a.quick else "int8_eval.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(perf[0])); wr.writeheader(); wr.writerows(perf)
    out2 = out.with_name(out.stem.replace("eval", "agree") + ".csv")
    with open(out2, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(agree[0])); wr.writeheader(); wr.writerows(agree)
    out3 = out.with_name(out.stem.replace("eval", "scores") + ".npz")
    np.savez_compressed(out3, **npz)
    print("->", out, out2, out3, sep="\n   ")


if __name__ == "__main__":
    main()
