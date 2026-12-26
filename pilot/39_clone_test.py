"""내 목소리 클론 시험 — 팀원 iPhone 녹음을 참조로 클론을 만들어, 시연 시나리오(아는 사람 목소리 복제 → 디지털 주입)를 검증한다.

1) 참조 만들기 + 생성 (생성기마다 그 conda 환경에서)
    conda activate xtts      && python pilot/39_clone_test.py gen --gen xtts
    conda activate qwen3tts  && python pilot/39_clone_test.py gen --gen qwen3
    conda activate cosyvoice3 && python pilot/39_clone_test.py gen --gen cosyvoice3
2) 채점 (analysis 환경, server/ 에서): tests/score_files.py ../data/clone_test --suffix _clone
3) 판정 요약: python pilot/39_clone_test.py report --tag "E10_all[원본]_clone"

참조: data/proc/iphone_real (38번) 에서 화자마다 2개, 각 8~10초.
  B: 실통화 덤프 B_talk / R1215_talk (앱 경로), A: 음성메모 홀수·짝수 번호, C: 음성메모 두 폴더.
  전사가 없으므로 음색만 복제: XTTS speaker_wav, Qwen3 x_vector_only_mode, CosyVoice3 cross_lingual.
  (한계: Qwen3 ICL 모드(참조 문장 포함)는 시험하지 않음 — 참조 방 소리를 더 많이 따라 할 수 있음)
문장: S1 dev(학습에 안 쓴 Qwen3 와 무관, 학습 가짜에도 없음)에서 25~55자 10개. 모든 참조에 같은 10문장.
출력: data/clone_test/<생성기>_<화자>_<참조>/<번호>.wav (생성기 샘플레이트 그대로, 채점 때 16k 로 바뀜)
"""
import argparse, csv, os, re, sys, time, zlib
from pathlib import Path
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
REF_DIR, OUT = ROOT / "data/clone_ref", ROOT / "data/clone_test"
OUT_TRAIN = ROOT / "data/clone_train"          # E11 학습용 (참조·문장 모두 시험용과 다름)
PROC = ROOT / "data/proc/clone"                # prep: 16k·trim·정규화 (진짜·가짜와 같은 전처리)
SPK_ID = {"B": "spkB", "A": "spkA", "C": "spkC"}
SEED = 20261216


def ref_groups():
    rows = list(csv.DictReader(open(ROOT / "data/proc/iphone_real/manifest.csv", encoding="utf-8")))
    num = lambda s: int(re.findall(r"(\d+)", s)[-1]) if re.findall(r"(\d+)", s) else 0
    g = {
        ("B", "a"): [r for r in rows if r["spk"] == "B" and r["src"] == "B_talk"],
        ("B", "b"): [r for r in rows if r["spk"] == "B" and r["src"] == "R1215_talk"],
        ("A", "a"): [r for r in rows if r["spk"] == "A" and num(r["src"]) % 2 == 1],
        ("A", "b"): [r for r in rows if r["spk"] == "A" and num(r["src"]) % 2 == 0],
        ("C", "a"): [r for r in rows if r["spk"] == "C" and "아이폰표준" not in r["src"]],
        ("C", "b"): [r for r in rows if r["spk"] == "C" and "아이폰표준" in r["src"]],
    }
    return g


def make_refs():
    REF_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for (spk, k), rs in ref_groups().items():
        p = REF_DIR / f"{SPK_ID[spk]}_{k}.wav"
        if not p.exists():
            rs = sorted(rs, key=lambda r: -int(r["sec"]))
            parts, tot = [], 0.0
            for r in rs:
                sr, x = wavfile.read(ROOT / r["path"]); x = x.astype(np.float32) / 32768
                parts += [x, np.zeros(int(0.2 * sr), np.float32)]; tot += len(x) / sr
                if tot >= 8:
                    break
            y = np.concatenate(parts)[: int(10 * sr)]
            wavfile.write(p, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))
        out[(spk, k)] = p
    return out


def make_refs_train(per_spk=4):
    """학습용 참조: 화자마다 구간을 섞어 4묶음 → 각 8~10초 (시험용 참조와 같은 구간이 섞일 수는 있으나 조합이 다름)"""
    rows = list(csv.DictReader(open(ROOT / "data/proc/iphone_real/manifest.csv", encoding="utf-8")))
    out = {}
    for spk in SPK_ID:
        rs = sorted([r for r in rows if r["spk"] == spk], key=lambda r: zlib.crc32(r["path"].encode()))
        for g in range(per_spk):
            p = REF_DIR / f"train_{SPK_ID[spk]}_{g}.wav"
            if not p.exists():
                parts, tot = [], 0.0
                for r in rs[g::per_spk]:
                    sr, x = wavfile.read(ROOT / r["path"]); x = x.astype(np.float32) / 32768
                    parts += [x, np.zeros(int(0.2 * sr), np.float32)]; tot += len(x) / sr
                    if tot >= 8:
                        break
                y = np.concatenate(parts)[: int(10 * sr)]
                REF_DIR.mkdir(parents=True, exist_ok=True)
                wavfile.write(p, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))
            out[(spk, str(g))] = p
    return out


def texts_train(n=20):
    rows = [r for r in csv.DictReader(open(ROOT / "pilot/s1_real.csv", encoding="utf-8")) if r["subset"] == "s1_train"]
    return [r["text_tts"] for r in rows if 25 <= len(r["text_tts"]) <= 55][:n]


def texts():
    rows = [r for r in csv.DictReader(open(ROOT / "pilot/s1_real.csv", encoding="utf-8")) if r["subset"] == "s1_dev"]
    return [r["text_tts"] for r in rows if 25 <= len(r["text_tts"]) <= 55][:10]


def load_gen(name):
    import torch
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if name == "xtts":
        os.environ["COQUI_TOS_AGREED"] = "1"
        from TTS.api import TTS
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
        sr = getattr(tts.synthesizer, "output_sample_rate", 24000)
        def synth(text, ref):
            torch.manual_seed(SEED)
            return np.asarray(tts.tts(text=text, speaker_wav=str(ref), language="ko"), np.float32), sr
        return synth
    if name == "qwen3":
        from qwen_tts import Qwen3TTSModel
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map=dev, dtype=torch.float32, attn_implementation="sdpa")
        def synth(text, ref):
            torch.manual_seed(SEED)
            wavs, sr = m.generate_voice_clone(text=text, language="Korean", ref_audio=str(ref), x_vector_only_mode=True)
            return np.asarray(wavs[0], np.float32), sr
        return synth
    if name == "cosyvoice3":
        cd = Path.home() / "tts/CosyVoice"
        sys.path.insert(0, str(cd)); sys.path.insert(0, str(cd / "third_party/Matcha-TTS"))
        from cosyvoice.cli.cosyvoice import AutoModel
        cosy = AutoModel(model_dir=str(cd / "pretrained_models/Fun-CosyVoice3-0.5B"))
        pre = "You are a helpful assistant.<|endofprompt|>"
        def synth(text, ref):
            torch.manual_seed(SEED)
            gen = cosy.inference_cross_lingual(pre + text, str(ref), stream=False)
            return torch.cat([j["tts_speech"] for j in gen], dim=1).squeeze(0).cpu().numpy().astype(np.float32), cosy.sample_rate
        return synth
    raise SystemExit(f"생성기 {name}?")


def gen(a):
    if a.set == "train":
        refs, T, out = make_refs_train(), texts_train(), OUT_TRAIN
        if a.n == 10:
            a.n = 20
    else:
        refs, T, out = make_refs(), texts(), OUT
    synth = load_gen(a.gen)
    t0, n, fail = time.time(), 0, []
    for (spk, k), ref in refs.items():
        d = out / f"{a.gen}_{SPK_ID[spk]}_{k}"; d.mkdir(parents=True, exist_ok=True)
        for i, t in enumerate(T[: a.n]):
            p = d / f"{i:02d}.wav"
            if p.exists():
                continue
            try:
                y, sr = synth(t, ref)
                wavfile.write(p, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16)); n += 1
            except Exception as e:  # 한 문장 실패해도 계속
                fail.append((p.name, repr(e)[:120]))
        print(f"  {d.name}: {len(list(d.glob('*.wav')))}개 ({time.time() - t0:.0f}s)", flush=True)
    print(f"{a.gen}: 새로 {n}개, 실패 {len(fail)}", *fail[:5], sep="\n")


def prep(a):
    """data/clone_{train,test} → data/proc/clone/{train,test}/<묶음>/<번호>.wav (preprocess.process: 16k·앞뒤 trim·−26dBFS) + manifest"""
    sys.path.insert(0, str(ROOT / "pilot"))
    import preprocess as P
    rows = []
    for st, src in (("train", OUT_TRAIN), ("test", OUT)):
        for f in sorted(src.glob("*/*.wav")):
            grp = f.parent.name; g, spk, ref = grp.split("_")
            o = PROC / st / grp / f.name
            if not o.exists():
                x, _ = P.process(f); o.parent.mkdir(parents=True, exist_ok=True); P.save(x, o)
            rows.append({"set": st, "group": grp, "gen": g, "spk": spk, "ref": ref, "path": str(o.relative_to(ROOT))})
    PROC.mkdir(parents=True, exist_ok=True)
    with open(PROC / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(Counter((r["set"], r["gen"]) for r in rows)); print("->", PROC / "manifest.csv")


def report(a):
    f = ROOT / "data/eval_micpath" / f"files_{a.tag}.csv"
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    by = {}
    for r in rows:
        if r["llr"] not in ("", "None"):
            by.setdefault(r["file"].split("/")[0], []).append((r["file"], int(r["k"]), float(r["llr"])))
    print(f"[{a.tag}]  묶음 = 생성기_화자_참조, 10문장을 이어 한 통화로 보고 서버 규칙(15초 평균 > 기준이면 확정)을 적용")
    print(f"{'묶음':26s}{'청크':>5s}{'LLR평균':>9s}{'1초>0':>7s}{'15초최대':>9s}  확정(기준 0 / -1)")
    agg = {}
    for g in sorted(by):
        l = np.array([v for _, _, v in sorted(by[g])])
        m15 = np.convolve(l, np.ones(15) / 15, "valid") if len(l) >= 15 else np.array([l.mean()])
        hit0, hit1 = (m15 > 0).any(), (m15 > -1).any()
        print(f"{g:26s}{len(l):5d}{l.mean():+9.2f}{(l > 0).mean():7.0%}{m15.max():+9.2f}  {'확정' if hit0 else '놓침':>4s} / {'확정' if hit1 else '놓침'}")
        gname = g.split("_")[0]
        agg.setdefault(gname, []).append((l, hit0, hit1))
    print("\n생성기별")
    for gname, v in agg.items():
        l = np.concatenate([x[0] for x in v])
        print(f"  {gname:11s} 1초>0 {(l > 0).mean():5.0%} | 통화 확정 기준0 {sum(x[1] for x in v)}/{len(v)}, 기준-1 {sum(x[2] for x in v)}/{len(v)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen"); g.add_argument("--gen", required=True, choices=["xtts", "qwen3", "cosyvoice3"]); g.add_argument("--n", type=int, default=10)
    g.add_argument("--set", default="test", choices=["test", "train"], help="train = E11 학습용 (참조 화자당 4개 × S1 train 문장 20개)")
    sp.add_parser("prep")
    r = sp.add_parser("report"); r.add_argument("--tag", required=True)
    sp.add_parser("refs")
    a = ap.parse_args()
    {"gen": gen, "report": report, "prep": prep, "refs": lambda a: print(*make_refs().values(), *make_refs_train().values(), sep="\n")}[a.cmd](a)
