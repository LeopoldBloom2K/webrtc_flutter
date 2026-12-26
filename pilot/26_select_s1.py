"""S1(1GB) 진짜 음성 선택 + 전처리 — 맥에서 실행 (numpy·scipy 만 필요, analysis 환경)
  cd ~/webrtc_flutter && conda activate analysis && python pilot/26_select_s1.py <RAW_ROOT>
  RAW_ROOT = KsponSpeech_01 ~ KsponSpeech_05 폴더가 들어 있는 곳 (06_select_long.py 와 같은 인자)

선택 기준 (파일럿 02 와 같은 전사 기준 + 학습용 길이)
  - 태그(b/ n/ o/ l/ u/) 없음, TTS 문장에 숫자·영문 없음, 한글 8자 이상
  - 원본 길이 3~15초 (3초 미만은 복제 참조로 짧고, 너무 긴 것은 생성 실패가 잦음)
분할: 하위 폴더(KsponSpeech_0001 …) 단위로 train/dev. 화자 ID 가 없어 같은 화자 혼입을 줄이는 차선책
  - 파일럿 long 평가 문장이 들어 있는 폴더는 통째로 제외 (평가 화자가 학습에 섞이지 않게)
뽑는 방식: 폴더를 돌아가며 한 개씩 → 목표 시간까지. 폴더(≈화자)마다 몇 개씩만 들어가 화자가 넓게 퍼짐
생성기 배정: 뽑힌 순서대로 melo → gptsovits → xtts 를 돌아가며 (생성기당 약 1/3, 가짜 총량 = 진짜 총량)
출력
  pilot/s1_real.csv : subset(s1_train/s1_dev), file, path, folder, gen, dur_file_s, dur_trim_s, text_raw, text_tts
  data/proc/s1/real_train/*.wav, data/proc/s1/real_dev/*.wav : 파일럿과 같은 전처리(16k, trim, −26dBFS)
이미 만든 wav 는 건너뜀 (끊겨도 다시 실행하면 이어서). csv 는 같은 SEED 로 매번 같은 결과
"""
import argparse, csv, importlib.util, random, re
from pathlib import Path

import preprocess as P

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sel02", ROOT / "pilot/02_select_pilot.py")
S02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S02)
TAG, tts_text, SEED, MIN_CHARS = S02.TAG, S02.tts_text, S02.SEED, S02.MIN_CHARS
GENS = ["melo", "gptsovits", "xtts"]                      # 학습 생성기만. Qwen3·CosyVoice3 는 넣지 않음
MIN_S, MAX_S = 3.0, 15.0
OUT_CSV = ROOT / "pilot/s1_real.csv"


def read_txt(p: Path) -> str:
    raw = p.read_bytes()
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc).strip()
        except UnicodeDecodeError:
            pass
    return ""


def accept(pcm: Path) -> dict | None:
    dur = pcm.stat().st_size / (2 * P.SR)
    if not MIN_S <= dur <= MAX_S:
        return None
    txt = pcm.with_suffix(".txt")
    if not txt.exists():
        return None
    raw = read_txt(txt); t = tts_text(raw)
    if not raw or TAG.search(raw) or re.search(r"[0-9A-Za-z]", t) or len(re.sub(r"[^가-힣]", "", t)) < MIN_CHARS:
        return None
    return {"dur_file_s": round(dur, 3), "text_raw": raw, "text_tts": t}


def pick(folders: list[Path], target_s: float, rng: random.Random) -> list[dict]:
    pools = {f: sorted(f.glob("*.pcm")) for f in folders}
    for f in folders:
        rng.shuffle(pools[f])
    pos = {f: 0 for f in folders}; out, total = [], 0.0
    while total < target_s:
        moved = False
        for f in folders:
            while pos[f] < len(pools[f]):
                p = pools[f][pos[f]]; pos[f] += 1
                r = accept(p)
                if r:
                    out.append({"file": p.name, "path": str(p.relative_to(p.parents[2])), "folder": f.name, **r})
                    total += r["dur_file_s"]; moved = True
                    break
            if total >= target_s:
                break
        if not moved:
            print(f"  후보 부족: {total/3600:.2f}h 에서 멈춤"); break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_root"); ap.add_argument("--hours", type=float, default=4.3); ap.add_argument("--dev", type=float, default=0.1)
    a = ap.parse_args()
    root = Path(a.raw_root).expanduser()
    folders = sorted(d for d in root.glob("KsponSpeech_0[1-5]/KsponSpeech_*") if d.is_dir())
    if not folders:
        raise SystemExit(f"{root} 아래에 KsponSpeech_0X/KsponSpeech_XXXX 폴더가 없습니다")
    held = {Path(r["path"]).parent.name for r in csv.DictReader(open(ROOT / "pilot/pilot_long.csv", encoding="utf-8"))}
    usable = [f for f in folders if f.name not in held]
    print(f"폴더 {len(folders)}개 중 평가 화자 폴더 {len(folders) - len(usable)}개 제외 → {len(usable)}개")
    rng = random.Random(SEED); rng.shuffle(usable)
    n_dev = max(1, round(len(usable) * a.dev))
    split = {"s1_dev": usable[:n_dev], "s1_train": usable[n_dev:]}
    rows = []
    for sub, fs in split.items():
        part = pick(fs, a.hours * 3600 * (a.dev if sub == "s1_dev" else 1 - a.dev), random.Random(f"{SEED}-{sub}"))
        for i, r in enumerate(part):
            rows.append({"subset": sub, **r, "gen": GENS[i % len(GENS)]})

    for i, r in enumerate(rows, 1):
        out = ROOT / "data/proc/s1" / ("real_train" if r["subset"] == "s1_train" else "real_dev") / (Path(r["file"]).stem + ".wav")
        if out.exists():
            r["dur_trim_s"] = round(P.load(out)[0].size / P.SR, 3)
        else:
            x, info = P.process(root / r["path"]); P.save(x, out); r["dur_trim_s"] = round(info["dur_out_s"], 3)
        if i % 500 == 0:
            print(f"  전처리 {i}/{len(rows)}")
    cols = ["subset", "file", "path", "folder", "gen", "dur_file_s", "dur_trim_s", "text_raw", "text_tts"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows([{k: r[k] for k in cols} for r in rows])

    print(f"-> {OUT_CSV}")
    for sub in split:
        R = [r for r in rows if r["subset"] == sub]
        print(f"[{sub}] 폴더 {len({r['folder'] for r in R})}개, {len(R)}개, 원본 {sum(r['dur_file_s'] for r in R)/3600:.2f}h, "
              f"trim 후 {sum(r['dur_trim_s'] for r in R)/3600:.2f}h | 생성기별 " +
              ", ".join(f"{g} {sum(r['dur_trim_s'] for r in R if r['gen'] == g)/3600:.2f}h" for g in GENS))


if __name__ == "__main__":
    main()
