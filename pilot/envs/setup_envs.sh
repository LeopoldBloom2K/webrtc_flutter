#!/usr/bin/env bash
# 파일럿 conda 환경 설치 + 검사 (macOS arm64, Python 3.11)
# 사용: bash pilot/envs/setup_envs.sh [환경 ...]     기본: analysis melotts xtts qwen3tts gptsovits cosyvoice3 resynth
# 결과: pilot/envs/logs/setup_<환경>.log, pilot/envs/logs/check_<환경>.json, logs/summary.txt
# 이미 있는 환경은 지우지 않고 그 위에 설치한다 (capstone 은 건드리지 않음)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
LOG="$HERE/logs"; mkdir -p "$LOG"
CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo /opt/anaconda3)}"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh" || { echo "conda 를 찾지 못함: $CONDA_BASE"; exit 1; }
GSV_DIR="${GSV_DIR:-$HOME/tts/GPT-SoVITS}"
ENVS=("$@"); [ ${#ENVS[@]} -eq 0 ] && ENVS=(analysis melotts xtts qwen3tts gptsovits cosyvoice3 resynth)
COSY_DIR="${COSY_DIR:-$HOME/tts/CosyVoice}"
BIGVGAN_DIR="${BIGVGAN_DIR:-$HOME/tts/bigvgan_v2_24khz_100band_256x}"
TORCH="torch==2.11.0 torchaudio==2.11.0"

BREW="$(command -v brew || true)"; [ -z "$BREW" ] && [ -x "$HOME/.homebrew/bin/brew" ] && BREW="$HOME/.homebrew/bin/brew"
need_tool() {   # need_tool <명령> <brew 패키지>
  command -v "$1" >/dev/null && return 0
  if [ -n "$BREW" ]; then echo "[brew] $2 설치"; "$BREW" install "$2"; else echo "[경고] $1 없음, brew 도 없음"; fi
}

echo "시작 $(date '+%F %T') | conda $CONDA_BASE | 대상 ${ENVS[*]}" | tee "$LOG/summary.txt"
for e in "${ENVS[@]}"; do
  L="$LOG/setup_$e.log"; : > "$L"
  {
    echo "===== $e $(date '+%F %T')"
    conda env list | awk '{print $1}' | grep -qx "$e" || conda create -n "$e" python=3.11 -y
    conda activate "$e"
    python -m pip install -q -U pip
    case "$e" in
      analysis)  pip install -r "$HERE/requirements-analysis.txt" ;;
      melotts)   pip install $TORCH && pip install -r "$HERE/requirements-melotts.txt" \
                   && pip install -e "$ROOT/MeloTTS" --no-deps ;;
      xtts)      need_tool ffmpeg ffmpeg
                 pip install $TORCH torchcodec==0.16.0 && pip install -r "$HERE/requirements-xtts.txt" ;;
      qwen3tts)  need_tool sox sox
                 pip install $TORCH && pip install -r "$HERE/requirements-qwen3tts.txt" ;;
      gptsovits) need_tool cmake cmake; need_tool wget wget      # install.sh 가 가중치를 wget 으로 받음 (macOS 기본에 없음)
                 [ -d "$GSV_DIR" ] || git clone https://github.com/RVC-Boss/GPT-SoVITS.git "$GSV_DIR"
                 (cd "$GSV_DIR" && bash install.sh --device MPS --source HF)
                 pip install -r "$HERE/requirements-gptsovits.txt" ;;
      cosyvoice3) conda install -y -c conda-forge ffmpeg        # torchcodec 은 환경 lib 안의 FFmpeg 만 찾음
                 [ -d "$COSY_DIR" ] || git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git "$COSY_DIR"
                 pip install $TORCH torchcodec==0.16.0 && pip install -r "$HERE/requirements-cosyvoice3.txt" ;;
      resynth)   [ -d "$BIGVGAN_DIR" ] || GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/nvidia/bigvgan_v2_24khz_100band_256x "$BIGVGAN_DIR"   # 코드만, 가중치는 실행 때 hub
                 pip install -r "$HERE/requirements-resynth.txt" ;;
      *) echo "알 수 없는 환경 $e" ;;
    esac
    echo "install_exit=$?"
    python -m ipykernel install --user --name "$e" --display-name "$e"
    echo "----- pip check"; pip check; echo "pip_check_exit=$?"
    echo "----- 기능 검사"; python "$HERE/check_env.py" "$e" "$ROOT" "$LOG/check_$e.json"
    conda deactivate
  } >>"$L" 2>&1
  r=$(python3 -c "import json,sys;d=json.load(open('$LOG/check_$e.json'));print('OK' if d.get('ok') else 'FAIL', d.get('failed',''))" 2>/dev/null || echo "FAIL 검사 결과 없음")
  pc=$(grep -o 'pip_check_exit=[0-9]*' "$L" | tail -1)
  echo "$e: $r | $pc | 로그 $L" | tee -a "$LOG/summary.txt"
done
echo "끝 $(date '+%F %T')" | tee -a "$LOG/summary.txt"
