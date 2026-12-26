#!/usr/bin/env bash
# 남은 생성 + 비교를 순서대로 무인 실행 (노트북을 headless 로 실행)
#   XTTS(08a, xtts 커널) → Qwen3(08c, qwen3tts 커널) → 비교(09, analysis 커널)
# 사용: caffeinate -i bash pilot/run_all.sh [노트북 ...]
# 결과: pilot/runs/<노트북>.ipynb (출력 포함 사본, 원본은 그대로), pilot/runs/run_all.log
# 하나가 실패해도 다음으로 넘어감. 이미 생성된 파일은 각 노트북이 건너뜀
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="$ROOT/pilot/runs"; mkdir -p "$RUN"; LOG="$RUN/run_all.log"
CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo /opt/anaconda3)}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate analysis
python -m pip install -q nbconvert nbclient >/dev/null 2>&1

JOBS=("$@"); [ ${#JOBS[@]} -eq 0 ] && JOBS=("08a_xtts:xtts" "08c_qwen3:qwen3tts" "09_compare_generators:analysis")
echo "=== 시작 $(date '+%F %T') : ${JOBS[*]}" | tee -a "$LOG"
for job in "${JOBS[@]}"; do
  nb="${job%%:*}"; kernel="${job##*:}"
  t0=$(date +%s); echo "--- $nb ($kernel) 시작 $(date '+%T')" | tee -a "$LOG"
  (cd "$ROOT/pilot" && jupyter nbconvert --to notebook --execute "$nb.ipynb" \
      --ExecutePreprocessor.kernel_name="$kernel" --ExecutePreprocessor.timeout=-1 \
      --output-dir "$RUN" --output "$nb") >>"$LOG" 2>&1
  rc=$?
  echo "--- $nb 끝 $(date '+%T') | exit=$rc | $(( ($(date +%s)-t0)/60 ))분" | tee -a "$LOG"
done
echo "=== 끝 $(date '+%F %T')" | tee -a "$LOG"
