#!/bin/zsh
# 실험용 서버 실행: 모델을 바꿔 가며 비교하고 통화 원음을 저장한다. 평소에는 start.sh 를 쓴다.
#   ./run_test_server.sh          → 동결 모델 E11_all 단독, 판정 기준 0 (12/16 동결, data/models/frozen_E11_20261216)
#   ./run_test_server.sh E9_all   → 그 모델 단독 (data/models/fuse_<모델>_E8m_mic.json 의 원본 보정; pilot/35_fuse_mic.py --models <모델>,E8m 로 만듦)
#   ./run_test_server.sh base     → 기존 E5b+E6m
#   ./run_test_server.sh E10_all -1  → 둘째 값 = 판정 기준 LLR (기본 0, VOICEGUARD_THRESH)
# 실시간 탐지와 원음 저장(data/live_dump)을 항상 켠다.
cd "$(dirname "$0")"
export VOICEGUARD_DETECT=fusion
export VOICEGUARD_DUMP_DIR="$(cd .. && pwd)/data/live_dump"
export VOICEGUARD_THRESH="${2:-0}"
if [[ "$1" == "base" ]]; then
  unset VOICEGUARD_E5B VOICEGUARD_E6M VOICEGUARD_FUSE VOICEGUARD_FUSE_MODE VOICEGUARD_SINGLE
else
  M="${1:-E11_all}"
  if [[ ! -f "../data/models/fuse_${M}_E8m_mic.json" ]]; then
    echo "../data/models/fuse_${M}_E8m_mic.json 없음 → 먼저: python pilot/35_fuse_mic.py --models ${M},E8m"; exit 1
  fi
  export VOICEGUARD_E5B="$M" VOICEGUARD_E6M=E8m VOICEGUARD_FUSE="fuse_${M}_E8m_mic.json" VOICEGUARD_FUSE_MODE=원본 VOICEGUARD_SINGLE=1
fi
exec python main.py
