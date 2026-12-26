#!/usr/bin/env bash
# 서버 실행. 처음이면 가상환경을 만들고 필요한 패키지를 설치한다.
#   bash server/start.sh
# server/models/detector.pth 가 있으면 AI 음성 탐지를 켜고, 없으면 통화 중계와 음성 보호만 한다.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  PY=""
  for c in python3.13 python3.12 python3.11 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then PY="$c"; break; fi
  done
  [ -n "$PY" ] || { echo "Python 3.11 이상이 필요합니다."; exit 1; }
  "$PY" -m venv .venv
fi

if [ -f models/detector.pth ]; then
  REQ=requirements-detect.txt
  export VOICEGUARD_DETECT=on
else
  REQ=requirements.txt
  echo "[!] server/models/detector.pth 가 없어 AI 음성 탐지 없이 실행합니다 (통화 중계와 음성 보호는 동작)."
fi

# 요구 패키지가 바뀌었을 때만 설치
if ! cat requirements.txt "$REQ" | cmp -s - .venv/installed.txt; then
  .venv/bin/python -m pip install -r "$REQ"
  cat requirements.txt "$REQ" > .venv/installed.txt
fi
exec .venv/bin/python main.py
