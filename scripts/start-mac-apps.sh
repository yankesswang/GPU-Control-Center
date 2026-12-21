#!/usr/bin/env bash
# Start already-installed local apps for this login session. No login items.
set -euo pipefail
state=${GCC_NATIVE_HOME:-$HOME/.local/share/gpu-control-center}
mkdir -p "$state/logs"
ready() { curl -fsS --max-time 3 "http://127.0.0.1:$1" >/dev/null 2>&1; }
wait_for_app() {
  for _ in {1..90}; do
    if ready "$1"; then echo "$2 online"; return; fi
    sleep 1
  done
  echo "$2 did not start" >&2
  return 1
}
if ! ready 11434/api/version; then
  launchctl submit -l com.gcc.ollama-session -e "$state/logs/ollama.log" -- "$(command -v ollama)" serve
fi
if ! ready 8188/system_stats; then
  cd "$state/ComfyUI"
  launchctl submit -l com.gcc.comfy-session -e "$state/logs/comfy.log" -- /bin/bash -c 'cd "$1" && exec .venv/bin/python main.py --listen 127.0.0.1 --port 8188' _ "$PWD"
fi
if ! ready 1234/api/v1/models; then
  open -g -a 'LM Studio'
  for _ in {1..15}; do
    "$HOME/.lmstudio/bin/lms" server start --port 1234 && break
    sleep 2
  done
fi
wait_for_app 11434/api/version Ollama
wait_for_app 1234/api/v1/models 'LM Studio'
wait_for_app 8188/system_stats ComfyUI
