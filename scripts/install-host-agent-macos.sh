#!/usr/bin/env bash
# Install and launch the GPU Control Center native host agent on macOS (LaunchAgent).
# Usage: ./scripts/install-host-agent-macos.sh [API_URL] [NODE_ID]
set -euo pipefail

cd "$(dirname "$0")/.."
repo_dir=$PWD
env_file="${AGENT_ENV_FILE:-$repo_dir/.env.agent}"
[[ "$env_file" = /* ]] || env_file="$repo_dir/$env_file"

default_api_url="http://127.0.0.1:8088"
if [[ -f "$repo_dir/.env" ]]; then
  env_api_port=$(sed -n 's/^API_PORT=//p' "$repo_dir/.env" | tail -n 1 | tr -d "\"'[:space:]" || true)
  if [[ -n "$env_api_port" ]]; then
    if [[ ! "$env_api_port" =~ ^[0-9]+$ ]] || (( env_api_port < 1 || env_api_port > 65535 )); then
      echo "Invalid API_PORT '$env_api_port' in $repo_dir/.env" >&2
      exit 1
    fi
    default_api_url="http://127.0.0.1:${env_api_port}"
  fi
fi

default_node_id=$(hostname -s 2>/dev/null || hostname)
default_node_id=${default_node_id//[^a-zA-Z0-9._-]/-}
[[ -n "$default_node_id" ]] || default_node_id="macos-node"

strip_quotes() {
  local v=$1
  v=${v#\'}; v=${v%\'}
  v=${v#\"}; v=${v%\"}
  printf '%s' "$v"
}

api_url="${1:-}"
node_id="${2:-}"

if [[ -z "$api_url" && -f "$env_file" ]]; then
  api_url=$(strip_quotes "$(sed -n 's/^API_URL=//p' "$env_file" | tail -n 1 || true)")
fi
if [[ -z "$node_id" && -f "$env_file" ]]; then
  node_id=$(strip_quotes "$(sed -n 's/^NODE_ID=//p' "$env_file" | tail -n 1 || true)")
fi

api_url="${api_url:-$default_api_url}"
api_url="${api_url%/}"
node_id="${node_id:-$default_node_id}"

reject_ctrl() {
  local name=$1 val=$2
  if [[ "$val" == *$'\n'* || "$val" == *$'\r'* || "$val" =~ [[:cntrl:]] ]]; then
    echo "Invalid $name: control characters or newlines are not allowed." >&2
    exit 1
  fi
}

origin_pattern='^https?://(\[[0-9a-fA-F:]+\]|[a-zA-Z0-9._-]+)(:[0-9]{1,5})?$'
url_pattern='^https?://(\[[0-9a-fA-F:]+\]|[a-zA-Z0-9._-]+)(:[0-9]{1,5})?(/[-a-zA-Z0-9._~:/?#\[\]@!$&()*+,;=%]*)?$'
reject_ctrl 'API_URL' "$api_url"
[[ "$api_url" =~ $origin_pattern ]] || {
  echo "Invalid API_URL '$api_url'. Use an http(s) origin without a path or credentials." >&2
  exit 1
}
reject_ctrl 'NODE_ID' "$node_id"
[[ "$node_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}$ ]] || {
  echo "Invalid NODE_ID '$node_id'. Use 1-100 letters, numbers, dots, underscores, or hyphens." >&2
  exit 1
}

agent_token="${AGENT_TOKEN:-}"
if [[ -z "$agent_token" && -f "$env_file" ]]; then
  agent_token=$(strip_quotes "$(sed -n 's/^AGENT_TOKEN=//p' "$env_file" | tail -n 1 || true)")
fi
if [[ -z "$agent_token" ]]; then
  read -r -s -p 'Central AGENT_TOKEN: ' agent_token
  printf '\n'
fi
reject_ctrl 'AGENT_TOKEN' "$agent_token"
[[ "$agent_token" =~ ^[a-zA-Z0-9._-]+$ ]] || {
  echo 'AGENT_TOKEN must contain only letters, numbers, dots, underscores, or hyphens.' >&2
  exit 1
}

validate_runtime_url() {
  local name=$1 val=$2
  reject_ctrl "$name" "$val"
  if [[ ! "$val" =~ $url_pattern || "$val" == *"'"* || "$val" == *'"'* || "$val" == *'$'* || "$val" == *'`'* || "$val" == *'\'* ]]; then
    echo "Invalid $name '$val'. Must be a safe http(s) URL without shell metacharacters." >&2
    exit 1
  fi
}

ollama_url="${OLLAMA_URL:-http://127.0.0.1:11434}"
lmstudio_url="${LMSTUDIO_URL:-http://127.0.0.1:1234}"
comfyui_url="${COMFYUI_URL:-http://127.0.0.1:8188}"
vllm_url="${VLLM_URL:-http://127.0.0.1:8000}"
llamacpp_url="${LLAMACPP_URL:-http://127.0.0.1:8080}"
auto_handoff="${AUTO_VRAM_HANDOFF:-false}"

validate_runtime_url 'OLLAMA_URL' "$ollama_url"
validate_runtime_url 'LMSTUDIO_URL' "$lmstudio_url"
validate_runtime_url 'COMFYUI_URL' "$comfyui_url"
validate_runtime_url 'VLLM_URL' "$vllm_url"
validate_runtime_url 'LLAMACPP_URL' "$llamacpp_url"
reject_ctrl 'AUTO_VRAM_HANDOFF' "$auto_handoff"
[[ "$auto_handoff" == "true" || "$auto_handoff" == "false" ]] || {
  echo "Invalid AUTO_VRAM_HANDOFF '$auto_handoff'. Expected 'true' or 'false'." >&2
  exit 1
}

# Create virtual environment via uv (preferred) or python3 -m venv.
if command -v uv >/dev/null 2>&1; then
  [[ -x "$repo_dir/backend/.venv/bin/python" ]] || uv venv --python 3.12 "$repo_dir/backend/.venv"
  uv pip install --python "$repo_dir/backend/.venv/bin/python" -r "$repo_dir/backend/requirements.txt"
elif command -v python3 >/dev/null 2>&1; then
  [[ -x "$repo_dir/backend/.venv/bin/python" ]] || python3 -m venv "$repo_dir/backend/.venv"
  "$repo_dir/backend/.venv/bin/python" -m pip install --upgrade pip
  "$repo_dir/backend/.venv/bin/python" -m pip install -r "$repo_dir/backend/requirements.txt"
else
  echo 'Neither uv nor python3 was found. Install uv (https://docs.astral.sh/uv/) or Python 3.11+ first.' >&2
  exit 1
fi

# Write .env.agent with owner-only permissions (0600) and safely quoted values.
umask 077
mkdir -p "$(dirname "$env_file")"
tmp_env=$(mktemp "${env_file}.tmp.XXXXXX")
trap 'rm -f "${tmp_env:-}"' EXIT
chmod 600 "$tmp_env"
cat > "$tmp_env" <<EOF
API_URL='$api_url'
NODE_ID='$node_id'
AGENT_TOKEN='$agent_token'
OLLAMA_URL='$ollama_url'
LMSTUDIO_URL='$lmstudio_url'
COMFYUI_URL='$comfyui_url'
VLLM_URL='$vllm_url'
LLAMACPP_URL='$llamacpp_url'
AUTO_VRAM_HANDOFF='$auto_handoff'
EOF
mv "$tmp_env" "$env_file"
trap - EXIT
unset agent_token

xml_escape() {
  local s=$1
  s=${s//&/&amp;}
  s=${s//</&lt;}
  s=${s//>/&gt;}
  printf '%s' "$s"
}

plist_dir="$HOME/Library/LaunchAgents"
log_dir="$HOME/Library/Logs"
plist_path="$plist_dir/com.gpucontrolcenter.agent.plist"
log_path="$log_dir/gpu-control-center-agent.log"
mkdir -p "$plist_dir" "$log_dir"

esc_env_file=$(xml_escape "$env_file")
esc_python_bin=$(xml_escape "$repo_dir/backend/.venv/bin/python")
esc_workdir=$(xml_escape "$repo_dir/backend")
esc_log_path=$(xml_escape "$log_path")

cat > "$plist_path" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.gpucontrolcenter.agent</string>
  <key>WorkingDirectory</key>
  <string>${esc_workdir}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/sh</string>
    <string>-c</string>
    <string>set -a; . "\$1"; set +a; exec "\$2" -m app.agent --mode host</string>
    <string>gcc-agent-launcher</string>
    <string>${esc_env_file}</string>
    <string>${esc_python_bin}</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>ThrottleInterval</key>
  <integer>5</integer>
  <key>StandardOutPath</key>
  <string>${esc_log_path}</string>
  <key>StandardErrorPath</key>
  <string>${esc_log_path}</string>
</dict>
</plist>
EOF

uid=$(id -u)
if launchctl bootout "gui/${uid}" "$plist_path" >/dev/null 2>&1; then
  true
fi
if ! launchctl bootstrap "gui/${uid}" "$plist_path" >/dev/null 2>&1; then
  launchctl unload "$plist_path" >/dev/null 2>&1 || true
  launchctl load -w "$plist_path"
fi

echo "LaunchAgent installed: $plist_path"
echo "Logs: $log_path"
echo "Agent configured for NODE_ID=$node_id -> $api_url"
echo "Check the GPU Control Center host list for its first heartbeat."
