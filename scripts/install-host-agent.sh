#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo_dir=$PWD
agent_env_file=${AGENT_ENV_FILE:-$repo_dir/.env}
[[ "$agent_env_file" = /* ]] || agent_env_file="$repo_dir/$agent_env_file"
[[ "$repo_dir" != *$'\n'* && "$repo_dir" != *$'\r'* && ! "$repo_dir" =~ [[:cntrl:]] ]] || { echo 'Invalid repository path.'; exit 1; }
[[ "$agent_env_file" != *$'\n'* && "$agent_env_file" != *$'\r'* && ! "$agent_env_file" =~ [[:cntrl:]] ]] || { echo 'Invalid AGENT_ENV_FILE path.'; exit 1; }
[[ -f "$agent_env_file" ]] || { echo 'Agent environment file missing. Run ./scripts/start.sh or ./scripts/connect-host.sh first.'; exit 1; }
command -v uv >/dev/null || { echo 'Install uv from https://docs.astral.sh/uv/ first'; exit 1; }
[[ -x backend/.venv/bin/python ]] || uv venv --python 3.12 backend/.venv
uv pip install --python backend/.venv/bin/python -r backend/requirements.txt
mkdir -p "$HOME/.config/systemd/user"
api_port=$(sed -n 's/^API_PORT=//p' "$agent_env_file" | tail -n 1 | tr -d "\"'[:space:]")
api_port=${api_port:-8088}
if [[ ! "$api_port" =~ ^[0-9]+$ ]] || (( api_port < 1 || api_port > 65535 )); then
  echo "Invalid API_PORT '$api_port' in $agent_env_file (expected 1-65535)." >&2
  exit 1
fi
cat > "$HOME/.config/systemd/user/gpu-control-center-agent.service" <<EOF
[Unit]
Description=GPU Control Center native host agent
After=network.target

[Service]
WorkingDirectory="$repo_dir/backend"
EnvironmentFile="$agent_env_file"
Environment="API_URL=http://127.0.0.1:$api_port"
ExecStart="$repo_dir/backend/.venv/bin/python" -m app.agent --mode host
Restart=on-failure
RestartSec=5
TimeoutStopSec=15

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable gpu-control-center-agent.service
systemctl --user restart gpu-control-center-agent.service
systemctl --user status gpu-control-center-agent.service --no-pager
