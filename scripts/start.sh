#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f .env ]]; then
  umask 077
  cp .env.example .env
  python3 - <<'PY'
from pathlib import Path
import secrets
p = Path('.env')
p.write_text(p.read_text().replace('replace-with-random-password', secrets.token_hex(24)).replace('replace-with-random-agent-token', secrets.token_hex(32)))
PY
fi
# If the stack is already running, shut it down first via stop.sh. Recreating
# containers in place can fail on hosts where AppArmor blocks the Docker daemon
# from sending stop signals ("cannot stop container: permission denied").
if [[ -n "$(docker ps -q --filter label=com.docker.compose.project=gpu-control-center)" ]]; then
  echo "Existing gpu-control-center containers detected; stopping them first..."
  scripts/stop.sh
fi
docker compose up -d --build --wait --wait-timeout 180
docker compose ps
if systemctl --user cat gpu-control-center-agent.service >/dev/null 2>&1; then
  systemctl --user start gpu-control-center-agent.service
fi
web_port=$(sed -n 's/^WEB_PORT=//p' .env)
api_port=$(sed -n 's/^API_PORT=//p' .env)
printf '\nGUI: http://localhost:%s\nAPI docs: http://localhost:%s/docs\n' "${web_port:-5180}" "${api_port:-8088}"

mcp_port=$(sed -n "s/^MCP_PORT=//p" .env)
printf "MCP: http://localhost:%s/mcp\n" "${mcp_port:-8090}"
