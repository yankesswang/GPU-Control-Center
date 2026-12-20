#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

USE_PREBUILT=false

for arg in "$@"; do
  case "$arg" in
    --prebuilt)
      USE_PREBUILT=true
      ;;
    -h|--help)
      cat <<'USAGE'
Usage: ./scripts/demo.sh [--prebuilt]

Launch GPU Control Center in Demo Mode (simulated host/GPU telemetry and simulated demo.progress jobs).

Options:
  --prebuilt   Use prebuilt GHCR images from compose.ghcr.yaml instead of building locally
  -h, --help   Show this help message
USAGE
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\nRun ./scripts/demo.sh --help for usage.\n' "$arg" >&2
      exit 1
      ;;
  esac
done

umask 077
if [[ ! -f .env ]]; then
  cp .env.example .env
fi
python3 - <<'PY'
from pathlib import Path
import os
import re
import secrets

p = Path('.env')
text = p.read_text(encoding='utf-8')
updated = (
    text.replace('replace-with-random-password', secrets.token_hex(24))
    .replace('replace-with-random-agent-token', secrets.token_hex(32))
)

lines = updated.splitlines()
needed = {
    'WEB_AUTH_SECRET': secrets.token_hex(32),
    'HOST_AUTH_SECRET': secrets.token_hex(32),
    'MCP_INTERNAL_SECRET': secrets.token_hex(32),
}
found = {}
for idx, line in enumerate(lines):
    m = re.match(r'^([A-Z0-9_]+)=(.*)$', line)
    if m and m.group(1) in needed:
        key, val = m.group(1), m.group(2).strip().strip('"').strip("'")
        found[key] = (idx, val)

for key, generated in needed.items():
    if key in found:
        idx, val = found[key]
        if not val or val.startswith('replace-with-'):
            lines[idx] = f'{key}={generated}'
    else:
        lines.append(f'{key}={generated}')

out = '\n'.join(lines) + '\n'
if out != text:
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(out)
os.chmod(p, 0o600)
PY
umask 022

if [[ "$USE_PREBUILT" == "true" ]]; then
  ENABLE_DEMO=true docker compose -f compose.ghcr.yaml --profile demo up -d --wait --wait-timeout 180
  docker compose -f compose.ghcr.yaml ps
else
  ENABLE_DEMO=true docker compose --profile demo up -d --build --wait --wait-timeout 180
  docker compose ps
fi

web_port=$(sed -n 's/^WEB_PORT=//p' .env)
api_port=$(sed -n 's/^API_PORT=//p' .env)
mcp_port=$(sed -n 's/^MCP_PORT=//p' .env)

cat <<EOF

====================================================================
GPU Control Center is running in DEMO MODE (simulated: true)
--------------------------------------------------------------------
NOTE: Demo hosts, GPU telemetry, and demo.progress jobs are
      SIMULATED — no local GPU hardware is required or claimed.
====================================================================

GUI:        http://localhost:${web_port:-5180}
API docs:   http://localhost:${api_port:-8088}/docs
MCP:        http://localhost:${mcp_port:-8090}/mcp
Metrics:    http://localhost:${api_port:-8088}/metrics

Next steps:
  - Run contention benchmark: make benchmark
  - Stop cleanly:             make down
EOF
