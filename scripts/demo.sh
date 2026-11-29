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

if [[ ! -f .env ]]; then
  umask 077
  cp .env.example .env
  python3 - <<'PY'
from pathlib import Path
import secrets
p = Path('.env')
p.write_text(
    p.read_text()
    .replace('replace-with-random-password', secrets.token_hex(24))
    .replace('replace-with-random-agent-token', secrets.token_hex(32))
)
PY
fi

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
