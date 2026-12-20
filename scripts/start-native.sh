#!/usr/bin/env bash
# Start GPU Control Center without Docker: PostgreSQL, API, MCP and web run as
# ordinary user processes. Requires uv plus conda (Linux: PostgreSQL 17 + Node 22) or
# Homebrew (macOS: installs postgresql@17, uv and node when missing).
# Stop with scripts/stop-native.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=$PWD
state=${GCC_NATIVE_HOME:-$HOME/.local/share/gpu-control-center}
env_prefix=$state/env
pgdata=$state/pgdata
run=$state/run
logs=$state/logs
mkdir -p "$run" "$logs"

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
updated = text.replace('replace-with-random-password', secrets.token_hex(24)).replace('replace-with-random-agent-token', secrets.token_hex(32))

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
PY
umask 022
set -a; source .env; set +a
WEB_PORT=${WEB_PORT:-5180} API_PORT=${API_PORT:-8088} DB_PORT=${DB_PORT:-5440} MCP_PORT=${MCP_PORT:-8090}
export REMOTE_WORKER_API_URL=${REMOTE_WORKER_API_URL:-http://127.0.0.1:$API_PORT}
export TRUSTED_PROXIES=${TRUSTED_PROXIES:-127.0.0.1,::1}
POSTGRES_DB=${POSTGRES_DB:-inference} POSTGRES_USER=${POSTGRES_USER:-inference}

# --- one-time toolchain setup ---------------------------------------------
if [[ $(uname -s) == Darwin ]]; then
  # macOS: no conda/setsid; use Homebrew PostgreSQL 17, Node and uv instead.
  command -v brew >/dev/null || { echo 'Homebrew is required on macOS: https://brew.sh'; exit 1; }
  for formula in postgresql@17 uv; do
    brew list --versions "$formula" >/dev/null 2>&1 || brew install "$formula"
  done
  command -v node >/dev/null || brew install node
  export PATH=$(brew --prefix postgresql@17)/bin:$PATH
  node_bin=$(command -v node)
else
  if [[ ! -x $env_prefix/bin/pg_ctl || ! -x $env_prefix/bin/node ]]; then
    command -v conda >/dev/null || { echo 'conda is required to install PostgreSQL and Node'; exit 1; }
    conda create -y -q -p "$env_prefix" -c conda-forge postgresql=17 nodejs=22
  fi
  export PATH=$env_prefix/bin:$PATH
  node_bin=$env_prefix/bin/node
fi
command -v uv >/dev/null || { echo 'Install uv from https://docs.astral.sh/uv/ first'; exit 1; }
[[ -x backend/.venv/bin/python ]] || uv venv --python 3.12 backend/.venv
uv pip install -q --python backend/.venv/bin/python -r backend/requirements.txt
py=$repo/backend/.venv/bin/python

running() { [[ -f $run/$1.pid ]] && kill -0 "$(cat "$run/$1.pid")" 2>/dev/null; }
wait_http() {
  for _ in $(seq 60); do
    "$py" -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=2)" "$1" 2>/dev/null && return 0
    sleep 1
  done
  echo "Timed out waiting for $1 (see $logs/$2.log)"; exit 1
}
launch() {  # name, workdir, command...
  local name=$1 dir=$2; shift 2
  if running "$name"; then echo "$name already running"; return; fi
  rm -f "$run/$name.pid"
  if command -v setsid >/dev/null; then
    # Detach into a new session; the child records its own pid, then execs the service.
    setsid -f bash -c 'cd "$1" && echo $$ >"$2" && shift 2 && exec "$@"' _ "$dir" "$run/$name.pid" "$@" \
      </dev/null >>"$logs/$name.log" 2>&1
  else
    # macOS has no setsid(1): start a new session from Python, restore SIGINT (background jobs
    # inherit SIG_IGN) so stop-native.sh can interrupt the service, then exec it.
    python3 -c 'import os, signal, sys
os.setsid(); signal.signal(signal.SIGINT, signal.SIG_DFL)
os.chdir(sys.argv[1]); open(sys.argv[2], "w").write(str(os.getpid()))
os.execvp(sys.argv[3], sys.argv[3:])' "$dir" "$run/$name.pid" "$@" \
      </dev/null >>"$logs/$name.log" 2>&1 &
  fi
  for _ in $(seq 50); do [[ -s $run/$name.pid ]] && break; sleep 0.1; done
}

if [[ ${1:-} == --api-only ]]; then
  export DB_HOST=127.0.0.1 DB_PORT DB_NAME=$POSTGRES_DB DB_USER=$POSTGRES_USER DB_PASSWORD=$POSTGRES_PASSWORD
  launch api backend "$py" -m uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT"
  wait_http "http://127.0.0.1:$API_PORT/health" api
  exit 0
fi

# --- PostgreSQL ------------------------------------------------------------
if [[ ! -f $pgdata/PG_VERSION ]]; then
  pwfile=$(mktemp)
  trap 'rm -f "${pwfile:-}"' EXIT
  chmod 600 "$pwfile"
  printf '%s' "$POSTGRES_PASSWORD" >"$pwfile"
  initdb -D "$pgdata" -U "$POSTGRES_USER" --pwfile="$pwfile" --auth=scram-sha-256 -E UTF8 >"$logs/initdb.log"
  rm -f "$pwfile"
  trap - EXIT
fi
if ! pg_ctl -D "$pgdata" status >/dev/null 2>&1; then
  pg_ctl -D "$pgdata" -l "$logs/postgres.log" -w -t 30 \
    -o "-p $DB_PORT -c listen_addresses=127.0.0.1 -k $run" start
fi
export PGPASSWORD=$POSTGRES_PASSWORD
if ! psql -h 127.0.0.1 -p "$DB_PORT" -U "$POSTGRES_USER" -d postgres -v dbname="$POSTGRES_DB" -tA \
     <<<"SELECT 1 FROM pg_database WHERE datname = :'dbname';" | grep -qx '1'; then
  createdb -h 127.0.0.1 -p "$DB_PORT" -U "$POSTGRES_USER" -- "$POSTGRES_DB"
fi
unset PGPASSWORD

# --- API -------------------------------------------------------------------
export DB_HOST=127.0.0.1 DB_PORT DB_NAME=$POSTGRES_DB DB_USER=$POSTGRES_USER DB_PASSWORD=$POSTGRES_PASSWORD
(cd backend && "$py" -m alembic upgrade head)
launch api backend "$py" -m uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT"
wait_http "http://127.0.0.1:$API_PORT/health" api

# --- MCP -------------------------------------------------------------------
API_URL=http://127.0.0.1:$API_PORT MCP_HOST=${MCP_BIND_HOST:-127.0.0.1} MCP_INTERNAL_PORT=$MCP_PORT \
  launch mcp backend "$py" -m app.mcp_server
wait_http "http://127.0.0.1:$MCP_PORT/health" mcp

# --- Web (production build served by vite preview, proxies like nginx) ------
if [[ ! -d frontend/node_modules ]]; then (cd frontend && npm ci); fi
(cd frontend && npm run build >"$logs/web-build.log" 2>&1) || { echo "Web build failed, see $logs/web-build.log"; exit 1; }
GCC_API_TARGET=http://127.0.0.1:$API_PORT GCC_MCP_TARGET=http://127.0.0.1:$MCP_PORT \
  launch web frontend "$node_bin" node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port "$WEB_PORT"
wait_http "http://127.0.0.1:$WEB_PORT/" web

# Dedicated Apple Silicon MLX server.
if [[ $(uname -s) == Darwin && -n ${GCC_MLX_MODEL:-} ]]; then
  export GCC_MLX_URL=http://127.0.0.1:8235
  export GCC_MLX_MODEL
  if [[ ! -x $state/mlx/bin/mlx_lm.server ]]; then
    uv venv --python 3.13 "$state/mlx"
    uv pip install --python "$state/mlx/bin/python" mlx-lm==0.32.2
  fi
  export GCC_MLX_EXECUTABLE="$state/mlx/bin/mlx_lm.server"
fi

# --- Native host agent (optional, real Ollama execution) --------------------
if systemctl --user cat gpu-control-center-agent.service >/dev/null 2>&1; then
  systemctl --user start gpu-control-center-agent.service
elif [[ ${GCC_START_AGENT:-1} == 1 ]]; then
  API_URL=http://127.0.0.1:$API_PORT launch agent backend "$py" -m app.agent --mode host
fi

printf '\nGUI: http://localhost:%s\nAPI docs: http://localhost:%s/docs\nMCP: http://localhost:%s/mcp\nLogs: %s\n' \
  "$WEB_PORT" "$API_PORT" "$MCP_PORT" "$logs"
