#!/usr/bin/env bash
# Start GPU Control Center without Docker: PostgreSQL, API, MCP and web run as
# ordinary user processes. Requires conda (for PostgreSQL 17 + Node 22) and uv.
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

if [[ ! -f .env ]]; then
  umask 077
  cp .env.example .env
  python3 - <<'PY'
from pathlib import Path
import secrets
p = Path('.env')
p.write_text(p.read_text().replace('replace-with-random-password', secrets.token_hex(24)).replace('replace-with-random-agent-token', secrets.token_hex(32)))
PY
  umask 022
fi
set -a; source .env; set +a
WEB_PORT=${WEB_PORT:-5180} API_PORT=${API_PORT:-8088} DB_PORT=${DB_PORT:-5440} MCP_PORT=${MCP_PORT:-8090}
POSTGRES_DB=${POSTGRES_DB:-inference} POSTGRES_USER=${POSTGRES_USER:-inference}

# --- one-time toolchain setup ---------------------------------------------
if [[ ! -x $env_prefix/bin/pg_ctl || ! -x $env_prefix/bin/node ]]; then
  command -v conda >/dev/null || { echo 'conda is required to install PostgreSQL and Node'; exit 1; }
  conda create -y -q -p "$env_prefix" -c conda-forge postgresql=17 nodejs=22
fi
export PATH=$env_prefix/bin:$PATH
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
  # Detach into a new session; the child records its own pid, then execs the service.
  setsid -f bash -c 'cd "$1" && echo $$ >"$2" && shift 2 && exec "$@"' _ "$dir" "$run/$name.pid" "$@" \
    </dev/null >>"$logs/$name.log" 2>&1
  for _ in $(seq 50); do [[ -s $run/$name.pid ]] && break; sleep 0.1; done
}

# --- PostgreSQL ------------------------------------------------------------
if [[ ! -f $pgdata/PG_VERSION ]]; then
  pwfile=$(mktemp); printf '%s' "$POSTGRES_PASSWORD" >"$pwfile"
  initdb -D "$pgdata" -U "$POSTGRES_USER" --pwfile="$pwfile" --auth=scram-sha-256 -E UTF8 >"$logs/initdb.log"
  rm -f "$pwfile"
fi
if ! pg_ctl -D "$pgdata" status >/dev/null 2>&1; then
  pg_ctl -D "$pgdata" -l "$logs/postgres.log" -w -t 30 \
    -o "-p $DB_PORT -c listen_addresses=127.0.0.1 -k $run" start
fi
export PGPASSWORD=$POSTGRES_PASSWORD
if ! psql -h 127.0.0.1 -p "$DB_PORT" -U "$POSTGRES_USER" -d postgres -tAc \
     "select 1 from pg_database where datname='$POSTGRES_DB'" | grep -q 1; then
  createdb -h 127.0.0.1 -p "$DB_PORT" -U "$POSTGRES_USER" "$POSTGRES_DB"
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
  launch web frontend "$env_prefix/bin/node" node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port "$WEB_PORT"
wait_http "http://127.0.0.1:$WEB_PORT/" web

# --- Native host agent (optional, real Ollama execution) --------------------
if systemctl --user cat gpu-control-center-agent.service >/dev/null 2>&1; then
  systemctl --user start gpu-control-center-agent.service
elif [[ ${GCC_START_AGENT:-1} == 1 ]]; then
  API_URL=http://127.0.0.1:$API_PORT launch agent backend "$py" -m app.agent --mode host
fi

printf '\nGUI: http://localhost:%s\nAPI docs: http://localhost:%s/docs\nMCP: http://localhost:%s/mcp\nLogs: %s\n' \
  "$WEB_PORT" "$API_PORT" "$MCP_PORT" "$logs"
