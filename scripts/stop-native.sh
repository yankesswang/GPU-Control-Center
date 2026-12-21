#!/usr/bin/env bash
# Stop the processes started by scripts/start-native.sh.
set -euo pipefail
state=${GCC_NATIVE_HOME:-$HOME/.local/share/gpu-control-center}
run=$state/run
if systemctl --user is-active --quiet gpu-control-center-agent.service 2>/dev/null; then
  systemctl --user stop gpu-control-center-agent.service
fi
matches_service_cmd() {
  local name=$1 cmd=$2
  case "$name" in
    agent) [[ $cmd == *"app.agent"* ]] ;;
    mlx) [[ $cmd == *"mlx_lm.server"* ]] ;;
    web) [[ $cmd == *"vite"* ]] ;;
    mcp) [[ $cmd == *"app.mcp_server"* ]] ;;
    api) [[ $cmd == *"uvicorn"* && $cmd == *"app.main:app"* ]] ;;
    *) return 1 ;;
  esac
}

for name in agent mlx web mcp api; do
  pidfile=$run/$name.pid
  [[ -f $pidfile ]] || continue
  pid=$(tr -d '[:space:]' <"$pidfile")
  if [[ ! $pid =~ ^[1-9][0-9]*$ ]]; then
    echo "skipping invalid pidfile $pidfile" >&2
    rm -f "$pidfile"
    continue
  fi
  if kill -0 "$pid" 2>/dev/null; then
    cmd=$(ps -p "$pid" -o command= 2>/dev/null || true)
    if ! matches_service_cmd "$name" "$cmd"; then
      echo "skipping $name pid $pid: unexpected command ($cmd)" >&2
      rm -f "$pidfile"
      continue
    fi
    children=$(pgrep -P "$pid" 2>/dev/null || true)
    pgid=$(ps -p "$pid" -o pgid= 2>/dev/null | tr -d '[:space:]' || true)
    kill -INT "$pid" 2>/dev/null || true
    if [[ $pgid =~ ^[1-9][0-9]*$ && $pgid == "$pid" ]]; then
      kill -INT -- "-$pgid" 2>/dev/null || true
    fi
    for _ in $(seq 15); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
      if [[ $pgid =~ ^[1-9][0-9]*$ && $pgid == "$pid" ]]; then
        kill -KILL -- "-$pgid" 2>/dev/null || true
      fi
    fi
    for cpid in $children; do
      [[ $cpid =~ ^[1-9][0-9]*$ ]] || continue
      if kill -0 "$cpid" 2>/dev/null; then
        ccmd=$(ps -p "$cpid" -o command= 2>/dev/null || true)
        if [[ $ccmd == *"mlx_lm.server"* || $ccmd == *"llama-server"* || $ccmd == *"app.agent"* ]]; then
          kill -TERM "$cpid" 2>/dev/null || true
          for _ in $(seq 5); do kill -0 "$cpid" 2>/dev/null || break; sleep 1; done
          kill -0 "$cpid" 2>/dev/null && kill -KILL "$cpid" 2>/dev/null || true
        fi
      fi
    done
    echo "stopped $name"
  fi
  rm -f "$pidfile"
done
pg_ctl_bin=$state/env/bin/pg_ctl
if [[ ! -x $pg_ctl_bin ]] && command -v brew >/dev/null 2>&1; then
  pg_ctl_bin=$(brew --prefix postgresql@17 2>/dev/null)/bin/pg_ctl
fi
if [[ -x $pg_ctl_bin ]] && "$pg_ctl_bin" -D "$state/pgdata" status >/dev/null 2>&1; then
  "$pg_ctl_bin" -D "$state/pgdata" stop -m fast -w -t 20
fi
