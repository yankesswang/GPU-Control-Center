#!/usr/bin/env bash
# Stop the processes started by scripts/start-native.sh.
set -euo pipefail
state=${GCC_NATIVE_HOME:-$HOME/.local/share/gpu-control-center}
run=$state/run
if systemctl --user is-active --quiet gpu-control-center-agent.service 2>/dev/null; then
  systemctl --user stop gpu-control-center-agent.service
fi
for name in agent web mcp api; do
  pidfile=$run/$name.pid
  [[ -f $pidfile ]] || continue
  pid=$(cat "$pidfile")
  if kill -0 "$pid" 2>/dev/null; then
    kill -INT "$pid"
    for _ in $(seq 15); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && kill -KILL "$pid"
    echo "stopped $name"
  fi
  rm -f "$pidfile"
done
if [[ -x $state/env/bin/pg_ctl ]] && "$state/env/bin/pg_ctl" -D "$state/pgdata" status >/dev/null 2>&1; then
  "$state/env/bin/pg_ctl" -D "$state/pgdata" stop -m fast -w -t 20
fi
