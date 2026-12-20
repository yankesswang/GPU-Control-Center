#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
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
