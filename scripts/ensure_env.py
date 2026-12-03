#!/usr/bin/env python3
"""Create .env from .env.example on first run and backfill required secrets.

Existing values are never changed. Secrets added in later releases are appended
to an existing .env so upgrades keep working without manual edits.
"""
from pathlib import Path
import os
import re
import secrets
import sys

PLACEHOLDERS = {
    'replace-with-random-password': lambda: secrets.token_hex(24),
    'replace-with-random-agent-token': lambda: secrets.token_hex(32),
}
# Each secret is independent: AGENT_TOKEN is copied to every GPU host, so it must
# not double as the console-session key, host-unlock key or API<->MCP credential.
REQUIRED_SECRETS = ('WEB_AUTH_SECRET', 'HOST_AUTH_SECRET', 'INTERNAL_API_TOKEN')


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
    env_path = root / '.env'
    created = False
    if not env_path.exists():
        text = (root / '.env.example').read_text()
        for placeholder, make in PLACEHOLDERS.items():
            text = text.replace(placeholder, make())
        fd = os.open(env_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as fh:
            fh.write(text)
        created = True

    text = env_path.read_text()
    missing = [key for key in REQUIRED_SECRETS
               if not re.search(rf'^{key}=\S+', text, flags=re.MULTILINE)]
    if missing:
        for key in missing:
            # Drop an empty `KEY=` line so the appended value is the only definition.
            text = re.sub(rf'^{key}=[ \t]*\n?', '', text, flags=re.MULTILINE)
        if text and not text.endswith('\n'):
            text += '\n'
        text += ''.join(f'{key}={secrets.token_hex(32)}\n' for key in missing)
        env_path.write_text(text)
        os.chmod(env_path, 0o600)
        if not created:
            print(f'Added missing secrets to .env: {", ".join(missing)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
