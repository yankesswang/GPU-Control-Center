"""KV-cache / prompt-prefix routing keys."""
from __future__ import annotations

import hashlib
from typing import Any

PREFIX_CACHE_TTL_S = 900.0


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8', errors='ignore')).hexdigest()[:16]


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict) and item.get('type') == 'text' and isinstance(item.get('text'), str):
                parts.append(item['text'].strip())
        return '\n'.join(p for p in parts if p)
    return ''


def compute_cache_routing_keys(params: dict[str, Any] | None) -> dict[str, Any]:
    """Compute privacy-preserving SHA-256 session & KV-cache prefix fingerprints.

    Produces hierarchical prefix tags so multi-turn conversations and shared-context
    RAG prompts naturally match the host that recently warmed the same KV-cache blocks.
    """
    p = params if isinstance(params, dict) else {}
    existing = p.get('cache_routing')
    if isinstance(existing, dict) and (existing.get('session_hash') or existing.get('prefix_hashes')):
        return {
            'session_hash': existing.get('session_hash') if isinstance(existing.get('session_hash'), str) else None,
            'prefix_hashes': [h for h in (existing.get('prefix_hashes') or []) if isinstance(h, str) and h],
        }

    session_hash: str | None = None
    raw_session = p.get('session_id')
    if isinstance(raw_session, str) and raw_session.strip():
        session_hash = _short_hash('session:' + raw_session.strip()[:128])

    prefix_hashes: list[str] = []
    seen: set[str] = set()

    def _add(tag: str) -> None:
        if tag not in seen:
            seen.add(tag)
            prefix_hashes.append(tag)

    system_parts: list[str] = []
    raw_sys = p.get('system_prompt')
    if isinstance(raw_sys, str) and raw_sys.strip():
        system_parts.append(raw_sys.strip())

    raw_messages = p.get('messages')
    canonical_turns: list[str] = []
    first_user_text = ''
    if isinstance(raw_messages, list) and raw_messages:
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get('role') or 'user').strip().lower()
            txt = _extract_message_text(msg.get('content'))
            if not txt:
                continue
            if role == 'system':
                if txt not in system_parts:
                    system_parts.append(txt)
            else:
                if role == 'user' and not first_user_text:
                    first_user_text = txt
                canonical_turns.append(f'{role}:{txt}')
    else:
        raw_prompt = p.get('prompt')
        if isinstance(raw_prompt, str) and raw_prompt.strip():
            first_user_text = raw_prompt.strip()
            canonical_turns.append(f'user:{first_user_text}')

    sys_joined = '\n'.join(system_parts).strip()
    if len(sys_joined) >= 24:
        _add('sys:' + _short_hash('sys:' + sys_joined[:2048]))

    if len(first_user_text) >= 24:
        turn1_seed = (sys_joined[:512] + '\n' + first_user_text[:256]).strip()
        _add('turn1:' + _short_hash('turn1:' + turn1_seed))

    full_canonical = ((('sys:' + sys_joined + '\n') if sys_joined else '') + '\n'.join(canonical_turns)).strip()
    if len(full_canonical) >= 48:
        _add('p256:' + _short_hash('p256:' + full_canonical[:256]))
    if len(full_canonical) >= 256:
        _add('p1024:' + _short_hash('p1024:' + full_canonical[:1024]))

    return {'session_hash': session_hash, 'prefix_hashes': prefix_hashes}
