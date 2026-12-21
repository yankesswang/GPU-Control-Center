"""Anthropic Messages API compatible endpoints (/v1/messages) backed by the central queue.

Enables Claude Code (`ANTHROPIC_BASE_URL=http://localhost:5180 claude`) and Anthropic SDK
clients to route local LLM inference & tool calls through GPU Control Center's single
PostgreSQL Fair-Share scheduler without creating any parallel queue state.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import StreamingResponse

from .. import db as database
from ..context_guard import (
    ContextLengthExceededError,
    estimate_prompt_tokens,
    is_context_overflow_job_snapshot,
    preflight_validate_context,
)
from ..scheduler import compute_cache_routing_keys
from .auth import ApiCaller, _resolve_source, require_api_role
from .jobs import (
    _enqueue_external_job,
    _extract_text_and_thinking,
    _read_job_snapshot,
    _wait_for_job_terminal,
)
from .resolution import (
    _as_dict,
    _default_job_name,
    _extract_prompt_preview,
    _normalize_fallback_models,
    _parse_csv_header,
    _parse_optional_float_header,
    _parse_optional_int_header,
    _parse_sla_header,
    _resolve_llm_candidates,
)
from .schemas import AnthropicCountTokensRequest, AnthropicMessageRequest

router = APIRouter()


def _extract_system_text(system: str | list[dict[str, Any]] | None) -> str:
    if isinstance(system, str):
        return system.strip()
    if isinstance(system, list):
        parts: list[str] = []
        for block in system:
            if isinstance(block, dict) and block.get('type') == 'text' and isinstance(block.get('text'), str):
                parts.append(block['text'])
        return '\n'.join(parts).strip()
    return ''


def _anthropic_tools_to_openai(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    out: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = str(tool.get('name') or '').strip()
        if not name:
            continue
        fn: dict[str, Any] = {'name': name}
        if isinstance(tool.get('description'), str) and tool['description'].strip():
            fn['description'] = tool['description']
        schema = tool.get('input_schema')
        if isinstance(schema, dict):
            fn['parameters'] = schema
        else:
            fn['parameters'] = {'type': 'object', 'properties': {}}
        out.append({'type': 'function', 'function': fn})
    return out


def _anthropic_tool_choice_to_openai(tool_choice: dict[str, Any] | None) -> str | dict[str, Any] | None:
    if not isinstance(tool_choice, dict):
        return None
    tc_type = str(tool_choice.get('type') or '').strip().lower()
    if tc_type == 'auto':
        return 'auto'
    if tc_type == 'any':
        return 'required'
    if tc_type == 'none':
        return 'none'
    if tc_type == 'tool':
        name = str(tool_choice.get('name') or '').strip()
        if name:
            return {'type': 'function', 'function': {'name': name}}
    return None


def _anthropic_messages_to_openai(
    messages: list[dict[str, Any]],
    system: str | list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    sys_text = _extract_system_text(system)
    if sys_text:
        converted.append({'role': 'system', 'content': sys_text})

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get('role') or 'user').strip().lower()
        content = msg.get('content')
        if isinstance(content, str):
            converted.append({'role': role, 'content': content})
            continue
        if not isinstance(content, list):
            converted.append({'role': role, 'content': '' if content is None else str(content)})
            continue

        if role == 'assistant':
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get('type')
                if btype == 'text' and isinstance(block.get('text'), str):
                    text_parts.append(block['text'])
                elif btype == 'tool_use':
                    call_id = str(block.get('id') or f'toolu_{len(tool_calls)}')
                    fn_name = str(block.get('name') or '').strip()
                    if not fn_name:
                        continue
                    raw_input = block.get('input')
                    args_str = json.dumps(raw_input if isinstance(raw_input, dict) else {}, ensure_ascii=False)
                    tool_calls.append({
                        'id': call_id,
                        'type': 'function',
                        'function': {'name': fn_name, 'arguments': args_str},
                    })
            entry: dict[str, Any] = {'role': 'assistant', 'content': '\n'.join(text_parts)}
            if tool_calls:
                entry['tool_calls'] = tool_calls
                if not entry['content']:
                    entry['content'] = None
            converted.append(entry)
            continue

        # User role: split out tool_result blocks into OpenAI 'tool' messages, keeping text/images in 'user'.
        user_parts: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for block in content:
            if isinstance(block, str):
                user_parts.append({'type': 'text', 'text': block})
                continue
            if not isinstance(block, dict):
                continue
            btype = block.get('type')
            if btype == 'text' and isinstance(block.get('text'), str):
                user_parts.append({'type': 'text', 'text': block['text']})
            elif btype == 'image':
                raw_src = block.get('source')
                src: dict[str, Any] = raw_src if isinstance(raw_src, dict) else {}
                if src.get('type') == 'base64' and isinstance(src.get('data'), str):
                    media_type = str(src.get('media_type') or 'image/png')
                    user_parts.append({
                        'type': 'image_url',
                        'image_url': {'url': f"data:{media_type};base64,{src['data']}"},
                    })
                elif src.get('type') == 'url' and isinstance(src.get('url'), str):
                    user_parts.append({'type': 'image_url', 'image_url': {'url': src['url']}})
            elif btype == 'tool_result':
                tool_use_id = str(block.get('tool_use_id') or '')
                tr_content = block.get('content')
                if isinstance(tr_content, list):
                    tr_text = '\n'.join(
                        str(p.get('text') or '') for p in tr_content if isinstance(p, dict) and p.get('type') == 'text'
                    )
                elif isinstance(tr_content, str):
                    tr_text = tr_content
                else:
                    tr_text = json.dumps(tr_content, ensure_ascii=False) if tr_content is not None else ''
                tool_results.append({
                    'role': 'tool',
                    'tool_call_id': tool_use_id,
                    'content': tr_text,
                })

        for tr in tool_results:
            converted.append(tr)
        if user_parts:
            if all(p.get('type') == 'text' for p in user_parts):
                converted.append({'role': 'user', 'content': '\n'.join(str(p.get('text') or '') for p in user_parts)})
            else:
                converted.append({'role': 'user', 'content': user_parts})
        elif not tool_results:
            converted.append({'role': 'user', 'content': ''})

    return converted


def _resolve_anthropic_model(
    requested: str | None,
    *,
    source: str,
    preferred_node_id: str | None,
    session_id: str | None = None,
    sla_class: str | None = None,
) -> tuple[str, list[str]]:
    """Resolve an Anthropic model request, mapping unknown `claude-*` aliases to local `auto`."""
    req = (requested or '').strip()
    try:
        return _resolve_llm_candidates(
            req or 'auto',
            source=source,
            preferred_node_id=preferred_node_id,
            session_id=session_id,
            sla_class=sla_class,
        )
    except HTTPException as exc:
        if exc.status_code == 422 and req.lower().startswith('claude'):
            return _resolve_llm_candidates(
                'auto',
                source=source,
                preferred_node_id=preferred_node_id,
                session_id=session_id,
                sla_class=sla_class,
            )
        raise


def _openai_tool_calls_to_anthropic_blocks(raw_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, list):
        return []
    blocks: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        raw_fn = tc.get('function')
        fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else {}
        fn_name = str(fn.get('name') or '').strip()
        if not fn_name:
            continue
        raw_args = fn.get('arguments')
        parsed_input: dict[str, Any]
        if isinstance(raw_args, dict):
            parsed_input = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                loaded = json.loads(raw_args)
                parsed_input = loaded if isinstance(loaded, dict) else {'value': loaded}
            except ValueError:
                parsed_input = {'raw': raw_args}
        else:
            parsed_input = {}
        blocks.append({
            'type': 'tool_use',
            'id': str(tc.get('id') or f'toolu_{idx}'),
            'name': fn_name,
            'input': parsed_input,
        })
    return blocks


def _anthropic_sse(event: str, payload: dict[str, Any]) -> str:
    return f'event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n'


async def _stream_anthropic_message(
    job_id: str,
    model_label: str,
    timeout_seconds: float,
):
    msg_id = f'msg_{job_id}'
    deadline = time.monotonic() + max(1.0, float(timeout_seconds))
    sent_text = 0
    sent_thinking = 0
    block_index = -1
    open_block_type: str | None = None

    yield _anthropic_sse(
        'message_start',
        {
            'type': 'message_start',
            'message': {
                'id': msg_id,
                'type': 'message',
                'role': 'assistant',
                'content': [],
                'model': model_label,
                'stop_reason': None,
                'stop_sequence': None,
                'usage': {'input_tokens': 0, 'output_tokens': 0},
            },
        },
    )

    def _close_open_block() -> list[str]:
        nonlocal open_block_type
        if open_block_type is None:
            return []
        open_block_type = None
        return [_anthropic_sse('content_block_stop', {'type': 'content_block_stop', 'index': block_index})]

    while True:
        snap = await asyncio.to_thread(_read_job_snapshot, job_id)
        if snap is None:
            for chunk in _close_open_block():
                yield chunk
            yield _anthropic_sse('error', {'type': 'error', 'error': {'type': 'api_error', 'message': 'Job not found'}})
            return

        text, thinking = _extract_text_and_thinking(snap)
        if len(thinking) > sent_thinking:
            delta_thinking = thinking[sent_thinking:]
            sent_thinking = len(thinking)
            if open_block_type != 'thinking':
                for chunk in _close_open_block():
                    yield chunk
                block_index += 1
                open_block_type = 'thinking'
                yield _anthropic_sse(
                    'content_block_start',
                    {
                        'type': 'content_block_start',
                        'index': block_index,
                        'content_block': {'type': 'thinking', 'thinking': ''},
                    },
                )
            yield _anthropic_sse(
                'content_block_delta',
                {
                    'type': 'content_block_delta',
                    'index': block_index,
                    'delta': {'type': 'thinking_delta', 'thinking': delta_thinking},
                },
            )

        if len(text) > sent_text:
            delta_text = text[sent_text:]
            sent_text = len(text)
            if open_block_type != 'text':
                for chunk in _close_open_block():
                    yield chunk
                block_index += 1
                open_block_type = 'text'
                yield _anthropic_sse(
                    'content_block_start',
                    {
                        'type': 'content_block_start',
                        'index': block_index,
                        'content_block': {'type': 'text', 'text': ''},
                    },
                )
            yield _anthropic_sse(
                'content_block_delta',
                {
                    'type': 'content_block_delta',
                    'index': block_index,
                    'delta': {'type': 'text_delta', 'text': delta_text},
                },
            )

        status = snap.get('status')
        if status == 'completed':
            for chunk in _close_open_block():
                yield chunk
            result = _as_dict(snap.get('result'))
            tool_blocks = _openai_tool_calls_to_anthropic_blocks(result.get('tool_calls'))
            for tb in tool_blocks:
                block_index += 1
                yield _anthropic_sse(
                    'content_block_start',
                    {
                        'type': 'content_block_start',
                        'index': block_index,
                        'content_block': {
                            'type': 'tool_use',
                            'id': tb['id'],
                            'name': tb['name'],
                            'input': {},
                        },
                    },
                )
                yield _anthropic_sse(
                    'content_block_delta',
                    {
                        'type': 'content_block_delta',
                        'index': block_index,
                        'delta': {
                            'type': 'input_json_delta',
                            'partial_json': json.dumps(tb['input'], ensure_ascii=False),
                        },
                    },
                )
                yield _anthropic_sse('content_block_stop', {'type': 'content_block_stop', 'index': block_index})

            input_tokens = int(result.get('prompt_tokens') or 0)
            output_tokens = int(result.get('completion_tokens') or result.get('tokens_generated') or 0)
            stop_reason = 'tool_use' if tool_blocks else 'end_turn'
            yield _anthropic_sse(
                'message_delta',
                {
                    'type': 'message_delta',
                    'delta': {'stop_reason': stop_reason, 'stop_sequence': None},
                    'usage': {'input_tokens': input_tokens, 'output_tokens': output_tokens},
                },
            )
            yield _anthropic_sse('message_stop', {'type': 'message_stop'})
            return

        if status in ('failed', 'cancelled', 'unknown'):
            for chunk in _close_open_block():
                yield chunk
            yield _anthropic_sse(
                'error',
                {
                    'type': 'error',
                    'error': {'type': 'api_error', 'message': str(snap.get('error') or f'Job {status}')},
                },
            )
            return

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            for chunk in _close_open_block():
                yield chunk
            yield _anthropic_sse(
                'error',
                {
                    'type': 'error',
                    'error': {
                        'type': 'overloaded_error',
                        'message': f'Generation timed out after {int(timeout_seconds)}s; poll /api/v1/jobs/{job_id}',
                    },
                },
            )
            return

        await asyncio.sleep(min(0.2, max(0.05, remaining)))


@router.post('/v1/messages', tags=['Anthropic-Compatible API'])
async def anthropic_messages(
    body: AnthropicMessageRequest,
    caller: ApiCaller = Depends(require_api_role('infer')),
    x_gcc_sla: str | None = Header(default=None, alias='X-GCC-SLA'),
    x_gcc_priority: str | None = Header(default=None, alias='X-GCC-Priority'),
    x_gcc_deadline_seconds: str | None = Header(default=None, alias='X-GCC-Deadline-Seconds'),
    x_gcc_preferred_node: str | None = Header(default=None, alias='X-GCC-Preferred-Node'),
    x_gcc_fallback_models: str | None = Header(default=None, alias='X-GCC-Fallback-Models'),
    x_gcc_timeout_seconds: str | None = Header(default=None, alias='X-GCC-Timeout-Seconds'),
    x_gcc_source: str | None = Header(default=None, alias='X-GCC-Source'),
    x_gcc_session_id: str | None = Header(default=None, alias='X-GCC-Session-ID'),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    preferred_node_id = body.preferred_node_id or (x_gcc_preferred_node.strip() if x_gcc_preferred_node else None)
    meta_user = (
        str(body.metadata.get('user_id')).strip()
        if isinstance(body.metadata, dict) and isinstance(body.metadata.get('user_id'), str)
        else ''
    )
    session_id = (
        (body.session_id.strip() if body.session_id and body.session_id.strip() else None)
        or (x_gcc_session_id.strip() if x_gcc_session_id and x_gcc_session_id.strip() else None)
        or (meta_user[:128] if meta_user else None)
    )
    source = _resolve_source(caller, body.source or 'anthropic-client', x_gcc_source)
    sla_class = body.sla_class or _parse_sla_header(x_gcc_sla)
    resolved_model, candidate_models = _resolve_anthropic_model(
        body.model,
        source=source,
        preferred_node_id=preferred_node_id,
        session_id=session_id,
        sla_class=sla_class,
    )
    priority = (
        body.priority
        if body.priority is not None
        else (_parse_optional_int_header(x_gcc_priority, 'X-GCC-Priority', 0, 10) or 0)
    )
    deadline_seconds = (
        body.deadline_seconds
        if body.deadline_seconds is not None
        else _parse_optional_int_header(x_gcc_deadline_seconds, 'X-GCC-Deadline-Seconds', 5, 86400)
    )
    raw_fallbacks = body.fallback_models if body.fallback_models is not None else _parse_csv_header(x_gcc_fallback_models)
    fallbacks = _normalize_fallback_models(raw_fallbacks, resolved_model)
    timeout_s = (
        body.timeout_seconds
        if body.timeout_seconds is not None
        else (_parse_optional_float_header(x_gcc_timeout_seconds, 'X-GCC-Timeout-Seconds', 5.0, 600.0) or 180.0)
    )

    messages = _anthropic_messages_to_openai(body.messages, body.system)
    prompt_preview = _extract_prompt_preview(messages)
    job_name = (
        body.name.strip()[:120]
        if body.name and body.name.strip()
        else _default_job_name('Messages', prompt_preview)
    )

    params: dict[str, Any] = {
        'task_type': 'text_generate',
        'prompt': prompt_preview,
        'messages': messages,
        'max_tokens': body.max_tokens,
        'timeout_seconds': timeout_s,
        'api_protocol': 'anthropic',
    }
    if len(candidate_models) > 1:
        params['candidate_models'] = candidate_models
        params['requested_model'] = (body.model or 'auto').strip()
    if session_id:
        params['session_id'] = session_id[:128]
    cache_keys = compute_cache_routing_keys(params)
    if cache_keys.get('session_hash') or cache_keys.get('prefix_hashes'):
        params['cache_routing'] = cache_keys
    if body.temperature is not None:
        params['temperature'] = body.temperature
    if body.top_p is not None:
        params['top_p'] = body.top_p
    if body.top_k is not None:
        params['top_k'] = body.top_k
    if body.stop_sequences:
        params['stop'] = body.stop_sequences
    openai_tools = _anthropic_tools_to_openai(body.tools)
    if openai_tools:
        params['tools'] = openai_tools
        mapped_tc = _anthropic_tool_choice_to_openai(body.tool_choice)
        if mapped_tc is not None:
            params['tool_choice'] = mapped_tc
    if isinstance(body.thinking, dict):
        t_type = str(body.thinking.get('type') or '').strip().lower()
        if t_type == 'disabled':
            params['think'] = False
        elif t_type == 'enabled':
            params['think'] = True
    if sla_class is not None:
        params['sla_class'] = sla_class
    if deadline_seconds is not None:
        params['deadline_seconds'] = deadline_seconds
    if preferred_node_id:
        params['preferred_node_id'] = preferred_node_id
    if fallbacks:
        params['fallback_models'] = fallbacks
    if body.allow_defer is not None:
        params['allow_defer'] = body.allow_defer
    if body.context_overflow is not None:
        params['context_overflow'] = body.context_overflow

    try:
        with database.Session() as db:
            params, ctx_meta = preflight_validate_context(
                db,
                candidate_models or [resolved_model],
                params,
            )
    except ContextLengthExceededError as exc:
        raise HTTPException(
            400,
            detail={
                'type': 'error',
                'error': {
                    'type': 'invalid_request_error',
                    'message': str(exc),
                },
            },
        ) from exc
    if ctx_meta.get('truncated'):
        params['_context_truncated'] = ctx_meta

    job, _reused = await asyncio.to_thread(
        _enqueue_external_job,
        name=job_name,
        source=source,
        model=resolved_model,
        priority=priority,
        parameters=params,
        sla_class=sla_class,
        idempotency_key=idempotency_key,
    )

    if body.stream:
        return StreamingResponse(
            _stream_anthropic_message(job['id'], resolved_model, timeout_s),
            media_type='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'X-Accel-Buffering': 'no',
                'X-GCC-Job-Id': job['id'],
            },
        )

    final_job, timed_out = await _wait_for_job_terminal(job['id'], timeout_s)
    if timed_out:
        raise HTTPException(
            504,
            detail={
                'type': 'error',
                'error': {
                    'type': 'overloaded_error',
                    'message': f'Inference timed out after {int(timeout_s)}s; poll /api/v1/jobs/{job["id"]}',
                },
                'job_id': job['id'],
            },
        )
    status = final_job.get('status')
    if status != 'completed':
        if status == 'failed' and is_context_overflow_job_snapshot(final_job):
            raise HTTPException(
                400,
                detail={
                    'type': 'error',
                    'error': {
                        'type': 'invalid_request_error',
                        'message': final_job.get('error') or 'Prompt exceeds model context length',
                    },
                    'job_id': job['id'],
                },
            )
        code = 409 if status == 'cancelled' else 502
        raise HTTPException(
            code,
            detail={
                'type': 'error',
                'error': {
                    'type': 'api_error',
                    'message': final_job.get('error') or f'Job ended with status {status}',
                },
                'job_id': job['id'],
            },
        )

    result = _as_dict(final_job.get('result'))
    text, thinking = _extract_text_and_thinking(final_job)
    tool_blocks = _openai_tool_calls_to_anthropic_blocks(result.get('tool_calls'))
    content_blocks: list[dict[str, Any]] = []
    if thinking:
        content_blocks.append({'type': 'thinking', 'thinking': thinking})
    if text or not tool_blocks:
        content_blocks.append({'type': 'text', 'text': text})
    content_blocks.extend(tool_blocks)

    input_tokens = int(result.get('prompt_tokens') or 0)
    output_tokens = int(result.get('completion_tokens') or result.get('tokens_generated') or 0)
    return {
        'id': f"msg_{final_job['id']}",
        'type': 'message',
        'role': 'assistant',
        'model': final_job.get('model') or resolved_model,
        'content': content_blocks,
        'stop_reason': 'tool_use' if tool_blocks else 'end_turn',
        'stop_sequence': None,
        'usage': {
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
        },
        'gcc': {
            'job_id': final_job['id'],
            'node_id': final_job.get('node_id'),
            'source': final_job.get('source'),
            'requested_model': body.model,
            'tokens_per_second': result.get('tokens_per_second'),
            'ttft_ms': result.get('ttft_ms'),
            'total_duration_ms': result.get('total_duration_ms'),
        },
    }


@router.post('/v1/messages/count_tokens', tags=['Anthropic-Compatible API'])
def anthropic_count_tokens(
    body: AnthropicCountTokensRequest,
    _caller: ApiCaller = Depends(require_api_role('read')),
):
    """Lightweight CJK-aware token counter for Anthropic SDK / Claude Code preflight checks."""
    messages = _anthropic_messages_to_openai(body.messages, body.system)
    est_tokens, _ = estimate_prompt_tokens({'messages': messages, 'tools': body.tools or []})
    return {'input_tokens': max(1, est_tokens)}
