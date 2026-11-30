"""`gpucc` — command-line client for GPU Control Center.

Every command calls the same MCP tools that agents use, so it shares the server's RBAC,
source tagging and central queue. Nothing is scheduled locally.

Examples:
    gpucc nodes
    gpucc models --llm
    gpucc ask "Explain KV cache in three sentences" --no-think
    cat app.log | gpucc ask "Summarize the errors in this log"
    gpucc chat -m lmstudio:qwen3.8-27b
    gpucc image "a red cube on marble" -o cube.png
    gpucc jobs --status queued
    gpucc call simulate_dispatch model=lmstudio:qwen3.8-27b sla_class=interactive
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

DEFAULT_URL = 'http://localhost:8090/mcp'

try:  # Python 3.11+
    _ExceptionGroup: tuple | type = BaseExceptionGroup  # noqa: F821
except NameError:  # Python 3.10: anyio raises its backport, which we unwrap by attribute below
    _ExceptionGroup = ()


class ToolError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# MCP plumbing
# ---------------------------------------------------------------------------

class Client:
    def __init__(self, session: ClientSession):
        self.session = session

    async def raw(self, name: str, arguments: dict[str, Any] | None = None):
        result = await self.session.call_tool(name, arguments or {})
        if result.isError:
            text = ' '.join(getattr(c, 'text', '') for c in result.content).strip()
            raise ToolError(text or f'{name} failed')
        return result

    async def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        result = await self.raw(name, arguments)
        if result.structuredContent is not None:
            sc = result.structuredContent
            # FastMCP wraps non-object return values as {"result": ...}.
            if isinstance(sc, dict) and set(sc) == {'result'}:
                return sc['result']
            return sc
        texts = [c.text for c in result.content if getattr(c, 'type', '') == 'text']
        if len(texts) == 1:
            try:
                return json.loads(texts[0])
            except ValueError:
                return texts[0]
        return texts


async def _with_client(args: argparse.Namespace, fn) -> int:
    headers = {'Authorization': f'Bearer {args.token.strip()}'} if args.token.strip() else None
    async with streamablehttp_client(args.url, headers=headers, timeout=30, sse_read_timeout=args.read_timeout) as (r, w, _):
        async with ClientSession(r, w) as session:
            await session.initialize()
            return await fn(Client(session), args)


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _dump(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _note(msg: str) -> None:
    print(msg, file=sys.stderr)


def _table(rows: list[list[Any]], headers: list[str]) -> None:
    cells = [[str(h) for h in headers]] + [['' if v is None else str(v) for v in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for idx, row in enumerate(cells):
        print('  '.join(v.ljust(widths[i]) for i, v in enumerate(row)).rstrip())
        if idx == 0:
            print('  '.join('-' * w for w in widths))


def _gb(value: Any) -> str:
    return f'{value / 1e9:.1f}' if isinstance(value, (int, float)) and value else '-'


def _parse_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _gen_args(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {'max_tokens': args.max_tokens, 'timeout_seconds': args.timeout}
    if args.model:
        out['model'] = args.model
    if args.system:
        out['system_prompt'] = args.system
    if args.temperature is not None:
        out['temperature'] = args.temperature
    if args.think is not None:
        out['think'] = args.think
    if args.effort:
        out['reasoning_effort'] = args.effort
    if args.node:
        out['preferred_node_id'] = args.node
    return out


def _report_inference(res: dict[str, Any], args: argparse.Namespace) -> int:
    if args.json:
        _dump(res)
        if res.get('completed'):
            return 0
        return 2 if res.get('timed_out') else 1
    thinking = ((res.get('result') or {}).get('thinking') or '').strip()
    if args.show_thinking and thinking:
        _note(f'[thinking]\n{thinking}\n[/thinking]')
    if res.get('completed'):
        print(res.get('text') or '')
        tps = res.get('tokens_per_second')
        speed = f', {tps:.1f} tok/s' if isinstance(tps, (int, float)) else ''
        _note(f"— {res.get('model')} @ {res.get('node_id')}{speed}")
        if not (res.get('text') or '').strip() and thinking:
            _note('Answer is empty: the model spent max_tokens on thinking. Use --no-think or a larger --max-tokens.')
        return 0
    if res.get('timed_out'):
        _note(f"Still {res.get('status')} after {args.timeout}s; job {res.get('job_id')} keeps running.")
        _note(f"Follow up with: gpucc wait {res.get('job_id')}")
        return 2
    _note(f"Job {res.get('job_id')} {res.get('status')}: {res.get('error') or 'no error message'}")
    return 1


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

async def cmd_nodes(c: Client, args) -> int:
    data = await c.call('list_nodes', {'compact': True, 'include_offline': not args.online})
    if args.json:
        _dump(data)
        return 0
    rows = []
    for n in data.get('nodes', []):
        status = n['status'] + (' (maint)' if n.get('maintenance') else '')
        job = n.get('active_job')
        job_txt = f"{job['status']} {job['model']} [{job['id'][:8]}]" if job else '-'
        gpus = n.get('gpus') or [{}]
        for i, g in enumerate(gpus):
            gpu_txt = '-'
            if g:
                used, total = g.get('memory_used_mb'), g.get('memory_total_mb')
                mem = f'{used / 1024:.1f}/{total / 1024:.1f}GB' if used is not None and total else '?'
                idx = g.get('index')
                parts = [f"GPU{idx if idx is not None else i}"]
                if g.get('name'):
                    parts.append(str(g['name']))
                parts.append(mem)
                if g.get('utilization_pct') is not None:
                    parts.append(f"{g['utilization_pct']}%")
                if g.get('temperature_c') is not None:
                    parts.append(f"{g['temperature_c']}°C")
                if g.get('power_w') is not None:
                    parts.append(f"{g['power_w']}W")
                gpu_txt = ' '.join(parts)
            rows.append([n['id'] if i == 0 else '', status if i == 0 else '', gpu_txt, job_txt if i == 0 else ''])
    _table(rows, ['NODE', 'STATUS', 'GPU', 'ACTIVE JOB'])
    return 0


async def cmd_models(c: Client, args) -> int:
    params: dict[str, Any] = {'runtime': args.runtime, 'only_available': not args.all, 'only_llm': args.llm}
    data = await c.call('list_models', params)
    if args.json:
        _dump(data)
        return 0
    rows = [[m['id'], m.get('model_type', 'llm'), _gb(m.get('size_bytes')), ','.join(m.get('nodes') or [])]
            for m in data.get('models', [])]
    _table(rows, ['MODEL', 'TYPE', 'GB', 'NODES'])
    return 0


async def cmd_ask(c: Client, args) -> int:
    prompt = args.prompt or ''
    if not sys.stdin.isatty():
        piped = sys.stdin.read()
        if piped.strip():
            prompt = f'{prompt}\n\n{piped}' if prompt else piped
    if not prompt.strip():
        _note('Nothing to ask: pass a prompt or pipe text on stdin.')
        return 1
    res = await c.call('run_inference', {'prompt': prompt, 'name': 'CLI ask', **_gen_args(args)})
    return _report_inference(res, args)


async def cmd_chat(c: Client, args) -> int:
    history: list[dict[str, str]] = []
    session_id = f'cli-{uuid.uuid4().hex[:12]}'
    _note('Multi-turn chat through GPU Control Center. /reset clears history, /exit quits.')
    while True:
        try:
            line = (await asyncio.to_thread(input, 'you> ')).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ('/exit', '/quit'):
            return 0
        if line == '/reset':
            history.clear()
            session_id = f'cli-{uuid.uuid4().hex[:12]}'
            _note('History cleared.')
            continue
        history.append({'role': 'user', 'content': line})
        try:
            res = await c.call('chat', {'messages': history, 'session_id': session_id, 'name': 'CLI chat', **_gen_args(args)})
        except ToolError as exc:
            history.pop()
            _note(f'error: {exc}')
            continue
        if not res.get('completed'):
            history.pop()
            _report_inference(res, args)
            continue
        reply = res.get('text') or ''
        history.append({'role': 'assistant', 'content': reply})
        if args.json:
            _dump(res)
            continue
        thinking = ((res.get('result') or {}).get('thinking') or '').strip()
        if args.show_thinking and thinking:
            _note(f'[thinking]\n{thinking}\n[/thinking]')
        print(f'ai> {reply}')
        if not reply.strip():
            _note('(empty reply: the model spent max_tokens on thinking; try --no-think or larger --max-tokens)')


async def cmd_image(c: Client, args) -> int:
    params: dict[str, Any] = {
        'prompt': args.prompt, 'width': args.width, 'height': args.height, 'steps': args.steps,
        'cfg': args.cfg, 'batch_size': args.batch, 'timeout_seconds': args.timeout, 'name': 'CLI image',
    }
    for key, value in (('model', args.model), ('negative_prompt', args.negative), ('seed', args.seed), ('preferred_node_id', args.node)):
        if value is not None:
            params[key] = value
    res = await c.call('generate_image', params)
    if not res.get('completed'):
        if args.json:
            _dump(res)
        elif res.get('timed_out'):
            _note(f"Still {res.get('status')} after {args.timeout}s; follow up with: gpucc wait {res.get('job_id')}")
        else:
            _note(f"Job {res.get('job_id')} {res.get('status')}: {res.get('error')}")
        return 2 if res.get('timed_out') else 1
    saved: list[Path] = []
    images = res.get('images') or []
    for i, img in enumerate(images):
        artifact_id = img.get('artifact_id')
        if not artifact_id:
            continue
        target = _image_target(args.output, res['job_id'], i, len(images))
        path = await _save_artifact(c, artifact_id, target)
        if path is not None:
            saved.append(path)
    if args.json:
        _dump({**res, 'saved': [str(p) for p in saved]})
    else:
        for p in saved:
            print(p)
        _note(f"— {res.get('model')} @ {res.get('node_id')}, seed {res.get('seed')}")
    if not saved:
        if not images:
            _note('Job completed without any generated image artifacts.')
        return 1
    return 0


def _image_target(output: str | None, job_id: str, index: int, count: int) -> Path:
    if not output:
        return Path(f'gpucc-{job_id[:8]}-{index + 1}.png')
    path = Path(output)
    if count > 1:
        return path.with_name(f'{path.stem}-{index + 1}{path.suffix or ".png"}')
    return path


async def _save_artifact(c: Client, artifact_id: str, target: Path) -> Path | None:
    result = await c.raw('get_artifact', {'artifact_id': artifact_id})
    for item in result.content:
        if getattr(item, 'type', '') == 'image':
            ext = (item.mimeType or 'image/png').split('/', 1)[1].replace('jpeg', 'jpg')
            if not target.suffix:
                target = target.with_suffix('.' + ext)
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(base64.b64decode(item.data))
            except OSError as exc:
                raise ToolError(f'Failed to save artifact to {target}: {exc}') from exc
            return target
    meta = next((getattr(i, 'text', '') for i in result.content if getattr(i, 'type', '') == 'text'), '')
    _note(f'Artifact {artifact_id} was not returned inline: {meta}')
    return None


async def cmd_artifact(c: Client, args) -> int:
    path = await _save_artifact(c, args.artifact_id, Path(args.output or f'gpucc-{args.artifact_id[:8]}'))
    if path:
        print(path)
        return 0
    return 1


async def cmd_jobs(c: Client, args) -> int:
    params: dict[str, Any] = {'limit': args.limit}
    if args.status:
        params['status'] = args.status
    if args.source:
        params['source'] = args.source
    data = await c.call('list_jobs', params)
    if args.json:
        _dump(data)
        return 0
    rows = [[j['id'][:8], j['status'], j['model'], j.get('node_id') or '-', j['source'], (j.get('created_at') or '')[:19].replace('T', ' '),
             (j.get('error') or j.get('preview_text') or '').replace('\n', ' ')[:50]]
            for j in data.get('jobs', [])]
    _table(rows, ['ID', 'STATUS', 'MODEL', 'NODE', 'SOURCE', 'CREATED (UTC)', 'OUTPUT / ERROR'])
    return 0


async def _resolve_job_id(c: Client, prefix: str) -> str:
    if len(prefix) >= 32:
        return prefix
    data = await c.call('list_jobs', {'limit': 100})
    matches = [j['id'] for j in data.get('jobs', []) if j['id'].startswith(prefix)]
    if len(matches) != 1:
        raise ToolError(f"Job id prefix '{prefix}' matched {len(matches)} recent jobs; pass the full id.")
    return matches[0]


async def cmd_job(c: Client, args) -> int:
    job_id = await _resolve_job_id(c, args.job_id)
    if args.action == 'show':
        data = await c.call('get_job', {'job_id': job_id})
        if args.json:
            _dump(data)
            return 0
        print(f"{data['id']}  {data['status']}  {data['model']}  @ {data.get('node_id') or '-'}  source={data['source']}")
        for e in data.get('events') or []:
            print(f"  {e['created_at'][11:19]}  {e['message']}")
        text = ((data.get('result') or {}).get('text') or (data.get('runtime_state') or {}).get('text') or '').strip()
        if text:
            print('\n' + text)
        if data.get('error'):
            print(f"\nerror: {data['error']}")
        return 0
    if args.action == 'wait':
        res = await c.call('wait_for_job', {'job_id': job_id, 'timeout_seconds': args.timeout})
        args.show_thinking = False
        return _report_inference(res, args)
    tool = {'explain': 'explain_wait', 'cancel': 'cancel_job', 'retry': 'retry_job'}[args.action]
    _dump(await c.call(tool, {'job_id': job_id}))
    return 0


async def cmd_energy(c: Client, args) -> int:
    params: dict[str, Any] = {'range': args.range}
    if args.node:
        params['node_id'] = args.node
    data = await c.call('get_energy_analytics', params)
    if args.json:
        _dump(data)
        return 0
    _dump({k: data.get(k) for k in ('range', 'currency', 'tariff_mode', 'live', 'summary', 'insights')})
    return 0


async def cmd_hw(c: Client, args) -> int:
    if args.action == 'events':
        params: dict[str, Any] = {'severity': args.severity, 'only_unacknowledged': args.unacked, 'limit': args.limit}
        if args.node:
            params['node_id'] = args.node
        data = await c.call('get_hardware_events', params)
        if args.json:
            _dump(data)
            return 0
        rows = [[e['id'][:8], e['severity'], e.get('node_name') or e['node_id'], e.get('gpu_index'), e['event_type'],
                 'yes' if e.get('acknowledged') else 'no', (e.get('recorded_at') or '')[:19].replace('T', ' '), e['message'][:60]]
                for e in data.get('events', [])]
        _table(rows, ['ID', 'SEVERITY', 'NODE', 'GPU', 'TYPE', 'ACKED', 'TIME (UTC)', 'MESSAGE'])
        _note(f"{data.get('unacknowledged', 0)} unacknowledged")
        return 0
    params = {'range': args.range}
    if args.node:
        params['node_id'] = args.node
    data = await c.call('get_hardware_analytics', params)
    _dump(data if args.json else {k: data.get(k) for k in ('range', 'summary', 'insights', 'thresholds')})
    return 0


async def cmd_tools(c: Client, args) -> int:
    listed = await c.session.list_tools()
    if args.json:
        _dump([t.model_dump(exclude_none=True) for t in listed.tools])
        return 0
    rows = [[t.name, (t.description or '').strip().splitlines()[0][:90]] for t in listed.tools]
    _table(rows, ['TOOL', 'DESCRIPTION'])
    return 0


async def cmd_call(c: Client, args) -> int:
    if args.json_args:
        try:
            parsed = json.loads(args.json_args)
        except ValueError as exc:
            raise ToolError(f'Invalid JSON for --args: {exc}') from exc
        if not isinstance(parsed, dict):
            raise ToolError('--args must be a JSON object')
        params: dict[str, Any] = parsed
    else:
        params = {}
    for pair in args.params:
        if '=' not in pair:
            raise ToolError(f"Expected key=value, got '{pair}'")
        key, raw = pair.split('=', 1)
        params[key] = _parse_value(raw)
    result = await c.raw(args.tool, params)
    if result.structuredContent is not None:
        _dump(result.structuredContent)
        return 0
    for item in result.content:
        if getattr(item, 'type', '') == 'text':
            print(item.text)
        else:
            _note(f'[{item.type} content omitted; use `gpucc artifact` to save images]')
    return 0


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _add_common(p: argparse.ArgumentParser, *, suppress: bool) -> None:
    def d(value):
        return argparse.SUPPRESS if suppress else value

    p.add_argument('--url', default=d(os.getenv('GPU_CONTROL_CENTER_MCP_URL', DEFAULT_URL)),
                   help=f'MCP endpoint (env GPU_CONTROL_CENTER_MCP_URL, default {DEFAULT_URL})')
    p.add_argument('--token', default=d(os.getenv('GPU_CONTROL_CENTER_MCP_TOKEN', '')),
                   help='Bearer token (env GPU_CONTROL_CENTER_MCP_TOKEN)')
    p.add_argument('--json', action='store_true', default=d(False), help='print raw JSON')
    p.add_argument('--read-timeout', type=float, default=d(660.0), help=argparse.SUPPRESS)


def _add_generation(p: argparse.ArgumentParser) -> None:
    p.add_argument('-m', '--model', help='exact model id (default: auto-pick an available LLM)')
    p.add_argument('-s', '--system', help='system prompt')
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('-t', '--temperature', type=float)
    think = p.add_mutually_exclusive_group()
    think.add_argument('--think', dest='think', action='store_true', default=None, help='force reasoning on')
    think.add_argument('--no-think', dest='think', action='store_false', help='answer directly without reasoning')
    p.add_argument('--effort', choices=['off', 'on', 'low', 'medium', 'high'], help='reasoning effort')
    p.add_argument('--node', help='preferred node id')
    p.add_argument('--timeout', type=int, default=300, help='seconds to wait (5-600)')
    p.add_argument('--show-thinking', action='store_true', help='print reasoning to stderr')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='gpucc',
        description='GPU Control Center command-line client (uses the MCP server; same RBAC and queue as agents).',
    )
    _add_common(parser, suppress=False)
    common = argparse.ArgumentParser(add_help=False)
    _add_common(common, suppress=True)
    sub = parser.add_subparsers(dest='command', required=True, metavar='COMMAND')

    p = sub.add_parser('nodes', parents=[common], help='hosts, GPUs and the job holding each slot')
    p.add_argument('--online', action='store_true', help='hide offline hosts')
    p.set_defaults(fn=cmd_nodes)

    p = sub.add_parser('models', parents=[common], help='model catalog')
    p.add_argument('--runtime', default='all', choices=['all', 'ollama', 'lmstudio', 'comfyui', 'vllm', 'llamacpp', 'demo'])
    p.add_argument('--llm', action='store_true', help='only text-generation models')
    p.add_argument('--all', action='store_true', help='include unavailable models')
    p.set_defaults(fn=cmd_models)

    p = sub.add_parser('ask', parents=[common], help='single prompt -> answer (stdin is appended)')
    p.add_argument('prompt', nargs='?', default='')
    _add_generation(p)
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser('chat', parents=[common], help='interactive multi-turn chat')
    _add_generation(p)
    p.set_defaults(fn=cmd_chat)

    p = sub.add_parser('image', parents=[common], help='generate an image with ComfyUI and save it')
    p.add_argument('prompt')
    p.add_argument('-o', '--output', help='output file (default gpucc-<job>-N.png)')
    p.add_argument('-m', '--model', help='ComfyUI model (default: first available checkpoint)')
    p.add_argument('-n', '--negative', help='negative prompt')
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--height', type=int, default=1024)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--cfg', type=float, default=7.0)
    p.add_argument('--seed', type=int)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--node', help='preferred node id')
    p.add_argument('--timeout', type=int, default=300)
    p.set_defaults(fn=cmd_image)

    p = sub.add_parser('artifact', parents=[common], help='save a generated artifact by id')
    p.add_argument('artifact_id')
    p.add_argument('-o', '--output')
    p.set_defaults(fn=cmd_artifact)

    p = sub.add_parser('jobs', parents=[common], help='recent jobs')
    p.add_argument('--status', choices=['queued', 'running', 'cancelling', 'completed', 'failed', 'cancelled', 'unknown'])
    p.add_argument('--source')
    p.add_argument('--limit', type=int, default=20)
    p.set_defaults(fn=cmd_jobs)

    for action, help_text in (
        ('show', 'job detail with event timeline'),
        ('wait', 'wait until a job finishes'),
        ('explain', 'why a job is still waiting'),
        ('cancel', 'cancel a job'),
        ('retry', 'retry a failed/cancelled job'),
    ):
        p = sub.add_parser(action, parents=[common], help=help_text)
        p.add_argument('job_id', help='full id or a unique prefix of a recent job')
        if action == 'wait':
            p.add_argument('--timeout', type=int, default=300)
        p.set_defaults(fn=cmd_job, action=action)

    p = sub.add_parser('energy', parents=[common], help='power draw, kWh and cost')
    p.add_argument('--range', default='24h', choices=['1h', '6h', '24h', '7d', '30d', '90d', 'all'])
    p.add_argument('--node')
    p.set_defaults(fn=cmd_energy)

    p = sub.add_parser('hw', parents=[common], help='hardware alerts and history')
    p.add_argument('action', choices=['events', 'stats'])
    p.add_argument('--severity', default='all', choices=['all', 'info', 'warning', 'critical'])
    p.add_argument('--unacked', action='store_true', help='only unacknowledged alerts')
    p.add_argument('--limit', type=int, default=30)
    p.add_argument('--range', default='24h', choices=['1h', '6h', '24h', '7d', '30d', '90d', 'all'])
    p.add_argument('--node')
    p.set_defaults(fn=cmd_hw)

    p = sub.add_parser('tools', parents=[common], help='list every MCP tool the server exposes')
    p.set_defaults(fn=cmd_tools)

    p = sub.add_parser('call', parents=[common], help='call any MCP tool: gpucc call TOOL key=value ...')
    p.add_argument('tool')
    p.add_argument('params', nargs='*', help='key=value (values are parsed as JSON when possible)')
    p.add_argument('--args', dest='json_args', help='arguments as a JSON object')
    p.set_defaults(fn=cmd_call)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        code = asyncio.run(_with_client(args, args.fn))
    except ToolError as exc:
        _note(f'error: {exc}')
        code = 1
    except KeyboardInterrupt:
        code = 130
    except Exception as exc:  # connection errors arrive wrapped in ExceptionGroups from anyio
        root = exc
        while (isinstance(root, _ExceptionGroup) or hasattr(root, 'exceptions')) and getattr(root, 'exceptions', None):
            root = root.exceptions[0]
        if isinstance(root, ToolError):
            _note(f'error: {root}')
        elif isinstance(root, (httpx.HTTPError, ConnectionError, TimeoutError)):
            _note(f'error: cannot reach {args.url}: {root}')
        else:
            _note(f'error: {root}')
        code = 1
    sys.exit(code)


if __name__ == '__main__':
    main()
