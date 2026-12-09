#!/usr/bin/env python3
"""Benchmark sequential vs continuous batching and KV-cache prefix reuse on local llama-server.

Launches an isolated temporary llama-server on a chosen GPU (default: GPU 1) using a local GGUF
model, measures:
  1. Sequential (--parallel 1, 1 request at a time)
  2. Continuous Batching (--parallel N --cont-batching --kv-unified, N concurrent requests)
  3. Long shared-prefix KV Cache OFF (--no-cache-prompt) vs ON (--cache-prompt --cache-reuse 256)
     in both sequential and parallel modes.

Always terminates its temporary llama-server process cleanly on exit.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

# Allow importing find_llama_server from backend/app when run from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / 'backend'))
from app.local_runtime import find_llama_server  # noqa: E402


SHARED_DOCUMENT = (
    "You are a senior distributed systems and GPU infrastructure engineer reviewing an internal "
    "architecture specification for a multi-node inference control plane.\n\n"
    + "\n".join(
        f"[Section {i:02d}] Subsystem requirement {i}: The central scheduler maintains authoritative "
        f"queue ownership inside PostgreSQL transactions using row-level locks. Each compute host "
        f"reports GPU utilization, VRAM consumption, temperature, memory PSI, and warm model residency "
        f"every few seconds. When multiple requests target the same resident model on an RTX 4090 node, "
        f"continuous batching amortizes model weight reads across parallel decoding slots, while "
        f"prefix KV-cache reuse avoids recomputing the shared system instruction and retrieved context "
        f"blocks during prefill. Operators configure context window limits, quantization type (f16, q8_0, "
        f"q4_0), flash attention, and slot concurrency to balance aggregate throughput against tail TTFT."
        for i in range(1, 22)
    )
)

SHORT_PROMPTS = [
    "Explain why GPU memory bandwidth limits single-request LLM token generation in 5 concise bullet points.",
    "Explain how continuous batching improves aggregate LLM throughput in 5 concise bullet points.",
    "Explain how KV-cache prefix reuse reduces time-to-first-token (TTFT) in 5 concise bullet points.",
    "Explain the VRAM trade-offs of increasing parallel slots in llama-server in 5 concise bullet points.",
]

SHARED_PREFIX_QUESTIONS = [
    "Based on the specification above, summarize the scheduler's locking model in 4 bullet points.",
    "Based on the specification above, explain how continuous batching interacts with RTX 4090 weight reads in 4 bullet points.",
    "Based on the specification above, explain what metrics each host reports and why they matter in 4 bullet points.",
    "Based on the specification above, list the operator-configurable knobs and the trade-off they balance in 4 bullet points.",
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


def _gpu_vram_mib(gpu_index: int) -> int | None:
    try:
        out = subprocess.check_output(
            [
                'nvidia-smi',
                f'--id={gpu_index}',
                '--query-gpu=memory.used',
                '--format=csv,noheader,nounits',
            ],
            text=True,
            timeout=3,
        ).strip()
        return int(float(out.splitlines()[0].strip()))
    except Exception:
        return None


def _start_server(
    binary: Path,
    lib_dir: Path,
    model_path: Path,
    *,
    gpu_index: int,
    ctx_size: int,
    parallel: int,
    cont_batching: bool,
    kv_unified: bool,
    cache_prompt: bool,
    cache_reuse: int,
    cache_ram: int,
    flash_attn: str = 'on',
    kv_quant: str | None = None,
) -> tuple[subprocess.Popen[bytes], int, Path]:
    port = _free_port()
    env = os.environ.copy()
    existing_ld = env.get('LD_LIBRARY_PATH', '')
    env['LD_LIBRARY_PATH'] = f'{lib_dir}:{existing_ld}' if existing_ld else str(lib_dir)
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_index)

    cmd = [
        str(binary),
        '--model', str(model_path),
        '--host', '127.0.0.1',
        '--port', str(port),
        '--ctx-size', str(ctx_size),
        '--n-gpu-layers', '999',
        '--split-mode', 'none',
        '--main-gpu', '0',
        '--parallel', str(parallel),
        '--cont-batching' if cont_batching else '--no-cont-batching',
        '--kv-unified' if kv_unified else '--no-kv-unified',
        '--cache-prompt' if cache_prompt else '--no-cache-prompt',
        '--cache-reuse', str(cache_reuse if cache_prompt else 0),
        '--cache-ram', str(cache_ram if cache_prompt else 0),
        '--flash-attn', flash_attn,
        '--reasoning', 'off',
    ]
    if kv_quant:
        cmd.extend(['--cache-type-k', kv_quant, '--cache-type-v', kv_quant])

    fd, raw_log = tempfile.mkstemp(prefix='gcc-bench-llama-', suffix='.log')
    log_path = Path(raw_log)
    with os.fdopen(fd, 'wb') as fh:
        proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)

    deadline = time.monotonic() + 120.0
    url = f'http://127.0.0.1:{port}/health'
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding='utf-8', errors='replace')[-1500:]
            raise RuntimeError(f'llama-server exited early (rc={proc.returncode}):\n{tail}')
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return proc, port, log_path
        except Exception:
            time.sleep(0.3)

    proc.terminate()
    raise RuntimeError('Timed out waiting for llama-server /health')


def _stop_server(proc: subprocess.Popen[bytes], log_path: Path) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    finally:
        log_path.unlink(missing_ok=True)


def _send_chat_stream(
    port: int,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    cache_prompt: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'model': 'bench',
        'messages': messages,
        'max_tokens': max_tokens,
        'temperature': 0.0,
        'stream': True,
        'stream_options': {'include_usage': True},
        'cache_prompt': cache_prompt,
        'chat_template_kwargs': {'enable_thinking': False, 'thinking': False},
    }
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/chat/completions',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    t0 = time.monotonic()
    first_tok_t: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    predicted_tps: float | None = None
    chunks = 0

    with urllib.request.urlopen(req, timeout=180.0) as resp:
        for raw_line in resp:
            line = raw_line.decode('utf-8', errors='replace').strip()
            if not line or not line.startswith('data:'):
                continue
            body = line[5:].strip()
            if body == '[DONE]':
                break
            part = json.loads(body)
            for choice in part.get('choices') or []:
                delta = choice.get('delta') or {}
                if delta.get('content') or delta.get('reasoning_content'):
                    if first_tok_t is None:
                        first_tok_t = time.monotonic()
                    chunks += 1
            usage = part.get('usage')
            if isinstance(usage, dict):
                if isinstance(usage.get('prompt_tokens'), int):
                    prompt_tokens = usage['prompt_tokens']
                if isinstance(usage.get('completion_tokens'), int):
                    completion_tokens = usage['completion_tokens']
                details = usage.get('prompt_tokens_details')
                if isinstance(details, dict) and isinstance(details.get('cached_tokens'), int):
                    cached_tokens = max(cached_tokens, details['cached_tokens'])
            timings = part.get('timings')
            if isinstance(timings, dict):
                if isinstance(timings.get('cache_n'), int):
                    cached_tokens = max(cached_tokens, timings['cache_n'])
                if isinstance(timings.get('prompt_ms'), (int, float)):
                    prompt_ms = float(timings['prompt_ms'])
                if isinstance(timings.get('predicted_ms'), (int, float)):
                    predicted_ms = float(timings['predicted_ms'])
                if isinstance(timings.get('predicted_per_second'), (int, float)):
                    predicted_tps = float(timings['predicted_per_second'])

    elapsed_s = max(0.001, time.monotonic() - t0)
    ttft_ms = (first_tok_t - t0) * 1000.0 if first_tok_t is not None else elapsed_s * 1000.0
    effective_completion = completion_tokens or chunks
    return {
        'elapsed_s': elapsed_s,
        'ttft_ms': ttft_ms,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': effective_completion,
        'cached_tokens': cached_tokens,
        'prompt_ms': prompt_ms,
        'predicted_ms': predicted_ms,
        'tok_per_s': effective_completion / elapsed_s,
        'server_predicted_tps': predicted_tps,
    }


def _run_batch(
    port: int,
    message_sets: list[list[dict[str, str]]],
    *,
    concurrency: int,
    max_tokens: int,
    cache_prompt: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if concurrency <= 1:
        results = [
            _send_chat_stream(port, msgs, max_tokens=max_tokens, cache_prompt=cache_prompt)
            for msgs in message_sets
        ]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [
                pool.submit(_send_chat_stream, port, msgs, max_tokens=max_tokens, cache_prompt=cache_prompt)
                for msgs in message_sets
            ]
            results = [f.result() for f in futs]
    wall_s = max(0.001, time.monotonic() - t0)
    total_completion = sum(r['completion_tokens'] for r in results)
    total_prompt = sum(r['prompt_tokens'] for r in results)
    total_cached = sum(r['cached_tokens'] for r in results)
    avg_ttft_ms = sum(r['ttft_ms'] for r in results) / len(results)
    avg_req_tps = sum(r['tok_per_s'] for r in results) / len(results)
    return {
        'wall_s': wall_s,
        'total_prompt_tokens': total_prompt,
        'total_completion_tokens': total_completion,
        'total_cached_tokens': total_cached,
        'agg_decode_tps': total_completion / wall_s,
        'avg_req_tps': avg_req_tps,
        'avg_ttft_ms': avg_ttft_ms,
        'per_request': results,
    }


def run_suite(model_path: Path, gpu_index: int, max_tokens: int, n_parallel: int, kv_quant: str | None = None) -> dict[str, Any]:
    resolved = find_llama_server()
    if resolved is None:
        raise RuntimeError('llama-server binary not found')
    binary, lib_dir = resolved
    q_label = f', kv_quant={kv_quant}' if kv_quant else ''
    print(f'=== Model: {model_path.name} (GPU {gpu_index}, max_tokens={max_tokens}, parallel={n_parallel}{q_label}) ===')
    report: dict[str, Any] = {'model': model_path.name, 'gpu_index': gpu_index, 'kv_quant': kv_quant, 'cases': {}}

    short_sets = [[{'role': 'user', 'content': p}] for p in SHORT_PROMPTS[:n_parallel]]
    prefix_warmup = [{'role': 'system', 'content': SHARED_DOCUMENT}, {'role': 'user', 'content': 'Reply OK in one word.'}]
    prefix_sets = [
        [{'role': 'system', 'content': SHARED_DOCUMENT}, {'role': 'user', 'content': q}]
        for q in SHARED_PREFIX_QUESTIONS[:n_parallel]
    ]
    prefix_sets_wave2 = [
        [{'role': 'system', 'content': SHARED_DOCUMENT}, {'role': 'user', 'content': q + ' Keep it under 120 words.'}]
        for q in SHARED_PREFIX_QUESTIONS[:n_parallel]
    ]

    # Case 1: Sequential (parallel=1, no prompt cache)
    proc, port, log_path = _start_server(
        binary, lib_dir, model_path,
        gpu_index=gpu_index, ctx_size=4096, parallel=1,
        cont_batching=False, kv_unified=False, cache_prompt=False, cache_reuse=0, cache_ram=0,
        kv_quant=kv_quant,
    )
    try:
        # tiny warmup
        _send_chat_stream(port, [{'role': 'user', 'content': 'Hi'}], max_tokens=8, cache_prompt=False)
        vram_seq = _gpu_vram_mib(gpu_index)
        seq_short = _run_batch(port, short_sets, concurrency=1, max_tokens=max_tokens, cache_prompt=False)
        seq_short['vram_mib'] = vram_seq
        report['cases']['seq_short'] = seq_short

        # Long shared prefix WITHOUT KV cache
        _send_chat_stream(port, prefix_warmup, max_tokens=8, cache_prompt=False)
        seq_prefix_nocache = _run_batch(port, prefix_sets, concurrency=1, max_tokens=max_tokens, cache_prompt=False)
        seq_prefix_nocache['vram_mib'] = _gpu_vram_mib(gpu_index)
        report['cases']['seq_prefix_nocache'] = seq_prefix_nocache
    finally:
        _stop_server(proc, log_path)
        time.sleep(1.0)

    # Case 2: Continuous Batching + Unified KV + Prompt Cache Reuse (parallel=N)
    proc, port, log_path = _start_server(
        binary, lib_dir, model_path,
        gpu_index=gpu_index, ctx_size=4096 * n_parallel, parallel=n_parallel,
        cont_batching=True, kv_unified=True, cache_prompt=True, cache_reuse=256, cache_ram=4096,
        kv_quant=kv_quant,
    )
    try:
        _send_chat_stream(port, [{'role': 'user', 'content': 'Hi'}], max_tokens=8, cache_prompt=True)
        vram_par = _gpu_vram_mib(gpu_index)
        par_short = _run_batch(port, short_sets, concurrency=n_parallel, max_tokens=max_tokens, cache_prompt=True)
        par_short['vram_mib'] = vram_par
        report['cases']['par_short'] = par_short

        # Long shared prefix WITH KV cache: warmup once, then sequential (to isolate KV cache) and parallel waves!
        _send_chat_stream(port, prefix_warmup, max_tokens=8, cache_prompt=True)
        seq_prefix_cache = _run_batch(port, prefix_sets, concurrency=1, max_tokens=max_tokens, cache_prompt=True)
        seq_prefix_cache['vram_mib'] = _gpu_vram_mib(gpu_index)
        report['cases']['seq_prefix_cache'] = seq_prefix_cache

        par_prefix_cache_w1 = _run_batch(port, prefix_sets, concurrency=n_parallel, max_tokens=max_tokens, cache_prompt=True)
        par_prefix_cache_w1['vram_mib'] = _gpu_vram_mib(gpu_index)
        report['cases']['par_prefix_cache_w1'] = par_prefix_cache_w1

        par_prefix_cache_w2 = _run_batch(port, prefix_sets_wave2, concurrency=n_parallel, max_tokens=max_tokens, cache_prompt=True)
        par_prefix_cache_w2['vram_mib'] = _gpu_vram_mib(gpu_index)
        report['cases']['par_prefix_cache_w2'] = par_prefix_cache_w2
    finally:
        _stop_server(proc, log_path)
        time.sleep(1.0)

    s1 = report['cases']['seq_short']
    p1 = report['cases']['par_short']
    s2_no = report['cases']['seq_prefix_nocache']
    s2_yes = report['cases']['seq_prefix_cache']
    p2_w1 = report['cases']['par_prefix_cache_w1']
    p2_w2 = report['cases']['par_prefix_cache_w2']

    print(f"\n[1] Short prompts ({n_parallel} requests, max_tokens={max_tokens}):")
    print(f"  Sequential (np=1):  wall={s1['wall_s']:.2f}s | agg={s1['agg_decode_tps']:.1f} tok/s | per-req={s1['avg_req_tps']:.1f} tok/s | avg TTFT={s1['avg_ttft_ms']:.0f}ms | VRAM={s1['vram_mib']} MiB")
    print(f"  Parallel   (np={n_parallel}):  wall={p1['wall_s']:.2f}s | agg={p1['agg_decode_tps']:.1f} tok/s | per-req={p1['avg_req_tps']:.1f} tok/s | avg TTFT={p1['avg_ttft_ms']:.0f}ms | VRAM={p1['vram_mib']} MiB")
    print(f"  => Batching speedup: wall {s1['wall_s']/p1['wall_s']:.2f}x faster | agg throughput {p1['agg_decode_tps']/s1['agg_decode_tps']:.2f}x")

    print(f"\n[2] Shared long prefix (~{s2_no['total_prompt_tokens']//n_parallel} prompt tok/req, {n_parallel} requests):")
    print(f"  Seq  NO KV Cache:     wall={s2_no['wall_s']:.2f}s | agg={s2_no['agg_decode_tps']:.1f} tok/s | avg TTFT={s2_no['avg_ttft_ms']:.0f}ms | cached={s2_no['total_cached_tokens']} tok")
    print(f"  Seq  WITH KV Cache:   wall={s2_yes['wall_s']:.2f}s | agg={s2_yes['agg_decode_tps']:.1f} tok/s | avg TTFT={s2_yes['avg_ttft_ms']:.0f}ms | cached={s2_yes['total_cached_tokens']} tok")
    print(f"  Par  WITH KV (cold):  wall={p2_w1['wall_s']:.2f}s | agg={p2_w1['agg_decode_tps']:.1f} tok/s | avg TTFT={p2_w1['avg_ttft_ms']:.0f}ms | cached={p2_w1['total_cached_tokens']} tok")
    print(f"  Par  WITH KV (warm):  wall={p2_w2['wall_s']:.2f}s | agg={p2_w2['agg_decode_tps']:.1f} tok/s | avg TTFT={p2_w2['avg_ttft_ms']:.0f}ms | cached={p2_w2['total_cached_tokens']} tok")
    print(f"  => KV Cache TTFT speedup (seq): {s2_no['avg_ttft_ms']/max(1.0, s2_yes['avg_ttft_ms']):.2f}x | Combined Par+KV(warm) wall speedup: {s2_no['wall_s']/p2_w2['wall_s']:.2f}x\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to GGUF model file')
    parser.add_argument('--gpu', type=int, default=1, help='CUDA GPU index (default: 1)')
    parser.add_argument('--max-tokens', type=int, default=192)
    parser.add_argument('--parallel', type=int, default=4)
    parser.add_argument('--kv-quant', default=None, choices=['f16', 'q8_0', 'q4_0'])
    parser.add_argument('--json-out', default='')
    args = parser.parse_args()
    res = run_suite(Path(args.model), args.gpu, args.max_tokens, args.parallel, kv_quant=args.kv_quant)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
