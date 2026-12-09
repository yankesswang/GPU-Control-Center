"""Unit tests for disk-based model discovery and direct managed llama-server runtime."""
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.local_runtime import (
    LocalLlamaManager,
    control_direct_llama,
    discover_disk_comfyui_snapshot,
    discover_disk_lmstudio_models,
    _backend_rank,
)


def test_discover_disk_lmstudio_models_skips_mmproj_shards_and_empty(tmp_path):
    (tmp_path / 'unsloth' / 'Qwen3.5-4B-GGUF').mkdir(parents=True)
    (tmp_path / 'unsloth' / 'Qwen3.5-4B-GGUF' / 'Qwen3.5-4B-Q4_K_S.gguf').write_bytes(b'gguf-main')
    (tmp_path / 'unsloth' / 'Qwen3.5-4B-GGUF' / 'mmproj-F32.gguf').write_bytes(b'mmproj')
    (tmp_path / 'unsloth' / 'Qwen3.8-27B-GGUF').mkdir(parents=True)
    (tmp_path / 'unsloth' / 'Qwen3.8-27B-GGUF' / 'Qwen3.8-27B-UD-Q4_K_S-00001-of-00002.gguf').write_bytes(b'part1')
    (tmp_path / 'unsloth' / 'Qwen3.8-27B-GGUF' / 'Qwen3.8-27B-UD-Q4_K_S-00002-of-00002.gguf').write_bytes(b'part2')
    (tmp_path / 'gpustack' / 'bge-m3-GGUF').mkdir(parents=True)
    (tmp_path / 'gpustack' / 'bge-m3-GGUF' / 'bge-m3-Q8_0.gguf').write_bytes(b'embed')
    (tmp_path / 'empty.gguf').write_bytes(b'')

    catalog, index, _ = discover_disk_lmstudio_models([tmp_path])
    by_name = {m['name']: m for m in catalog}
    assert set(by_name) == {'qwen3.5-4b', 'qwen3.8-27b', 'text-embedding-bge-m3'}
    assert by_name['qwen3.8-27b']['size_bytes'] == len(b'part1part2')
    assert by_name['qwen3.5-4b']['model_type'] == 'llm'
    assert by_name['qwen3.8-27b']['model_type'] == 'llm'
    assert by_name['text-embedding-bge-m3']['model_type'] == 'embedding'
    assert index['qwen3.5-4b']['path'].name == 'Qwen3.5-4B-Q4_K_S.gguf'


def test_discover_disk_comfyui_snapshot_lists_models_and_ignores_placeholders(tmp_path):
    (tmp_path / 'diffusion_models').mkdir()
    (tmp_path / 'diffusion_models' / 'flux.safetensors').write_bytes(b'weights')
    (tmp_path / 'diffusion_models' / 'put_diffusion_model_files_here').write_bytes(b'')
    (tmp_path / 'unet_gguf').mkdir()
    (tmp_path / 'unet_gguf' / 'qwen.gguf').write_bytes(b'gguf')
    (tmp_path / 'custom_nodes').mkdir()
    (tmp_path / 'custom_nodes' / 'ignored.safetensors').write_bytes(b'skip')

    snap = discover_disk_comfyui_snapshot(tmp_path)
    assert snap['status'] == 'offline'
    assert snap['catalog_source'] == 'disk'
    assert snap['models_status'] == 'online'
    groups = {g['folder']: g['files'] for g in snap['model_groups']}
    assert groups['diffusion_models'] == ['flux.safetensors']
    assert groups['unet_gguf'] == ['qwen.gguf']
    assert 'custom_nodes' not in groups


def test_backend_rank_prefers_newest_cuda12():
    paths = [
        Path('/x/llama.cpp-linux-x86_64-avx2-2.20.1/llama-server'),
        Path('/x/llama.cpp-linux-x86_64-vulkan-avx2-2.99.0/llama-server'),
        Path('/x/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.47.0/llama-server'),
        Path('/x/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.83.0/llama-server'),
    ]
    assert max(paths, key=_backend_rank) == paths[-1]


def test_local_llama_manager_load_observe_and_unload(tmp_path, monkeypatch):
    # Create a tiny fake llama-server python script that serves /health and prints CUDA_VISIBLE_DEVICES.
    fake_bin = tmp_path / 'llama-server'
    fake_bin.write_text(
        '#!/usr/bin/env python3\n'
        'import os, sys, json\n'
        'from http.server import BaseHTTPRequestHandler, HTTPServer\n'
        'port = int(sys.argv[sys.argv.index("--port") + 1])\n'
        'class H(BaseHTTPRequestHandler):\n'
        '    def do_GET(self):\n'
        '        self.send_response(200)\n'
        '        self.end_headers()\n'
        '        self.wfile.write(json.dumps({"status": "ok", "cuda": os.getenv("CUDA_VISIBLE_DEVICES")}).encode())\n'
        '    def log_message(self, *a): pass\n'
        'HTTPServer(("127.0.0.1", port), H).serve_forever()\n',
        encoding='utf-8',
    )
    fake_bin.chmod(0o755)
    gguf = tmp_path / 'Qwen3.5-4B-Q4_K_S.gguf'
    gguf.write_bytes(b'fake-gguf-data')

    manager = LocalLlamaManager(binary_resolver=lambda: (fake_bin, tmp_path))
    disk_index = {'qwen3.5-4b': {'key': 'qwen3.5-4b', 'path': gguf, 'size_bytes': 14, 'model_type': 'llm'}}
    reports = []
    try:
        control_direct_llama(
            manager,
            disk_index,
            {'model': 'lmstudio:qwen3.5-4b', 'parameters': {'model_action': 'load', 'gpu_indices': [1]}},
            lambda **p: reports.append(p) or {'status': 'running'},
            available_gpu_indices=[0, 1],
        )
        assert reports[-1]['status'] == 'completed'
        assert reports[-1]['result']['loaded'] is True
        assert reports[-1]['result']['configured_placement']['mode'] == 'pinned'
        assert reports[-1]['result']['configured_placement']['gpu_indices'] == [1]

        inst = manager.get_instance('qwen3.5-4b')
        assert inst is not None and inst.is_alive()

        matched = set()
        loaded = manager.loaded_models(
            {inst.pid: {'pid': inst.pid, 'gpus': [{'index': 1, 'memory_used_mb': 2800.0}]}},
            matched_pids=matched,
        )
        assert matched == {inst.pid}
        assert loaded[0]['observed_status'] == 'observed'
        assert loaded[0]['observed_gpus'] == [{'index': 1, 'memory_used_mb': 2800.0}]

        unload_reports = []
        control_direct_llama(
            manager,
            disk_index,
            {'model': 'lmstudio:qwen3.5-4b', 'parameters': {'model_action': 'unload'}},
            lambda **p: unload_reports.append(p) or {'status': 'running'},
            available_gpu_indices=[0, 1],
        )
        assert unload_reports[-1]['status'] == 'completed'
        assert unload_reports[-1]['result']['loaded'] is False
        assert manager.get_instance('qwen3.5-4b') is None

        import httpx

        replicas = [
            manager.load('qwen3.5-4b', disk_index['qwen3.5-4b'], target_gpus=[i],
                         available_gpu_indices=[0, 1], replica_gpu_uuid=f'GPU-test-{i}')
            for i in range(2)
        ]
        assert replicas[0].pid != replicas[1].pid
        assert len({item['instance_id'] for item in manager.loaded_models()}) == 2
        for i, replica in enumerate(replicas):
            gpu_uuid = f'GPU-test-{i}'
            assert manager.get_instance('qwen3.5-4b', gpu_uuid) is replica
            assert httpx.get(f'http://127.0.0.1:{replica.port}/health').json()['cuda'] == gpu_uuid
        assert manager.unload('qwen3.5-4b')
        assert all(not replica.is_alive() for replica in replicas)
    finally:
        manager.shutdown_all()


@pytest.mark.parametrize(('has_mtp_head', 'binary_supports_mtp'), [(True, True), (True, False), (False, True)])
def test_local_llama_manager_passes_load_config_flags(tmp_path, monkeypatch, has_mtp_head, binary_supports_mtp):
    monkeypatch.delenv('LLAMA_DIRECT_PARALLEL', raising=False)
    monkeypatch.delenv('LLAMA_DIRECT_PROMPT_CACHE', raising=False)
    monkeypatch.delenv('LLAMA_DIRECT_CACHE_REUSE', raising=False)
    monkeypatch.delenv('LLAMA_DIRECT_CACHE_RAM_MB', raising=False)
    monkeypatch.setenv('LLAMA_DIRECT_MTP_TOKENS', '2')
    args_file = tmp_path / 'argv.json'
    fake_bin = tmp_path / 'llama-server'
    fake_bin.write_text(
        '#!/usr/bin/env python3\n'
        'import sys, json\n'
        'from pathlib import Path\n'
        'from http.server import BaseHTTPRequestHandler, HTTPServer\n'
        'if "--help" in sys.argv:\n'
        f'    print({("--spec-type none,draft-mtp --spec-draft-n-max" if binary_supports_mtp else "")!r})\n'
        '    sys.exit(0)\n'
        f'Path({str(args_file)!r}).write_text(json.dumps(sys.argv[1:]))\n'
        'port = int(sys.argv[sys.argv.index("--port") + 1])\n'
        'class H(BaseHTTPRequestHandler):\n'
        '    def do_GET(self):\n'
        '        self.send_response(200)\n'
        '        self.end_headers()\n'
        '        self.wfile.write(b"ok")\n'
        '    def log_message(self, *a): pass\n'
        'HTTPServer(("127.0.0.1", port), H).serve_forever()\n',
        encoding='utf-8',
    )
    fake_bin.chmod(0o755)
    gguf = tmp_path / 'Qwen3.5-4B-Q4_K_S.gguf'
    _write_gguf(gguf, {'general.architecture': 'qwen35', 'qwen35.nextn_predict_layers': int(has_mtp_head)})

    manager = LocalLlamaManager(binary_resolver=lambda: (fake_bin, tmp_path))
    disk_index = {'qwen3.5-4b': {'key': 'qwen3.5-4b', 'path': gguf, 'size_bytes': 14, 'model_type': 'llm'}}
    reports = []
    try:
        control_direct_llama(
            manager,
            disk_index,
            {
                'model': 'lmstudio:qwen3.5-4b',
                'parameters': {
                    'model_action': 'load',
                    'gpu_indices': [0],
                    'load_config': {
                        'context_length': 8192,
                        'eval_batch_size': 512,
                        'flash_attention': True,
                        'offload_kv_cache_to_gpu': False,
                        'kv_cache_quantization': 'q8_0',
                        'keep_model_in_memory': True,
                        'try_mmap': False,
                        'seed': 99,
                    },
                },
            },
            lambda **p: reports.append(p) or {'status': 'running'},
            available_gpu_indices=[0, 1],
        )
        assert reports[-1]['status'] == 'completed'
        argv = __import__('json').loads(args_file.read_text())
        assert '--ctx-size' in argv and argv[argv.index('--ctx-size') + 1] == '8192'
        assert '--batch-size' in argv and argv[argv.index('--batch-size') + 1] == '512'
        assert '--flash-attn' in argv and argv[argv.index('--flash-attn') + 1] == 'on'
        assert '--no-kv-offload' in argv
        assert '--cache-type-k' in argv and argv[argv.index('--cache-type-k') + 1] == 'q8_0'
        assert '--cache-type-v' in argv and argv[argv.index('--cache-type-v') + 1] == 'q8_0'
        assert '--mlock' in argv
        assert '--no-mmap' in argv
        assert '--seed' in argv and argv[argv.index('--seed') + 1] == '99'
        assert '--cache-prompt' in argv
        assert '--cache-reuse' in argv and argv[argv.index('--cache-reuse') + 1] == '256'
        assert '--cache-ram' in argv and argv[argv.index('--cache-ram') + 1] == '4096'
        assert reports[-1]['result']['load_config']['context_length'] == 8192
        assert reports[-1]['result']['load_config']['prompt_cache'] is True
        if has_mtp_head and binary_supports_mtp:
            assert argv[argv.index('--spec-type') + 1] == 'draft-mtp'
            assert argv[argv.index('--spec-draft-n-max') + 1] == '2'
            assert reports[-1]['result']['load_config']['mtp_draft_tokens'] == 2
        else:
            assert '--spec-type' not in argv
    finally:
        manager.shutdown_all()


def test_local_llama_manager_parallel_slots_and_kv_cache_flags(tmp_path):
    args_file = tmp_path / 'argv.json'
    fake_bin = tmp_path / 'llama-server'
    fake_bin.write_text(
        '#!/usr/bin/env python3\n'
        'import sys, json\n'
        'from pathlib import Path\n'
        'from http.server import BaseHTTPRequestHandler, HTTPServer\n'
        f'Path({str(args_file)!r}).write_text(json.dumps(sys.argv[1:]))\n'
        'port = int(sys.argv[sys.argv.index("--port") + 1])\n'
        'class H(BaseHTTPRequestHandler):\n'
        '    def do_GET(self):\n'
        '        self.send_response(200)\n'
        '        self.end_headers()\n'
        '        self.wfile.write(b"ok")\n'
        '    def log_message(self, *a): pass\n'
        'HTTPServer(("127.0.0.1", port), H).serve_forever()\n',
        encoding='utf-8',
    )
    fake_bin.chmod(0o755)
    gguf = tmp_path / 'Qwen3.8-27B-Q4_K_S.gguf'
    gguf.write_bytes(b'fake-gguf-data')

    manager = LocalLlamaManager(binary_resolver=lambda: (fake_bin, tmp_path))
    disk_index = {'qwen3.8-27b': {'key': 'qwen3.8-27b', 'path': gguf, 'size_bytes': 14, 'model_type': 'llm'}}
    try:
        reports = []
        control_direct_llama(
            manager,
            disk_index,
            {
                'model': 'lmstudio:qwen3.8-27b',
                'parameters': {
                    'model_action': 'load',
                    'gpu_indices': [1],
                    'load_config': {
                        'context_length': 4096,
                        'parallel_slots': 4,
                        'prompt_cache': True,
                        'cache_reuse': 128,
                        'kv_cache_ram_mb': 8192,
                        'kv_cache_quantization': 'q8_0',
                    },
                },
            },
            lambda **p: reports.append(p) or {'status': 'running'},
            available_gpu_indices=[0, 1],
        )
        assert reports[-1]['status'] == 'completed'
        argv = __import__('json').loads(args_file.read_text())
        assert argv[argv.index('--ctx-size') + 1] == '16384'
        assert argv[argv.index('--parallel') + 1] == '4'
        assert '--cont-batching' in argv
        assert '--kv-unified' in argv
        assert '--cache-prompt' in argv
        assert argv[argv.index('--cache-reuse') + 1] == '128'
        assert argv[argv.index('--cache-ram') + 1] == '8192'

        loaded = manager.loaded_models()
        assert loaded[0]['parallel_slots'] == 4
        assert loaded[0]['load_config']['prompt_cache'] is True

        # Reload with prompt_cache disabled -> --no-cache-prompt, no --cache-reuse
        reports2 = []
        control_direct_llama(
            manager,
            disk_index,
            {
                'model': 'lmstudio:qwen3.8-27b',
                'parameters': {
                    'model_action': 'load',
                    'replace': True,
                    'gpu_indices': [1],
                    'load_config': {
                        'context_length': 4096,
                        'parallel_slots': 1,
                        'prompt_cache': False,
                    },
                },
            },
            lambda **p: reports2.append(p) or {'status': 'running'},
            available_gpu_indices=[0, 1],
        )
        assert reports2[-1]['status'] == 'completed'
        argv2 = __import__('json').loads(args_file.read_text())
        assert '--no-cache-prompt' in argv2
        assert '--cache-reuse' not in argv2
        assert argv2[argv2.index('--ctx-size') + 1] == '4096'
    finally:
        manager.shutdown_all()


def test_summarize_llama_error_formats_cuda_oom_and_strips_noise(tmp_path):
    from app.local_runtime import _summarize_llama_error
    from app.agent import _format_agent_error
    import httpx

    oom_log = tmp_path / 'oom.log'
    oom_log.write_text(
        "lmstudio/models/unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_S.gguf': error loading model: unable to allocate CUDA0 buffer\n"
        'LMSTUDIO_STARTUP_ERROR:{"schemaVersion":1,"code":"model_load_failed","message":"error loading model: unable to allocate CUDA0 buffer"}\n'
        '0.02.612.305 I srv operator(): operator(): cleaning up before exit...\n'
        '0.02.613.475 E srv server_run_i: exiting due to model loading error\n',
        encoding='utf-8',
    )
    msg = _summarize_llama_error(oom_log, target_gpus=[1], rc=1)
    assert 'GPU 01' in msg
    assert '顯存不足' in msg
    assert 'LMSTUDIO_STARTUP_ERROR' not in msg

    # RuntimeError should not get double-prefixed by agent error formatter
    formatted_rt = _format_agent_error(RuntimeError(msg))
    assert formatted_rt == msg

    # HTTPStatusError should extract JSON error message without mozilla docs URL
    req = httpx.Request('POST', 'http://127.0.0.1:1234/api/v1/models/load')
    resp = httpx.Response(400, request=req, json={'error': {'message': 'CUDA out of memory'}})
    formatted_http = _format_agent_error(httpx.HTTPStatusError('bad', request=req, response=resp))
    assert '顯存不足' in formatted_http
    assert 'developer.mozilla.org' not in formatted_http


def _write_gguf(path: Path, kv: dict) -> None:
    """Write a minimal GGUF v3 header with string / uint32 / bool metadata and a large tokenizer array."""
    import struct

    def s(text: str) -> bytes:
        raw = text.encode()
        return struct.pack('<Q', len(raw)) + raw

    items = list(kv.items()) + [('tokenizer.ggml.tokens', ['tok'] * 1000)]
    body = b''
    for key, val in items:
        body += s(key)
        if isinstance(val, bool):
            body += struct.pack('<I', 7) + struct.pack('<?', val)
        elif isinstance(val, int):
            body += struct.pack('<I', 4) + struct.pack('<I', val)
        elif isinstance(val, list):
            body += struct.pack('<I', 9) + struct.pack('<I', 8) + struct.pack('<Q', len(val)) + b''.join(s(v) for v in val)
        else:
            body += struct.pack('<I', 8) + s(val)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'GGUF' + struct.pack('<I', 3) + struct.pack('<QQ', 0, len(items)) + body)


def test_disk_scan_classifies_gguf_by_header_metadata(tmp_path):
    from app.local_runtime import classify_gguf_model, read_gguf_header

    _write_gguf(tmp_path / 'OpenVoiceOS' / 'qwen3-tts-0.6b' / 'qwen3-tts-tokenizer-0.6b-q4-k-m.gguf',
                {'general.architecture': 'qwen3-tts-tokenizer'})
    _write_gguf(tmp_path / 'DevQuasar' / 'Qwen.Qwen3-Reranker-4B-GGUF' / 'Qwen.Qwen3-Reranker-4B.Q4_K_S.gguf',
                {'general.architecture': 'qwen3'})
    _write_gguf(tmp_path / 'acme' / 'mystery-GGUF' / 'mystery-ranker.gguf',
                {'general.architecture': 'qwen3', 'qwen3.pooling_type': 4})
    _write_gguf(tmp_path / 'Qwen' / 'Qwen3-Embedding-0.6B-GGUF' / 'Qwen3-Embedding-0.6B-Q8_0.gguf',
                {'general.architecture': 'qwen3', 'qwen3.pooling_type': 3})
    _write_gguf(tmp_path / 'acme' / 'enc-GGUF' / 'sentence-encoder-Q8_0.gguf',
                {'general.architecture': 'bert', 'bert.attention.causal': False, 'bert.pooling_type': 1})
    _write_gguf(tmp_path / 'unsloth' / 'Qwen3.5-4B-GGUF' / 'Qwen3.5-4B-Q4_K_S.gguf',
                {'general.architecture': 'qwen35'})

    catalog, _, _ = discover_disk_lmstudio_models([tmp_path])
    types = {m['name']: m['model_type'] for m in catalog}
    assert types['qwen3-tts-tokenizer-0.6b'] == 'audio'
    assert types['qwen.qwen3-reranker-4b'] == 'reranker'
    assert types['mystery-ranker'] == 'reranker'
    assert types['text-embedding-qwen3-embedding-0.6b'] == 'embedding'
    assert types['text-embedding-sentence-encoder'] == 'embedding'
    assert types['qwen3.5-4b'] == 'llm'

    hdr = read_gguf_header(tmp_path / 'Qwen' / 'Qwen3-Embedding-0.6B-GGUF' / 'Qwen3-Embedding-0.6B-Q8_0.gguf')
    assert hdr == {'architecture': 'qwen3', 'pooling_type': 3, 'causal': None}

    # Non-GGUF / truncated files never raise and fall back to name hints.
    junk = tmp_path / 'junk' / 'whisper-small.gguf'
    junk.parent.mkdir()
    junk.write_bytes(b'GGUF\x03\x00')
    assert read_gguf_header(junk) == {}
    assert classify_gguf_model(junk) == 'audio'

    # Malformed GGUF with absurd non-scalar array length must fail fast instead of hanging.
    import struct
    bogus = tmp_path / 'junk' / 'corrupt-array.gguf'
    key = b'general.tags'
    bogus.write_bytes(
        b'GGUF'
        + struct.pack('<I', 3)
        + struct.pack('<QQ', 0, 1)
        + struct.pack('<Q', len(key)) + key
        + struct.pack('<I', 9)      # array
        + struct.pack('<I', 8)      # string element type
        + struct.pack('<Q', 1 << 50)
    )
    assert read_gguf_header(bogus) == {}
