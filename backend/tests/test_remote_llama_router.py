"""The standalone script GCC runs over SSH to serve LM Studio's GGUF models with llama-server instances."""
from pathlib import Path

from app import local_runtime
from app import remote_llama_router as router


def test_naming_regexes_match_native_agent():
    assert router._QUANT_SUFFIX_RE.pattern == local_runtime._QUANT_SUFFIX_RE.pattern
    assert router._SHARD_RE.pattern == local_runtime._SHARD_RE.pattern
    assert router._EMBED_HINTS == local_runtime._EMBED_HINTS


def _gguf(path: Path, size=16):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'\0' * size)
    return path


def test_scan_matches_native_disk_names_and_pairs_mmproj(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    models = tmp_path / '.lmstudio' / 'models'
    big = _gguf(models / 'unsloth' / 'Qwen3.8-27B-GGUF' / 'Qwen3.8-27B-UD-Q4_K_S.gguf')
    mmproj = _gguf(models / 'unsloth' / 'Qwen3.8-27B-GGUF' / 'mmproj-F16.gguf')
    _gguf(models / 'unsloth' / 'Qwen3.8-27B-GGUF' / 'mmproj-F32.gguf')
    _gguf(models / 'lmstudio-community' / 'gpt-oss-20b-GGUF' / 'gpt-oss-20b-MXFP4.gguf')
    shard1 = _gguf(models / 'org' / 'Big-GGUF' / 'Big-Q4_K_M-00001-of-00002.gguf')
    _gguf(models / 'org' / 'Big-GGUF' / 'Big-Q4_K_M-00002-of-00002.gguf')
    _gguf(models / 'org' / 'Rerank-GGUF' / 'bge-reranker-v2-Q8_0.gguf')
    _gguf(models / 'org' / 'Empty-GGUF' / 'empty-Q4_0.gguf', size=0)

    scanned = {key: (path, mm) for key, path, mm in router.scan_models()}
    assert set(scanned) == {'qwen3.8-27b', 'gpt-oss-20b', 'big'}
    assert scanned['qwen3.8-27b'] == (big, mmproj)
    assert scanned['gpt-oss-20b'][1] is None
    assert scanned['big'][0] == shard1
    native, _, _ = local_runtime.discover_disk_lmstudio_models([models])
    native_llm = {spec['name'] for spec in native if spec['model_type'] == 'llm'}
    assert set(scanned) <= native_llm  # Same names as a native agent would list for these files.


def test_backend_rank_prefers_newest_cuda12(tmp_path):
    names = ['llama.cpp-linux-x86_64-avx2-2.28.2', 'llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.28.2',
             'llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.27.1', 'llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.86.1']
    paths = [tmp_path / n / 'llama-server' for n in names]
    assert max(paths, key=router.backend_rank).parent.name == 'llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.86.1'


# ------------------------------------------- deleting LM Studio files it serves

import pytest  # noqa: E402

from app.model_storage import require_idle  # noqa: E402

ROUTER_IDLE = {'status': 'online', 'router': True, 'loaded_models_status': 'online', 'loaded_models': []}
ROUTER_BUSY = {**ROUTER_IDLE, 'loaded_models': [{'name': 'qwen3.8-27b'}]}
LMS_OFFLINE = {'status': 'offline', 'loaded_models_status': 'unavailable', 'loaded_models': None}


def test_router_residency_stands_in_for_offline_lmstudio():
    require_idle('lmstudio', {'remote': True, 'lmstudio': LMS_OFFLINE, 'llamacpp': ROUTER_IDLE})
    with pytest.raises(RuntimeError):
        require_idle('lmstudio', {'remote': True, 'lmstudio': LMS_OFFLINE, 'llamacpp': ROUTER_BUSY})
    # The deletion job unloads router models itself, so they do not block offering it.
    require_idle('lmstudio', {'remote': True, 'lmstudio': LMS_OFFLINE, 'llamacpp': ROUTER_BUSY}, router_unloads=True)


@pytest.mark.parametrize('metrics', [
    # Router residency unknown.
    {'remote': True, 'lmstudio': LMS_OFFLINE, 'llamacpp': {'status': 'online', 'router': True, 'loaded_models_status': 'unavailable'}},
    # A running LM Studio still holding a model.
    {'remote': True, 'lmstudio': {'status': 'online', 'loaded_models_status': 'online', 'loaded_models': [{'name': 'x'}]},
     'llamacpp': ROUTER_IDLE},
    # A user's own single-model llama-server is not GCC's router.
    {'remote': True, 'lmstudio': LMS_OFFLINE, 'llamacpp': {**ROUTER_IDLE, 'router': False}},
    # Local hosts keep their own rules (the native agent manages llama.cpp directly).
    {'lmstudio': LMS_OFFLINE, 'llamacpp': ROUTER_IDLE},
])
def test_router_does_not_hide_other_residency(metrics):
    with pytest.raises(RuntimeError):
        require_idle('lmstudio', metrics, router_unloads=True)


def _fake_instances_env(tmp_path, monkeypatch):
    """A fake llama-server (keeps its argv, so the PID check sees the model path) and two fake GPUs."""
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    state = tmp_path / 'state'
    monkeypatch.setattr(router, 'STATE_DIR', state)
    monkeypatch.setattr(router, 'INSTANCE_DIR', state / 'instances')
    monkeypatch.setattr(router, 'INSTANCE_KEY_FILE', state / 'llama-instance.key')
    backend = tmp_path / '.lmstudio' / 'extensions' / 'backends' / 'llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.0.0'
    backend.mkdir(parents=True)
    binary = backend / 'llama-server'
    # Avoid a second exec via /usr/bin/env during the immediate /proc/cmdline check.
    import sys
    binary.write_text(f'#!{sys.executable}\nimport time\ntime.sleep(60)\n')
    binary.chmod(0o755)
    monkeypatch.setattr(router, 'gpu_table', lambda: {0: ('GPU-aaa', 1000.0), 1: ('GPU-bbb', 20000.0)})
    return _gguf(tmp_path / '.lmstudio' / 'models' / 'org' / 'Qwen-GGUF' / 'Qwen3.5-4B-Q4_K_M.gguf', size=32)


def test_instances_lists_ssd_models_and_pins_a_load_to_the_chosen_gpu(tmp_path, monkeypatch):
    model = _fake_instances_env(tmp_path, monkeypatch)
    listing = router.instances_action({'action': 'instances'})
    assert listing['ok'] and listing['binary'] and listing['instances'] == []
    assert listing['models'] == [{'key': 'qwen3.5-4b', 'path': str(model), 'size_bytes': 32, 'mmproj_size_bytes': None}]

    loaded = router.instances_action({'action': 'instance_load', 'model': 'qwen3.5-4b', 'bind': '127.0.0.1',
                                      'api_key': 'k', 'gpu_indices': [0], 'context_length': 4096})
    try:
        assert loaded['ok'], loaded
        inst = loaded['instance']
        assert inst['gpu_indices'] == [0] and inst['gpu_uuids'] == ['GPU-aaa'] and inst['context_length'] == 4096
        (running,) = router.read_instances()
        assert running['alive'] and running['pid'] == inst['pid']
        assert (router.INSTANCE_KEY_FILE.stat().st_mode & 0o777) == 0o600

        # Loading the same model elsewhere moves it: one instance per model.
        moved = router.instances_action({'action': 'instance_load', 'model': 'qwen3.5-4b', 'bind': '127.0.0.1',
                                         'api_key': 'k', 'gpu_indices': [1]})
        assert moved['ok'] and moved['instance']['gpu_uuids'] == ['GPU-bbb']
        assert [s['gpu_indices'] for s in router.read_instances()] == [[1]]
    finally:
        assert router.instances_action({'action': 'instance_unload', 'model': 'qwen3.5-4b'}) == {'ok': True, 'unloaded': True}
    assert router.read_instances() == []


def test_instance_load_without_gpu_picks_most_free_and_rejects_unknown(tmp_path, monkeypatch):
    _fake_instances_env(tmp_path, monkeypatch)
    base = {'action': 'instance_load', 'bind': '127.0.0.1', 'api_key': 'k'}
    assert router.instances_action({**base, 'model': 'missing'}) == {'ok': False, 'error': 'model_not_found'}
    assert router.instances_action({**base, 'model': 'qwen3.5-4b', 'gpu_indices': [7]}) == {'ok': False, 'error': 'gpu_not_found'}
    auto = router.instances_action({**base, 'model': 'qwen3.5-4b'})
    try:
        assert auto['ok'] and auto['instance']['gpu_indices'] == [1]
    finally:
        router.instances_action({'action': 'instance_unload', 'model': 'qwen3.5-4b'})


def test_replicas_hold_one_copy_per_card_and_unload_one_card_at_a_time(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    _fake_instances_env(tmp_path, monkeypatch)
    launched = []

    def fake_popen(command, env=None, **kwargs):
        launched.append((command, env['CUDA_VISIBLE_DEVICES']))
        return SimpleNamespace(pid=10_000 + len(launched))

    stopped = []
    monkeypatch.setattr(subprocess, 'Popen', fake_popen)
    monkeypatch.setattr(router, 'free_port', lambda bind, taken: 18100 + len(launched))
    monkeypatch.setattr(router, 'instance_alive', lambda state: state['pid'] not in stopped)
    monkeypatch.setattr(router, 'stop_instance', lambda state: (stopped.append(state['pid']), router.state_file(state).unlink()))

    def load(gpu, **extra):
        return router.instances_action({'action': 'instance_load', 'model': 'qwen3.5-4b', 'bind': '127.0.0.1',
                                        'api_key': 'k', 'gpu_indices': [gpu], 'context_length': 8192,
                                        'replica': True, **extra})

    first = load(0, parallel_slots=2, kv_cache_quantization='q8_0', flash_attention=True)
    second = load(1)
    assert first['ok'] and second['ok']
    assert {i['replica_gpu_uuid'] for i in router.read_instances()} == {'GPU-aaa', 'GPU-bbb'}
    command, devices = launched[0]
    assert devices == 'GPU-aaa'
    assert command[command.index('--parallel') + 1] == '2' and '--cont-batching' in command
    assert command[command.index('--cache-type-k') + 1] == 'q8_0' and '--flash-attn' in command
    assert first['instance']['parallel_slots'] == 2 and first['instance']['kv_cache_quantization'] == 'q8_0'

    unloaded = router.instances_action({'action': 'instance_unload', 'model': 'qwen3.5-4b',
                                        'gpu_indices': [0], 'replica': True})
    assert unloaded == {'ok': True, 'unloaded': True}
    assert [i['replica_gpu_uuid'] for i in router.read_instances()] == ['GPU-bbb']
    # A shared load on card 1 replaces the replica holding that card only; a later shared load moves the shared copy.
    shared = router.instances_action({'action': 'instance_load', 'model': 'qwen3.5-4b', 'bind': '127.0.0.1',
                                      'api_key': 'k', 'gpu_indices': [1], 'parallel_slots': 4})
    assert shared['ok']
    load(0)
    assert sorted((i['gpu_indices'], bool(i['replica_gpu_uuid'])) for i in router.read_instances()) == [
        ([0], True), ([1], False)]
    monkeypatch.setattr(router, 'gpu_table', lambda: {0: ('GPU-aaa', 1000.0), 1: ('GPU-bbb', 20000.0),
                                                      2: ('GPU-ccc', 20000.0)})
    assert router.instances_action({'action': 'instance_load', 'model': 'qwen3.5-4b', 'bind': '127.0.0.1',
                                    'api_key': 'k', 'gpu_indices': [2], 'parallel_slots': 4})['ok']
    assert sorted((i['gpu_indices'], bool(i['replica_gpu_uuid'])) for i in router.read_instances()) == [
        ([0], True), ([2], False)]
    # Stopping a failed shared start names its cards and leaves the replica serving.
    assert router.instances_action({'action': 'instance_unload', 'model': 'qwen3.5-4b', 'gpu_indices': [2]}) == {
        'ok': True, 'unloaded': True}
    assert [i['replica_gpu_uuid'] for i in router.read_instances()] == ['GPU-aaa']
    # A model-level unload without cards still stops every copy.
    assert router.instances_action({'action': 'instance_unload', 'model': 'qwen3.5-4b'})['unloaded']
    assert router.read_instances() == []
    # A scheduler-placed instance must name its card(s).
    assert router.instances_action({'action': 'instance_load', 'model': 'qwen3.5-4b', 'bind': '127.0.0.1',
                                    'api_key': 'k', 'replica': True}) == {'ok': False, 'error': 'bad_input'}


def test_instance_spanning_cards_is_named_by_its_first_card_and_unloaded_by_it(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    _fake_instances_env(tmp_path, monkeypatch)
    launched = []
    monkeypatch.setattr(subprocess, 'Popen',
                        lambda command, env=None, **kw: launched.append(env['CUDA_VISIBLE_DEVICES']) or SimpleNamespace(pid=20_000))
    monkeypatch.setattr(router, 'free_port', lambda bind, taken: 18150)
    stopped = []
    monkeypatch.setattr(router, 'instance_alive', lambda state: state['pid'] not in stopped)
    monkeypatch.setattr(router, 'stop_instance', lambda state: (stopped.append(state['pid']), router.state_file(state).unlink()))
    loaded = router.instances_action({'action': 'instance_load', 'model': 'qwen3.5-4b', 'bind': '127.0.0.1',
                                      'api_key': 'k', 'gpu_indices': [1, 0], 'context_length': 8192, 'replica': True})
    assert loaded['ok'], loaded
    # Order kept: the scheduler assigned the request to GPU 1, so the instance is named by it.
    assert loaded['instance']['gpu_indices'] == [1, 0] and loaded['instance']['replica_gpu_uuid'] == 'GPU-bbb'
    assert launched == ['GPU-bbb,GPU-aaa']
    assert router.instances_action({'action': 'instance_unload', 'model': 'qwen3.5-4b', 'gpu_indices': [1],
                                    'replica': True}) == {'ok': True, 'unloaded': True}


def test_router_stop_leaves_a_router_gcc_did_not_start(tmp_path, monkeypatch):
    monkeypatch.setattr(router, 'PID_FILE', tmp_path / 'llama-router.pid')
    assert router.instances_action({'action': 'router_stop'}) == {'ok': True, 'stopped': False}
    (tmp_path / 'llama-router.pid').write_text('1')  # PID 1 is not our router.
    assert router.instances_action({'action': 'router_stop'}) == {'ok': True, 'stopped': False}
