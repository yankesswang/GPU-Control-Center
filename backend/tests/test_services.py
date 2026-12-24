import json
from contextlib import contextmanager
from types import SimpleNamespace
import httpx
import pytest
from app.placement import (
    attach_gpu_other_processes,
    attach_lmstudio_observations,
    attach_ollama_observations,
    build_lmstudio_gpu_config,
    extract_comfyui_models_from_paths,
    merge_comfyui_active_models,
    normalize_lmstudio_gpu_config,
    parse_nvidia_compute_apps,
    summarize_process_entry,
)
from app.runtimes import control_ollama, generate_ollama, resident_ollama, ExecutionUncertain
from app.services import (
    _lmstudio_sdk_load_mtp,
    _lmstudio_sdk_read_mtp,
    lmstudio_inventory,
    control_lmstudio,
    generate_lmstudio,
    comfyui_snapshot,
    comfyui_loaded_models_telemetry,
    comfyui_catalog_from_snapshot,
    comfyui_select_device_options,
    control_comfyui,
)


def client_for(handler):
    return httpx.Client(base_url='http://runtime.test', transport=httpx.MockTransport(handler))


def inventory(loaded=False):
    return {'models':[{'key':'test','type':'llm','display_name':'Test',
                       'loaded_instances':[{'id':'real-instance-id'}] if loaded else []}]}


@pytest.mark.parametrize('draft_tokens', [0, 2])
def test_lmstudio_sdk_loads_and_reads_mtp_config(draft_tokens):
    class Namespace:
        @contextmanager
        def _create_channel(self, endpoint):
            self.fields = endpoint.creation_params['loadConfigStack']['layers'][0]['config']['fields']
            yield SimpleNamespace(wait_for_result=lambda: SimpleNamespace(identifier='test'))

        def remote_call(self, endpoint, params):
            assert endpoint == 'getLoadConfig'
            assert params.to_dict()['specifier']['query']['identifier'] == 'test'
            return {'fields': self.fields}

    namespace = Namespace()
    assert _lmstudio_sdk_load_mtp(namespace, 'test', {'contextLength': 4096}, draft_tokens) == 'test'
    fields = {field['key']: field['value'] for field in namespace.fields}
    assert fields['llm.load.contextLength'] == 4096
    assert fields['llm.load.llama.speculativeDecoding.draftMtp'] is bool(draft_tokens)
    assert fields['llm.load.speculativeDecoding.draftMtp'] is bool(draft_tokens)
    if draft_tokens:
        assert fields['llm.load.llama.speculativeDecoding.draftMtpMaxTokens'] == draft_tokens
        assert fields['llm.load.speculativeDecoding.draftMaxTokens'] == draft_tokens
    assert _lmstudio_sdk_read_mtp(namespace, 'test') == draft_tokens


def test_lmstudio_mtp_missing_bundled_head_returns_download_prerequisite(monkeypatch):
    from lmstudio.json_api import LMStudioServerError

    from app import services
    from app.runtimes import MtpPrerequisiteError

    @contextmanager
    def sdk_factory(_):
        yield SimpleNamespace(llm=object())

    def load(*_):
        raise LMStudioServerError('MTP speculative decoding requires a GGUF model with a bundled supported MTP head.')

    monkeypatch.setattr(services, '_lmstudio_sdk_load_mtp', load)
    with client_for(lambda _: httpx.Response(200, json=inventory())) as client:
        with pytest.raises(MtpPrerequisiteError) as exc:
            control_lmstudio(
                client,
                {'model': 'lmstudio:test', 'parameters': {
                    'model_action': 'load', 'load_config': {'mtp_draft_tokens': 2},
                }},
                lambda **_: {'status': 'running'},
                sdk_client_factory=sdk_factory,
            )
    assert exc.value.prerequisite == 'model'


def test_lmstudio_mtp_requires_sdk_before_unloading():
    def handler(request):
        assert request.method == 'GET'
        return httpx.Response(200, json=inventory(loaded=True))

    with client_for(handler) as client, pytest.raises(RuntimeError, match='LM Studio SDK'):
        control_lmstudio(
            client,
            {'model': 'lmstudio:test', 'parameters': {
                'model_action': 'load', 'replace': True, 'load_config': {'mtp_draft_tokens': 2},
            }},
            lambda **_: {'status': 'running'},
        )


@pytest.mark.parametrize('action', ['load', 'unload'])
def test_lmstudio_controls_use_native_api_and_real_instance_ids(action):
    loaded = action == 'unload'
    def handler(request):
        nonlocal loaded
        if request.method == 'GET':
            return httpx.Response(200, json=inventory(loaded))
        body = json.loads(request.content)
        if action == 'unload':
            assert request.url.path == '/api/v1/models/unload'
            assert body == {'instance_id':'real-instance-id'}
        else:
            assert request.url.path == '/api/v1/models/load'
            assert body['model'] == 'test'
        loaded = action == 'load'
        return httpx.Response(200, json={'status':'loaded','instance_id':'real-instance-id'})
    reports = []
    with client_for(handler) as client:
        control_lmstudio(client, {'model':'lmstudio:test','parameters':{'model_action':action}}, lambda **p: reports.append(p) or {'status':'running'})
    assert reports[-1]['status'] == 'completed'
    assert reports[-1]['result']['loaded'] == (action == 'load')


def test_lmstudio_discovery_does_not_invent_memory_usage():
    with client_for(lambda r: httpx.Response(200, json=inventory(True))) as client:
        catalog, state = lmstudio_inventory(client)
    assert catalog[0]['runtime'] == 'lmstudio'
    assert state['loaded_models'][0] == {'name':'test','instance_id':'real-instance-id','size_bytes':None,'vram_bytes':None}


def test_lmstudio_rest_loaded_context_reaches_scheduler_limits():
    # A remote LM Studio app without SDK details (Emily-PC, 2026-12-15): the REST config is the only place the
    # loaded context appears; without it the scheduler assumed the 262144 catalog maximum.
    from app.context_guard import extract_node_model_context_limits
    body = {'models': [{'key': 'test', 'type': 'llm', 'max_context_length': 262144, 'loaded_instances': [{
        'id': 'real-instance-id',
        'config': {'context_length': 16384, 'parallel': 4, 'flash_attention': True, 'eval_batch_size': 2048},
    }]}]}
    with client_for(lambda r: httpx.Response(200, json=body)) as client:
        catalog, state = lmstudio_inventory(client)
    assert state['loaded_models'][0]['load_config'] == {
        'context_length': 16384, 'eval_batch_size': 2048, 'flash_attention': True,
    }
    warm, catalog_max = extract_node_model_context_limits({'lmstudio': state}, catalog)
    assert warm == {'lmstudio:test': 16384} and catalog_max == {'lmstudio:test': 262144}


def test_lmstudio_stream_requires_done_and_keeps_model_resident():
    calls, reports = [], []
    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Hello"}}]}\n\ndata: {"choices":[],"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n')
    with client_for(handler) as client:
        generate_lmstudio(client, {'model':'lmstudio:test','parameters':{'prompt':'Hi'}}, lambda **p: reports.append(p) or {'status':'running'})
    assert reports[-1]['result']['simulated'] is False
    assert reports[-1]['result']['text'] == 'Hello'
    assert reports[-1]['result']['tokens_generated'] == 1
    assert calls == ['/v1/chat/completions']
    with client_for(lambda r: httpx.Response(200, text='data: {"choices":[]}\n')) as client:
        with pytest.raises(ExecutionUncertain):
            generate_lmstudio(client, {'model':'lmstudio:test','parameters':{'prompt':'Hi'}}, lambda **p: {'status':'running'})


def test_model_control_network_uncertainty_retains_slot():
    def handler(request):
        raise httpx.ReadTimeout('uncertain', request=request)
    with client_for(handler) as client:
        with pytest.raises(ExecutionUncertain):
            control_lmstudio(client, {'model':'lmstudio:test','parameters':{'model_action':'load'}}, lambda **p: {'status':'running'})


def test_ollama_manual_residency_is_preserved_after_generation():
    reports = []
    def handler(request):
        if request.method == 'GET':
            return httpx.Response(200, json={'models':[{'name':'test'}]})
        assert json.loads(request.content)['keep_alive'] == -1
        return httpx.Response(200, text='{"done":true,"message":{"content":"Hi"},"eval_count":1}\n')
    with client_for(handler) as client:
        generate_ollama(client, {'model':'ollama:test','parameters':{'prompt':'Hi'},'keep_model_loaded':True}, lambda **p: reports.append(p) or {'status':'running'})
    assert reports[-1]['status'] == 'completed'
    assert reports[-1]['result']['model_released'] is False


@pytest.mark.parametrize('action', ['load', 'unload'])
def test_ollama_native_model_control(action):
    reports=[]
    def handler(request):
        if request.method=='POST':
            payload=json.loads(request.content)
            assert payload['messages']==[]
            assert payload['keep_alive']==(-1 if action=='load' else 0)
            return httpx.Response(200,json={'done':True})
        return httpx.Response(200,json={'models':[{'name':'test'}] if action=='load' else []})
    with client_for(handler) as client:
        control_ollama(client,{'model':'ollama:test','parameters':{'model_action':action}},lambda **p:reports.append(p) or {'status':'running'})
    assert reports[-1]['status']=='completed'


@pytest.mark.parametrize('action', ['load', 'unload'])
def test_ollama_embedding_model_control_uses_embed(action):
    reports, paths = [], []
    def handler(request):
        if request.method == 'POST':
            paths.append(request.url.path)
            if request.url.path == '/api/chat':
                return httpx.Response(400, json={'error': '"bge-m3:latest" does not support chat'})
            payload = json.loads(request.content)
            assert payload == {'model': 'bge-m3:latest', 'input': [], 'keep_alive': -1 if action == 'load' else 0}
            return httpx.Response(200, json={'model': 'bge-m3:latest', 'embeddings': []})
        return httpx.Response(200, json={'models': [{'name': 'bge-m3:latest'}] if action == 'load' else []})
    with client_for(handler) as client:
        control_ollama(client, {'model': 'ollama:bge-m3:latest', 'parameters': {'model_action': action}},
                       lambda **p: reports.append(p) or {'status': 'running'})
    assert paths == ['/api/chat', '/api/embed']
    assert reports[-1]['status'] == 'completed'


def test_comfyui_snapshot_is_read_only_and_does_not_forward_workflows():
    def handler(request):
        assert request.method == 'GET'
        return httpx.Response(200,json={
            '/system_stats':{'system':{'comfyui_version':'test','argv':['private']},'devices':[]},
            '/queue':{'queue_running':[[0,'prompt-id',{'secret':'workflow'}]],'queue_pending':[]},
            '/models':['checkpoints'], '/models/checkpoints':['model.safetensors'],
        }[request.url.path])
    with client_for(handler) as client:
        state = comfyui_snapshot(client)
    assert state['running']==[{'id':'prompt-id'}]
    assert state['model_groups'][0]['files']==['model.safetensors']
    assert 'secret' not in json.dumps(state) and 'private' not in json.dumps(state)


def test_comfyui_failure_does_not_report_empty_queue_as_fact():
    with client_for(lambda r:httpx.Response(503)) as client:
        state=comfyui_snapshot(client)
    assert state['status']=='offline'
    assert state['queue_status']=='unavailable'
    assert 'running' not in state


class FakeSdkHandle:
    def __init__(self, identifier, path, load_config):
        self.identifier = identifier
        self._info = {'identifier': identifier, 'path': path}
        self._cfg = load_config

    def get_info(self):
        return self._info

    def get_load_config(self):
        return self._cfg


class FakeSdkNamespace:
    def __init__(self, calls, kind, on_load):
        self._calls = calls
        self._kind = kind
        self._on_load = on_load

    def load_new_instance(self, model_key, instance_identifier=None, ttl=None, config=None):
        self._calls.append((self._kind, model_key, instance_identifier, ttl, config))
        self._on_load(model_key, config)


class FakeSdkClient:
    def __init__(self, calls, loaded_handles, on_load):
        self.llm = FakeSdkNamespace(calls, 'llm', on_load)
        self.embedding = FakeSdkNamespace(calls, 'embedding', on_load)
        self._loaded_handles = loaded_handles

    def list_loaded_models(self):
        return list(self._loaded_handles())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_lmstudio_gpu_config_build_and_normalize():
    cfg_single = build_lmstudio_gpu_config([1], [0, 1])
    assert cfg_single == {'ratio': 1.0, 'mainGpu': 1, 'splitStrategy': 'favorMainGpu', 'disabledGpus': [0]}
    norm_single = normalize_lmstudio_gpu_config({'gpu': cfg_single}, [0, 1])
    assert norm_single['mode'] == 'pinned'
    assert norm_single['gpu_indices'] == [1]
    assert norm_single['disabled_gpus'] == [0]

    cfg_auto = build_lmstudio_gpu_config(None, [0, 1])
    assert cfg_auto == {'ratio': 1.0, 'splitStrategy': 'evenly', 'disabledGpus': []}
    norm_auto = normalize_lmstudio_gpu_config({'gpu': cfg_auto}, [0, 1])
    assert norm_auto['mode'] == 'auto'
    assert norm_auto['gpu_indices'] == [0, 1]


def test_lmstudio_sdk_load_targets_gpu_and_replaces_existing_instance():
    loaded = True
    current_cfg = {'gpu': {'ratio': 1.0, 'splitStrategy': 'evenly', 'disabledGpus': []}}
    sdk_calls = []
    unloads = []

    def handler(request):
        nonlocal loaded
        if request.method == 'GET':
            return httpx.Response(200, json=inventory(loaded))
        if request.url.path == '/api/v1/models/unload':
            unloads.append(json.loads(request.content))
            loaded = False
            return httpx.Response(200, json={'status': 'unloaded'})
        raise AssertionError(f'Unexpected REST path {request.url.path}')

    def on_load(model_key, config):
        nonlocal loaded, current_cfg
        loaded = True
        current_cfg = config

    def factory(_url):
        return FakeSdkClient(
            sdk_calls,
            lambda: [FakeSdkHandle('real-instance-id', 'unsloth/test/test.gguf', current_cfg)] if loaded else [],
            on_load,
        )

    reports = []
    with client_for(handler) as client:
        control_lmstudio(
            client,
            {'model': 'lmstudio:test', 'parameters': {'model_action': 'load', 'gpu_indices': [1], 'replace': True}},
            lambda **p: reports.append(p) or {'status': 'running'},
            lmstudio_url='http://127.0.0.1:1234',
            available_gpu_indices=[0, 1],
            sdk_client_factory=factory,
        )

    assert unloads == [{'instance_id': 'real-instance-id'}]
    assert len(sdk_calls) == 1
    assert sdk_calls[0][0] == 'llm'
    assert sdk_calls[0][4]['gpu'] == {'ratio': 1.0, 'mainGpu': 1, 'splitStrategy': 'favorMainGpu', 'disabledGpus': [0]}
    assert reports[-1]['status'] == 'completed'
    assert reports[-1]['result']['requested_gpu_indices'] == [1]
    assert reports[-1]['result']['configured_placement']['mode'] == 'pinned'
    assert reports[-1]['result']['configured_placement']['gpu_indices'] == [1]


def test_process_observation_separates_configured_and_observed_gpus():
    csv_output = '\n'.join([
        'GPU-AAA, 1001, /home/u/.lmstudio/.internal/utils/node, 386',
        'GPU-BBB, 1001, /home/u/.lmstudio/.internal/utils/node, 3074',
        'GPU-AAA, 2002, /usr/lib/ollama/llama-server, 1328',
    ])
    procs = parse_nvidia_compute_apps(csv_output, {'GPU-AAA': 0, 'GPU-BBB': 1})
    procs[1001]['cmdline'] = 'node llmworker.js'
    procs[1001]['paths'] = {'/home/u/.lmstudio/models/unsloth/Qwen/model.gguf'}
    procs[2002]['cmdline'] = '/usr/lib/ollama/llama-server --model /home/u/.ollama/models/blobs/sha256-abc123'
    procs[2002]['paths'] = {'/home/u/.ollama/models/blobs/sha256-abc123'}

    lms_enriched = attach_lmstudio_observations(
        [{'name': 'qwen', 'instance_id': 'inst-1', 'size_bytes': None, 'vram_bytes': None,
          'configured_placement': {'mode': 'pinned', 'gpu_indices': [1], 'disabled_gpus': [0]}}],
        procs,
        {'inst-1': 'unsloth/Qwen/model.gguf'},
    )
    assert lms_enriched[0]['observed_status'] == 'observed'
    assert lms_enriched[0]['observed_gpus'] == [
        {'index': 1, 'memory_used_mb': 3074.0},
        {'index': 0, 'memory_used_mb': 386.0},
    ]

    ollama_enriched = attach_ollama_observations(
        [{'name': 'qwen2.5:0.5b', 'size_bytes': 900, 'vram_bytes': 900}],
        procs,
        {'qwen2.5:0.5b': '/home/u/.ollama/models/blobs/sha256-abc123'},
    )
    assert ollama_enriched[0]['configured_placement'] is None
    assert ollama_enriched[0]['observed_status'] == 'observed'
    assert ollama_enriched[0]['observed_gpus'] == [{'index': 0, 'memory_used_mb': 1328.0}]


def test_ollama_resident_attaches_observed_gpus_via_show():
    procs = {
        2002: {
            'pid': 2002,
            'process_name': '/home/u/.local/ollama/llama-server',
            'cmdline': 'llama-server --model /home/u/.ollama/models/blobs/sha256-xyz',
            'paths': set(),
            'gpus': [{'index': 1, 'memory_used_mb': 1024.0}],
        }
    }
    def handler(request):
        if request.url.path == '/api/ps':
            return httpx.Response(200, json={'models': [{'name': 'tiny', 'size': 1000, 'size_vram': 1000}]})
        if request.url.path == '/api/show':
            return httpx.Response(200, json={'modelfile': 'FROM /home/u/.ollama/models/blobs/sha256-xyz\n'})
        raise AssertionError(request.url.path)
    with client_for(handler) as client:
        state = resident_ollama(client, gpu_processes=procs, blob_cache={})
    assert state['loaded_models'][0]['observed_gpus'] == [{'index': 1, 'memory_used_mb': 1024.0}]
    assert state['loaded_models'][0]['configured_placement'] is None


def test_comfyui_catalog_and_control_load_unload():
    snap = {
        'status': 'online',
        'model_groups': [
            {'folder': 'diffusion_models', 'status': 'online', 'files': ['flux.safetensors']},
            {'folder': 'unet_gguf', 'status': 'online', 'files': ['qwen.gguf']},
            {'folder': 'loras', 'status': 'online', 'files': ['style.safetensors']},
        ],
    }
    catalog = comfyui_catalog_from_snapshot(snap)
    assert [m['id'] for m in catalog] == ['comfyui:flux.safetensors', 'comfyui:qwen.gguf']

    calls = []
    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path == '/models/diffusion_models':
            return httpx.Response(200, json=['flux.safetensors'])
        if request.url.path == '/object_info/SelectModelDevice':
            return httpx.Response(200, json={'SelectModelDevice': {}})
        if request.url.path == '/object_info/GCCLoadToGPU':
            return httpx.Response(404)
        if request.url.path == '/free':
            assert json.loads(request.content) == {'unload_models': True, 'free_memory': True}
            return httpx.Response(200)
        if request.url.path == '/gcc/loaded_models':
            return httpx.Response(200, json={'models': []})
        if request.url.path == '/prompt':
            body = json.loads(request.content)['prompt']
            assert body['1']['class_type'] == 'UNETLoader'
            assert body['1']['inputs']['unet_name'] == 'flux.safetensors'
            assert body['2']['class_type'] == 'SelectModelDevice'
            assert body['2']['inputs']['device'] == 'gpu:1'
            return httpx.Response(200, json={'prompt_id': 'p-123', 'node_errors': {}})
        if request.url.path == '/history/p-123':
            return httpx.Response(200, json={'p-123': {'status': {'status_str': 'success', 'completed': True}}})
        raise AssertionError(request.url.path)

    reports = []
    with client_for(handler) as client:
        control_comfyui(
            client,
            {'model': 'comfyui:flux.safetensors', 'parameters': {'model_action': 'load', 'gpu_indices': [1], 'replace': True}},
            lambda **p: reports.append(p) or {'status': 'running'},
        )
    assert reports[-1]['status'] == 'completed'
    assert reports[-1]['result']['loaded'] is True
    assert reports[-1]['result']['target_device'] == 'gpu:1'
    assert ('POST', '/free') in calls

    unload_reports = []
    with client_for(handler) as client:
        control_comfyui(
            client,
            {'model': 'comfyui:*', 'parameters': {'model_action': 'unload'}},
            lambda **p: unload_reports.append(p) or {'status': 'running'},
        )
    assert unload_reports[-1]['status'] == 'completed'
    assert unload_reports[-1]['result']['cleared_all_cache'] is True


def test_comfyui_catalog_indexes_text_encoders_and_clip():
    snap = {
        'status': 'online',
        'model_groups': [
            {'folder': 'diffusion_models', 'status': 'online', 'files': ['flux.safetensors']},
            {'folder': 'text_encoders', 'status': 'online', 'files': ['qwen_3_4b.safetensors']},
            {'folder': 'clip', 'status': 'online', 'files': ['clip_l.safetensors', 'qwen_3_4b.safetensors']},
            {'folder': 'loras', 'status': 'online', 'files': ['style.safetensors']},
        ],
    }
    catalog = comfyui_catalog_from_snapshot(snap)
    assert [(m['id'], m['model_type']) for m in catalog] == [
        ('comfyui:flux.safetensors', 'diffusion'),
        ('comfyui:qwen_3_4b.safetensors', 'text_encoder'),
        ('comfyui:clip_l.safetensors', 'text_encoder'),
    ]


@pytest.mark.parametrize(
    'model_file,folder,explicit_clip_type,expected_clip_type',
    [
        ('qwen_3_4b.safetensors', 'text_encoders', 'qwen_image', 'qwen_image'),
        ('qwen3vl_fp8.safetensors', 'text_encoders', None, 'qwen_image'),
        ('minimax_enc.safetensors', 'text_encoders', None, 'minimax'),
        ('clip_l.safetensors', 'clip', None, 'stable_diffusion'),
        ('clip_l.safetensors', 'clip', 'sd3', 'sd3'),
    ],
)
def test_comfyui_control_loads_text_encoder_via_clip_loader_without_select_device(
    model_file, folder, explicit_clip_type, expected_clip_type
):
    submitted_prompts = []
    called_paths = []

    def handler(request):
        called_paths.append(request.url.path)
        if request.url.path == f'/models/{folder}':
            return httpx.Response(200, json=[model_file])
        if request.url.path.startswith('/models/'):
            return httpx.Response(200, json=[])
        if request.url.path == '/object_info/GCCLoadToGPU':
            return httpx.Response(404)
        if request.url.path == '/prompt':
            body = json.loads(request.content)['prompt']
            submitted_prompts.append(body)
            return httpx.Response(200, json={'prompt_id': 'clip-1', 'node_errors': {}})
        if request.url.path == '/history/clip-1':
            return httpx.Response(200, json={'clip-1': {'status': {'status_str': 'success', 'completed': True}}})
        raise AssertionError(f'Unexpected path: {request.url.path}')

    params = {'model_action': 'load', 'gpu_indices': [0]}
    if explicit_clip_type is not None:
        params['clip_type'] = explicit_clip_type

    reports = []
    with client_for(handler) as client:
        control_comfyui(
            client,
            {'model': f'comfyui:{model_file}', 'parameters': params},
            lambda **p: reports.append(p) or {'status': 'running'},
        )

    assert '/object_info/SelectModelDevice' not in called_paths
    assert len(submitted_prompts) == 1
    prompt = submitted_prompts[0]
    assert list(prompt.keys()) == ['1', '2']
    assert prompt['1'] == {
        'class_type': 'CLIPLoader',
        'inputs': {'clip_name': model_file, 'type': expected_clip_type, 'device': 'default'},
    }
    assert prompt['2'] == {
        'class_type': 'PreviewAny',
        'inputs': {'source': ['1', 0]},
    }
    assert reports[-1]['status'] == 'completed'
    assert reports[-1]['result']['loaded'] is True
    assert reports[-1]['result']['clip_type'] == expected_clip_type
    assert reports[-1]['result']['target_device'] == 'default'


def test_comfyui_single_gpu_select_model_device_fallback_and_rejection():
    single_gpu_object_info = {
        'SelectModelDevice': {
            'input': {
                'required': {
                    'model': ['MODEL'],
                    'device': [['default', 'cpu'], {'default': 'default'}],
                }
            }
        }
    }
    submitted = []

    def handler(request):
        if request.url.path == '/models/diffusion_models':
            return httpx.Response(200, json=['z_image.safetensors'])
        if request.url.path == '/object_info/SelectModelDevice':
            return httpx.Response(200, json=single_gpu_object_info)
        if request.url.path == '/object_info/GCCLoadToGPU':
            return httpx.Response(404)
        if request.url.path == '/prompt':
            body = json.loads(request.content)['prompt']
            submitted.append(body)
            return httpx.Response(200, json={'prompt_id': 'single-1', 'node_errors': {}})
        if request.url.path == '/history/single-1':
            return httpx.Response(200, json={'single-1': {'status': {'status_str': 'success', 'completed': True}}})
        raise AssertionError(f'Unexpected path: {request.url.path}')

    with client_for(handler) as client:
        assert comfyui_select_device_options(client) == ['default', 'cpu']
        reports = []
        control_comfyui(
            client,
            {'model': 'comfyui:z_image.safetensors', 'parameters': {'model_action': 'load', 'gpu_indices': [0]}},
            lambda **p: reports.append(p) or {'status': 'running'},
        )
    assert len(submitted) == 1
    assert 'SelectModelDevice' not in json.dumps(submitted[0])
    assert submitted[0]['1']['class_type'] == 'UNETLoader'
    assert submitted[0]['2'] == {'class_type': 'PreviewAny', 'inputs': {'source': ['1', 0]}}
    assert reports[-1]['status'] == 'completed'
    assert reports[-1]['result']['target_device'] == 'gpu:0 (default)'
    assert reports[-1]['result']['requested_gpu_indices'] == [0]

    # Requesting gpu:1 on a single-GPU host must still fail cleanly.
    with client_for(handler) as client:
        with pytest.raises(RuntimeError, match='gpu:1'):
            control_comfyui(
                client,
                {'model': 'comfyui:z_image.safetensors', 'parameters': {'model_action': 'load', 'gpu_indices': [1]}},
                lambda **p: {'status': 'running'},
            )

    # Absent SelectModelDevice must still fail cleanly even for gpu_indices=[0].
    def no_select_handler(request):
        if request.url.path == '/models/diffusion_models':
            return httpx.Response(200, json=['z_image.safetensors'])
        if request.url.path == '/object_info/SelectModelDevice':
            return httpx.Response(404)
        if request.url.path == '/object_info/GCCLoadToGPU':
            return httpx.Response(404)
        raise AssertionError(f'Unexpected path: {request.url.path}')

    with client_for(no_select_handler) as client:
        assert comfyui_select_device_options(client) is None
        with pytest.raises(RuntimeError, match='SelectModelDevice'):
            control_comfyui(
                client,
                {'model': 'comfyui:z_image.safetensors', 'parameters': {'model_action': 'load', 'gpu_indices': [0]}},
                lambda **p: {'status': 'running'},
            )


def test_other_gpu_processes_summarizes_safely_and_excludes_matched_llm():
    csv_output = '\n'.join([
        'GPU-AAA, 1001, /home/u/.lmstudio/.internal/utils/node, 3410',
        'GPU-AAA, 2001, /home/u/Project/LiveTalking/tts_server/.venv/bin/python, 5118',
        'GPU-AAA, 2002, .venv/bin/python, 548',
        'GPU-BBB, 2003, .venv/bin/python, 9174',
    ])
    procs = parse_nvidia_compute_apps(csv_output, {'GPU-AAA': 0, 'GPU-BBB': 1})
    procs[1001].update(cmdline='node llmworker.js', cwd='/home/u', paths={'/home/u/.lmstudio/models/qwen.gguf'})
    procs[2001].update(
        cmdline='.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8091 --api-key super-secret-token',
        cwd='/home/u/Project/LiveTalking/tts_server',
        paths=set(),
    )
    procs[2002].update(
        cmdline='.venv/bin/python main.py --listen 127.0.0.1 --port 8188 --enable-triton-backend',
        cwd='/home/u/ComfyUI',
        paths=set(),
    )
    procs[2003].update(
        cmdline='.venv/bin/python app.py --model musetalk --listenport 8012 --token my-secret',
        cwd='/home/u/Project/LiveTalking',
        paths=set(),
    )

    matched = set()
    attach_lmstudio_observations(
        [{'name': 'qwen', 'instance_id': 'inst-1', 'size_bytes': None, 'vram_bytes': None}],
        procs,
        {'inst-1': 'qwen.gguf'},
        matched_pids=matched,
    )
    assert matched == {1001}

    gpus = [{'index': 0, 'name': 'RTX 4090'}, {'index': 1, 'name': 'RTX 4090'}]
    attach_gpu_other_processes(gpus, procs, exclude_pids=matched)

    assert [p['pid'] for p in gpus[0]['other_processes']] == [2001, 2002]
    assert gpus[0]['other_processes'][0] == {
        'pid': 2001, 'label': 'tts_server (:8091)', 'category': 'external', 'memory_used_mb': 5118.0,
    }
    assert gpus[0]['other_processes'][1] == {
        'pid': 2002, 'label': 'ComfyUI (:8188)', 'category': 'comfyui', 'memory_used_mb': 548.0,
    }
    assert gpus[1]['other_processes'] == [{
        'pid': 2003, 'label': 'LiveTalking · musetalk (:8012)', 'category': 'external', 'memory_used_mb': 9174.0,
    }]
    serialized = json.dumps(gpus)
    assert 'super-secret-token' not in serialized
    assert 'my-secret' not in serialized
    assert summarize_process_entry({'process_name': '/usr/bin/blender', 'cmdline': 'blender --background'}) == ('blender', 'external')


def test_comfyui_active_models_from_queue_and_history_without_leaking_prompts():
    workflow = {
        'unet': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'minimax_h3.safetensors', 'weight_dtype': 'default'}},
        'clip': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'qwen3vl.safetensors', 'type': 'minimax'}},
        'lora': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['unet', 0], 'lora_name': 'turbo_lora.safetensors'}},
        'vae': {'class_type': 'VAELoader', 'inputs': {'vae_name': 'video_vae.safetensors'}},
        'img': {'class_type': 'LoadImage', 'inputs': {'image': 'private_user_photo.png'}},
        'cond': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'super secret prompt text'}},
    }
    def running_handler(request):
        return httpx.Response(200, json={
            '/system_stats': {'system': {'comfyui_version': '0.45.0'}, 'devices': [{'index': 0, 'torch_vram_total': 1024}]},
            '/queue': {'queue_running': [[0, 'p-1', workflow]], 'queue_pending': []},
            '/models': ['diffusion_models', 'text_encoders', 'loras', 'vae'],
            '/models/diffusion_models': ['minimax_h3.safetensors'],
            '/models/text_encoders': ['qwen3vl.safetensors'],
            '/models/loras': ['turbo_lora.safetensors'],
            '/models/vae': ['video_vae.safetensors'],
        }[request.url.path])
    with client_for(running_handler) as client:
        snap = comfyui_snapshot(client)
    assert snap['active_models_source'] == 'queue'
    assert [(m['role'], m['name']) for m in snap['active_models']] == [
        ('diffusion', 'minimax_h3.safetensors'),
        ('text_encoder', 'qwen3vl.safetensors'),
        ('lora', 'turbo_lora.safetensors'),
        ('vae', 'video_vae.safetensors'),
    ]
    dumped = json.dumps(snap)
    assert 'super secret prompt text' not in dumped
    assert 'private_user_photo.png' not in dumped

    def idle_history_handler(request):
        path = request.url.path
        if path == '/history':
            return httpx.Response(200, json={'p-1': {'prompt': [1, 'p-1', workflow]}})
        return httpx.Response(200, json={
            '/system_stats': {'system': {'comfyui_version': '0.45.0'}, 'devices': [{'index': 0, 'torch_vram_total': 2048}]},
            '/queue': {'queue_running': [], 'queue_pending': []},
            '/models': ['diffusion_models'],
            '/models/diffusion_models': ['minimax_h3.safetensors'],
        }[path])
    with client_for(idle_history_handler) as client:
        idle_snap = comfyui_snapshot(client)
    assert idle_snap['active_models_source'] == 'history'
    assert idle_snap['active_models'][0] == {'name': 'minimax_h3.safetensors', 'role': 'diffusion', 'folder': 'diffusion_models'}


def test_comfyui_proc_paths_and_multi_gpu_attachment():
    paths = {
        '/home/u/ComfyUI/models/diffusion_models/flux_dev.safetensors',
        '/home/u/ComfyUI/models/text_encoders/t5xxl.safetensors',
        '/home/u/ComfyUI/models/vae/ae.safetensors',
        '/home/u/ComfyUI/.venv/lib/python3.12/site-packages/safetensors/_safetensors_rust.abi3.so',
        '/home/u/ComfyUI/models/custom_nodes/ignore_me.pt',
    }
    extracted = extract_comfyui_models_from_paths(paths)
    assert extracted == [
        {'name': 'flux_dev.safetensors', 'role': 'diffusion', 'folder': 'diffusion_models'},
        {'name': 't5xxl.safetensors', 'role': 'text_encoder', 'folder': 'text_encoders'},
        {'name': 'ae.safetensors', 'role': 'vae', 'folder': 'vae'},
    ]
    assert '/home/u/' not in json.dumps(extracted)

    procs = {
        27203: {
            'pid': 27203,
            'process_name': '.venv/bin/python',
            'cmdline': '.venv/bin/python main.py --listen 127.0.0.1 --port 8188',
            'cwd': '/home/u/ComfyUI',
            'paths': paths,
            'gpus': [
                {'index': 0, 'memory_used_mb': 22664.0},
                {'index': 1, 'memory_used_mb': 386.0},
            ],
        }
    }
    comfy_snap = {
        'status': 'online',
        'devices': [
            {'index': 0, 'torch_vram_total': 1073741824},
            {'index': 1, 'torch_vram_total': 0},
        ],
        'active_models': [],
        'active_models_source': 'none',
    }
    merge_comfyui_active_models(comfy_snap, procs, comfyui_url='http://127.0.0.1:8188')
    assert comfy_snap['active_models_source'] == 'process'
    assert [m['name'] for m in comfy_snap['active_models']] == ['flux_dev.safetensors', 't5xxl.safetensors', 'ae.safetensors']

    gpus = [{'index': 0, 'name': 'RTX 4090'}, {'index': 1, 'name': 'RTX 4090'}]
    attach_gpu_other_processes(gpus, procs, comfyui=comfy_snap, comfyui_url='http://127.0.0.1:8188')
    # GPU 0 has the actual VRAM allocation and receives the model list.
    assert [m['name'] for m in gpus[0]['other_processes'][0]['models']] == [
        'flux_dev.safetensors', 't5xxl.safetensors', 'ae.safetensors',
    ]
    # GPU 1 only has CUDA context overhead (386 MiB, torch_vram_total=0) and should not claim the model.
    assert 'models' not in gpus[1]['other_processes'][0]


def test_comfyui_restricted_to_one_gpu_maps_its_device_zero_to_the_physical_gpu():
    # z890: ComfyUI runs with CUDA_VISIBLE_DEVICES=3, so it reports its models on cuda:0.
    procs = {
        103592: {
            'pid': 103592,
            'process_name': '.venv/bin/python',
            'cmdline': '.venv/bin/python main.py --listen 0.0.0.0 --port 8188',
            'cwd': '/home/u/ComfyUI',
            'paths': set(),
            'gpus': [{'index': 3, 'memory_used_mb': 23106.0}],
        }
    }
    comfy_snap = {
        'status': 'online',
        'loaded_models_telemetry': 'online',
        'devices': [{'index': 0, 'torch_vram_total': 33554432, 'torch_vram_free': 17837004}],
        'active_models': [
            {'name': 'minimax_h3_image.safetensors', 'role': 'diffusion', 'gpu_index': 0,
             'vram_bytes': 20972723228, 'memory_source': 'comfyui_internal'},
            {'name': 'minimax_h3_image_vae.safetensors', 'role': 'vae', 'gpu_index': 0,
             'vram_bytes': 939681164, 'memory_source': 'comfyui_internal'},
        ],
    }
    gpus = [{'index': i, 'name': 'RTX 4090'} for i in range(4)]
    attach_gpu_other_processes(gpus, procs, comfyui=comfy_snap, comfyui_url='http://10.0.0.5:8188')
    comfy_row = gpus[3]['other_processes'][0]
    assert comfy_row['category'] == 'comfyui'
    assert [m['name'] for m in comfy_row['models']] == ['minimax_h3_image.safetensors', 'minimax_h3_image_vae.safetensors']
    assert all(m['gpu_index'] == 3 for m in comfy_row['models'])
    # The shared snapshot keeps ComfyUI's own numbering.
    assert comfy_snap['active_models'][0]['gpu_index'] == 0


def test_comfyui_internal_vram_telemetry_merges_and_routes_per_gpu():
    def handler(request):
        if request.url.path == '/gcc/loaded_models':
            return httpx.Response(200, json={
                'schema_version': 1,
                'models': [
                    {
                        'name': 'minimax_h3.safetensors',
                        'files': ['minimax_h3.safetensors'],
                        'role': 'diffusion',
                        'folder': 'diffusion_models',
                        'device': 'cuda:0',
                        'gpu_index': 0,
                        'vram_bytes': 18 * 1024**3,
                        'total_bytes': 20 * 1024**3,
                        'offloaded_bytes': 2 * 1024**3,
                        'ram_bytes': 2 * 1024**3,
                        'is_dynamic': True,
                        'currently_used': True,
                        'name_source': 'cached_init',
                    },
                    {
                        'name': 'qwen3vl.safetensors',
                        'files': ['qwen3vl.safetensors'],
                        'role': 'text_encoder',
                        'folder': 'text_encoders',
                        'device': 'cuda:0',
                        'gpu_index': 0,
                        'vram_bytes': 0,
                        'total_bytes': 15 * 1024**3,
                        'offloaded_bytes': 15 * 1024**3,
                        'ram_bytes': 15 * 1024**3,
                        'is_dynamic': True,
                        'currently_used': False,
                        'name_source': 'cached_init',
                    },
                    {
                        'name': 'video_vae.safetensors',
                        'files': ['video_vae.safetensors'],
                        'role': 'vae',
                        'folder': 'vae',
                        'device': 'cuda:1',
                        'gpu_index': 1,
                        'vram_bytes': 2 * 1024**3,
                        'total_bytes': 2 * 1024**3,
                        'offloaded_bytes': 0,
                        'ram_bytes': 0,
                        'is_dynamic': False,
                        'currently_used': False,
                        'name_source': 'cached_init',
                    },
                ],
            })
        return httpx.Response(404)

    with client_for(handler) as client:
        telemetry = comfyui_loaded_models_telemetry(client)
    assert telemetry is not None
    assert [m['name'] for m in telemetry] == ['minimax_h3.safetensors', 'video_vae.safetensors', 'qwen3vl.safetensors']
    assert telemetry[0]['vram_bytes'] == 18 * 1024**3
    assert telemetry[0]['memory_source'] == 'comfyui_internal'

    with client_for(lambda _r: httpx.Response(404)) as client:
        assert comfyui_loaded_models_telemetry(client) is None

    procs = {
        27203: {
            'pid': 27203,
            'process_name': '.venv/bin/python',
            'cmdline': '.venv/bin/python main.py --listen 127.0.0.1 --port 8188',
            'cwd': '/home/u/ComfyUI',
            'paths': {
                '/home/u/ComfyUI/models/diffusion_models/minimax_h3.safetensors',
                '/home/u/ComfyUI/models/loras/turbo_lora.safetensors',
                '/home/u/ComfyUI/models/text_encoders/qwen3vl.safetensors',
                '/home/u/ComfyUI/models/vae/video_vae.safetensors',
            },
            'gpus': [
                {'index': 0, 'memory_used_mb': 19500.0},
                {'index': 1, 'memory_used_mb': 2400.0},
            ],
        }
    }
    snap = {
        'status': 'online',
        'devices': [{'index': 0, 'torch_vram_total': 1024}, {'index': 1, 'torch_vram_total': 1024}],
        'loaded_models_telemetry': 'online',
        'loaded_models': telemetry,
        'active_models': [],
        'active_models_source': 'none',
    }
    merge_comfyui_active_models(snap, procs, comfyui_url='http://127.0.0.1:8188')
    assert snap['active_models_source'] == 'telemetry'
    by_name = {m['name']: m for m in snap['active_models']}
    assert by_name['minimax_h3.safetensors']['vram_bytes'] == 18 * 1024**3
    assert by_name['qwen3vl.safetensors']['vram_bytes'] == 0
    assert by_name['qwen3vl.safetensors']['offloaded_bytes'] == 15 * 1024**3
    assert 'turbo_lora.safetensors' in by_name

    gpus = [{'index': 0, 'name': 'RTX 4090'}, {'index': 1, 'name': 'RTX 4090'}]
    attach_gpu_other_processes(gpus, procs, comfyui=snap, comfyui_url='http://127.0.0.1:8188')
    gpu0_names = [m['name'] for m in gpus[0]['other_processes'][0]['models']]
    gpu1_names = [m['name'] for m in gpus[1]['other_processes'][0]['models']]
    assert 'minimax_h3.safetensors' in gpu0_names
    assert 'qwen3vl.safetensors' in gpu0_names
    assert 'video_vae.safetensors' not in gpu0_names
    assert 'video_vae.safetensors' in gpu1_names
    assert 'minimax_h3.safetensors' not in gpu1_names


def test_comfyui_unloaded_telemetry_clears_stale_history_models():
    procs = {
        358594: {
            'pid': 358594,
            'process_name': '.venv/bin/python',
            'cmdline': '.venv/bin/python main.py --listen 127.0.0.1 --port 8188',
            'cwd': '/home/u/ComfyUI',
            'paths': set(),
            'gpus': [
                {'index': 0, 'memory_used_mb': 630.0},
                {'index': 1, 'memory_used_mb': 386.0},
            ],
        }
    }
    snap = {
        'status': 'online',
        'running': [],
        'devices': [
            {'index': 0, 'torch_vram_total': 134217728, 'torch_vram_free': 124649408},
            {'index': 1, 'torch_vram_total': 0, 'torch_vram_free': 0},
        ],
        'loaded_models_telemetry': 'online',
        'loaded_models': [],
        'active_models': [
            {'name': 'minimax_h3_image_pruned_int8_convrot.safetensors', 'role': 'diffusion', 'folder': 'diffusion_models'},
            {'name': 'minimax_h3_image_vae_fp16.safetensors', 'role': 'vae', 'folder': 'vae'},
        ],
        'active_models_source': 'history',
    }
    merge_comfyui_active_models(snap, procs, comfyui_url='http://127.0.0.1:8188')
    assert snap['active_models'] == []
    assert snap['active_models_source'] == 'none'

    gpus = [{'index': 0, 'name': 'RTX 4090'}, {'index': 1, 'name': 'RTX 4090'}]
    attach_gpu_other_processes(gpus, procs, comfyui=snap, comfyui_url='http://127.0.0.1:8188')
    assert 'models' not in gpus[0]['other_processes'][0]
    assert 'models' not in gpus[1]['other_processes'][0]

    # Without telemetry, an empty 128 MiB cudaMallocAsync pool (only ~9 MiB allocated) must also not resurrect history.
    snap_no_telemetry = {
        **snap,
        'loaded_models_telemetry': 'unavailable',
        'active_models': [
            {'name': 'minimax_h3_image_pruned_int8_convrot.safetensors', 'role': 'diffusion', 'folder': 'diffusion_models'},
        ],
        'active_models_source': 'history',
    }
    merge_comfyui_active_models(snap_no_telemetry, procs, comfyui_url='http://127.0.0.1:8188')
    assert snap_no_telemetry['active_models'] == []
    assert snap_no_telemetry['active_models_source'] == 'none'


def test_comfyui_control_load_uses_gcc_load_to_gpu_when_available():
    submitted = []

    def handler(request):
        path = request.url.path
        if path == '/models/diffusion_models':
            return httpx.Response(200, json=['minimax_h3.safetensors'])
        if path == '/object_info/GCCLoadToGPU':
            return httpx.Response(200, json={'GCCLoadToGPU': {'input': {'required': {'source': ['*', {}]}}}})
        if path == '/object_info/SelectModelDevice':
            return httpx.Response(200, json={
                'SelectModelDevice': {'input': {'required': {'device': ['COMBO', {'options': ['default', 'gpu:0', 'gpu:1']}]}}}
            })
        if path == '/prompt':
            body = json.loads(request.content)
            submitted.append(body['prompt'])
            return httpx.Response(200, json={'prompt_id': 'p-vram'})
        if path == '/history/p-vram':
            return httpx.Response(200, json={'p-vram': {'status': {'status_str': 'success', 'completed': True}}})
        return httpx.Response(404)

    reports = []
    with client_for(handler) as client:
        control_comfyui(
            client,
            {'model': 'comfyui:minimax_h3.safetensors', 'parameters': {'model_action': 'load', 'gpu_indices': [1]}},
            lambda **p: reports.append(p) or {'status': 'running'},
        )
    assert reports[-1]['status'] == 'completed'
    assert reports[-1]['result']['cache_mode'] == 'comfyui_vram'
    assert submitted[0]['2'] == {'class_type': 'SelectModelDevice', 'inputs': {'model': ['1', 0], 'device': 'gpu:1'}}
    assert submitted[0]['3'] == {'class_type': 'GCCLoadToGPU', 'inputs': {'source': ['2', 0]}}


def test_external_script_using_comfyui_venv_is_not_mislabeled_as_comfyui():
    from app.placement import summarize_process_entry

    proc = {
        'pid': 839070,
        'process_name': '/opt/ComfyUI/.venv/bin/python',
        'cmdline': '/opt/ComfyUI/.venv/bin/python /opt/projects/custom-app/scripts/sam_server.py',
        'cwd': '/opt/projects/custom-app',
    }
    label, category = summarize_process_entry(proc)
    assert category == 'external'
    assert 'custom-app' in label
    assert 'sam_server.py' in label


def test_lmstudio_generate_forwards_all_sampling_parameters_and_system_prompt():
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{"reasoning_content":"Think..."}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"Answer"}}]}\n\n'
                'data: {"choices":[],"usage":{"completion_tokens":12}}\n\n'
                'data: [DONE]\n\n'
            ),
        )

    reports = []
    with client_for(handler) as client:
        generate_lmstudio(
            client,
            {
                'model': 'lmstudio:qwen3.5',
                'parameters': {
                    'prompt': 'Explain CUDA',
                    'system_prompt': 'Be concise.',
                    'max_tokens': 512,
                    'temperature': 0.35,
                    'top_p': 0.9,
                    'top_k': 40,
                    'min_p': 0.05,
                    'repeat_penalty': 1.12,
                    'presence_penalty': 0.2,
                    'frequency_penalty': 0.1,
                    'seed': 42,
                    'stop': ['END', '###'],
                    'reasoning_effort': 'high',
                },
            },
            lambda **p: reports.append(p) or {'status': 'running'},
        )

    assert len(captured) == 1
    body = captured[0]
    assert body['messages'] == [
        {'role': 'system', 'content': 'Be concise.'},
        {'role': 'user', 'content': 'Explain CUDA'},
    ]
    assert body['max_tokens'] == 512
    assert body['temperature'] == 0.35
    assert body['top_p'] == 0.9
    assert body['top_k'] == 40
    assert body['min_p'] == 0.05
    assert body['repeat_penalty'] == 1.12
    assert body['presence_penalty'] == 0.2
    assert body['frequency_penalty'] == 0.1
    assert body['seed'] == 42
    assert body['stop'] == ['END', '###']
    assert body['reasoning_effort'] == 'high'
    final = reports[-1]
    assert final['status'] == 'completed'
    assert final['result']['text'] == 'Answer'
    assert final['result']['thinking'] == 'Think...'
    assert final['result']['tokens_generated'] == 12
    assert final['result']['tokens_per_second'] > 0


def test_ollama_generate_forwards_all_sampling_parameters_and_system_prompt():
    captured = []

    def handler(request):
        if request.method == 'GET':
            return httpx.Response(200, json={'models': []})
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            text='{"done":true,"message":{"content":"Hi"},"eval_count":5,"eval_duration":500000000}\n',
        )

    reports = []
    with client_for(handler) as client:
        generate_ollama(
            client,
            {
                'model': 'ollama:llama3',
                'parameters': {
                    'prompt': 'Hello',
                    'system_prompt': 'You are helpful.',
                    'max_tokens': 300,
                    'num_ctx': 8192,
                    'temperature': 0.6,
                    'top_p': 0.92,
                    'top_k': 50,
                    'min_p': 0.08,
                    'repeat_penalty': 1.15,
                    'presence_penalty': 0.1,
                    'frequency_penalty': 0.2,
                    'seed': 7,
                    'stop': ['STOP'],
                    'think': False,
                },
            },
            lambda **p: reports.append(p) or {'status': 'running'},
        )

    assert len(captured) == 1
    body = captured[0]
    assert body['messages'] == [
        {'role': 'system', 'content': 'You are helpful.'},
        {'role': 'user', 'content': 'Hello'},
    ]
    assert body['think'] is False
    opts = body['options']
    assert opts['num_predict'] == 300
    assert opts['num_ctx'] == 8192
    assert opts['temperature'] == 0.6
    assert opts['top_p'] == 0.92
    assert opts['top_k'] == 50
    assert opts['min_p'] == 0.08
    assert opts['repeat_penalty'] == 1.15
    assert opts['presence_penalty'] == 0.1
    assert opts['frequency_penalty'] == 0.2
    assert opts['seed'] == 7
    assert opts['stop'] == ['STOP']


def test_lmstudio_sdk_load_applies_custom_load_config():
    loaded = False
    current_cfg = {}
    sdk_calls = []

    def handler(request):
        if request.method == 'GET':
            return httpx.Response(200, json=inventory(loaded))
        raise AssertionError(f'Unexpected REST path {request.url.path}')

    def on_load(model_key, config):
        nonlocal loaded, current_cfg
        loaded = True
        current_cfg = config

    def factory(_url):
        return FakeSdkClient(
            sdk_calls,
            lambda: [FakeSdkHandle('real-instance-id', 'unsloth/test/test.gguf', current_cfg)] if loaded else [],
            on_load,
        )

    reports = []
    with client_for(handler) as client:
        control_lmstudio(
            client,
            {
                'model': 'lmstudio:test',
                'parameters': {
                    'model_action': 'load',
                    'gpu_indices': [0],
                    'load_config': {
                        'context_length': 16384,
                        'gpu_offload_ratio': 0.75,
                        'eval_batch_size': 1024,
                        'flash_attention': True,
                        'offload_kv_cache_to_gpu': True,
                        'kv_cache_quantization': 'q8_0',
                        'keep_model_in_memory': True,
                        'try_mmap': False,
                        'seed': 123,
                    },
                },
            },
            lambda **p: reports.append(p) or {'status': 'running'},
            lmstudio_url='http://127.0.0.1:1234',
            available_gpu_indices=[0, 1],
            sdk_client_factory=factory,
        )

    assert len(sdk_calls) == 1
    sent_cfg = sdk_calls[0][4]
    assert sent_cfg['contextLength'] == 16384
    assert sent_cfg['evalBatchSize'] == 1024
    assert sent_cfg['flashAttention'] is True
    assert sent_cfg['offloadKVCacheToGpu'] is True
    assert sent_cfg['llamaKCacheQuantizationType'] == 'q8_0'
    assert sent_cfg['llamaVCacheQuantizationType'] == 'q8_0'
    assert sent_cfg['keepModelInMemory'] is True
    assert sent_cfg['tryMmap'] is False
    assert sent_cfg['seed'] == 123
    assert sent_cfg['gpu']['ratio'] == 0.75
    assert sent_cfg['gpu']['mainGpu'] == 0
    assert sent_cfg['gpu']['disabledGpus'] == [1]

    final = reports[-1]
    assert final['status'] == 'completed'
    assert final['result']['load_config']['context_length'] == 16384
    assert final['result']['load_config']['kv_cache_quantization'] == 'q8_0'
    assert final['result']['load_config']['gpu_offload_ratio'] == 0.75


def test_comfyui_control_applies_weight_dtype_and_clip_device():
    submitted = []

    def handler(request):
        if request.url.path == '/models/diffusion_models':
            return httpx.Response(200, json=['minimax_img.safetensors'])
        if request.url.path == '/models/text_encoders':
            return httpx.Response(200, json=['qwen3vl.safetensors'])
        if request.url.path.startswith('/models/'):
            return httpx.Response(200, json=[])
        if request.url.path == '/object_info/GCCLoadToGPU':
            return httpx.Response(404)
        if request.url.path == '/prompt':
            body = json.loads(request.content)['prompt']
            submitted.append(body)
            return httpx.Response(200, json={'prompt_id': f'p-{len(submitted)}', 'node_errors': {}})
        if request.url.path.startswith('/history/p-'):
            pid = request.url.path.split('/')[-1]
            return httpx.Response(200, json={pid: {'status': {'status_str': 'success', 'completed': True}}})
        raise AssertionError(request.url.path)

    reports = []
    with client_for(handler) as client:
        control_comfyui(
            client,
            {'model': 'comfyui:minimax_img.safetensors', 'parameters': {'model_action': 'load', 'weight_dtype': 'fp8_e4m3fn'}},
            lambda **p: reports.append(p) or {'status': 'running'},
        )
        control_comfyui(
            client,
            {'model': 'comfyui:qwen3vl.safetensors', 'parameters': {'model_action': 'load', 'clip_type': 'minimax', 'clip_device': 'cpu'}},
            lambda **p: reports.append(p) or {'status': 'running'},
        )

    assert submitted[0]['1']['class_type'] == 'UNETLoader'
    assert submitted[0]['1']['inputs']['weight_dtype'] == 'fp8_e4m3fn'
    assert submitted[1]['1']['class_type'] == 'CLIPLoader'
    assert submitted[1]['1']['inputs']['type'] == 'minimax'
    assert submitted[1]['1']['inputs']['device'] == 'cpu'


def test_comfyui_generate_supports_split_diffusion_clip_vae_workflow():
    from app.services import build_comfyui_txt2img_workflow

    wf = build_comfyui_txt2img_workflow(
        {
            'prompt': 'neon city',
            'negative_prompt': 'blurry',
            'width': 1280,
            'height': 720,
            'steps': 4,
            'cfg': 1.0,
            'sampler_name': 'euler',
            'scheduler': 'simple',
            'seed': 77,
            'weight_dtype': 'fp8_e4m3fn',
            'lora_name': 'turbo_4step.safetensors',
            'lora_strength_model': 1.0,
            'lora_strength_clip': 0.9,
        },
        'minimax_img.safetensors',
        loader_kind='diffusion',
        clip_name='qwen3vl_minimax.safetensors',
        clip_type='minimax',
        vae_name='minimax_image_vae.safetensors',
    )
    assert wf['1']['class_type'] == 'UNETLoader'
    assert wf['1']['inputs'] == {'unet_name': 'minimax_img.safetensors', 'weight_dtype': 'fp8_e4m3fn'}
    assert wf['12']['class_type'] == 'CLIPLoader'
    assert wf['12']['inputs'] == {'clip_name': 'qwen3vl_minimax.safetensors', 'type': 'minimax', 'device': 'default'}
    assert wf['13']['class_type'] == 'VAELoader'
    assert wf['13']['inputs'] == {'vae_name': 'minimax_image_vae.safetensors'}
    assert wf['10']['class_type'] == 'LoraLoader'
    assert wf['6']['inputs']['steps'] == 4
    assert wf['6']['inputs']['cfg'] == 1.0
    assert wf['4']['inputs']['width'] == 1280
    assert wf['4']['inputs']['height'] == 720

    gguf_wf = build_comfyui_txt2img_workflow(
        {'prompt': 'cat', 'steps': 12, 'cfg': 5.0, 'seed': 1},
        'qwen-image.gguf',
        loader_kind='diffusion_gguf',
        clip_name='qwen3vl.safetensors',
        vae_name='image_vae.safetensors',
    )
    assert gguf_wf['1']['class_type'] == 'UnetLoaderGGUF'
    assert gguf_wf['1']['inputs'] == {'unet_name': 'qwen-image.gguf'}


def test_reasoning_controls_map_think_and_effort_for_openai_and_ollama():
    from app.runtimes import apply_openai_reasoning_controls, resolve_thinking

    payload = {}
    apply_openai_reasoning_controls(payload, {'think': False})
    assert payload == {'chat_template_kwargs': {'enable_thinking': False, 'thinking': False}}

    payload = {}
    apply_openai_reasoning_controls(payload, {'reasoning_effort': 'off'})
    assert payload['chat_template_kwargs']['enable_thinking'] is False
    assert 'reasoning_effort' not in payload

    # agent_api translates reasoning_effort="off" -> "none" for lmstudio workers;
    # resolve_thinking must still treat "none" as thinking disabled.
    payload = {}
    apply_openai_reasoning_controls(payload, {'reasoning_effort': 'none'})
    assert payload['chat_template_kwargs'] == {'enable_thinking': False, 'thinking': False}
    assert 'reasoning_effort' not in payload

    payload = {}
    apply_openai_reasoning_controls(payload, {'reasoning_effort': 'medium'})
    assert payload['reasoning_effort'] == 'medium'
    assert payload['chat_template_kwargs']['enable_thinking'] is True

    # think=False wins over an effort level; nothing set leaves the payload untouched.
    assert resolve_thinking({'think': False, 'reasoning_effort': 'high'}) == (False, None)
    payload = {}
    apply_openai_reasoning_controls(payload, {})
    assert payload == {}


def test_lmstudio_generate_sends_enable_thinking_false_when_think_disabled():
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"2"}}]}\n\ndata: [DONE]\n\n',
            headers={'content-type': 'text/event-stream'},
        )

    reports = []
    with client_for(handler) as client:
        generate_lmstudio(
            client,
            {'model': 'lmstudio:qwen3.5-4b', 'parameters': {'prompt': '1+1?', 'max_tokens': 32, 'think': False}},
            lambda **p: reports.append(p) or {'status': 'running'},
        )
    assert captured[0]['chat_template_kwargs'] == {'enable_thinking': False, 'thinking': False}
    # The LM Studio app ignores chat_template_kwargs; only reasoning_effort="none" stops thinking there.
    assert captured[0]['reasoning_effort'] == 'none'
    assert reports[-1]['result']['text'] == '2'

    # Also verify reasoning_effort="none" (as delivered by agent_api claim for reasoning_effort="off")
    captured.clear()
    with client_for(handler) as client:
        generate_lmstudio(
            client,
            {'model': 'lmstudio:qwen3.5-4b', 'parameters': {'prompt': '1+1?', 'max_tokens': 32, 'reasoning_effort': 'none'}},
            lambda **p: {'status': 'running'},
        )
    assert captured[0]['chat_template_kwargs'] == {'enable_thinking': False, 'thinking': False}
    assert captured[0]['reasoning_effort'] == 'none'


def test_ollama_generate_maps_reasoning_effort_to_think():
    captured = []

    def handler(request):
        if request.method == 'GET':
            return httpx.Response(200, json={'models': []})
        captured.append(json.loads(request.content))
        return httpx.Response(200, text='{"done":true,"message":{"content":"ok"},"eval_count":1,"eval_duration":1000000}\n')

    for params, expected in (({'reasoning_effort': 'off'}, False), ({'reasoning_effort': 'high'}, 'high')):
        with client_for(handler) as client:
            generate_ollama(
                client,
                {'model': 'ollama:gpt-oss', 'parameters': {'prompt': 'hi', **params}},
                lambda **p: {'status': 'running'},
            )
        assert captured[-1]['think'] == expected


def test_streaming_http_error_is_reported_with_detail_and_never_crashes_formatter():
    from app.agent import _format_agent_error

    def handler(request):
        return httpx.Response(500, json={'error': {'message': 'image input is not supported - hint: mmproj missing'}})

    with client_for(handler) as client:
        with pytest.raises(httpx.HTTPStatusError) as caught:
            generate_lmstudio(
                client,
                {'model': 'lmstudio:qwen3.8-27b', 'parameters': {'prompt': 'hi', 'max_tokens': 8}},
                lambda **p: {'status': 'running'},
            )
    msg = _format_agent_error(caught.value)
    assert 'HTTP 500' in msg and 'mmproj missing' in msg

    # A closed, never-read streaming response must still format (status only) instead of raising.
    req = httpx.Request('POST', 'http://x/v1/chat/completions')
    unread = httpx.Response(500, request=req, stream=httpx.ByteStream(b'{"error":"boom"}'))
    exc = httpx.HTTPStatusError('500', request=req, response=unread)
    assert _format_agent_error(exc) == '推論服務回應錯誤（HTTP 500）。'


def test_lmstudio_json_object_mode_is_sent_as_json_schema():
    from app.services import lmstudio_response_format

    assert lmstudio_response_format({'type': 'json_object'}) == {
        'type': 'json_schema',
        'json_schema': {'name': 'json_object', 'strict': False, 'schema': {'type': 'object'}},
    }
    schema = {'type': 'object', 'properties': {'score': {'type': 'number'}}}
    assert lmstudio_response_format({'type': 'json_object', 'schema': schema})['json_schema']['schema'] == schema
    passthrough = {'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': schema}}
    assert lmstudio_response_format(passthrough) is passthrough
    assert lmstudio_response_format({'type': 'text'}) == {'type': 'text'}


def test_lmstudio_read_timeout_after_output_closes_stream_before_recovery():
    closed = []
    reports = []

    class SlowStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            raise httpx.ReadTimeout('stalled')

        def close(self):
            closed.append(True)

    def report(**payload):
        if payload['status'] == 'unknown':
            assert closed
        reports.append(payload)
        return {'status': payload['status']}

    with client_for(lambda req: httpx.Response(200, stream=SlowStream())) as client:
        generate_lmstudio(client, {'model': 'lmstudio:test', 'parameters': {'prompt': 'Hi'}}, report)
    assert reports[-1]['runtime_state']['phase'] == 'lmstudio_stream_timeout'
    assert reports[-1]['runtime_state']['text'] == 'partial'
