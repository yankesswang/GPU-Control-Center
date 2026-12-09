"""Start a llama.cpp router server on a remote Linux/macOS host over SSH.

The central API sends this file as ``python3 -c <program>`` over the host's
SSH telemetry session (see ``runtime_autostart``). It must stay standalone
(standard library only, Python 3.8+) because it runs on the remote host.

stdin: JSON ``{"bind": "<ip>", "port": <int>, "api_key": "<secret>"}``.
stdout: one line, ``OK`` | ``NOT_INSTALLED`` | ``NO_MODELS`` | ``FAILED <reason>``.

With ``"action"`` in stdin it instead manages per-GPU llama-server instances
(``instances`` / ``instance_load`` / ``instance_unload``) and prints one JSON line.

It serves the GGUF models that LM Studio downloaded, with LM Studio's own
bundled llama-server, so a host without the LM Studio app/daemon (for example
an AppImage install with no desktop session) still runs them. Model names
match the native agent's disk scan (``local_runtime.discover_disk_lmstudio_models``).
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Kept identical to local_runtime (a test enforces it) so model names match.
_QUANT_SUFFIX_RE = re.compile(
    r'(?:[-._](?:UD|IQ\d_[A-Z0-9_]+|Q\d_[A-Z0-9_]+|Q\d-[A-Z0-9-]+|Q\d_0|Q\d_1|F16|F32|BF16|FP16|FP32|MXFP4(?:_MOE)?))+$',
    re.IGNORECASE,
)
_SHARD_RE = re.compile(r'-(\d{5})-of-(\d{5})$', re.IGNORECASE)
_VERSION_RE = re.compile(r'(\d+)\.(\d+)\.(\d+)')
_EMBED_HINTS = ('embed', 'bge-m3', 'minilm', 'e5-small', 'e5-base', 'e5-large')
_SKIP_HINT_RE = re.compile(r're[-_. ]?rank|cross[-_. ]?encoder|(?:^|[/_.\s-])(?:tts|stt|asr|whisper)(?:[/_.\s-]|$)', re.IGNORECASE)

STATE_DIR = Path.home() / '.cache' / 'gpu-control-center'
PRESET = STATE_DIR / 'llama-router.ini'
KEY_FILE = STATE_DIR / 'llama-router.key'
PID_FILE = STATE_DIR / 'llama-router.pid'
LOG_FILE = STATE_DIR / 'llama-router.log'
READY_TIMEOUT_S = 40


def backend_rank(binary):
    parent = binary.parent.name.lower()
    if 'cuda12' in parent:
        family = 4
    elif 'cuda' in parent:
        family = 3
    elif 'vulkan' in parent:
        family = 2
    else:
        family = 1
    match = _VERSION_RE.search(parent)
    return family, tuple(int(g) for g in match.groups()) if match else (0, 0, 0)


def find_llama_server():
    roots = [Path.home() / '.lmstudio' / 'extensions' / 'backends', Path.home() / '.cache' / 'lm-studio' / 'extensions' / 'backends']
    candidates = [p for root in roots if root.is_dir() for p in root.glob('llama.cpp-*/llama-server')
                  if p.is_file() and os.access(str(p), os.X_OK)]
    if candidates:
        return max(candidates, key=backend_rank)
    for directory in os.environ.get('PATH', '').split(os.pathsep):
        candidate = Path(directory) / 'llama-server'
        if candidate.is_file() and os.access(str(candidate), os.X_OK):
            return candidate
    return None


def model_dirs():
    dirs = []
    for settings in (Path.home() / '.lmstudio' / 'settings.json', Path.home() / '.cache' / 'lm-studio' / 'settings.json'):
        try:
            folder = json.loads(settings.read_text(encoding='utf-8')).get('downloadsFolder')
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(folder, str) and folder:
            dirs.append(Path(folder).expanduser())
    dirs += [Path.home() / '.lmstudio' / 'models', Path.home() / '.cache' / 'lm-studio' / 'models']
    unique = []
    for d in dirs:
        if d.is_dir() and d.resolve() not in [u.resolve() for u in unique]:
            unique.append(d)
    return unique


def sibling_mmproj(model_path):
    try:
        candidates = sorted(p for p in model_path.parent.glob('*.gguf')
                            if 'mmproj' in p.name.lower() and p.is_file() and p.stat().st_size > 0)
    except OSError:
        return None
    if not candidates:
        return None
    return next((p for p in candidates if 'f16' in p.name.lower()), candidates[0])


def scan_models():
    """[(key, path, mmproj_or_None)] for chat models, named like the native agent's disk scan."""
    models, seen = [], set()
    for root in model_dirs():
        root_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(str(root)):
            current = Path(dirpath)
            depth = len(current.parts) - root_depth
            dirnames[:] = [d for d in sorted(dirnames) if not d.startswith('.') and depth < 4]
            for fname in sorted(filenames):
                low = fname.lower()
                if not low.endswith('.gguf') or 'mmproj' in low:
                    continue
                shard = _SHARD_RE.search(Path(fname).stem)
                if shard and int(shard.group(1)) != 1:
                    continue
                path = current / fname
                hint = '{} {}'.format(path.name, path.parent.name).lower()
                if _SKIP_HINT_RE.search(hint):
                    continue  # rerankers and audio models are not chat models
                try:
                    if path.stat().st_size <= 0:
                        continue
                except OSError:
                    continue
                stem = _SHARD_RE.sub('', path.stem)
                cleaned = _QUANT_SUFFIX_RE.sub('', stem).strip(' -._') or stem
                key = cleaned.lower().replace(' ', '-')
                embedding = any(h in hint for h in _EMBED_HINTS)
                if embedding and not key.startswith('text-embedding-'):
                    key = 'text-embedding-' + key
                key = key[:86].rstrip('-._')
                if key in seen:
                    parent_slug = re.sub(r'[^a-z0-9._-]+', '-', path.parent.name.lower()).strip('-')
                    alt = '{}-{}'.format(key, parent_slug)[:86] if parent_slug else '{}-2'.format(key)[:86]
                    suffix = 2
                    while alt in seen:
                        alt = '{}-{}'.format(key[:80], suffix)
                        suffix += 1
                    key = alt
                seen.add(key)
                models.append((key, path, None if embedding else sibling_mmproj(path)))
    return models


def healthy_gpu_uuids():
    """UUIDs of the NVIDIA GPUs nvidia-smi can still query, or None when all are healthy or none exist.

    One GPU that fell off the bus (Xid 79) makes CUDA initialisation fail for
    every process that can see it, so the router is limited to the rest.
    """
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    uuids = [line.strip() for line in result.stdout.decode('utf-8', 'replace').splitlines()
             if line.strip().startswith('GPU-')]
    broken = result.returncode != 0 or b'Unable to determine' in result.stderr or b'Unknown Error' in result.stderr
    return uuids if broken and uuids else None


ROUTER_VRAM_BUDGET = 0.9
# A router child loads at the model's trained context, so KV cache and compute buffers can exceed the weights.
ROUTER_FOOTPRINT_FACTOR = 2.5
ROUTER_FOOTPRINT_PAD_MIB = 1024


def gpu_totals_mib(gpus=None):
    """Total MiB of each GPU the router may use (all when ``gpus`` is None)."""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=uuid,memory.total', '--format=csv,noheader,nounits'],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return []
    totals = []
    for line in result.stdout.decode('utf-8', 'replace').splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) != 2 or not parts[0].startswith('GPU-') or (gpus and parts[0] not in gpus):
            continue
        try:
            totals.append(float(parts[1]))
        except ValueError:
            continue
    return totals


def router_models_max(models, totals_mib):
    """How many models the router may keep resident at once.

    A cap of 1 makes interleaved requests for two models reload weights on every
    switch. Allow as many models as fit together even in the worst case (the
    largest ones loaded at once); LRU eviction still applies beyond that.
    """
    if not models or not totals_mib:
        return 1
    budget = sum(totals_mib) * ROUTER_VRAM_BUDGET
    footprints = []
    for _key, path, mmproj in models:
        size = (model_size(path) or 0) + ((model_size(mmproj) or 0) if mmproj is not None else 0)
        footprints.append(size / (1024.0 * 1024.0) * ROUTER_FOOTPRINT_FACTOR + ROUTER_FOOTPRINT_PAD_MIB)
    count, used = 0, 0.0
    for footprint in sorted(footprints, reverse=True):
        if used + footprint > budget:
            break
        used += footprint
        count += 1
    return max(1, count)


def ini_value(value):
    text = str(value)
    if any(ch in text for ch in '\r\n'):
        raise ValueError('newline in preset value')
    return text


def render_preset(models, gpus=None, models_max=None):
    lines = ['; Generated by GPU Control Center. Rewritten on every start.']
    if gpus:
        lines.append('; GPUs: {}'.format(','.join(gpus)))  # A changed GPU set restarts the router.
    if models_max is not None:
        lines.append('; models-max: {}'.format(int(models_max)))  # So does a changed resident-model cap.
    for key, path, mmproj in models:
        lines.append('')
        lines.append('[{}]'.format(ini_value(key)))
        lines.append('model = {}'.format(ini_value(path)))
        if mmproj is not None:
            lines.append('mmproj = {}'.format(ini_value(mmproj)))
        if key.startswith('text-embedding-'):
            lines.append('embeddings = true')
    return '\n'.join(lines) + '\n'


def write_private(path, text):
    tmp = path.with_name('.' + path.name + '.tmp')
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, text.encode('utf-8'))
    finally:
        os.close(fd)
    os.chmod(str(tmp), 0o600)
    os.replace(str(tmp), str(path))


def ready(bind, port, api_key):
    host = '[{}]'.format(bind) if ':' in bind else bind
    req = urllib.request.Request('http://{}:{}/v1/models'.format(host, port),
                                 headers={'Authorization': 'Bearer ' + api_key})
    try:
        with urllib.request.urlopen(req, timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def stop_previous():
    try:
        pid = int(PID_FILE.read_text().strip())
    except (OSError, ValueError):
        return
    try:
        cmdline = Path('/proc/{}/cmdline'.format(pid)).read_bytes() if Path('/proc').is_dir() else b''
    except OSError:
        cmdline = b''
    # Never signal a recycled PID that is not our router.
    if Path('/proc').is_dir() and (b'llama-server' not in cmdline or str(PRESET).encode() not in cmdline):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


INSTANCE_DIR = STATE_DIR / 'instances'
INSTANCE_KEY_FILE = STATE_DIR / 'llama-instance.key'
INSTANCE_PORTS = range(18100, 18200)
INSTANCE_DEFAULT_CTX = 16384
_INSTANCE_FILE_RE = re.compile(r'[^a-z0-9._-]+')


def model_size(path):
    shard = _SHARD_RE.search(path.stem)
    try:
        if not shard:
            return path.stat().st_size
        prefix, count = path.stem[:shard.start()], int(shard.group(2))
        return sum(path.with_name('{}-{:05d}-of-{:05d}{}'.format(prefix, part, count, path.suffix)).stat().st_size
                   for part in range(1, count + 1))
    except OSError:
        return None


def gpu_table():
    """{nvidia-smi index: (uuid, free MiB)}. CUDA_VISIBLE_DEVICES takes the UUID so CUDA's own ordering cannot misplace a model."""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return {}
    table = {}
    for line in result.stdout.decode('utf-8', 'replace').splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 3 and parts[0].isdigit() and parts[1].startswith('GPU-'):
            try:
                free = float(parts[2])
            except ValueError:
                free = 0.0
            table[int(parts[0])] = (parts[1], free)
    return table


def instance_file(key, replica_gpu_uuid=None):
    """One file per model, plus one per single-GPU replica of it (several cards may each hold a copy)."""
    name = _INSTANCE_FILE_RE.sub('-', key.lower())[:100]
    if replica_gpu_uuid:
        name += '@' + _INSTANCE_FILE_RE.sub('-', str(replica_gpu_uuid).lower())[:60]
    return INSTANCE_DIR / (name + '.json')


def state_file(state):
    return instance_file(state.get('model', ''), state.get('replica_gpu_uuid'))


def instance_alive(state):
    pid = state.get('pid')
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    if Path('/proc').is_dir():
        try:
            cmdline = Path('/proc/{}/cmdline'.format(pid)).read_bytes()
        except OSError:
            return False
        # A recycled PID is not our instance.
        return b'llama-server' in cmdline and str(state.get('path', '')).encode() in cmdline
    return True


def read_instances():
    items = []
    if not INSTANCE_DIR.is_dir():
        return items
    for path in sorted(INSTANCE_DIR.glob('*.json')):
        try:
            state = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(state, dict):
            continue
        state['alive'] = instance_alive(state)
        if not state['alive']:
            try:
                state['log_tail'] = Path(state.get('log', '')).read_text(encoding='utf-8', errors='replace')[-600:]
            except (OSError, ValueError):
                state['log_tail'] = ''
        items.append(state)
    return items


def stop_instance(state):
    if instance_alive(state):
        pid = state['pid']
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        for _ in range(100):
            if not instance_alive(state):
                break
            time.sleep(0.1)
        else:
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
    try:
        state_file(state).unlink()
    except OSError:
        pass


def free_port(bind, taken):
    import socket
    for port in INSTANCE_PORTS:
        if port in taken:
            continue
        family = socket.AF_INET6 if ':' in bind else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((bind, port))
            except OSError:
                continue
        return port
    return None


def instances_action(params):
    """Per-GPU llama-server instances: list, load (one model pinned to chosen GPUs) and unload."""
    action = params.get('action')
    if action == 'instances':
        binary = find_llama_server()
        models = [{'key': key, 'path': str(path), 'size_bytes': model_size(path),
                   'mmproj_size_bytes': model_size(mmproj) if mmproj else None}
                  for key, path, mmproj in scan_models()]
        return {'ok': True, 'binary': binary is not None, 'models': models, 'instances': read_instances()}
    key = params.get('model')
    if not isinstance(key, str) or not key:
        return {'ok': False, 'error': 'bad_input'}
    current = [s for s in read_instances() if s.get('model') == key]
    try:
        gpu_indices = sorted({int(i) for i in params.get('gpu_indices') or []})
    except (TypeError, ValueError):
        return {'ok': False, 'error': 'bad_input'}
    replica = params.get('replica') is True
    if action == 'instance_unload':
        if replica:  # Only the copy on the given card; the model's other replicas keep serving.
            current = [s for s in current if s.get('replica_gpu_uuid') and s.get('gpu_indices') == gpu_indices]
        for state in current:
            stop_instance(state)
        return {'ok': True, 'unloaded': bool(current)}
    if action != 'instance_load':
        return {'ok': False, 'error': 'bad_input'}
    try:
        bind, api_key = str(params['bind']), str(params['api_key'])
        ctx = int(params.get('context_length') or INSTANCE_DEFAULT_CTX)
        parallel = int(params.get('parallel_slots') or 1)
    except (KeyError, TypeError, ValueError):
        return {'ok': False, 'error': 'bad_input'}
    kv_quant = params.get('kv_cache_quantization')
    if (not api_key or any(ch.isspace() for ch in api_key) or ctx < 256 or not 1 <= parallel <= 16
            or kv_quant not in (None, 'f16', 'q8_0', 'q4_0') or (replica and len(gpu_indices) != 1)):
        return {'ok': False, 'error': 'bad_input'}
    binary = find_llama_server()
    if binary is None:
        return {'ok': False, 'error': 'not_installed'}
    match = next(((path, mmproj) for k, path, mmproj in scan_models() if k == key), None)
    if match is None:
        return {'ok': False, 'error': 'model_not_found'}
    table = gpu_table()
    if not gpu_indices and table:
        gpu_indices = [max(table, key=lambda i: table[i][1])]  # No GPU chosen: the one with the most free memory.
    if not gpu_indices or any(i not in table for i in gpu_indices):
        return {'ok': False, 'error': 'gpu_not_found'}
    uuids = [table[i][0] for i in gpu_indices]
    for state in current:
        # A shared instance moves when loaded elsewhere; a replica only replaces what holds its own card.
        if not replica or set(state.get('gpu_uuids') or ()) & set(uuids):
            stop_instance(state)
    port = free_port(bind, {s.get('port') for s in read_instances()})
    if port is None:
        return {'ok': False, 'error': 'no_port'}
    path, mmproj = match
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(str(STATE_DIR), 0o700)
    write_private(INSTANCE_KEY_FILE, api_key + '\n')
    replica_uuid = uuids[0] if replica else None
    log_path = INSTANCE_DIR / (instance_file(key, replica_uuid).stem + '.log')
    command = [str(binary), '--model', str(path), '--alias', key, '--host', bind, '--port', str(port),
               '--ctx-size', str(ctx), '--n-gpu-layers', '999', '--api-key-file', str(INSTANCE_KEY_FILE), '--no-webui']
    if parallel > 1:
        # Continuous batching: one card serves several requests at once; the scheduler sized VRAM for them.
        command += ['--parallel', str(parallel), '--cont-batching', '--kv-unified']
    if params.get('flash_attention') is True:
        command += ['--flash-attn', 'on']
    if kv_quant in ('q8_0', 'q4_0'):
        command += ['--cache-type-k', kv_quant, '--cache-type-v', kv_quant]
    if mmproj is not None:
        command += ['--mmproj', str(mmproj)]
    if key.startswith('text-embedding-'):
        command.append('--embeddings')
    env = dict(os.environ)
    lib_dir = str(binary.parent)
    env['LD_LIBRARY_PATH'] = lib_dir + (os.pathsep + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    env['CUDA_VISIBLE_DEVICES'] = ','.join(uuids)
    with open(str(log_path), 'wb') as log:
        process = subprocess.Popen(command, env=env, cwd=str(STATE_DIR), stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    state = {'model': key, 'path': str(path), 'gpu_indices': gpu_indices, 'gpu_uuids': uuids, 'port': port,
             'pid': process.pid, 'context_length': ctx, 'size_bytes': model_size(path),
             'parallel_slots': parallel, 'kv_cache_quantization': kv_quant or 'f16',
             'replica_gpu_uuid': replica_uuid, 'log': str(log_path), 'started_at': time.time()}
    write_private(state_file(state), json.dumps(state))
    return {'ok': True, 'instance': state}


def main():
    try:
        params = json.loads(sys.stdin.read())
        if isinstance(params, dict) and params.get('action'):
            print(json.dumps(instances_action(params)))
            return
        bind, port, api_key = str(params['bind']), int(params['port']), str(params['api_key'])
    except (ValueError, KeyError, TypeError):
        print('FAILED bad_input')
        return
    if not api_key or any(ch.isspace() for ch in api_key):
        print('FAILED bad_input')
        return
    binary = find_llama_server()
    if binary is None:
        print('NOT_INSTALLED')
        return
    models = scan_models()
    if not models:
        print('NO_MODELS')
        return
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(str(STATE_DIR), 0o700)
    gpus = healthy_gpu_uuids()
    models_max = router_models_max(models, gpu_totals_mib(gpus))
    preset = render_preset(models, gpus, models_max)
    unchanged = PRESET.is_file() and PRESET.read_text(encoding='utf-8') == preset
    if unchanged and ready(bind, port, api_key):
        print('OK')
        return
    stop_previous()
    write_private(PRESET, preset)
    write_private(KEY_FILE, api_key + '\n')
    env = dict(os.environ)
    lib_dir = str(binary.parent)
    env['LD_LIBRARY_PATH'] = lib_dir + (os.pathsep + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    if gpus:
        env['CUDA_VISIBLE_DEVICES'] = ','.join(gpus)
    command = [str(binary), '--host', bind, '--port', str(port), '--models-preset', str(PRESET),
               '--models-max', str(models_max), '--api-key-file', str(KEY_FILE), '--no-webui']
    with open(str(LOG_FILE), 'ab') as log:
        process = subprocess.Popen(command, env=env, cwd=str(STATE_DIR), stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    PID_FILE.write_text(str(process.pid))
    deadline = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            print('FAILED exited')
            return
        if ready(bind, port, api_key):
            print('OK')
            return
        time.sleep(0.5)
    print('FAILED timeout')


if __name__ == '__main__':
    main()
