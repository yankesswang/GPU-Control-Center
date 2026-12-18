"""Manage GCC's llama-server instances on a remote Linux/macOS host over SSH.

The central API sends this file as ``python3 -c <program>`` over the host's SSH telemetry session (see
``runtime_autostart.remote_instance_action``). It must stay standalone (standard library only, Python 3.8+)
because it runs on the remote host.

stdin: JSON with ``"action"``: ``instances`` (list SSD models and running instances), ``instance_load`` /
``instance_unload`` (one model on the GPUs the scheduler chose) or ``router_stop`` (stop the on-demand router
earlier GCC versions started here). stdout: one JSON line.

It serves the GGUF models that LM Studio downloaded, with LM Studio's own bundled llama-server, so a host
without the LM Studio app/daemon (for example an AppImage install with no desktop session) still runs them.
Model names match the native agent's disk scan (``local_runtime.discover_disk_lmstudio_models``).
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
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
# Files of the on-demand router earlier versions started; only router_stop still reads them.
PRESET = STATE_DIR / 'llama-router.ini'
PID_FILE = STATE_DIR / 'llama-router.pid'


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


def write_private(path, text):
    tmp = path.with_name('.' + path.name + '.tmp')
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, text.encode('utf-8'))
    finally:
        os.close(fd)
    os.chmod(str(tmp), 0o600)
    os.replace(str(tmp), str(path))


def stop_router():
    """Stop the on-demand router an earlier GCC version started here. True when one was running."""
    try:
        pid = int(PID_FILE.read_text().strip())
    except (OSError, ValueError):
        return False
    try:
        cmdline = Path('/proc/{}/cmdline'.format(pid)).read_bytes() if Path('/proc').is_dir() else b''
    except OSError:
        cmdline = b''
    # Never signal a recycled PID that is not our router.
    if Path('/proc').is_dir() and (b'llama-server' not in cmdline or str(PRESET).encode() not in cmdline):
        return False
    try:
        os.killpg(pid, signal.SIGTERM)  # Its per-model children share its process group.
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return False
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except OSError:
            break
        time.sleep(0.1)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        PID_FILE.unlink()
    except OSError:
        pass
    return True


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
    """One file per operator-loaded model, plus one per scheduler-placed instance, named by its first GPU."""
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
    """llama-server instances: list, load (one model pinned to chosen GPUs) and unload."""
    action = params.get('action')
    if action == 'router_stop':
        return {'ok': True, 'stopped': stop_router()}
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
        # Order kept: an instance is named by its first GPU, the one the scheduler assigned the request to.
        gpu_indices = list(dict.fromkeys(int(i) for i in params.get('gpu_indices') or []))
    except (TypeError, ValueError):
        return {'ok': False, 'error': 'bad_input'}
    replica = params.get('replica') is True
    if action == 'instance_unload':
        if replica:  # Only the copy that starts on the given card; the model's other instances keep serving.
            current = [s for s in current if s.get('replica_gpu_uuid') and (s.get('gpu_indices') or [])[:1] == gpu_indices[:1]]
        elif gpu_indices:  # The shared instance on these cards (a failed shared load); replicas keep serving.
            current = [s for s in current if not s.get('replica_gpu_uuid') and s.get('gpu_indices') == gpu_indices]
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
            or kv_quant not in (None, 'f16', 'q8_0', 'q4_0') or (replica and not gpu_indices)):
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
        # A shared instance moves when loaded elsewhere. Either load replaces the same model's copy on its own
        # cards; instances of other models on those cards keep serving (the scheduler sized VRAM for both).
        moves = not replica and not state.get('replica_gpu_uuid')
        if moves or set(state.get('gpu_uuids') or ()) & set(uuids):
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
    except ValueError:
        params = None
    if not isinstance(params, dict) or not params.get('action'):
        print(json.dumps({'ok': False, 'error': 'bad_input'}))
        return
    print(json.dumps(instances_action(params)))


if __name__ == '__main__':
    main()
