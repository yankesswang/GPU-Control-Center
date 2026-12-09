"""Model file inventory. Also runs over SSH using only the standard library.

Only rediscovered regular files under configured model roots may be removed.
Identifiers bind the path, inode, size and modification time to the confirmation.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time

EXTENSIONS = {'.gguf', '.safetensors', '.ckpt', '.pt', '.pth', '.bin', '.onnx', '.sft'}


def model_roots():
    home = Path.home()
    lm = os.getenv('LMSTUDIO_MODELS_DIR', '')
    if not lm:
        try:
            lm = json.loads((home / '.lmstudio/settings.json').read_text()).get('downloadsFolder', '')
        except (OSError, ValueError, AttributeError):
            pass
    roots = [('lmstudio', Path(p).expanduser()) for p in lm.split(os.pathsep) if p] if lm else [('lmstudio', home / '.lmstudio/models')]
    roots.append(('comfyui', Path(os.getenv('COMFYUI_MODELS_DIR', str(home / 'ComfyUI/models'))).expanduser()))
    return roots


def inventory(roots=None):
    entries, warnings, seen = [], [], set()
    system_device = os.stat(os.path.abspath(os.sep)).st_dev
    for provider, configured in model_roots() if roots is None else roots:
        root = Path(configured).resolve()
        if not root.is_dir():
            continue
        def onerror(_error):
            warnings.append('Some model directories could not be read.')
        for parent, dirs, files in os.walk(root, followlinks=False, onerror=onerror):
            current = Path(parent)
            dirs[:] = sorted(d for d in dirs if not d.startswith('.') and not (current / d).is_symlink() and len(current.relative_to(root).parts) < 8)
            for name in sorted(files):
                path = current / name
                if path.suffix.lower() not in ({'.gguf'} if provider == 'lmstudio' else EXTENSIONS):
                    continue
                try:
                    info = path.lstat()
                    if not stat.S_ISREG(info.st_mode) or path.is_symlink() or info.st_nlink != 1 or str(path) in seen:
                        continue
                    seen.add(str(path))
                    identity = f'{path}:{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}'
                    entries.append(dict(id=hashlib.sha256(identity.encode()).hexdigest(), provider=provider,
                        name=str(path.relative_to(root)), path=str(path), size_bytes=info.st_size,
                        allocated_bytes=info.st_blocks * 512 if hasattr(info, 'st_blocks') else info.st_size,
                        on_system_disk=info.st_dev == system_device, kind='file'))
                    if len(entries) >= 5000:
                        warnings.append('Inventory limited to 5000 files.')
                        return dict(entries=entries, warnings=warnings, sampled_at=time.time())
                except OSError:
                    warnings.append('Some model files could not be read.')
    entries.sort(key=lambda entry: entry['size_bytes'], reverse=True)
    return dict(entries=entries, warnings=sorted(set(warnings)), sampled_at=time.time())


def delete_file(entry_id, roots=None):
    snapshot = inventory(roots)
    entry = next((e for e in snapshot['entries'] if e['id'] == entry_id), None)
    if entry is None:
        raise RuntimeError('Model file changed or disappeared. Refresh the inventory before deleting.')
    path = Path(entry['path'])
    # Recheck immediately before unlink; never recurse or follow a symlink.
    info = path.lstat()
    identity = f'{path}:{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}'
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or hashlib.sha256(identity.encode()).hexdigest() != entry_id:
        raise RuntimeError('Model file changed. Nothing deleted.')
    path.unlink()
    return {'deleted': entry['name'], 'size_bytes': entry['size_bytes']}


def _require_known_and_empty(runtime):
    if (runtime.get('loaded_models_status') != 'online'
            or not isinstance(runtime.get('loaded_models'), list) or runtime.get('loaded_models')):
        raise RuntimeError('Unload models first; runtime residency must be known and empty before deleting files.')


def gcc_router(metrics):
    """The llama.cpp router GCC starts on a remote host to serve LM Studio's files, if it is online."""
    router = metrics.get('llamacpp') or {}
    if metrics.get('remote') and router.get('router') and router.get('status') == 'online':
        return router
    return None


def require_idle(provider, metrics, *, router_unloads=False):
    """File identities differ across runtimes; require the entire runtime idle.

    On a remote host whose LM Studio files GCC's llama.cpp router serves, the
    router's residency counts too, and LM Studio's only while LM Studio runs.
    ``router_unloads``: the deletion job unloads router models itself, so they
    do not block offering or claiming it (the worker checks strictly after unloading).
    """
    runtime = metrics.get(provider) or {}
    router = gcc_router(metrics) if provider == 'lmstudio' else None
    if router is not None:
        if runtime.get('status') == 'online':
            _require_known_and_empty(runtime)
        if router_unloads:
            if router.get('loaded_models_status') != 'online' or not isinstance(router.get('loaded_models'), list):
                raise RuntimeError('Unload models first; runtime residency must be known and empty before deleting files.')
        else:
            _require_known_and_empty(router)
        return
    if provider == 'comfyui':
        if (runtime.get('queue_status') != 'online'
                or not isinstance(runtime.get('running'), list) or not isinstance(runtime.get('pending'), list)
                or runtime.get('running') or runtime.get('pending')
                or runtime.get('loaded_models_telemetry') not in ('online', 'available')
                or not isinstance(runtime.get('loaded_models'), list)
                or runtime.get('loaded_models') or runtime.get('active_models')):
            raise RuntimeError('Unload ComfyUI models and stop its queue before deleting files; residency must be known.')
    else:
        _require_known_and_empty(runtime)


if __name__ == '__main__':
    payload = json.loads(sys.stdin.read() or '{}')
    result = delete_file(payload['delete_id']) if payload.get('delete_id') else inventory()
    disk = shutil.disk_usage(os.path.abspath(os.sep))
    result['disk'] = dict(disk_total_bytes=disk.total, disk_used_bytes=disk.used, disk_free_bytes=disk.free)
    print(json.dumps(result))
