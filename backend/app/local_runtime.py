"""Disk-based model discovery and direct managed llama-server execution.

Allows the host agent to list installed GGUF / ComfyUI models directly from
configured filesystem paths and load/unload/serve GGUF models on specific GPUs
using a local llama-server binary even when the LM Studio desktop app is closed.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from .runtimes import ExecutionUncertain

log = logging.getLogger('agent.local_runtime')

_QUANT_SUFFIX_RE = re.compile(
    r'(?:[-._](?:UD|IQ\d_[A-Z0-9_]+|Q\d_[A-Z0-9_]+|Q\d-[A-Z0-9-]+|Q\d_0|Q\d_1|F16|F32|BF16|FP16|FP32|MXFP4(?:_MOE)?))+$',
    re.IGNORECASE,
)
_SHARD_RE = re.compile(r'-(\d{5})-of-(\d{5})$', re.IGNORECASE)
_EMBED_HINTS = ('embed', 'bge-m3', 'minilm', 'e5-small', 'e5-base', 'e5-large')
_COMFY_MODEL_EXTS = {'.safetensors', '.gguf', '.ckpt', '.pt', '.pth', '.bin', '.onnx', '.sft'}
_COMFY_SKIP_DIRS = {'custom_nodes', 'configs', 'datasets', '__pycache__'}
_VERSION_RE = re.compile(r'(\d+)\.(\d+)\.(\d+)')


def abbreviate_home(path: Path) -> str:
    try:
        rel = path.resolve().relative_to(Path.home().resolve())
        return '~' if str(rel) == '.' else f'~/{rel.as_posix()}'
    except ValueError:
        return str(path)


def resolve_lmstudio_model_dirs() -> tuple[list[Path], str]:
    """Return existing LM Studio model directories and a short display label."""
    env_dirs = os.getenv('LMSTUDIO_MODELS_DIR', '').strip()
    candidates: list[Path] = []
    if env_dirs:
        for raw in env_dirs.split(os.pathsep):
            raw = raw.strip()
            if raw:
                candidates.append(Path(raw).expanduser())
    else:
        settings_path = Path.home() / '.lmstudio' / 'settings.json'
        downloads_dir: Path | None = None
        try:
            data = json.loads(settings_path.read_text(encoding='utf-8'))
            raw_dl = data.get('downloadsFolder')
            if isinstance(raw_dl, str) and raw_dl.strip():
                downloads_dir = Path(raw_dl).expanduser()
        except (OSError, ValueError, TypeError):
            downloads_dir = None
        candidates.append(downloads_dir or (Path.home() / '.lmstudio' / 'models'))
        bundled = Path.home() / '.lmstudio' / '.internal' / 'bundled-models'
        if bundled.is_dir():
            candidates.append(bundled)

    seen: set[Path] = set()
    existing: list[Path] = []
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            existing.append(resolved)
    display = abbreviate_home(existing[0]) if existing else abbreviate_home(candidates[0])
    return existing, display


def _derive_gguf_metadata(path: Path) -> tuple[str, str, str]:
    """Return (model_key, display_name, model_type) from a GGUF file path."""
    stem = path.stem
    stem = _SHARD_RE.sub('', stem)
    cleaned = _QUANT_SUFFIX_RE.sub('', stem).strip(' -._') or stem
    hint_text = f'{path.name} {path.parent.name}'.lower()
    model_type = 'embedding' if any(h in hint_text for h in _EMBED_HINTS) else 'llm'
    key = cleaned.lower().replace(' ', '-')
    if model_type == 'embedding' and not key.startswith('text-embedding-'):
        key = 'text-embedding-' + key
    if len(key) > 86:
        key = key[:86].rstrip('-._')
    return key, cleaned, model_type


def _walk_gguf_files(root: Path, max_depth: int = 4) -> list[Path]:
    found: list[Path] = []
    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        depth = len(current.parts) - root_depth
        dirnames[:] = [d for d in sorted(dirnames) if not d.startswith('.') and depth < max_depth]
        for fname in sorted(filenames):
            if not fname.lower().endswith('.gguf'):
                continue
            low = fname.lower()
            if 'mmproj' in low:
                continue
            shard = _SHARD_RE.search(Path(fname).stem)
            if shard and int(shard.group(1)) != 1:
                continue
            fpath = current / fname
            try:
                if fpath.stat().st_size <= 0:
                    continue
            except OSError:
                continue
            found.append(fpath)
    return found


def _gguf_total_size_bytes(fpath: Path) -> int:
    """Return total byte size across all parts of a sharded GGUF, or single file size."""
    try:
        base_size = fpath.stat().st_size
    except OSError:
        return 0
    shard = _SHARD_RE.search(fpath.stem)
    if not shard:
        return base_size
    prefix = fpath.stem[:shard.start()]
    total_str = shard.group(2)
    total_bytes = 0
    try:
        for cand in fpath.parent.glob(f'{prefix}-*-of-{total_str}{fpath.suffix}'):
            c_shard = _SHARD_RE.search(cand.stem)
            if c_shard and c_shard.group(2) == total_str and cand.is_file():
                try:
                    total_bytes += cand.stat().st_size
                except OSError:
                    continue
    except OSError:
        return base_size
    return total_bytes if total_bytes > 0 else base_size


def _read_gguf_block_count(model_path: Path) -> int | None:
    """Read `<arch>.block_count` from a GGUF header without loading weights."""
    _SCALAR_SIZES = {
        0: 1,   # UINT8
        1: 1,   # INT8
        2: 2,   # UINT16
        3: 2,   # INT16
        4: 4,   # UINT32
        5: 4,   # INT32
        6: 4,   # FLOAT32
        7: 1,   # BOOL
        10: 8,  # UINT64
        11: 8,  # INT64
        12: 8,  # FLOAT64
    }
    _INT_FMTS = {
        0: '<B',
        1: '<b',
        2: '<H',
        3: '<h',
        4: '<I',
        5: '<i',
        10: '<Q',
        11: '<q',
    }

    def _read_exact(f, n: int) -> bytes:
        data = f.read(n)
        if len(data) != n:
            raise EOFError('Unexpected EOF in GGUF header')
        return data

    def _read_str(f, len_fmt: str) -> str:
        length = struct.unpack(len_fmt, _read_exact(f, struct.calcsize(len_fmt)))[0]
        if length > 1024 * 1024:
            raise ValueError('GGUF string too long')
        return _read_exact(f, length).decode('utf-8', errors='replace')

    def _skip_value(f, vtype: int, len_fmt: str) -> None:
        if vtype in _SCALAR_SIZES:
            f.seek(_SCALAR_SIZES[vtype], os.SEEK_CUR)
            return
        if vtype == 8:
            length = struct.unpack(len_fmt, _read_exact(f, struct.calcsize(len_fmt)))[0]
            if length > 16 * 1024 * 1024:
                raise ValueError('GGUF string too long')
            f.seek(length, os.SEEK_CUR)
            return
        if vtype == 9:
            elem_type = struct.unpack('<I', _read_exact(f, 4))[0]
            count = struct.unpack(len_fmt, _read_exact(f, struct.calcsize(len_fmt)))[0]
            if count > 4_000_000:
                raise ValueError('GGUF array too large')
            if elem_type in _SCALAR_SIZES:
                f.seek(count * _SCALAR_SIZES[elem_type], os.SEEK_CUR)
            else:
                for _ in range(count):
                    _skip_value(f, elem_type, len_fmt)
            return
        raise ValueError(f'Unknown GGUF type {vtype}')

    try:
        with model_path.open('rb') as f:
            if _read_exact(f, 4) != b'GGUF':
                return None
            version = struct.unpack('<I', _read_exact(f, 4))[0]
            if version == 1:
                len_fmt = '<I'
                _tensor_count = struct.unpack('<I', _read_exact(f, 4))[0]
                kv_count = struct.unpack('<I', _read_exact(f, 4))[0]
            elif version in (2, 3):
                len_fmt = '<Q'
                _tensor_count = struct.unpack('<Q', _read_exact(f, 8))[0]
                kv_count = struct.unpack('<Q', _read_exact(f, 8))[0]
            else:
                return None
            for _ in range(min(kv_count, 4096)):
                key = _read_str(f, len_fmt)
                vtype = struct.unpack('<I', _read_exact(f, 4))[0]
                if key.endswith('.block_count') and vtype in _INT_FMTS:
                    fmt = _INT_FMTS[vtype]
                    val = struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
                    return int(val) if val > 0 else None
                _skip_value(f, vtype, len_fmt)
    except (OSError, EOFError, struct.error, ValueError):
        return None
    return None


def discover_disk_lmstudio_models(
    dirs: list[Path] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], str]:
    """Scan local model directories for GGUF files without requiring LM Studio app."""
    if dirs is None:
        scan_dirs, display_dir = resolve_lmstudio_model_dirs()
    else:
        scan_dirs = [Path(d).expanduser() for d in dirs if Path(d).expanduser().is_dir()]
        display_dir = abbreviate_home(scan_dirs[0]) if scan_dirs else ''

    catalog: list[dict[str, Any]] = []
    index: dict[str, dict[str, Any]] = {}
    for root in scan_dirs:
        for fpath in _walk_gguf_files(root):
            key, display_name, model_type = _derive_gguf_metadata(fpath)
            if key in index:
                parent_slug = re.sub(r'[^a-z0-9._-]+', '-', fpath.parent.name.lower()).strip('-')
                alt = f'{key}-{parent_slug}'[:86] if parent_slug else f'{key}-2'[:86]
                suffix = 2
                while alt in index:
                    alt = f'{key[:80]}-{suffix}'
                    suffix += 1
                key = alt
            size_bytes = _gguf_total_size_bytes(fpath)
            index[key] = {
                'key': key,
                'path': fpath,
                'size_bytes': size_bytes,
                'model_type': model_type,
                'display_name': display_name,
            }
            catalog.append(dict(
                id='lmstudio:' + key,
                name=key,
                runtime='lmstudio',
                runtime_model=key,
                model_type=model_type,
                capability='lmstudio:' + key,
                description=f'本機 GGUF（磁碟掃描）· {display_name} · {model_type}',
                size_bytes=size_bytes or None,
            ))
    catalog.sort(key=lambda item: item['name'])
    return catalog, index, display_dir


def resolve_comfyui_models_dir() -> Path | None:
    env_dir = os.getenv('COMFYUI_MODELS_DIR', '').strip()
    candidates = [Path(env_dir).expanduser()] if env_dir else [Path.home() / 'ComfyUI' / 'models']
    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()
    return None


def discover_disk_comfyui_snapshot(models_dir: Path | None = None) -> dict[str, Any]:
    """Scan ComfyUI's models directory on disk when the ComfyUI HTTP server is offline."""
    root = models_dir if models_dir is not None else resolve_comfyui_models_dir()
    if root is None or not root.is_dir():
        return {'status': 'offline', 'queue_status': 'unavailable', 'models_status': 'unavailable'}

    groups: list[dict[str, Any]] = []
    try:
        entries = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('.'))
    except OSError:
        return {'status': 'offline', 'queue_status': 'unavailable', 'models_status': 'unavailable'}

    for folder_path in entries[:32]:
        folder = folder_path.name
        if folder in _COMFY_SKIP_DIRS:
            continue
        files: list[str] = []
        base_depth = len(folder_path.parts)
        for dirpath, dirnames, filenames in os.walk(folder_path):
            cur = Path(dirpath)
            depth = len(cur.parts) - base_depth
            dirnames[:] = [d for d in sorted(dirnames) if not d.startswith('.') and depth < 3]
            for fname in sorted(filenames):
                if fname.startswith('.'):
                    continue
                fpath = cur / fname
                if fpath.suffix.lower() not in _COMFY_MODEL_EXTS:
                    continue
                try:
                    if fpath.stat().st_size <= 0:
                        continue
                except OSError:
                    continue
                rel = fpath.relative_to(folder_path).as_posix()
                files.append(rel)
        groups.append({
            'folder': folder,
            'status': 'online',
            'count': len(files),
            'files': files[:200],
            'truncated': len(files) > 200,
        })

    return {
        'status': 'offline',
        'queue_status': 'unavailable',
        'models_status': 'online',
        'catalog_source': 'disk',
        'models_dir': abbreviate_home(root),
        'model_groups': groups,
        'model_folders_total': len(groups),
        'gpu_placement_supported': False,
    }


def _backend_rank(binary_path: Path) -> tuple[int, tuple[int, int, int]]:
    parent = binary_path.parent.name.lower()
    if 'nvidia-cuda12' in parent or 'cuda12' in parent:
        family = 5
    elif 'nvidia-cuda' in parent or 'cuda' in parent:
        family = 4
    elif 'metal' in parent or 'rocm' in parent or 'hip' in parent:
        family = 3
    elif 'vulkan' in parent:
        family = 2
    else:
        family = 1
    match = _VERSION_RE.search(parent)
    version = tuple(int(g) for g in match.groups()) if match else (0, 0, 0)
    return family, version


def _is_executable_binary(candidate: Path) -> bool:
    if not candidate.is_file():
        return False
    if os.name == 'nt' or sys.platform == 'win32':
        return candidate.suffix.lower() in ('.exe', '.bat', '.cmd', '')
    return os.access(candidate, os.X_OK)


def find_llama_server() -> tuple[Path, Path] | None:
    """Locate an executable llama-server binary and its shared library directory."""
    env_bin = os.getenv('LLAMA_SERVER_BIN', '').strip()
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if _is_executable_binary(candidate):
            return candidate, candidate.parent

    names = ('llama-server.exe', 'llama-server') if (os.name == 'nt' or sys.platform == 'win32') else ('llama-server',)
    for bin_name in names:
        on_path = shutil.which(bin_name)
        if on_path:
            p = Path(on_path)
            return p, p.parent

    backends_root = Path.home() / '.lmstudio' / 'extensions' / 'backends'
    if backends_root.is_dir():
        candidates = [
            p
            for bin_name in names
            for p in backends_root.glob(f'llama.cpp-*/{bin_name}')
            if _is_executable_binary(p)
        ]
        if candidates:
            best = max(candidates, key=_backend_rank)
            return best, best.parent
    return None


def _allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


def _tail_log_file(log_path: Path, max_chars: int = 400) -> str:
    try:
        text = log_path.read_text(encoding='utf-8', errors='replace').strip()
        if not text:
            return ''
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        snippet = ' | '.join(lines[-4:])
        return snippet[-max_chars:]
    except OSError:
        return ''


@dataclass
class ManagedLlamaInstance:
    model: str
    model_type: str
    path: Path
    port: int
    process: subprocess.Popen[bytes]
    target_gpus: list[int] | None
    available_gpu_indices: list[int]
    size_bytes: int
    log_path: Path
    load_config: dict[str, Any]

    @property
    def pid(self) -> int:
        return self.process.pid

    def is_alive(self) -> bool:
        return self.process.poll() is None

    def configured_placement(self) -> dict[str, Any]:
        all_indices = sorted({i for i in self.available_gpu_indices if isinstance(i, int) and i >= 0})
        ratio = self.load_config.get('gpu_offload_ratio', 1.0)
        if isinstance(ratio, (int, float)) and ratio <= 0.0:
            return {
                'mode': 'cpu',
                'gpu_indices': [],
                'main_gpu': None,
                'disabled_gpus': all_indices,
                'split_strategy': None,
                'ratio': 'off',
            }
        if self.target_gpus:
            selected = sorted(self.target_gpus)
            disabled = [i for i in all_indices if i not in selected]
            return {
                'mode': 'pinned',
                'gpu_indices': selected,
                'main_gpu': selected[0],
                'disabled_gpus': disabled,
                'split_strategy': 'favorMainGpu' if len(selected) == 1 else 'evenly',
                'ratio': ratio,
            }
        return {
            'mode': 'auto',
            'gpu_indices': all_indices,
            'main_gpu': None,
            'disabled_gpus': [],
            'split_strategy': 'evenly',
            'ratio': ratio,
        }


class LocalLlamaManager:
    """Manages host-local llama-server processes for direct GGUF loading and inference."""

    def __init__(self, binary_resolver=find_llama_server):
        self._binary_resolver = binary_resolver
        self._lock = threading.RLock()
        self._instances: dict[str, ManagedLlamaInstance] = {}
        self._model_locks: dict[str, threading.Lock] = {}
        self._shutdown_gen = 0

    def _get_model_lock(self, model_name: str) -> threading.Lock:
        with self._lock:
            lock = self._model_locks.get(model_name)
            if lock is None:
                lock = threading.Lock()
                self._model_locks[model_name] = lock
            return lock

    def binary_info(self) -> tuple[Path, Path] | None:
        return self._binary_resolver()

    def is_available(self) -> bool:
        return self.binary_info() is not None

    def _cleanup_instance(self, inst: ManagedLlamaInstance) -> None:
        try:
            if inst.is_alive():
                inst.process.terminate()
                try:
                    inst.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    inst.process.kill()
                    inst.process.wait(timeout=5)
        except OSError:
            pass
        try:
            inst.log_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _prune_dead_locked(self) -> None:
        dead = [name for name, inst in self._instances.items() if not inst.is_alive()]
        for name in dead:
            inst = self._instances.pop(name)
            try:
                inst.log_path.unlink(missing_ok=True)
            except OSError:
                pass

    def get_instance(self, model_name: str) -> ManagedLlamaInstance | None:
        with self._lock:
            self._prune_dead_locked()
            return self._instances.get(model_name)

    def has_instance(self, model_name: str) -> bool:
        return self.get_instance(model_name) is not None

    def unload(self, model_name: str) -> bool:
        with self._get_model_lock(model_name):
            with self._lock:
                inst = self._instances.pop(model_name, None)
            if inst is None:
                return False
            self._cleanup_instance(inst)
            return True

    def shutdown_all(self) -> None:
        with self._lock:
            self._shutdown_gen += 1
            instances = list(self._instances.values())
            self._instances.clear()
        for inst in instances:
            self._cleanup_instance(inst)

    def load(
        self,
        model_name: str,
        model_info: dict[str, Any],
        *,
        target_gpus: list[int] | None,
        available_gpu_indices: list[int],
        replace: bool = False,
        load_config: dict[str, Any] | None = None,
        timeout_s: float = 180.0,
    ) -> ManagedLlamaInstance:
        normalized_gpus = sorted({i for i in target_gpus if isinstance(i, int) and i >= 0}) if target_gpus is not None else None
        if target_gpus is not None and not normalized_gpus:
            raise ValueError('target_gpus must be non-empty when provided')
        cfg = dict(load_config) if isinstance(load_config, dict) else {}
        model_type = model_info.get('model_type') or 'llm'
        default_ctx = int(os.getenv('LLAMA_DIRECT_CTX_SIZE', '4096' if model_type != 'embedding' else '2048'))
        ctx_val = cfg.get('context_length')
        effective_ctx = int(ctx_val) if isinstance(ctx_val, int) and not isinstance(ctx_val, bool) and ctx_val > 0 else default_ctx
        effective_cfg: dict[str, Any] = {'context_length': effective_ctx}
        raw_ratio = cfg.get('gpu_offload_ratio')
        if raw_ratio is not None:
            if not isinstance(raw_ratio, (int, float)) or isinstance(raw_ratio, bool) or not math.isfinite(raw_ratio):
                raise ValueError('gpu_offload_ratio must be a finite number')
            requested_ratio = round(max(0.0, min(1.0, float(raw_ratio))), 4)
        else:
            requested_ratio = 1.0
        if isinstance(cfg.get('eval_batch_size'), int) and not isinstance(cfg.get('eval_batch_size'), bool) and cfg['eval_batch_size'] > 0:
            effective_cfg['eval_batch_size'] = cfg['eval_batch_size']
        if isinstance(cfg.get('flash_attention'), bool):
            effective_cfg['flash_attention'] = cfg['flash_attention']
        if isinstance(cfg.get('offload_kv_cache_to_gpu'), bool):
            effective_cfg['offload_kv_cache_to_gpu'] = cfg['offload_kv_cache_to_gpu']
        if isinstance(cfg.get('kv_cache_quantization'), str) and cfg['kv_cache_quantization'] in ('f16', 'q8_0', 'q4_0'):
            effective_cfg['kv_cache_quantization'] = cfg['kv_cache_quantization']
        if isinstance(cfg.get('keep_model_in_memory'), bool):
            effective_cfg['keep_model_in_memory'] = cfg['keep_model_in_memory']
        if isinstance(cfg.get('try_mmap'), bool):
            effective_cfg['try_mmap'] = cfg['try_mmap']
        if isinstance(cfg.get('seed'), int) and not isinstance(cfg.get('seed'), bool) and cfg['seed'] >= 0:
            effective_cfg['seed'] = cfg['seed']

        model_path = Path(model_info['path'])
        if requested_ratio <= 0.0:
            n_gpu_layers = '0'
            applied_ratio = 0.0
        elif requested_ratio >= 1.0:
            n_gpu_layers = '999'
            applied_ratio = 1.0
        else:
            if not model_path.is_file():
                raise RuntimeError(f'磁碟上找不到模型檔案：{model_path.name}')
            block_count = _read_gguf_block_count(model_path)
            if block_count is None or block_count <= 0:
                raise ValueError('無法從 GGUF 讀取模型層數，無法精確執行部分 gpu_offload_ratio（僅支援 0 或 1）。')
            layers = max(0, min(block_count, round(block_count * requested_ratio)))
            n_gpu_layers = str(layers)
            applied_ratio = round(layers / block_count, 4)
        effective_cfg['gpu_offload_ratio'] = applied_ratio

        with self._get_model_lock(model_name):
            with self._lock:
                start_gen = self._shutdown_gen
                self._prune_dead_locked()
                existing = self._instances.get(model_name)
                if existing is not None:
                    if not replace and existing.target_gpus == normalized_gpus and (not cfg or existing.load_config == effective_cfg):
                        return existing
                    self._instances.pop(model_name, None)
            if existing is not None:
                self._cleanup_instance(existing)

            resolved = self.binary_info()
            if resolved is None:
                raise RuntimeError('找不到可用的 llama-server 執行檔，請設定 LLAMA_SERVER_BIN 或開啟 LM Studio。')
            binary_path, lib_dir = resolved
            if not model_path.is_file():
                raise RuntimeError(f'磁碟上找不到模型檔案：{model_path.name}')

            port = _allocate_free_port()
            env = os.environ.copy()
            existing_path = env.get('PATH', '')
            env['PATH'] = f'{lib_dir}{os.pathsep}{existing_path}' if existing_path else str(lib_dir)
            existing_ld = env.get('LD_LIBRARY_PATH', '')
            env['LD_LIBRARY_PATH'] = f'{lib_dir}{os.pathsep}{existing_ld}' if existing_ld else str(lib_dir)
            if sys.platform == 'darwin':
                existing_dyld = env.get('DYLD_LIBRARY_PATH', '')
                env['DYLD_LIBRARY_PATH'] = f'{lib_dir}{os.pathsep}{existing_dyld}' if existing_dyld else str(lib_dir)
            env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
            if effective_cfg['gpu_offload_ratio'] <= 0.0:
                env['CUDA_VISIBLE_DEVICES'] = ''
                env['HIP_VISIBLE_DEVICES'] = ''
                env['ROCR_VISIBLE_DEVICES'] = ''
                env['GGML_VK_VISIBLE_DEVICES'] = ''
            elif normalized_gpus is not None:
                gpu_csv = ','.join(str(i) for i in normalized_gpus)
                env['CUDA_VISIBLE_DEVICES'] = gpu_csv
                env['HIP_VISIBLE_DEVICES'] = gpu_csv
                env['ROCR_VISIBLE_DEVICES'] = gpu_csv
                env['GGML_VK_VISIBLE_DEVICES'] = gpu_csv
            else:
                for var in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GGML_VK_VISIBLE_DEVICES'):
                    env.pop(var, None)

            cmd = [
                str(binary_path),
                '--model', str(model_path),
                '--alias', model_name,
                '--host', '127.0.0.1',
                '--port', str(port),
                '--ctx-size', str(effective_ctx),
                '--n-gpu-layers', n_gpu_layers,
            ]
            if 'eval_batch_size' in effective_cfg:
                cmd.extend(['--batch-size', str(effective_cfg['eval_batch_size'])])
            if 'flash_attention' in effective_cfg:
                cmd.extend(['--flash-attn', 'on' if effective_cfg['flash_attention'] else 'off'])
            if effective_cfg.get('offload_kv_cache_to_gpu') is False:
                cmd.append('--no-kv-offload')
            if 'kv_cache_quantization' in effective_cfg:
                kvq = effective_cfg['kv_cache_quantization']
                cmd.extend(['--cache-type-k', kvq, '--cache-type-v', kvq])
            if effective_cfg.get('keep_model_in_memory') is True:
                cmd.append('--mlock')
            if effective_cfg.get('try_mmap') is False:
                cmd.append('--no-mmap')
            if 'seed' in effective_cfg:
                cmd.extend(['--seed', str(effective_cfg['seed'])])
            if model_type == 'embedding':
                cmd.append('--embeddings')
            if effective_cfg['gpu_offload_ratio'] > 0.0:
                if normalized_gpus is not None and len(normalized_gpus) == 1:
                    cmd.extend(['--split-mode', 'none', '--main-gpu', '0'])
                else:
                    cmd.extend(['--split-mode', 'layer'])

            with self._lock:
                if self._shutdown_gen != start_gen:
                    raise RuntimeError('LocalLlamaManager shutting down')

            fd, raw_log = tempfile.mkstemp(prefix='gcc-llama-', suffix='.log')
            log_path = Path(raw_log)
            popen_kwargs: dict[str, Any] = (
                {'start_new_session': True}
                if os.name != 'nt'
                else {'creationflags': getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)}
            )
            try:
                with os.fdopen(fd, 'wb') as log_file:
                    proc = subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        **popen_kwargs,
                    )
            except OSError as exc:
                log_path.unlink(missing_ok=True)
                raise RuntimeError(f'無法啟動 llama-server：{exc}') from exc

            inst = ManagedLlamaInstance(
                model=model_name,
                model_type=model_type,
                path=model_path,
                port=port,
                process=proc,
                target_gpus=normalized_gpus,
                available_gpu_indices=list(available_gpu_indices),
                size_bytes=int(model_info.get('size_bytes') or 0),
                log_path=log_path,
                load_config=effective_cfg,
            )

            deadline = time.monotonic() + timeout_s
            try:
                with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=3.0, trust_env=False) as probe:
                    while time.monotonic() < deadline:
                        with self._lock:
                            aborted = self._shutdown_gen != start_gen
                        if aborted:
                            self._cleanup_instance(inst)
                            raise RuntimeError('LocalLlamaManager shutting down')
                        rc = proc.poll()
                        if rc is not None:
                            tail = _tail_log_file(log_path)
                            self._cleanup_instance(inst)
                            detail = f'：{tail}' if tail else ''
                            raise RuntimeError(f'llama-server 載入模型失敗（exit {rc}）{detail}')
                        try:
                            res = probe.get('/health')
                            if res.status_code == 200:
                                with self._lock:
                                    if self._shutdown_gen != start_gen:
                                        self._cleanup_instance(inst)
                                        raise RuntimeError('LocalLlamaManager shutting down')
                                    prev = self._instances.get(model_name)
                                    self._instances[model_name] = inst
                                if prev is not None and prev is not inst:
                                    self._cleanup_instance(prev)
                                return inst
                        except httpx.HTTPError:
                            pass
                        time.sleep(0.4)
            except RuntimeError:
                raise
            except Exception as exc:
                self._cleanup_instance(inst)
                raise ExecutionUncertain(f'等待 llama-server 就緒時發生異常：{exc}') from exc

            self._cleanup_instance(inst)
            raise ExecutionUncertain('llama-server 載入逾時，已中止並釋放程序。')

    def loaded_models(
        self,
        gpu_processes: dict[int, dict[str, Any]] | None = None,
        matched_pids: set[int] | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            self._prune_dead_locked()
            instances = list(self._instances.values())

        entries: list[dict[str, Any]] = []
        for inst in instances:
            entry: dict[str, Any] = {
                'name': inst.model,
                'instance_id': f'direct:{inst.model}',
                'size_bytes': inst.size_bytes or None,
                'vram_bytes': None,
                'configured_placement': inst.configured_placement(),
                'load_config': dict(inst.load_config),
            }
            if gpu_processes is None:
                entry['observed_gpus'] = []
                entry['observed_status'] = 'unavailable'
            else:
                proc_info = gpu_processes.get(inst.pid)
                if proc_info:
                    gpus = proc_info.get('gpus') or []
                    entry['observed_gpus'] = gpus
                    entry['observed_status'] = 'observed' if gpus else 'cpu_only'
                    if matched_pids is not None:
                        matched_pids.add(inst.pid)
                else:
                    entry['observed_gpus'] = []
                    entry['observed_status'] = 'unmatched'
            entries.append(entry)
        return entries


def control_direct_llama(
    manager: LocalLlamaManager,
    disk_index: dict[str, dict[str, Any]],
    job: dict[str, Any],
    report,
    *,
    available_gpu_indices: list[int],
) -> None:
    """Execute load/unload directly via managed llama-server without LM Studio app."""
    model = job['model'].split(':', 1)[1]
    params = job.get('parameters', {})
    action = params['model_action']
    target_gpus = params.get('gpu_indices')
    replace = bool(params.get('replace', False))

    ack = report(status='running', runtime_state={'phase': action}, message=f'正在透過本地 llama-server 執行模型 {action}。')
    if ack.get('status') == 'cancelling':
        report(status='cancelled', message='模型操作尚未執行，已取消。')
        return

    if action == 'unload':
        manager.unload(model)
        report(
            status='completed',
            progress=100,
            runtime_state={'phase': 'completed'},
            message='已卸載本地 llama-server 模型並釋放顯存。',
            result={'runtime': 'lmstudio', 'backend': 'direct_llama', 'model': model, 'model_action': 'unload', 'loaded': False},
        )
        return

    model_info = disk_index.get(model)
    if not model_info:
        raise RuntimeError(f'磁碟模型目錄中找不到 {model}。')

    raw_load_config = params.get('load_config') if isinstance(params.get('load_config'), dict) else None
    inst = manager.load(
        model,
        model_info,
        target_gpus=target_gpus,
        available_gpu_indices=available_gpu_indices,
        replace=replace,
        load_config=raw_load_config,
    )
    result: dict[str, Any] = {
        'runtime': 'lmstudio',
        'backend': 'direct_llama',
        'model': model,
        'model_action': 'load',
        'loaded': True,
        'configured_placement': inst.configured_placement(),
        'load_config': dict(inst.load_config),
    }
    if target_gpus is not None:
        result['requested_gpu_indices'] = target_gpus
    report(
        status='completed',
        progress=100,
        runtime_state={'phase': 'completed'},
        message='本地 llama-server 已載入模型並就緒。',
        result=result,
    )


def generate_direct_llama(
    manager: LocalLlamaManager,
    disk_index: dict[str, dict[str, Any]],
    job: dict[str, Any],
    report,
    *,
    available_gpu_indices: list[int],
) -> None:
    """Run real OpenAI-compatible streaming inference directly on a managed llama-server."""
    from .services import generate_lmstudio

    model = job['model'].split(':', 1)[1]
    params = job.get('parameters', {})
    inst = manager.get_instance(model)
    loaded_temporarily = False
    if inst is None:
        model_info = disk_index.get(model)
        if not model_info:
            raise RuntimeError(f'磁碟模型目錄中找不到 {model}。')
        ack = report(status='running', runtime_state={'phase': 'loading', 'text': ''}, message='正在啟動本地 llama-server 載入模型。')
        if ack.get('status') == 'cancelling':
            report(status='cancelled', message='尚未啟動本地推論，已取消。')
            return
        temp_load_cfg = {}
        raw_ctx = params.get('num_ctx')
        if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0:
            temp_load_cfg['context_length'] = raw_ctx
        inst = manager.load(
            model,
            model_info,
            target_gpus=None,
            available_gpu_indices=available_gpu_indices,
            replace=False,
            load_config=temp_load_cfg or None,
        )
        loaded_temporarily = True

    try:
        with httpx.Client(base_url=f'http://127.0.0.1:{inst.port}', timeout=httpx.Timeout(180, connect=5), trust_env=False) as direct_client:
            generate_lmstudio(direct_client, job, report)
    finally:
        if loaded_temporarily and not job.get('keep_model_loaded', False):
            manager.unload(model)
