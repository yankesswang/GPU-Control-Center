"""Disk-based model discovery and direct managed llama-server execution.

Allows the host agent to list installed GGUF / ComfyUI models directly from
configured filesystem paths and load/unload/serve GGUF models on specific GPUs
using a local llama-server binary even when the LM Studio desktop app is closed.
"""
from __future__ import annotations

import json
import logging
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
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from .context_guard import (
    AdaptiveContextPlan,
    ContextLengthExceededError,
    estimate_full_output_context_tokens,
    estimate_needed_context_tokens,
    pick_auto_context_size,
    plan_adaptive_context_candidates,
    resolve_overflow_policy,
    truncate_params_to_context,
)
from .runtimes import ExecutionUncertain, MtpPrerequisiteError

log = logging.getLogger('agent.local_runtime')

_QUANT_SUFFIX_RE = re.compile(
    r'(?:[-._](?:UD|IQ\d_[A-Z0-9_]+|Q\d_[A-Z0-9_]+|Q\d-[A-Z0-9-]+|Q\d_0|Q\d_1|F16|F32|BF16|FP16|FP32|MXFP4(?:_MOE)?))+$',
    re.IGNORECASE,
)
_SHARD_RE = re.compile(r'-(\d{5})-of-(\d{5})$', re.IGNORECASE)
_EMBED_HINTS = ('embed', 'bge-m3', 'minilm', 'e5-small', 'e5-base', 'e5-large')
_RERANK_RE = re.compile(r're[-_. ]?rank|cross[-_. ]?encoder', re.IGNORECASE)
_AUDIO_RE = re.compile(r'(?:^|[/_.\s-])(?:tts|stt|asr|whisper)(?:[/_.\s-]|$)', re.IGNORECASE)
_AUDIO_ARCH_HINTS = ('tts', 'stt', 'asr', 'whisper', 'audio', 'wav', 'snac', 'encodec', 'codec')
# llama.cpp `<arch>.pooling_type`: 0 none, 1 mean, 2 cls, 3 last, 4 rank.
_EMBED_POOLING = {1, 2, 3}
_RANK_POOLING = 4
_GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_SCALAR_FMT = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
_GGUF_MAX_STR = 1 << 20
_GGUF_MAX_KV = 100_000
_gguf_header_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
_COMFY_MODEL_EXTS = {'.safetensors', '.gguf', '.ckpt', '.pt', '.pth', '.bin', '.onnx', '.sft'}
_COMFY_SKIP_DIRS = {'custom_nodes', 'configs', 'datasets', '__pycache__'}
_VERSION_RE = re.compile(r'(\d+)\.(\d+)\.(\d+)')


@lru_cache(maxsize=16)
def _llama_server_help(binary_path: Path, lib_dir: Path) -> str:
    try:
        env = os.environ.copy()
        existing_ld = env.get('LD_LIBRARY_PATH', '')
        env['LD_LIBRARY_PATH'] = f'{lib_dir}:{existing_ld}' if existing_ld else str(lib_dir)
        out = subprocess.run(
            [str(binary_path), '--help'],
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return (out.stdout or '') + (out.stderr or '')
    except (OSError, subprocess.SubprocessError):
        return ''


def _supports_kv_unified_per_slot(binary_path: Path, lib_dir: Path) -> bool:
    return '--kv-unified-per-slot' in _llama_server_help(binary_path, lib_dir)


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


def read_gguf_header(path: Path) -> dict[str, Any]:
    """Read the small classification-relevant subset of a GGUF header.

    Reads architecture, pooling, context and MTP metadata. Parsing stops at the
    tokenizer section, so huge vocab arrays are never scanned. Results are cached by (path, size, mtime).
    Any malformed or unreadable file yields an empty dict instead of raising.
    """
    try:
        st = path.stat()
    except OSError:
        return {}
    cache_key = (str(path), st.st_size, int(st.st_mtime_ns))
    cached = _gguf_header_cache.get(cache_key)
    if cached is not None:
        return cached
    info: dict[str, Any] = {'architecture': None, 'pooling_type': None, 'causal': None}

    def read_exact(f, n: int) -> bytes:
        data = f.read(n)
        if len(data) != n:
            raise EOFError
        return data

    def read_str(f) -> str:
        (n,) = struct.unpack('<Q', read_exact(f, 8))
        if n > _GGUF_MAX_STR:
            raise ValueError('GGUF string too long')
        return read_exact(f, n).decode('utf-8', 'replace')

    def skip_value(f, vtype: int, depth: int = 0) -> None:
        if depth > 4:
            raise ValueError('GGUF array nesting too deep')
        if vtype == 8:
            (n,) = struct.unpack('<Q', read_exact(f, 8))
            if n > _GGUF_MAX_STR:
                raise ValueError('GGUF string too long')
            f.seek(n, 1)
        elif vtype == 9:
            (etype,) = struct.unpack('<I', read_exact(f, 4))
            (count,) = struct.unpack('<Q', read_exact(f, 8))
            if etype in _GGUF_SCALAR_SIZES:
                f.seek(_GGUF_SCALAR_SIZES[etype] * count, 1)
            else:
                if count > _GGUF_MAX_KV:
                    raise ValueError('GGUF array too large')
                for _ in range(count):
                    skip_value(f, etype, depth + 1)
        elif vtype in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[vtype], 1)
        else:
            raise ValueError(f'Unknown GGUF value type {vtype}')

    try:
        with open(path, 'rb') as f:
            if read_exact(f, 4) != b'GGUF':
                raise ValueError('not a GGUF file')
            read_exact(f, 4)  # version
            _n_tensors, n_kv = struct.unpack('<QQ', read_exact(f, 16))
            for _ in range(min(n_kv, _GGUF_MAX_KV)):
                key = read_str(f)
                (vtype,) = struct.unpack('<I', read_exact(f, 4))
                if key.startswith('tokenizer.'):
                    break
                wanted = (
                    key == 'general.architecture'
                    or key.endswith('.pooling_type')
                    or key.endswith('.attention.causal')
                    or key.endswith('.context_length')
                    or key.endswith('.block_count')
                    or key.endswith('.nextn_predict_layers')
                )
                if wanted and vtype == 8:
                    val: Any = read_str(f)
                elif wanted and vtype in _GGUF_SCALAR_FMT:
                    (val,) = struct.unpack('<' + _GGUF_SCALAR_FMT[vtype], read_exact(f, _GGUF_SCALAR_SIZES[vtype]))
                else:
                    skip_value(f, vtype)
                    continue
                if key == 'general.architecture':
                    info['architecture'] = str(val).lower()
                elif key.endswith('.pooling_type'):
                    info['pooling_type'] = int(val)
                elif key.endswith('.context_length'):
                    ctx_i = int(val)
                    if 256 <= ctx_i <= 2_097_152:
                        info['context_length'] = ctx_i
                elif key.endswith('.block_count'):
                    blk_i = int(val)
                    if 1 <= blk_i <= 512:
                        info['block_count'] = blk_i
                elif key.endswith('.nextn_predict_layers'):
                    if type(val) is int and val > 0:
                        info['nextn_predict_layers'] = val
                else:
                    info['causal'] = bool(val)
    except (OSError, EOFError, ValueError, struct.error):
        info = {}
    _gguf_header_cache[cache_key] = info
    return info


def classify_gguf_model(path: Path, header: dict[str, Any] | None = None) -> str:
    """Classify a GGUF file as llm / embedding / reranker / audio using header metadata, then name hints."""
    header = read_gguf_header(path) if header is None else header
    arch = str(header.get('architecture') or '')
    pooling = header.get('pooling_type')
    hint_text = f'{path.name} {path.parent.name}'.lower()
    if any(h in arch for h in _AUDIO_ARCH_HINTS) or _AUDIO_RE.search(hint_text):
        return 'audio'
    if pooling == _RANK_POOLING or _RERANK_RE.search(hint_text):
        return 'reranker'
    if pooling in _EMBED_POOLING or header.get('causal') is False or any(h in hint_text for h in _EMBED_HINTS):
        return 'embedding'
    return 'llm'


def _derive_gguf_metadata(path: Path) -> tuple[str, str, str]:
    """Return (model_key, display_name, model_type) from a GGUF file path."""
    stem = path.stem
    stem = _SHARD_RE.sub('', stem)
    cleaned = _QUANT_SUFFIX_RE.sub('', stem).strip(' -._') or stem
    model_type = classify_gguf_model(path)
    key = cleaned.lower().replace(' ', '-')
    if model_type == 'embedding' and not key.startswith('text-embedding-'):
        key = 'text-embedding-' + key
    if len(key) > 86:
        key = key[:86].rstrip('-._')
    return key, cleaned, model_type


def _sibling_mmproj(model_path: Path) -> Path | None:
    """The multimodal projector stored beside a GGUF model, preferring F16 over other precisions."""
    try:
        candidates = sorted(p for p in model_path.parent.glob('*.gguf')
                            if 'mmproj' in p.name.lower() and p.is_file() and p.stat().st_size > 0)
    except OSError:
        return None
    if not candidates:
        return None
    return next((p for p in candidates if 'f16' in p.name.lower()), candidates[0])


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
            hdr = read_gguf_header(fpath)
            header_ctx = hdr.get('context_length')
            max_ctx = int(header_ctx) if isinstance(header_ctx, int) and header_ctx >= 256 else None
            block_count = int(hdr['block_count']) if isinstance(hdr.get('block_count'), int) else None
            mmproj_path = _sibling_mmproj(fpath) if model_type == 'llm' else None
            try:
                mmproj_size_bytes = mmproj_path.stat().st_size if mmproj_path else 0
            except OSError:
                mmproj_size_bytes = 0
            index[key] = {
                'key': key,
                'path': fpath,
                'size_bytes': size_bytes,
                'model_type': model_type,
                'display_name': display_name,
                'max_context_length': max_ctx,
                'block_count': block_count,
                'mmproj_size_bytes': mmproj_size_bytes,
            }
            spec_entry = dict(
                id='lmstudio:' + key,
                name=key,
                runtime='lmstudio',
                runtime_model=key,
                model_type=model_type,
                capability='lmstudio:' + key,
                description=f'本機 GGUF（磁碟掃描）· {display_name} · {model_type}',
                size_bytes=size_bytes or None,
                mmproj_size_bytes=mmproj_size_bytes or None,
            )
            if max_ctx is not None:
                spec_entry['max_context_length'] = max_ctx
            if model_type == 'llm' and hdr.get('architecture'):
                spec_entry['mtp_supported'] = bool(hdr.get('nextn_predict_layers'))
            catalog.append(spec_entry)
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


def _gguf_total_size_bytes(fpath: Path) -> int:
    """Total bytes across every part of a sharded GGUF (name-00001-of-0000N.gguf), else the file's size."""
    try:
        shard = _SHARD_RE.search(fpath.stem)
        if shard:
            prefix = fpath.stem[:shard.start()]
            count = int(shard.group(2))
            return sum(
                fpath.with_name(f'{prefix}-{part:05d}-of-{count:05d}{fpath.suffix}').stat().st_size
                for part in range(1, count + 1)
            )
        return fpath.stat().st_size
    except OSError:
        return 0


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


_NOISE_LOG_RE = re.compile(
    r'^(?:LMSTUDIO_STARTUP_ERROR:|'
    r'\d+\.\d+\.\d+\.\d+\s+[IWE]\s+srv\s+|'
    r'.*cleaning up before exit|'
    r'.*exiting due to model loading error)',
    re.IGNORECASE,
)
_CUDA_ALLOC_RE = re.compile(r'unable to allocate\s+CUDA(\d+)\s+buffer', re.IGNORECASE)
_PATH_PREFIX_RE = re.compile(r"(?:[A-Za-z]:\\|/|~/)?[^\s:'\"]+[/\\]([^\s:'\"]+\.gguf)['\"]?\s*:?\s*", re.IGNORECASE)


def _format_gpu_target(target_gpus: list[int] | None, cuda_index: int | None = None) -> str:
    if target_gpus:
        if cuda_index is not None and 0 <= cuda_index < len(target_gpus):
            return f'GPU {target_gpus[cuda_index]:02d}'
        if len(target_gpus) == 1:
            return f'GPU {target_gpus[0]:02d}'
        return 'GPU ' + '、'.join(f'{g:02d}' for g in target_gpus)
    if cuda_index is not None:
        return f'GPU {cuda_index:02d}'
    return ''


def _summarize_llama_error(
    log_path: Path,
    target_gpus: list[int] | None = None,
    rc: int | None = None,
) -> str:
    try:
        raw_text = log_path.read_text(encoding='utf-8', errors='replace').strip()
    except OSError:
        raw_text = ''
    if raw_text:
        tail_for_log = ' | '.join(line.strip() for line in raw_text.splitlines() if line.strip())[-600:]
        log.warning('llama-server exited with code %s: %s', rc, tail_for_log)

    lower = raw_text.lower()
    cuda_match = _CUDA_ALLOC_RE.search(raw_text)
    if cuda_match or any(
        needle in lower
        for needle in (
            'out of memory',
            'cuda error: out of memory',
            'ggml_backend_cuda_buffer_type_alloc_buffer',
            'failed to allocate',
            'not enough memory',
            'insufficient memory',
        )
    ):
        cuda_idx = int(cuda_match.group(1)) if cuda_match else None
        gpu_label = _format_gpu_target(target_gpus, cuda_idx)
        if gpu_label:
            return f'{gpu_label} 顯存不足，無法載入模型。請先卸載其他模型或改選其他 GPU。'
        return '顯存不足，無法載入模型。請先卸載其他模型後再試。'

    if 'failed to create context' in lower or 'kv cache' in lower:
        return '顯存或記憶體不足，無法建立推論上下文，請調低 Context 長度或先釋放顯存。'

    if any(
        needle in lower
        for needle in (
            'failed to open gguf',
            'unknown model architecture',
            'invalid magic',
            'no such file or directory',
        )
    ):
        return '模型檔案無法讀取或不相容，請確認檔案完整且為支援的架構。'

    # Try extracting structured startup error message if emitted by LM Studio's llama-server build.
    for line in reversed(raw_text.splitlines()):
        stripped = line.strip()
        if stripped.startswith('LMSTUDIO_STARTUP_ERROR:'):
            try:
                payload = json.loads(stripped.split(':', 1)[1].strip())
                msg = str(payload.get('message') or '').strip()
                if msg:
                    msg = _PATH_PREFIX_RE.sub('', msg).strip()
                    return f'模型載入失敗：{msg[:180]}'
            except (ValueError, TypeError):
                pass

    meaningful = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip() and not _NOISE_LOG_RE.match(line.strip())
    ]
    if meaningful:
        picked = _PATH_PREFIX_RE.sub('', meaningful[-1]).strip()
        if picked:
            return f'模型載入失敗：{picked[:180]}'
    if rc is not None:
        return f'模型載入失敗（程序異常結束，代碼 {rc}）。'
    return '模型載入失敗。'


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


class InstanceBusyError(RuntimeError):
    """A reload was refused because requests are still streaming from the current process."""


def _drain_wait_seconds() -> float:
    try:
        return max(0.0, float(os.getenv('GCC_DIRECT_LLAMA_DRAIN_WAIT_S', '120')))
    except ValueError:
        return 120.0


def _process_exited(inst: ManagedLlamaInstance, timeout_s: float = 3.0) -> bool:
    """True once the llama-server process has really exited, so no inference can still be running."""
    try:
        inst.process.wait(timeout=timeout_s)
        return True
    except subprocess.TimeoutExpired:
        return False
    except OSError:
        return not inst.is_alive()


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
    max_context_length: int | None = None
    block_count: int | None = None
    mmproj_size_bytes: int = 0
    baseline_load_config: dict[str, Any] | None = None
    baseline_target_gpus: list[int] | None = None
    adapted_at: float | None = None
    last_used_at: float = 0.0
    replica_gpu_uuid: str | None = None
    # In-flight requests streaming from this process. Guarded by LocalLlamaManager._lock; while it is
    # non-zero the manager never terminates the process (replace/unload/revert/handoff all wait or skip).
    active_requests: int = 0
    # Loaded on demand for a job rather than by an explicit model load; unloaded once the last lease ends.
    temporary: bool = False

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
        self._cond = threading.Condition(self._lock)
        self._instances: dict[tuple[str, str | None], ManagedLlamaInstance] = {}
        # One lock per (model, replica): check-existing → spawn → register is atomic per key, so concurrent
        # cold requests reuse the first load instead of each spawning another copy into the same VRAM.
        self._load_locks: dict[tuple[str, str | None], threading.Lock] = {}
        # Keys whose current process is draining before a replace; new leases wait instead of extending it.
        self._draining: set[tuple[str, str | None]] = set()

    def _key_lock(self, key: tuple[str, str | None]) -> threading.Lock:
        with self._lock:
            lock = self._load_locks.get(key)
            if lock is None:
                lock = self._load_locks[key] = threading.Lock()
            return lock

    def acquire(
        self, model_name: str, replica_gpu_uuid: str | None = None, *, wait_s: float | None = None,
    ) -> ManagedLlamaInstance | None:
        """Lease the current instance for one request; pair with release(). None when nothing is loaded."""
        key = (model_name, replica_gpu_uuid)
        deadline = time.monotonic() + (_drain_wait_seconds() if wait_s is None else max(0.0, wait_s))
        with self._cond:
            while key in self._draining:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            self._prune_dead_locked()
            inst = self._instances.get(key)
            if inst is not None:
                inst.active_requests += 1
                inst.last_used_at = time.monotonic()
            return inst

    def release(self, inst: ManagedLlamaInstance) -> None:
        with self._cond:
            inst.active_requests = max(0, inst.active_requests - 1)
            inst.last_used_at = time.monotonic()
            self._cond.notify_all()

    def unload_instance_if_idle(self, inst: ManagedLlamaInstance) -> bool:
        """Unload exactly this process if it is still registered and nobody is using or reloading it."""
        key = (inst.model, inst.replica_gpu_uuid)
        with self._lock:
            if self._instances.get(key) is not inst or inst.active_requests > 0 or key in self._draining:
                return False
            self._instances.pop(key)
        self._cleanup_instance(inst)
        return True

    def _wait_for_drain_locked(
        self, key: tuple[str, str | None], existing: ManagedLlamaInstance, busy_wait_s: float | None,
    ) -> None:
        wait = _drain_wait_seconds() if busy_wait_s is None else max(0.0, busy_wait_s)
        deadline = time.monotonic() + wait
        self._draining.add(key)
        try:
            while existing.active_requests > 0 and existing.is_alive() and self._instances.get(key) is existing:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise InstanceBusyError(
                        f'{existing.model} 仍有 {existing.active_requests} 筆推論進行中，未重新載入以免中斷執行中的請求。'
                    )
                self._cond.wait(remaining)
        finally:
            self._draining.discard(key)
            self._cond.notify_all()

    def binary_info(self) -> tuple[Path, Path] | None:
        return self._binary_resolver()

    def supports_mtp(self) -> bool:
        resolved = self.binary_info()
        help_text = _llama_server_help(*resolved) if resolved is not None else ''
        return all(flag in help_text for flag in ('--spec-type', 'draft-mtp', '--spec-draft-n-max'))

    def is_available(self) -> bool:
        return self.binary_info() is not None

    def supports_cuda_replicas(self) -> bool:
        resolved = self.binary_info()
        return resolved is not None and (resolved[1] / 'libggml-cuda.so').is_file()

    def has_unscoped_instance(self) -> bool:
        with self._lock:
            self._prune_dead_locked()
            return any(gpu_uuid is None for _, gpu_uuid in self._instances)

    def unscoped_instance_on_gpu(self, gpu_index: int) -> bool:
        """True if a shared process may use this GPU (pinned to it, or unpinned and free to use any GPU)."""
        with self._lock:
            self._prune_dead_locked()
            for (_, gpu_uuid), inst in self._instances.items():
                if gpu_uuid is not None:
                    continue
                if inst.load_config.get('gpu_offload_ratio', 1.0) <= 0.0:
                    continue
                if inst.target_gpus is None or gpu_index in inst.target_gpus:
                    return True
            return False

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

    def get_instance(self, model_name: str, replica_gpu_uuid: str | None = None) -> ManagedLlamaInstance | None:
        with self._lock:
            self._prune_dead_locked()
            return self._instances.get((model_name, replica_gpu_uuid))

    def has_instance(self, model_name: str) -> bool:
        with self._lock:
            self._prune_dead_locked()
            return any(name == model_name for name, _ in self._instances)

    def unload(self, model_name: str, *, force: bool = False) -> bool:
        """Unload a model's processes. Busy ones are skipped unless force (explicit user unload / shutdown)."""
        with self._lock:
            keys = [
                key for key, inst in self._instances.items()
                if key[0] == model_name and (force or (inst.active_requests == 0 and key not in self._draining))
            ]
            instances = [self._instances.pop(key) for key in keys]
        for inst in instances:
            self._cleanup_instance(inst)
        return bool(instances)

    def unload_replicas(self, *, idle_after_s: float = 0) -> bool:
        cutoff = time.monotonic() - idle_after_s
        with self._lock:
            keys = [
                key for key, inst in self._instances.items()
                if key[1] and inst.active_requests == 0 and key not in self._draining and inst.last_used_at <= cutoff
            ]
            instances = [self._instances.pop(key) for key in keys]
        for inst in instances:
            self._cleanup_instance(inst)
        return bool(instances)

    def shutdown_all(self) -> None:
        with self._lock:
            instances = list(self._instances.values())
            self._instances.clear()
        for inst in instances:
            self._cleanup_instance(inst)

    def load(self, model_name: str, model_info: dict[str, Any], **kwargs: Any) -> ManagedLlamaInstance:
        """Load (or reuse) a model process.

        Serialized per (model, replica). reuse_existing=True returns whatever is already registered (cold
        on-demand requests); otherwise an incompatible or replace=True instance is swapped only after its
        in-flight requests drain (busy_wait_s, default GCC_DIRECT_LLAMA_DRAIN_WAIT_S), raising
        InstanceBusyError on timeout. acquire=True returns the instance already leased to the caller.
        """
        key = (model_name, kwargs.get('replica_gpu_uuid'))
        with self._key_lock(key):
            return self._load_serialized(model_name, model_info, **kwargs)

    def _load_serialized(
        self,
        model_name: str,
        model_info: dict[str, Any],
        *,
        target_gpus: list[int] | None,
        available_gpu_indices: list[int],
        replace: bool = False,
        load_config: dict[str, Any] | None = None,
        timeout_s: float = 180.0,
        tensor_split: list[float] | None = None,
        preserve_baseline: tuple[dict[str, Any], list[int] | None, float] | None = None,
        replica_gpu_uuid: str | None = None,
        reuse_existing: bool = False,
        acquire: bool = False,
        temporary: bool = False,
        busy_wait_s: float | None = None,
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
        if isinstance(cfg.get('gpu_offload_ratio'), (int, float)) and not isinstance(cfg.get('gpu_offload_ratio'), bool):
            effective_cfg['gpu_offload_ratio'] = round(max(0.0, min(1.0, float(cfg['gpu_offload_ratio']))), 4)
        else:
            effective_cfg['gpu_offload_ratio'] = 1.0
        if isinstance(cfg.get('eval_batch_size'), int) and not isinstance(cfg.get('eval_batch_size'), bool) and cfg['eval_batch_size'] > 0:
            effective_cfg['eval_batch_size'] = cfg['eval_batch_size']
        raw_parallel = cfg.get('parallel_slots')
        if model_type == 'llm':
            if isinstance(raw_parallel, int) and not isinstance(raw_parallel, bool) and raw_parallel >= 1:
                parallel_slots = max(1, min(16, raw_parallel))
            else:
                try:
                    parallel_slots = max(1, min(16, int(os.getenv('LLAMA_DIRECT_PARALLEL', '1'))))
                except ValueError:
                    parallel_slots = 1
            if parallel_slots > 1 or raw_parallel is not None:
                effective_cfg['parallel_slots'] = parallel_slots
        else:
            parallel_slots = 1
        if model_type == 'llm':
            raw_prompt_cache = cfg.get('prompt_cache')
            if isinstance(raw_prompt_cache, bool):
                prompt_cache = raw_prompt_cache
            else:
                prompt_cache = os.getenv('LLAMA_DIRECT_PROMPT_CACHE', 'true').strip().lower() not in ('0', 'false', 'off', 'no')
            effective_cfg['prompt_cache'] = prompt_cache
            if prompt_cache:
                raw_reuse = cfg.get('cache_reuse')
                if isinstance(raw_reuse, int) and not isinstance(raw_reuse, bool) and raw_reuse >= 0:
                    cache_reuse = min(8192, raw_reuse)
                else:
                    try:
                        cache_reuse = max(0, min(8192, int(os.getenv('LLAMA_DIRECT_CACHE_REUSE', '256'))))
                    except ValueError:
                        cache_reuse = 256
                effective_cfg['cache_reuse'] = cache_reuse
                raw_cram = cfg.get('kv_cache_ram_mb')
                if isinstance(raw_cram, int) and not isinstance(raw_cram, bool) and raw_cram >= 0:
                    kv_cache_ram_mb = min(65536, raw_cram)
                else:
                    try:
                        kv_cache_ram_mb = max(0, min(65536, int(os.getenv('LLAMA_DIRECT_CACHE_RAM_MB', '4096'))))
                    except ValueError:
                        kv_cache_ram_mb = 4096
                effective_cfg['kv_cache_ram_mb'] = kv_cache_ram_mb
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
        hdr_meta = read_gguf_header(model_path)
        resolved = None
        explicit_mtp = cfg.get('mtp_draft_tokens')
        has_mtp = model_type == 'llm' and bool(hdr_meta.get('nextn_predict_layers'))
        try:
            mtp_tokens = explicit_mtp if explicit_mtp is not None else (
                int(os.getenv('LLAMA_DIRECT_MTP_TOKENS', '').strip() or '0') if has_mtp else 0
            )
        except ValueError as exc:
            raise ValueError('LLAMA_DIRECT_MTP_TOKENS 必須是 0 到 32 的整數。') from exc
        if type(mtp_tokens) is not int or not 0 <= mtp_tokens <= 32:
            raise ValueError('MTP 草稿 token 數必須是 0 到 32 的整數。')
        if explicit_mtp == 0:
            effective_cfg['mtp_draft_tokens'] = 0
        elif mtp_tokens:
            if not has_mtp:
                raise MtpPrerequisiteError('model', '此 GGUF 模型沒有內嵌 MTP 層。')
            resolved = self.binary_info()
            if self.supports_mtp():
                effective_cfg['mtp_draft_tokens'] = mtp_tokens
            elif explicit_mtp is not None:
                raise MtpPrerequisiteError('engine', '這個 llama-server 執行檔不支援 MTP。')
            else:
                log.warning('Skipping MTP for %s: llama-server does not advertise draft-mtp support', model_name)

        key = (model_name, replica_gpu_uuid)
        with self._cond:
            self._prune_dead_locked()
            existing = self._instances.get(key)
            if existing is not None:
                compatible = existing.target_gpus == normalized_gpus and (
                    existing.load_config == effective_cfg
                    or (not cfg and existing.load_config.get('mtp_draft_tokens') == effective_cfg.get('mtp_draft_tokens'))
                )
                if not replace and (compatible or reuse_existing):
                    if not temporary:
                        existing.temporary = False
                    if acquire:
                        existing.active_requests += 1
                        existing.last_used_at = time.monotonic()
                    return existing
                # Never terminate a process that is still streaming someone else's response.
                if existing.active_requests > 0:
                    self._wait_for_drain_locked(key, existing, busy_wait_s)
                self._instances.pop(key, None)
        if existing is not None:
            self._cleanup_instance(existing)

        resolved = resolved or self.binary_info()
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
        elif replica_gpu_uuid is not None:
            env['CUDA_VISIBLE_DEVICES'] = replica_gpu_uuid
            for var in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GGML_VK_VISIBLE_DEVICES'):
                env.pop(var, None)
        elif normalized_gpus is not None:
            gpu_csv = ','.join(str(i) for i in normalized_gpus)
            for var in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GGML_VK_VISIBLE_DEVICES'):
                env[var] = gpu_csv
        else:
            # Auto placement: never inherit a GPU mask from the agent's own environment.
            for var in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GGML_VK_VISIBLE_DEVICES'):
                env.pop(var, None)

        raw_blk = model_info.get('block_count')
        block_count = (
            int(raw_blk)
            if isinstance(raw_blk, int) and not isinstance(raw_blk, bool) and raw_blk >= 1
            else (int(hdr_meta['block_count']) if isinstance(hdr_meta.get('block_count'), int) else None)
        )
        gpu_ratio = effective_cfg['gpu_offload_ratio']
        if gpu_ratio <= 0.0:
            n_gpu_layers = '0'
        elif gpu_ratio >= 0.999:
            n_gpu_layers = '999'
        else:
            est_layers = block_count if block_count is not None else 40
            n_gpu_layers = str(max(1, round(est_layers * gpu_ratio)))
        total_ctx = effective_ctx * parallel_slots if parallel_slots > 1 else effective_ctx
        cmd = [
            str(binary_path),
            '--model', str(model_path),
            '--alias', model_name,
            '--host', '127.0.0.1',
            '--port', str(port),
            '--ctx-size', str(total_ctx),
            '--n-gpu-layers', n_gpu_layers,
        ]
        if effective_cfg.get('mtp_draft_tokens'):
            cmd.extend(['--spec-type', 'draft-mtp', '--spec-draft-n-max', str(effective_cfg['mtp_draft_tokens'])])
        if parallel_slots > 1:
            cmd.extend(['--parallel', str(parallel_slots), '--cont-batching', '--kv-unified'])
            if _supports_kv_unified_per_slot(binary_path, lib_dir):
                cmd.extend(['--kv-unified-per-slot', str(effective_ctx)])
        elif 'parallel_slots' in effective_cfg:
            cmd.extend(['--parallel', '1'])
        if model_type == 'llm':
            if effective_cfg.get('prompt_cache', True):
                cmd.append('--cache-prompt')
                reuse_val = effective_cfg.get('cache_reuse')
                if isinstance(reuse_val, int) and reuse_val > 0:
                    cmd.extend(['--cache-reuse', str(reuse_val)])
                cram_val = effective_cfg.get('kv_cache_ram_mb')
                if isinstance(cram_val, int) and cram_val >= 0:
                    cmd.extend(['--cache-ram', str(cram_val)])
            else:
                cmd.append('--no-cache-prompt')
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
        elif model_type == 'reranker':
            cmd.append('--reranking')
        elif (mmproj := _sibling_mmproj(model_path)) is not None:
            # Vision models ship their projector next to the weights (LM Studio layout). The disk scan skips
            # mmproj files as models, so without this the server rejects image input even though the
            # scheduler routes image requests here.
            cmd.extend(['--mmproj', str(mmproj)])
        if effective_cfg['gpu_offload_ratio'] > 0.0:
            if normalized_gpus is not None and len(normalized_gpus) == 1:
                cmd.extend(['--split-mode', 'none', '--main-gpu', '0'])
            else:
                cmd.extend(['--split-mode', 'layer'])
                if isinstance(tensor_split, list) and len(tensor_split) >= 2:
                    split_str = ','.join(f'{max(0.1, float(w)):.2f}' for w in tensor_split)
                    cmd.extend(['--tensor-split', split_str])

        fd, raw_log = tempfile.mkstemp(prefix='gcc-llama-', suffix='.log')
        log_path = Path(raw_log)
        try:
            with os.fdopen(fd, 'wb') as log_file:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as exc:
            log_path.unlink(missing_ok=True)
            raise RuntimeError(f'無法啟動 llama-server：{exc}') from exc

        raw_max_ctx = model_info.get('max_context_length')
        model_max_ctx = (
            int(raw_max_ctx)
            if isinstance(raw_max_ctx, int) and not isinstance(raw_max_ctx, bool) and raw_max_ctx >= 256
            else hdr_meta.get('context_length')
        )
        raw_mmproj_sz = model_info.get('mmproj_size_bytes')
        if isinstance(raw_mmproj_sz, int) and raw_mmproj_sz >= 0:
            mmproj_sz = raw_mmproj_sz
        else:
            mm_p = _sibling_mmproj(model_path) if model_type == 'llm' else None
            try:
                mmproj_sz = mm_p.stat().st_size if mm_p else 0
            except OSError:
                mmproj_sz = 0
        now_m = time.monotonic()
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
            max_context_length=model_max_ctx if isinstance(model_max_ctx, int) else None,
            block_count=block_count,
            mmproj_size_bytes=mmproj_sz,
            baseline_load_config=dict(preserve_baseline[0]) if preserve_baseline else None,
            baseline_target_gpus=(list(preserve_baseline[1]) if preserve_baseline[1] is not None else None) if preserve_baseline else None,
            adapted_at=preserve_baseline[2] if preserve_baseline else None,
            last_used_at=now_m,
            replica_gpu_uuid=replica_gpu_uuid,
            temporary=temporary,
        )

        deadline = time.monotonic() + timeout_s
        try:
            with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=3.0, trust_env=False) as probe:
                while time.monotonic() < deadline:
                    rc = proc.poll()
                    if rc is not None:
                        summary = _summarize_llama_error(log_path, normalized_gpus, rc)
                        self._cleanup_instance(inst)
                        raise RuntimeError(summary)
                    try:
                        res = probe.get('/health')
                        if res.status_code == 200:
                            with self._lock:
                                if acquire:
                                    inst.active_requests = 1
                                self._instances[key] = inst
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

    def touch(self, model_name: str, replica_gpu_uuid: str | None = None) -> None:
        with self._lock:
            inst = self._instances.get((model_name, replica_gpu_uuid))
            if inst is not None:
                inst.last_used_at = time.monotonic()

    def revert_idle_adapted(self, *, idle_after_s: float = 180.0) -> list[str]:
        """Restore adaptively degraded/expanded instances back to their high-throughput baseline after idle cooldown."""
        if idle_after_s <= 0:
            return []
        now_m = time.monotonic()
        with self._lock:
            self._prune_dead_locked()
            due = [
                inst for inst in self._instances.values()
                if inst.baseline_load_config is not None
                and inst.active_requests == 0
                and (now_m - max(inst.last_used_at, inst.adapted_at or 0.0)) >= idle_after_s
            ]
        reverted: list[str] = []
        for inst in due:
            base_cfg = dict(inst.baseline_load_config or {})
            base_gpus = list(inst.baseline_target_gpus) if inst.baseline_target_gpus is not None else None
            model_info = {
                'key': inst.model,
                'path': inst.path,
                'size_bytes': inst.size_bytes,
                'model_type': inst.model_type,
                'max_context_length': inst.max_context_length,
                'block_count': inst.block_count,
                'mmproj_size_bytes': inst.mmproj_size_bytes,
            }
            try:
                self.load(
                    inst.model,
                    model_info,
                    target_gpus=base_gpus,
                    available_gpu_indices=inst.available_gpu_indices,
                    replace=True,
                    load_config=base_cfg,
                    busy_wait_s=0,
                    temporary=inst.temporary,
                )
                reverted.append(inst.model)
                log.info('Auto-reverted %s back to baseline config (ctx=%s, slots=%s)',
                         inst.model, base_cfg.get('context_length'), base_cfg.get('parallel_slots', 1))
            except Exception as exc:
                log.warning('Failed to auto-revert %s to baseline: %s', inst.model, exc)
        return reverted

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
                'parallel_slots': int(inst.load_config.get('parallel_slots') or 1),
            }
            if inst.replica_gpu_uuid is not None:
                entry['instance_id'] += ':' + inst.replica_gpu_uuid
                entry['replica_gpu_uuid'] = inst.replica_gpu_uuid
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
        manager.unload(model, force=True)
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
    manager.unload_replicas()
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


def _apply_adaptive_plan_to_load_config(base_cfg: dict[str, Any], plan: AdaptiveContextPlan) -> dict[str, Any]:
    cfg = dict(base_cfg)
    cfg['context_length'] = plan.context_length
    cfg['parallel_slots'] = plan.parallel_slots
    cfg['flash_attention'] = plan.flash_attention
    cfg['offload_kv_cache_to_gpu'] = plan.offload_kv_cache_to_gpu
    cfg['gpu_offload_ratio'] = plan.gpu_offload_ratio
    if plan.kv_cache_quantization:
        cfg['kv_cache_quantization'] = plan.kv_cache_quantization
    return cfg


def _is_vram_oom_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        needle in text
        for needle in (
            '顯存不足',
            '無法建立推論上下文',
            'out of memory',
            'unable to allocate',
            'insufficient memory',
            'failed to create context',
            'kv cache',
        )
    )


def _load_with_oom_downgrade(
    manager: LocalLlamaManager,
    model: str,
    model_info: dict[str, Any],
    base_cfg: dict[str, Any],
    candidates: list[AdaptiveContextPlan],
    *,
    available_gpu_indices: list[int],
    report,
    replace: bool,
    preserve_baseline: tuple[dict[str, Any], list[int] | None, float] | None = None,
    max_attempts: int = 4,
    on_vram_oom_free=None,
    reuse_existing: bool = False,
    acquire: bool = False,
    temporary: bool = False,
) -> tuple[ManagedLlamaInstance, AdaptiveContextPlan]:
    """Attempt loading with the highest-throughput candidate; on CUDA OOM, free idle peer VRAM or step down."""
    last_exc: Exception | None = None
    attempts = candidates[:max(1, max_attempts)]
    freed_peer_vram = False
    idx = 0
    while idx < len(attempts):
        plan = attempts[idx]
        cfg = _apply_adaptive_plan_to_load_config(base_cfg, plan)
        try:
            inst = manager.load(
                model,
                model_info,
                target_gpus=plan.target_gpus,
                available_gpu_indices=available_gpu_indices,
                # A failed attempt never registers its process, so a retry has nothing of its own to replace.
                # Forcing replace here used to terminate a concurrent request's freshly loaded instance.
                replace=replace,
                load_config=cfg,
                tensor_split=plan.tensor_split,
                preserve_baseline=preserve_baseline,
                reuse_existing=reuse_existing,
                acquire=acquire,
                temporary=temporary,
            )
            return inst, plan
        except RuntimeError as exc:
            last_exc = exc
            if _is_vram_oom_error(exc):
                if not freed_peer_vram and callable(on_vram_oom_free):
                    freed_peer_vram = True
                    try:
                        if on_vram_oom_free():
                            report(
                                status='running',
                                runtime_state={'phase': 'loading', 'text': ''},
                                message='顯存不足，已自動釋放閒置 ComfyUI 快取並重新嘗試載入模型。',
                            )
                            continue
                    except Exception:
                        pass
                if idx + 1 < len(attempts):
                    nxt = attempts[idx + 1]
                    report(
                        status='running',
                        runtime_state={'phase': 'loading', 'text': ''},
                        message=f'顯存載入超限，自動降階改採「{nxt.reason}」重試。',
                    )
                    idx += 1
                    continue
            raise
    assert last_exc is not None
    raise last_exc


def _is_degraded_vs_baseline(inst: ManagedLlamaInstance) -> bool:
    base = inst.baseline_load_config
    if not isinstance(base, dict):
        return False
    cur = inst.load_config
    if int(cur.get('parallel_slots') or 1) < int(base.get('parallel_slots') or 1):
        return True
    if cur.get('offload_kv_cache_to_gpu') is False and base.get('offload_kv_cache_to_gpu', True) is not False:
        return True
    if float(cur.get('gpu_offload_ratio', 1.0)) < float(base.get('gpu_offload_ratio', 1.0)) - 0.01:
        return True
    if inst.baseline_target_gpus is not None and inst.target_gpus != inst.baseline_target_gpus:
        return True
    return False


def generate_direct_llama_replica(manager, job, report, *, host_metrics_snapshot, on_model_loaded) -> None:
    """Serve a scheduler-assigned request from a process isolated to one CUDA device."""
    from .services import generate_lmstudio

    model = job['model'].split(':', 1)[1]
    gpu_index = job['assigned_gpu_index']
    gpu_uuid = job.get('assigned_gpu_uuid')
    config = job['scheduler_decision']['replica_load_config']
    context_length = config['context_length']
    gpus = host_metrics_snapshot.get('gpus') or []
    if not manager.supports_cuda_replicas() or not gpu_uuid or not any(
        gpu.get('index') == gpu_index and gpu.get('uuid') == gpu_uuid for gpu in gpus
    ):
        raise RuntimeError('指定的 CUDA GPU 已無法使用。')
    if manager.unscoped_instance_on_gpu(gpu_index):
        raise RuntimeError(f'GPU {gpu_index} 已有共用的 llama-server 行程，無法在同一張卡啟動單卡副本。')

    inst = manager.acquire(model, gpu_uuid)
    try:
        resize = bool(config.get('resize'))
        if inst is None or inst.load_config['context_length'] < context_length or (resize and (
            inst.load_config['context_length'], int(inst.load_config.get('parallel_slots') or 1)
        ) != (context_length, int(config.get('parallel_slots') or 1))):
            cold = inst is None
            if inst is not None:
                manager.release(inst)
                inst = None
            ack = report(status='running', runtime_state={'phase': 'loading', 'text': ''},
                         message=f'正在 GPU {gpu_index} 載入模型副本。')
            if ack.get('status') == 'cancelling':
                report(status='cancelled', message='模型載入前已取消。')
                return
            for victim in config.get('evict') or []:
                # Idle instances of other models the scheduler chose to unload to make room on this card.
                other = manager.get_instance(victim['model'], gpu_uuid)
                if other is not None and manager.unload_instance_if_idle(other):
                    log.info('Unloaded idle %s on GPU %s to make room for %s', victim['model'], gpu_index, model)
            _, disk_index, _ = discover_disk_lmstudio_models()
            if model not in disk_index:
                raise RuntimeError(f'磁碟模型目錄中找不到 {model}。')
            inst = manager.load(
                model,
                disk_index[model],
                target_gpus=[gpu_index],
                available_gpu_indices=[gpu['index'] for gpu in gpus if isinstance(gpu.get('index'), int)],
                load_config={
                    **config,
                    # Continuous batching inside the replica; the scheduler sized VRAM for this slot count.
                    'parallel_slots': max(1, min(16, int(config.get('parallel_slots') or 1))),
                    'flash_attention': True,
                    'kv_cache_ram_mb': 1024,
                },
                replica_gpu_uuid=gpu_uuid,
                acquire=True,
                # A concurrent request may have just started this replica; share it rather than restart it.
                reuse_existing=cold and not resize,
            )
            on_model_loaded()

        try:
            with httpx.Client(base_url=f'http://127.0.0.1:{inst.port}', timeout=httpx.Timeout(180, connect=5), trust_env=False) as direct_client:
                generate_lmstudio(
                    direct_client, job, report,
                    cache_prompt=bool(inst.load_config.get('prompt_cache', True)),
                    context_length=inst.load_config['context_length'],
                )
        except ExecutionUncertain as exc:
            if _process_exited(inst):
                raise RuntimeError(f'本地 llama-server 行程已結束，推論已確定中止：{exc}') from exc
            raise
    finally:
        if inst is not None:
            manager.release(inst)


class _InstanceLease:
    """Tracks the one instance a request currently holds a lease on."""

    def __init__(self, manager: LocalLlamaManager):
        self.manager = manager
        self.inst: ManagedLlamaInstance | None = None

    def acquire(self, model: str) -> ManagedLlamaInstance | None:
        self.drop()
        self.inst = self.manager.acquire(model)
        return self.inst

    def hold(self, inst: ManagedLlamaInstance) -> ManagedLlamaInstance:
        """Adopt an instance returned by load(acquire=True)."""
        self.inst = inst
        return inst

    def drop(self) -> None:
        if self.inst is not None:
            self.manager.release(self.inst)
            self.inst = None

    def finish(self, *, keep_loaded: bool) -> None:
        inst = self.inst
        self.drop()
        if inst is not None and inst.temporary and not keep_loaded:
            self.manager.unload_instance_if_idle(inst)


def _reload_leased(lease: _InstanceLease, model: str, load) -> tuple[ManagedLlamaInstance, bool]:
    """Swap the leased instance via load(); keep serving from the current one if others are still streaming."""
    lease.drop()
    try:
        return lease.hold(load()), True
    except InstanceBusyError:
        inst = lease.acquire(model)
        if inst is None:
            raise RuntimeError(f'{model} 在重新載入期間已被卸載，請重新送出請求。') from None
        return inst, False


# Context for an on-demand embedding server. llama-server's embedding default
# (2048) rejects a full resume; clients send up to ~8k characters.
_EMBED_DIRECT_CTX = 8192


def embed_direct_llama(
    manager: LocalLlamaManager,
    disk_index: dict[str, dict[str, Any]],
    job: dict[str, Any],
    report,
    *,
    available_gpu_indices: list[int] | None = None,
) -> None:
    """Serve an LM Studio embedding job from a GCC-managed llama-server.

    The chat path already falls back to direct llama-server when the LM Studio
    app is not running; embeddings did not, so every embedding routed to such a
    host failed to connect and was left `unknown`, holding the host slot.
    The model stays loaded afterwards: embedding bursts arrive one text per
    request, and reloading per request would cost more than the request itself.
    """
    from .openai_runtimes import embed_openai_compat

    model = job['model'].split(':', 1)[1]
    lease = _InstanceLease(manager)
    try:
        inst = lease.acquire(model)
        if inst is None:
            model_info = disk_index.get(model)
            if not model_info:
                _, fresh_index, _ = discover_disk_lmstudio_models()
                model_info = fresh_index.get(model)
            if not model_info:
                raise RuntimeError(f'磁碟模型目錄中找不到 {model}。')
            ack = report(status='running', runtime_state={'phase': 'loading', 'text': ''},
                         message='正在啟動本地 llama-server 載入嵌入模型。')
            if ack.get('status') == 'cancelling':
                report(status='cancelled', message='尚未啟動本地嵌入，已取消。')
                return
            inst = lease.hold(manager.load(
                model,
                model_info,
                target_gpus=None,
                available_gpu_indices=list(available_gpu_indices or []),
                replace=False,
                load_config={'context_length': _EMBED_DIRECT_CTX},
                reuse_existing=True,
                acquire=True,
                temporary=False,
            ))
        with httpx.Client(base_url=f'http://127.0.0.1:{inst.port}', timeout=httpx.Timeout(180, connect=5), trust_env=False) as client:
            embed_openai_compat(client, job, report, runtime_name='llamacpp')
    finally:
        lease.finish(keep_loaded=True)


def generate_direct_llama(
    manager: LocalLlamaManager,
    disk_index: dict[str, dict[str, Any]],
    job: dict[str, Any],
    report,
    *,
    available_gpu_indices: list[int],
    host_metrics_snapshot: dict[str, Any] | None = None,
    on_model_reloaded=None,
    on_vram_oom_free=None,
) -> None:
    """Run real OpenAI-compatible streaming inference directly on a managed llama-server.

    Automatically adapts context length, KV cache quantization, parallel slots, heterogeneous
    multi-GPU tensor-split, RAM KV offload, or partial GPU layer offload based on live host
    GPU/RAM telemetry, with OOM auto-downgrade retry, queue lookahead, and baseline auto-revert.

    The request holds a lease on its llama-server for its whole lifetime, so concurrent requests can
    share one process but never terminate it under each other.
    """
    lease = _InstanceLease(manager)
    try:
        _generate_direct_llama(
            manager, disk_index, job, report, lease,
            available_gpu_indices=available_gpu_indices,
            host_metrics_snapshot=host_metrics_snapshot,
            on_model_reloaded=on_model_reloaded,
            on_vram_oom_free=on_vram_oom_free,
        )
    finally:
        lease.finish(keep_loaded=bool(job.get('keep_model_loaded', False)))


def _generate_direct_llama(
    manager: LocalLlamaManager,
    disk_index: dict[str, dict[str, Any]],
    job: dict[str, Any],
    report,
    lease: _InstanceLease,
    *,
    available_gpu_indices: list[int],
    host_metrics_snapshot: dict[str, Any] | None,
    on_model_reloaded,
    on_vram_oom_free,
) -> None:
    from .services import generate_lmstudio

    model = job['model'].split(':', 1)[1]
    params = dict(job.get('parameters', {}))
    sched_dec = job.get('scheduler_decision') if isinstance(job.get('scheduler_decision'), dict) else {}
    keep_loaded = bool(job.get('keep_model_loaded', False))
    inst = lease.acquire(model)
    loaded_temporarily = False
    adaptive_meta: dict[str, Any] | None = None

    gpus_telemetry = (
        host_metrics_snapshot.get('gpus')
        if isinstance(host_metrics_snapshot, dict) and isinstance(host_metrics_snapshot.get('gpus'), list)
        else []
    )
    raw_ram_avail = host_metrics_snapshot.get('ram_available_gb') if isinstance(host_metrics_snapshot, dict) else None
    ram_avail_gb = float(raw_ram_avail) if isinstance(raw_ram_avail, (int, float)) else None

    needed_tokens, est_prompt, min_prompt = estimate_needed_context_tokens(params)
    requested_max_tokens = int(params.get('max_tokens') or 256)
    lookahead_tokens = int(sched_dec.get('lookahead_needed_tokens') or 0)
    # Prefer a context that also holds the full requested output; planners fall back to needed_tokens.
    full_output_tokens = estimate_full_output_context_tokens(params)
    if full_output_tokens > lookahead_tokens:
        lookahead_tokens = full_output_tokens
    short_burst_count = int(sched_dec.get('queued_same_model_short_count') or 0)

    if inst is None:
        model_info = disk_index.get(model)
        if not model_info:
            # The caller may pass an empty index when it saw a warm instance that has since been unloaded.
            _, fresh_index, _ = discover_disk_lmstudio_models()
            model_info = fresh_index.get(model)
        if not model_info:
            raise RuntimeError(f'磁碟模型目錄中找不到 {model}。')
        ack = report(status='running', runtime_state={'phase': 'loading', 'text': ''}, message='正在啟動本地 llama-server 載入模型。')
        if ack.get('status') == 'cancelling':
            report(status='cancelled', message='尚未啟動本地推論，已取消。')
            return
        temp_load_cfg: dict[str, Any] = {}
        raw_ctx = params.get('num_ctx')
        default_ctx = int(os.getenv('LLAMA_DIRECT_CTX_SIZE', '4096'))
        try:
            default_parallel = max(1, min(16, int(os.getenv('LLAMA_DIRECT_PARALLEL', '1'))))
        except ValueError:
            default_parallel = 1

        if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0:
            temp_load_cfg['context_length'] = raw_ctx
            inst = lease.hold(manager.load(
                model,
                model_info,
                target_gpus=None,
                available_gpu_indices=available_gpu_indices,
                replace=False,
                load_config=temp_load_cfg,
                reuse_existing=True,
                acquire=True,
                temporary=not keep_loaded,
            ))
        else:
            target_need = max(needed_tokens, lookahead_tokens) if lookahead_tokens > needed_tokens else needed_tokens
            candidates = plan_adaptive_context_candidates(
                needed_tokens=max(default_ctx, target_need),
                model_size_bytes=int(model_info.get('size_bytes') or 0) or None,
                model_max_ctx=model_info.get('max_context_length'),
                gpus=gpus_telemetry,
                ram_available_gb=ram_avail_gb,
                current_parallel_slots=default_parallel,
                mmproj_size_bytes=int(model_info.get('mmproj_size_bytes') or 0) or None,
            )
            if not candidates and target_need > needed_tokens:
                # Lookahead burst exceeded hardware; plan just for the current request.
                candidates = plan_adaptive_context_candidates(
                    needed_tokens=max(default_ctx, needed_tokens),
                    model_size_bytes=int(model_info.get('size_bytes') or 0) or None,
                    model_max_ctx=model_info.get('max_context_length'),
                    gpus=gpus_telemetry,
                    ram_available_gb=ram_avail_gb,
                    current_parallel_slots=default_parallel,
                    mmproj_size_bytes=int(model_info.get('mmproj_size_bytes') or 0) or None,
                )
            if candidates and (target_need > default_ctx or candidates[0].tier != 'keep_parallel' or candidates[0].tensor_split):
                report(status='running', runtime_state={'phase': 'loading', 'text': ''}, message=f'依硬體狀態自動配置：{candidates[0].reason}。')
                inst, chosen = _load_with_oom_downgrade(
                    manager,
                    model,
                    model_info,
                    temp_load_cfg,
                    candidates,
                    available_gpu_indices=available_gpu_indices,
                    report=report,
                    replace=False,
                    on_vram_oom_free=on_vram_oom_free,
                    reuse_existing=True,
                    acquire=True,
                    temporary=not keep_loaded,
                )
                lease.hold(inst)
                adaptive_meta = {
                    'adapted': True,
                    'mode': 'cold_load',
                    'tier': chosen.tier,
                    'previous_context_length': default_ctx,
                    'context_length': chosen.context_length,
                    'parallel_slots': chosen.parallel_slots,
                    'kv_cache_quantization': chosen.kv_cache_quantization,
                    'offload_kv_cache_to_gpu': chosen.offload_kv_cache_to_gpu,
                    'gpu_offload_ratio': chosen.gpu_offload_ratio,
                    'target_gpus': chosen.target_gpus,
                    'tensor_split': chosen.tensor_split,
                    'reason': chosen.reason,
                }
            else:
                if needed_tokens > default_ctx:
                    max_auto_ctx = max(default_ctx, int(os.getenv('LLAMA_DIRECT_AUTO_MAX_CTX', '16384')))
                    temp_load_cfg['context_length'] = pick_auto_context_size(
                        est_prompt, requested_max_tokens, default_ctx=default_ctx, max_auto_ctx=max_auto_ctx,
                    )
                inst = lease.hold(manager.load(
                    model,
                    model_info,
                    target_gpus=candidates[0].target_gpus if candidates else None,
                    available_gpu_indices=available_gpu_indices,
                    replace=False,
                    load_config=temp_load_cfg or None,
                    reuse_existing=True,
                    acquire=True,
                    temporary=not keep_loaded,
                ))
        loaded_temporarily = True

    active_ctx = inst.load_config.get('context_length')
    overflow_policy = resolve_overflow_policy(params)

    # Anti-sticky-bloat: if this warm instance was previously degraded (reduced slots / multi-GPU / RAM KV)
    # and a burst of short requests arrives after cooldown, restore the high-throughput baseline cleanly.
    try:
        revert_cooldown_s = max(0.0, float(os.getenv('GCC_ADAPTIVE_COOLDOWN_S', '60')))
    except ValueError:
        revert_cooldown_s = 60.0
    if (
        not loaded_temporarily
        and inst.baseline_load_config is not None
        and _is_degraded_vs_baseline(inst)
        and short_burst_count >= 1
        and needed_tokens <= int(inst.baseline_load_config.get('context_length') or 4096)
        and (time.monotonic() - (inst.adapted_at or 0.0)) >= revert_cooldown_s
    ):
        base_cfg = dict(inst.baseline_load_config)
        base_gpus = list(inst.baseline_target_gpus) if inst.baseline_target_gpus is not None else None
        report(
            status='running',
            runtime_state={'phase': 'loading', 'text': ''},
            message=f"偵測到多筆短請求排隊，自動恢復高吞吐基準設定（ctx {base_cfg.get('context_length')} · {base_cfg.get('parallel_slots', 1)} 槽）。",
        )
        model_info = {
            'key': inst.model,
            'path': inst.path,
            'size_bytes': inst.size_bytes,
            'model_type': inst.model_type,
            'max_context_length': inst.max_context_length,
            'block_count': inst.block_count,
            'mmproj_size_bytes': inst.mmproj_size_bytes,
        }
        prior_temporary = inst.temporary
        # Opportunistic optimization: if other requests are mid-stream, skip it rather than wait or interrupt.
        inst, reloaded = _reload_leased(lease, model, lambda: manager.load(
            model,
            model_info,
            target_gpus=base_gpus,
            available_gpu_indices=available_gpu_indices,
            replace=True,
            load_config=base_cfg,
            acquire=True,
            busy_wait_s=0,
            temporary=prior_temporary,
        ))
        active_ctx = inst.load_config.get('context_length')
        if reloaded and callable(on_model_reloaded):
            on_model_reloaded()

    # Smart hardware-aware adaptive reload: if warm instance ctx is too small for this request,
    # inspect live GPU/RAM headroom (plus queue lookahead) and auto-reload with OOM fallback retry.
    if (
        isinstance(active_ctx, int)
        and active_ctx > 0
        and (needed_tokens > active_ctx or full_output_tokens > active_ctx)
        and overflow_policy != 'truncate'
        and os.getenv('GCC_ADAPTIVE_CONTEXT', 'true').strip().lower() not in ('0', 'false', 'off', 'no')
    ):
        reclaim_mb = ((inst.size_bytes + inst.mmproj_size_bytes) / (1024.0 * 1024.0) * 1.15) if inst.size_bytes > 0 else 4096.0
        target_need = max(needed_tokens, lookahead_tokens) if lookahead_tokens > needed_tokens else needed_tokens
        candidates = plan_adaptive_context_candidates(
            needed_tokens=target_need,
            model_size_bytes=inst.size_bytes or None,
            model_max_ctx=inst.max_context_length,
            gpus=gpus_telemetry,
            ram_available_gb=ram_avail_gb,
            current_target_gpus=inst.target_gpus,
            current_parallel_slots=int(inst.load_config.get('parallel_slots') or 1),
            current_kv_quant=inst.load_config.get('kv_cache_quantization'),
            reclaim_vram_mb=reclaim_mb,
            mmproj_size_bytes=inst.mmproj_size_bytes or None,
        )
        if not candidates and target_need > needed_tokens:
            candidates = plan_adaptive_context_candidates(
                needed_tokens=needed_tokens,
                model_size_bytes=inst.size_bytes or None,
                model_max_ctx=inst.max_context_length,
                gpus=gpus_telemetry,
                ram_available_gb=ram_avail_gb,
                current_target_gpus=inst.target_gpus,
                current_parallel_slots=int(inst.load_config.get('parallel_slots') or 1),
                current_kv_quant=inst.load_config.get('kv_cache_quantization'),
                reclaim_vram_mb=reclaim_mb,
                mmproj_size_bytes=inst.mmproj_size_bytes or None,
            )
        candidates = [c for c in candidates if c.context_length > active_ctx]
        if candidates:
            ack = report(
                status='running',
                runtime_state={'phase': 'loading', 'text': ''},
                message=f'偵測到請求需約 {needed_tokens:,} tokens（超過目前 ctx {active_ctx:,}），{candidates[0].reason}，正在自動重新載入模型。',
            )
            if ack.get('status') == 'cancelling':
                report(status='cancelled', message='自動擴展上下文前已取消。')
                return
            baseline_cfg = inst.baseline_load_config if inst.baseline_load_config is not None else dict(inst.load_config)
            baseline_gpus = inst.baseline_target_gpus if inst.baseline_load_config is not None else (
                list(inst.target_gpus) if inst.target_gpus is not None else None
            )
            model_info = {
                'key': inst.model,
                'path': inst.path,
                'size_bytes': inst.size_bytes,
                'model_type': inst.model_type,
                'max_context_length': inst.max_context_length,
                'block_count': inst.block_count,
                'mmproj_size_bytes': inst.mmproj_size_bytes,
            }
            current_cfg = dict(inst.load_config)
            prior_temporary = inst.temporary
            if inst.active_requests > 1:
                report(
                    status='running',
                    runtime_state={'phase': 'loading', 'text': ''},
                    message=f'同一模型仍有 {inst.active_requests - 1} 筆推論進行中，等待完成後再重新載入，不會中斷它們。',
                )
            chosen = None

            def _warm_reload() -> ManagedLlamaInstance:
                nonlocal chosen
                new_inst, chosen = _load_with_oom_downgrade(
                    manager,
                    model,
                    model_info,
                    current_cfg,
                    candidates,
                    available_gpu_indices=available_gpu_indices,
                    report=report,
                    replace=True,
                    preserve_baseline=(baseline_cfg, baseline_gpus, time.monotonic()),
                    on_vram_oom_free=on_vram_oom_free,
                    acquire=True,
                    temporary=prior_temporary,
                )
                return new_inst

            inst, reloaded = _reload_leased(lease, model, _warm_reload)
            if reloaded and chosen is not None:
                adaptive_meta = {
                    'adapted': True,
                    'mode': 'warm_reload',
                    'tier': chosen.tier,
                    'previous_context_length': active_ctx,
                    'context_length': chosen.context_length,
                    'parallel_slots': chosen.parallel_slots,
                    'kv_cache_quantization': chosen.kv_cache_quantization,
                    'offload_kv_cache_to_gpu': chosen.offload_kv_cache_to_gpu,
                    'gpu_offload_ratio': chosen.gpu_offload_ratio,
                    'target_gpus': chosen.target_gpus,
                    'tensor_split': chosen.tensor_split,
                    'lookahead_applied': bool(lookahead_tokens > needed_tokens and chosen.context_length >= lookahead_tokens),
                    'reason': chosen.reason,
                }
                if callable(on_model_reloaded):
                    on_model_reloaded()
            else:
                report(
                    status='running',
                    runtime_state={'phase': 'running', 'text': ''},
                    message='其他推論長時間佔用此模型，本次不重新載入，改用目前的上下文設定執行。',
                )
            active_ctx = inst.load_config.get('context_length')

    effective_job = job
    if adaptive_meta is not None:
        params['_adaptive_context'] = adaptive_meta
        effective_job = {**job, 'parameters': params}

    if isinstance(active_ctx, int) and active_ctx > 0:
        if overflow_policy == 'truncate' and est_prompt > active_ctx - 32:
            trimmed_params, trim_meta = truncate_params_to_context(
                params,
                active_ctx,
                reserve_output_tokens=min(requested_max_tokens, max(64, active_ctx // 4)),
            )
            trimmed_params['_context_truncated'] = trim_meta
            effective_job = {**job, 'parameters': trimmed_params}
        elif min_prompt > active_ctx:
            raise ContextLengthExceededError(
                f'請求提示詞預估約 {est_prompt:,} tokens，已超過本機硬體與模型 {model} 可承載的上下文上限（{active_ctx:,} tokens）。'
                f'請縮短輸入或設定 context_overflow="truncate"。',
                estimated_tokens=est_prompt,
                context_length=active_ctx,
            )

    try:
        with httpx.Client(base_url=f'http://127.0.0.1:{inst.port}', timeout=httpx.Timeout(180, connect=5), trust_env=False) as direct_client:
            generate_lmstudio(
                direct_client,
                effective_job,
                report,
                cache_prompt=bool(inst.load_config.get('prompt_cache', True)),
                context_length=active_ctx if isinstance(active_ctx, int) else None,
            )
    except ExecutionUncertain as exc:
        # A dead process cannot still be generating: report a definite failure so the host slot is
        # released immediately instead of sitting in `unknown` until the stale-lease reaper runs.
        if _process_exited(inst):
            raise RuntimeError(f'本地 llama-server 行程已結束，推論已確定中止：{exc}') from exc
        raise
