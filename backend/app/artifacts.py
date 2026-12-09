"""Safe disk storage and metadata inspection for generated image artifacts."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import re
import struct
import tempfile

logger = logging.getLogger(__name__)

MAX_ARTIFACT_BYTES = int(os.getenv('GCC_MAX_ARTIFACT_BYTES', str(25 * 1024 * 1024)))

ALLOWED_MIME_TYPES: dict[str, str] = {
    'image/png': '.png',
    'image/jpeg': '.jpg',
    'image/webp': '.webp',
    'image/gif': '.gif',
    # ComfyUI workflow outputs (SaveVideo) — stored as-is, no dimension sniffing.
    'video/mp4': '.mp4',
    'video/webm': '.webm',
}

_SAFE_ID_RE = re.compile(r'^[a-zA-Z0-9_-]{1,128}$')
_SAFE_STORAGE_NAME_RE = re.compile(r'^[a-zA-Z0-9_.-]{1,180}$')
_JPEG_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3,
    0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB,
    0xCD, 0xCE, 0xCF,
})


def get_artifacts_dir() -> Path:
    env_dir = (os.getenv('GCC_ARTIFACTS_DIR') or '').strip()
    if env_dir:
        artifacts_dir = Path(env_dir).expanduser().resolve()
    else:
        artifacts_dir = (Path(__file__).resolve().parents[2] / 'data' / 'artifacts').resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return artifacts_dir


def _sniff_png(data: bytes) -> tuple[int | None, int | None]:
    if len(data) >= 24 and data[:8] == b'\x89PNG\r\n\x1a\n' and data[12:16] == b'IHDR':
        width, height = struct.unpack('>II', data[16:24])
        if width > 0 and height > 0:
            return int(width), int(height)
    return None, None


def _sniff_gif(data: bytes) -> tuple[int | None, int | None]:
    if len(data) >= 10 and data[:6] in (b'GIF87a', b'GIF89a'):
        width, height = struct.unpack('<HH', data[6:10])
        if width > 0 and height > 0:
            return int(width), int(height)
    return None, None


def _sniff_webp(data: bytes) -> tuple[int | None, int | None]:
    if len(data) < 25 or data[:4] != b'RIFF' or data[8:12] != b'WEBP':
        return None, None
    chunk = data[12:16]
    if chunk == b'VP8 ' and len(data) >= 30:
        if data[23:26] == b'\x9d\x01\x2a':
            raw_w, raw_h = struct.unpack('<HH', data[26:30])
            width = raw_w & 0x3FFF
            height = raw_h & 0x3FFF
            if width > 0 and height > 0:
                return int(width), int(height)
    elif chunk == b'VP8L' and len(data) >= 25:
        if data[20] == 0x2F:
            bits = struct.unpack('<I', data[21:25])[0]
            width = (bits & 0x3FFF) + 1
            height = ((bits >> 14) & 0x3FFF) + 1
            if width > 0 and height > 0:
                return int(width), int(height)
    elif chunk == b'VP8X' and len(data) >= 30:
        width = 1 + int.from_bytes(data[24:27], 'little')
        height = 1 + int.from_bytes(data[27:30], 'little')
        if width > 0 and height > 0:
            return int(width), int(height)
    return None, None


def _sniff_jpeg(data: bytes) -> tuple[int | None, int | None]:
    if len(data) < 4 or data[:2] != b'\xff\xd8':
        return None, None
    pos = 2
    size = len(data)
    while pos < size:
        while pos < size and data[pos] != 0xFF:
            pos += 1
        while pos < size and data[pos] == 0xFF:
            pos += 1
        if pos >= size:
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD9, 0xDA):  # EOI or SOS
            break
        if marker == 0x01 or (0xD0 <= marker <= 0xD8):
            continue
        if pos + 2 > size:
            break
        seg_len = struct.unpack('>H', data[pos:pos + 2])[0]
        if seg_len < 2 or pos + seg_len > size:
            break
        if marker in _JPEG_SOF_MARKERS:
            if pos + 7 <= size:
                height, width = struct.unpack('>HH', data[pos + 3:pos + 7])
                if width > 0 and height > 0:
                    return int(width), int(height)
            break
        pos += seg_len
    return None, None


def sniff_image_dimensions(data: bytes, mime_type: str) -> tuple[int | None, int | None]:
    """Pure-Python header parser for PNG, GIF, WEBP, and JPEG dimensions."""
    if not data:
        return None, None
    try:
        mime = (mime_type or '').split(';')[0].strip().lower()
        sniffers = {
            'image/png': _sniff_png,
            'image/gif': _sniff_gif,
            'image/webp': _sniff_webp,
            'image/jpeg': _sniff_jpeg,
        }
        primary = sniffers.get(mime)
        if primary is not None:
            dims = primary(data)
            if dims != (None, None):
                return dims
        for candidate_mime, fn in sniffers.items():
            if candidate_mime == mime:
                continue
            dims = fn(data)
            if dims != (None, None):
                return dims
    except Exception:
        return None, None
    return None, None


def sanitize_filename(name: str, fallback_ext: str) -> str:
    ext = (fallback_ext or '').strip().lower()
    if ext and not ext.startswith('.'):
        ext = f'.{ext}'
    ext = re.sub(r'[^a-z0-9.]', '', ext)[:16]

    raw = (name or '').strip()
    base = re.split(r'[/\\]+', raw)[-1] if raw else ''
    cleaned = re.sub(r'[^a-zA-Z0-9._-]+', '_', base).lstrip('._-')
    cleaned = re.sub(r'_+', '_', cleaned)

    if not cleaned:
        cleaned = f'artifact{ext}'
    elif '.' not in cleaned and ext:
        cleaned = f'{cleaned}{ext}'

    if len(cleaned) > 120:
        stem, dot, suffix = cleaned.rpartition('.')
        if dot and stem and len(suffix) <= 16:
            max_stem = max(1, 120 - 1 - len(suffix))
            cleaned = f'{stem[:max_stem]}.{suffix}'
        else:
            cleaned = cleaned[:120]

    return cleaned


def _resolve_safe_artifact_path(storage_path: str) -> Path:
    if not isinstance(storage_path, str) or not storage_path:
        raise ValueError('Invalid artifact storage path')
    if (
        '/' in storage_path
        or '\\' in storage_path
        or '\x00' in storage_path
        or storage_path in ('.', '..')
        or '..' in storage_path
        or not _SAFE_STORAGE_NAME_RE.match(storage_path)
    ):
        raise ValueError('Unsafe artifact storage path')
    base = get_artifacts_dir().resolve()
    candidate = (base / storage_path).resolve()
    if candidate.parent != base:
        raise ValueError('Artifact storage path escapes artifacts directory')
    return candidate


def store_artifact_file(artifact_id: str, data: bytes, filename: str, mime_type: str) -> dict:
    if not isinstance(artifact_id, str) or not _SAFE_ID_RE.match(artifact_id):
        raise ValueError('Invalid artifact_id')

    mime = (mime_type or '').split(';')[0].strip().lower()
    if mime not in ALLOWED_MIME_TYPES:
        raise ValueError(f'Unsupported artifact MIME type: {mime_type!r}')

    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise ValueError('Artifact data must be non-empty bytes')

    raw_bytes = bytes(data)
    if len(raw_bytes) > MAX_ARTIFACT_BYTES:
        raise ValueError(f'Artifact exceeds maximum allowed size of {MAX_ARTIFACT_BYTES} bytes')

    ext = ALLOWED_MIME_TYPES[mime]
    safe_name = sanitize_filename(filename, ext)
    storage_path = f'{artifact_id}{ext}'
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    width, height = sniff_image_dimensions(raw_bytes, mime)

    artifacts_dir = get_artifacts_dir()
    target_path = _resolve_safe_artifact_path(storage_path)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='wb',
            dir=artifacts_dir,
            prefix=f'.{artifact_id}.',
            suffix='.tmp',
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(raw_bytes)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return {
        'filename': safe_name,
        'mime_type': mime,
        'size_bytes': len(raw_bytes),
        'width': width,
        'height': height,
        'sha256': sha256,
        'storage_path': storage_path,
    }


def load_artifact_bytes(storage_path: str) -> bytes:
    target = _resolve_safe_artifact_path(storage_path)
    if not target.is_file():
        raise FileNotFoundError(f'Artifact not found: {storage_path}')
    return target.read_bytes()


def delete_artifact_file(storage_path: str) -> None:
    try:
        target = _resolve_safe_artifact_path(storage_path)
        target.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning('Failed to delete artifact file %r: %s', storage_path, exc)
