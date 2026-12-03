"""Cross-platform host hardware telemetry (Linux, macOS Apple Silicon, Windows)."""
from __future__ import annotations

import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        match = re.search(r'\d+', value.strip())
        if match:
            try:
                return int(match.group(0))
            except ValueError:
                return None
    return None


def collect_nvidia_gpus() -> list[dict[str, Any]]:
    """Query NVIDIA GPUs via `nvidia-smi` (works on both Linux and Windows)."""
    gpus: list[dict[str, Any]] = []
    query = (
        'index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,'
        'power.draw,power.limit,fan.speed,clocks.current.graphics,clocks.current.memory,pstate,display_active'
    )
    try:
        result = subprocess.run(
            ['nvidia-smi', f'--query-gpu={query}', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=4,
            check=True,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return gpus

    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 8:
            continue
        index, uuid, name, util, used, total, temp, power = parts[:8]
        try:
            gpu_index = int(index)
        except ValueError:
            continue
        gpu_entry: dict[str, Any] = dict(
            index=gpu_index,
            uuid=uuid,
            name=name,
            vendor='nvidia',
            unified_memory=False,
            utilization=_float_or_none(util),
            memory_used_mb=_float_or_none(used),
            memory_total_mb=_float_or_none(total),
            temperature_c=_float_or_none(temp),
            power_w=_float_or_none(power),
        )
        if len(parts) >= 13:
            gpu_entry.update(
                power_limit_w=_float_or_none(parts[8]),
                fan_speed_pct=_float_or_none(parts[9]),
                clock_sm_mhz=_float_or_none(parts[10]),
                clock_mem_mhz=_float_or_none(parts[11]),
                pstate=parts[12] if parts[12] and not parts[12].startswith('[') else None,
            )
        gpu_entry['display_active'] = (
            parts[13].lower() == 'enabled' if len(parts) >= 14 and parts[13].lower() in ('enabled', 'disabled') else None
        )
        gpus.append(gpu_entry)
    return gpus


def parse_apple_displays_json(
    raw_json: str,
    memory_total_mb: float,
    memory_used_mb: float,
) -> list[dict[str, Any]]:
    """Parse `system_profiler SPDisplaysDataType -json` output into GPU telemetry dicts.

    Apple Silicon uses a unified memory pool shared with CPU/RAM; this is reported
    explicitly via `unified_memory=True` rather than fabricating dedicated VRAM metrics.
    """
    try:
        payload = json.loads(raw_json)
    except (ValueError, TypeError):
        return []
    if not isinstance(payload, dict):
        return []
    displays = payload.get('SPDisplaysDataType')
    if not isinstance(displays, list):
        return []

    gpus: list[dict[str, Any]] = []
    total_mb = round(float(memory_total_mb), 1) if memory_total_mb is not None else None
    used_mb = round(float(memory_used_mb), 1) if memory_used_mb is not None else None

    for entry in displays:
        if not isinstance(entry, dict):
            continue
        raw_model = entry.get('sppci_model') or entry.get('_name') or ''
        raw_vendor = entry.get('sppci_vendor') or ''
        model = str(raw_model).strip()
        vendor = str(raw_vendor).strip()
        if 'apple' not in model.lower() and 'apple' not in vendor.lower():
            continue
        cores = _int_or_none(entry.get('sppci_cores'))
        gpus.append(
            dict(
                index=len(gpus),
                uuid=None,
                name=model or 'Apple Silicon GPU',
                vendor='apple',
                unified_memory=True,
                cores=cores,
                utilization=None,
                memory_used_mb=used_mb,
                memory_total_mb=total_mb,
                temperature_c=None,
                power_w=None,
            )
        )
    return gpus


def collect_apple_silicon_gpus(memory: Any) -> list[dict[str, Any]]:
    """Collect Apple Silicon GPU info on macOS via `system_profiler`."""
    try:
        result = subprocess.run(
            ['system_profiler', 'SPDisplaysDataType', '-json'],
            capture_output=True,
            text=True,
            timeout=4,
            check=True,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    memory_total_mb = round(memory.total / 1024**2, 1)
    memory_used_mb = round(memory.used / 1024**2, 1)
    return parse_apple_displays_json(result.stdout, memory_total_mb, memory_used_mb)


def collect_memory_psi() -> float | None:
    """Linux memory-stall percentage over 10s; unsupported/unreadable is unknown."""
    if not sys.platform.startswith('linux'):
        return None
    try:
        for line in Path('/proc/pressure/memory').read_text().splitlines():
            if line.startswith('some '):
                value = float(dict(item.split('=', 1) for item in line.split()[1:])['avg10'])
                return value if math.isfinite(value) and 0 <= value <= 100 else None
    except (OSError, ValueError, KeyError):
        pass
    return None


def collect_host_metrics() -> dict[str, Any]:
    """Collect host CPU, memory, disk, and GPU telemetry across Linux, macOS, and Windows."""
    memory = psutil.virtual_memory()
    try:
        swap = psutil.swap_memory()
    except (OSError, NotImplementedError):
        swap = None
    gpus = collect_nvidia_gpus()
    if not gpus and sys.platform == 'darwin':
        gpus = collect_apple_silicon_gpus(memory)

    cpu_temp_c = None
    try:
        sensors_fn = getattr(psutil, 'sensors_temperatures', None)
        temps = (sensors_fn() or {}) if callable(sensors_fn) else {}
        for key in ('k10temp', 'coretemp', 'zenpower', 'acpitz'):
            entries = temps.get(key)
            if entries:
                vals = [e.current for e in entries if getattr(e, 'current', None) is not None]
                if vals:
                    cpu_temp_c = round(max(vals), 1)
                    break
    except (AttributeError, OSError, NotImplementedError):
        pass

    load_avg_1m = None
    try:
        load_avg_1m = round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        pass

    disk_percent = None
    disk = None
    try:
        disk = psutil.disk_usage(os.path.abspath(os.sep))
        disk_percent = round(disk.percent, 1)
    except OSError:
        pass

    return dict(
        cpu_percent=psutil.cpu_percent(),
        cpu_temp_c=cpu_temp_c,
        load_avg_1m=load_avg_1m,
        ram_available_gb=round(memory.available / 1024**3, 3) if hasattr(memory, 'available') else None,
        swap_used_gb=round(swap.used / 1024**3, 3) if swap else None,
        swap_total_gb=round(swap.total / 1024**3, 3) if swap else None,
        memory_psi_some_avg10=collect_memory_psi(),
        ram_percent=memory.percent,
        ram_used_gb=round(memory.used / 1024**3, 1),
        ram_total_gb=round(memory.total / 1024**3, 1),
        disk_percent=disk_percent,
        disk_total_bytes=getattr(disk, 'total', None) if disk else None,
        disk_used_bytes=getattr(disk, 'used', None) if disk else None,
        disk_free_bytes=getattr(disk, 'free', None) if disk else None,
        gpus=gpus,
        platform_os=platform.system().lower(),
        platform_arch=platform.machine().lower(),
        simulated=False,
    )
