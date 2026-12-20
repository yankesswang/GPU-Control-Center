"""Cross-platform host hardware telemetry (Linux, macOS Apple Silicon, Windows)."""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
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


def _first_line(text: str | None, limit: int = 240) -> str | None:
    for line in (text or '').splitlines():
        cleaned = ' '.join(line.split())
        if cleaned and cleaned.isprintable():
            return cleaned[:limit]
    return None


def collect_nvidia_gpus_with_status() -> tuple[list[dict[str, Any]], str | None, bool]:
    """Query NVIDIA GPUs via `nvidia-smi` (works on both Linux and Windows) with error details."""
    gpus: list[dict[str, Any]] = []
    query = (
        'index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,'
        'power.draw,power.limit,fan.speed,clocks.current.graphics,clocks.current.memory,pstate'
    )
    try:
        result = subprocess.run(
            ['nvidia-smi', f'--query-gpu={query}', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=4,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        combined = (exc.stderr or '') + '\n' + (exc.stdout or '')
        mismatch = 'driver/library version mismatch' in combined.lower()
        detail = _first_line(combined) or f'nvidia-smi exited with code {exc.returncode}'
        return gpus, detail, mismatch
    except subprocess.TimeoutExpired:
        return gpus, 'nvidia-smi timed out', False
    except FileNotFoundError:
        return gpus, 'nvidia-smi not found', False
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return gpus, _first_line(str(exc)) or type(exc).__name__, False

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
        gpus.append(gpu_entry)
    if not gpus:
        detail = _first_line(result.stdout)
        return gpus, detail, False
    return gpus, None, False


def collect_nvidia_gpus() -> list[dict[str, Any]]:
    """Query NVIDIA GPUs via `nvidia-smi` (works on both Linux and Windows)."""
    gpus, _, _ = collect_nvidia_gpus_with_status()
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
    hardware = payload.get('SPHardwareDataType')
    model_name = hardware[0].get('machine_name') if isinstance(hardware, list) and hardware and isinstance(hardware[0], dict) else None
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
                mac_model=model_name if isinstance(model_name, str) else None,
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


def collect_apple_silicon_gpus_with_status(memory: Any) -> tuple[list[dict[str, Any]], str | None]:
    """Collect Apple Silicon GPU info on macOS via `system_profiler` with error details."""
    try:
        result = subprocess.run(
            ['system_profiler', 'SPDisplaysDataType', 'SPHardwareDataType', '-json'],
            capture_output=True,
            text=True,
            timeout=4,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        detail = _first_line((exc.stderr or '') + '\n' + (exc.stdout or ''))
        return [], detail or f'system_profiler exited with code {exc.returncode}'
    except subprocess.TimeoutExpired:
        return [], 'system_profiler timed out'
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return [], _first_line(str(exc)) or type(exc).__name__
    memory_total_mb = round(memory.total / 1024**2, 1)
    memory_used_mb = round(memory.used / 1024**2, 1)
    return parse_apple_displays_json(result.stdout, memory_total_mb, memory_used_mb), None


def collect_apple_silicon_gpus(memory: Any) -> list[dict[str, Any]]:
    """Collect Apple Silicon GPU info on macOS via `system_profiler`."""
    gpus, _ = collect_apple_silicon_gpus_with_status(memory)
    return gpus


def collect_host_metrics() -> dict[str, Any]:
    """Collect host CPU, memory, disk, and GPU telemetry across Linux, macOS, and Windows."""
    memory = psutil.virtual_memory()
    gpus, gpu_error, nvml_mismatch = collect_nvidia_gpus_with_status()
    if not gpus and sys.platform == 'darwin':
        gpus, gpu_error = collect_apple_silicon_gpus_with_status(memory)
        nvml_mismatch = False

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
    try:
        disk_percent = round(psutil.disk_usage(os.path.abspath(os.sep)).percent, 1)
    except OSError:
        pass

    return dict(
        cpu_percent=psutil.cpu_percent(),
        cpu_temp_c=cpu_temp_c,
        load_avg_1m=load_avg_1m,
        ram_percent=memory.percent,
        ram_used_gb=round(memory.used / 1024**3, 1),
        ram_total_gb=round(memory.total / 1024**3, 1),
        disk_percent=disk_percent,
        gpus=gpus,
        gpu_error=gpu_error,
        nvml_mismatch=nvml_mismatch,
        platform_os=platform.system().lower(),
        platform_arch=platform.machine().lower(),
        simulated=False,
    )
