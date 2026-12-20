"""Standalone Linux application inventory. Run with python3, no dependencies."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

HOME = Path.home()
PORTS = {'ollama': 11434, 'lmstudio': 1234, 'comfyui': 8188, 'vllm': 8000, 'llama-server': 8080}


def execute(*args):
    return subprocess.run(args, timeout=6, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def listening(port):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=.3):
            return True
    except OSError:
        return False


def inventory(action='', target='', registered=()):
    paths = [HOME / '.lmstudio/bin', HOME / '.local/bin', HOME / 'bin', HOME / 'llama.cpp/build/bin',
             Path('/opt/llama.cpp/build/bin'), Path('/usr/local/bin')]
    search = os.pathsep.join([os.environ.get('PATH', ''), *map(str, paths)])
    commands = {}
    for name, binary in [('ollama', 'ollama'), ('lmstudio', 'lms'), ('vllm', 'vllm'), ('llama-server', 'llama-server')]:
        exe = shutil.which(binary, path=search)
        if exe:
            commands[name] = [exe]
    if 'ollama' in commands:
        commands['ollama'].append('serve')
    for root in (HOME, HOME/'AI', HOME/'Documents', HOME/'Projects', HOME/'Project', Path('/opt')):
        folder = root / 'ComfyUI'
        if (folder/'main.py').is_file() and (folder/'comfy').is_dir():
            commands['comfyui'] = []
            for env in ('.venv', 'venv'):
                python = folder/env/'bin/python'
                if os.access(python, os.X_OK):
                    commands['comfyui'] = [str(python), str(folder/'main.py')]
                    break
            break
    if 'lmstudio' not in commands and any(root.is_dir() and next(root.glob('*[Ss]tudio*.AppImage'), None)
                                         for root in (HOME/'Applications', HOME/'Downloads')):
        commands['lmstudio'] = []
    user_bus = bool(shutil.which('systemd-run') and execute('systemctl', '--user', 'show-environment'))
    result = []
    for name, command in commands.items():
        if name in registered:
            continue
        key = 'app/' + name
        unit = 'gcc-' + name + '.service'
        managed = user_bus and execute('systemctl', '--user', 'is-active', unit)
        local = listening(PORTS[name])
        lms = name == 'lmstudio' and bool(command)
        runnable = lms or (user_bus and name in ('ollama', 'comfyui') and bool(command))
        state = 'active' if managed else 'listening' if local else 'installed'
        if key == target:
            if action == 'start' and runnable and not local and not managed:
                ok = execute(*command, 'server', 'start', '--port', '1234') if lms else execute(
                    'systemd-run', '--user', '--collect', '--unit='+unit, '--', *command)
                state = 'activating' if ok else 'failed'
            elif action == 'stop' and (managed or (lms and local)):
                ok = execute(*command, 'server', 'stop') if lms else execute('systemctl', '--user', 'stop', unit)
                state = 'deactivating' if ok else 'stop_failed'
            else:
                raise ValueError('Action unavailable')
        result.append(dict(id=key, name=name, scope='app', state=state,
                           canStart=bool(runnable and not local and not managed),
                           canStop=bool(managed or (lms and local))))
    return result


def lmstudio_models(home):
    """Return relative model names only. None means no readable model directory."""
    base = home / '.lmstudio'
    roots = [base/'models', home/'.cache/lm-studio/models']
    try:
        settings = json.loads((base/'settings.json').read_text())
        custom = settings.get('downloadsFolder') if isinstance(settings, dict) else None
        if isinstance(custom, str) and custom.strip():
            folder = Path(custom).expanduser()
            if folder.is_absolute() and folder.parent != folder:
                roots = [folder]
    except (OSError, ValueError):
        pass
    if os.getenv('LMSTUDIO_MODELS_DIR'):
        roots = [Path(d).expanduser() for d in os.environ['LMSTUDIO_MODELS_DIR'].split(os.pathsep) if d]
    roots.append(base/'.internal/bundled-models')
    names = set()
    readable = False
    for root in roots:
        for current, dirs, files in os.walk(root):
            readable = True
            rel = Path(current).relative_to(root)
            dirs[:] = [d for d in dirs if not d.startswith('.')] if len(rel.parts) < 5 else []
            for file in files:
                if file.startswith('.') or not file.lower().endswith(('.gguf', '.safetensors')):
                    continue
                try:
                    if not (Path(current)/file).stat().st_size:
                        continue
                except OSError:
                    continue
                name = rel if rel.parts and file.endswith('.safetensors') else rel/file
                names.add(str(name)[:300])
                if len(names) >= 500:
                    return sorted(names)
    return sorted(names) if readable else None


def _first_line(text, limit=240):
    for line in (text or '').splitlines():
        cleaned = ' '.join(line.split())
        if cleaned and cleaned.isprintable():
            return cleaned[:limit]
    return None


def driver_gpus(root=Path('/proc/driver/nvidia/gpus')):
    """Read identity independently of NVML. Never infer measurements."""
    devices = []
    for info in sorted(root.glob('*/information')):
        try:
            fields = dict(line.split(':', 1) for line in info.read_text().splitlines() if ':' in line)
            name = fields.get('Model', '').strip()
            if name and name.isprintable():
                devices.append({'index': len(devices), 'name': name[:160], 'vendor': 'nvidia'})
        except (OSError, UnicodeError):
            continue
    return devices


def hardware():
    import platform
    import time
    import csv
    result = {'cpu': platform.machine(), 'cores': os.cpu_count(), 'gpus': []}
    try:
        def counters():
            values = [int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
            return sum(values), sum(values[3:5])
        total, idle = counters()
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                result['cpu'] = line.split(':', 1)[1].strip()
                break
        mem = {r[0]: int(r[1]) for line in Path('/proc/meminfo').read_text().splitlines()
               if (r := line.split()) and r[0] in ('MemTotal:', 'MemAvailable:')}
        result['ram_total_gb'] = round(mem['MemTotal:']/1048576, 1)
        result['ram_percent'] = round(100*(1-mem['MemAvailable:']/mem['MemTotal:']), 1)
        time.sleep(.15)
        end, free = counters()
        if end > total:
            result['cpu_percent'] = round(100*(1-(free-idle)/(end-total)), 1)
    except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError):
        pass
    try:
        fields = 'index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw'
        output = subprocess.check_output(['nvidia-smi', '--query-gpu='+fields, '--format=csv,noheader,nounits'],
                                         stderr=subprocess.PIPE, text=True, timeout=3)
        for row in csv.reader(output.splitlines(), skipinitialspace=True):
            if len(row) != 7:
                continue
            gpu = {'index': int(row[0]), 'name': row[1], 'vendor': 'nvidia'}
            for key, value in zip(('memory_total_mb','memory_used_mb','utilization','temperature_c','power_w'), row[2:]):
                try:
                    gpu[key] = float(value)
                except ValueError:
                    gpu[key] = None
            result['gpus'].append(gpu)
        if not result['gpus']:
            detail = _first_line(output)
            if detail:
                result['gpu_error'] = detail
    except subprocess.CalledProcessError as exc:
        combined = (exc.stderr or '') + '\n' + (exc.stdout or '')
        if 'driver/library version mismatch' in combined.lower():
            result['nvml_mismatch'] = True
        result['gpu_error'] = _first_line(combined) or f'nvidia-smi exited with code {exc.returncode}'
    except subprocess.TimeoutExpired:
        result['gpu_error'] = 'nvidia-smi timed out'
    except FileNotFoundError:
        result['gpu_error'] = 'nvidia-smi not found'
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        result['gpu_error'] = _first_line(str(exc)) or type(exc).__name__
    if not result['gpus']:
        result['gpus'] = driver_gpus()
    return result


def other_models(home):
    result = {'ollama': set(), 'comfyui': set()}
    for base in [home/'.ollama/models', Path('/usr/share/ollama/.ollama/models'), Path('/var/lib/ollama/models')]:
        if os.getenv('OLLAMA_MODELS'):
            base = Path(os.environ['OLLAMA_MODELS'])
        manifests = base/'manifests'
        for root, dirs, files in os.walk(manifests):
            parts = Path(root).relative_to(manifests).parts
            if len(parts) >= 4:
                dirs.clear()
            if len(parts) >= 3:
                model = '/'.join(parts[2:] if parts[1]=='library' else parts[1:])
                result['ollama'].update(model+':'+tag for tag in files if not tag.startswith('.'))
    for parent in (home, home/'AI', home/'Documents', home/'Projects', home/'Project', Path('/opt')):
        base = parent/'ComfyUI/models'
        for root, dirs, files in os.walk(base):
            rel = Path(root).relative_to(base)
            if len(rel.parts) >= 5:
                dirs.clear()
            result['comfyui'].update(str(rel/f) for f in files if f.lower().endswith(('.gguf','.safetensors','.ckpt','.pt','.pth','.onnx')))
    return {k:sorted(v)[:500] for k,v in result.items()}


if __name__ == '__main__':
    if sys.argv[1:] == ['hardware']:
        print(json.dumps(hardware()))
        sys.exit(0)
    units = inventory(*sys.argv[1:3], registered=sys.argv[3:])
    print(json.dumps({'units': units, 'models': lmstudio_models(HOME), 'hardware': hardware(),
                      'other_models': other_models(HOME),
                      'local': ['llamacpp' if name == 'llama-server' else name
                                for name, port in PORTS.items() if listening(port)]}, ensure_ascii=False))
