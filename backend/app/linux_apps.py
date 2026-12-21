"""Standalone Linux application inventory. Run with python3, no dependencies."""
import json
import os
import re
from pathlib import Path
import shutil
import socket
import subprocess
import sys

HOME = Path.home()
PORTS = {'ollama': 11434, 'lmstudio': 1234, 'comfyui': 8188, 'vllm': 8000, 'llama-server': 8080}


def execute(*args):
    try:
        return subprocess.run(args, timeout=6, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def embedded_llama_server(pid, args):
    """LM Studio and Ollama run their own llama-server per loaded model; those are not llama.cpp."""
    exe = args[0].decode(errors='replace') if args else ''
    if '/.lmstudio/' in exe or '/lib/ollama/' in exe:
        return True
    try:
        parent = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1]
        owner = Path(f'/proc/{parent}/cmdline').read_bytes().split(b'\0')[0].decode(errors='replace')
    except (OSError, IndexError):
        return False
    return Path(owner).name in ('ollama', 'lm-studio', 'llmster')


def serving_ports():
    """Ports of runtimes started on a non-default port, e.g. OLLAMA_HOST=127.0.0.1:11435."""
    try:
        lines = subprocess.run(['ss', '-ltnpH'], timeout=3, stdin=subprocess.DEVNULL, capture_output=True,
                               text=True).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return {}
    found = {}
    for line in lines:
        match = re.search(r'(?:127\.0\.0\.1|\*|0\.0\.0\.0|\[::1?\]):(\d+)\s.*users:\(\("([^"]+)",pid=(\d+)', line)
        if not match:
            continue
        port, name, pid = int(match[1]), match[2], match[3]
        try:
            args = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        # Ollama model runners also listen on loopback; only the API server runs `serve`.
        if name == 'ollama' and b'serve' in args:
            found.setdefault('ollama', port)
        elif name == 'llama-server' and not embedded_llama_server(pid, args):
            found.setdefault('llama-server', port)
    return {k: v for k, v in found.items() if not listening(PORTS[k])}


def lmstudio_appimage():
    """The LM Studio desktop app; `lms server start` needs it (or llmster) running."""
    try:
        path = Path(json.loads((HOME/'.lmstudio/.internal/app-install-location.json').read_text())['path'])
        if path.suffix == '.AppImage' and os.access(path, os.X_OK):
            return path
    except (OSError, ValueError, KeyError, TypeError):
        pass
    found = [p for root in (HOME/'Applications', HOME/'Downloads') if root.is_dir()
             for p in root.glob('*[Ss]tudio*.AppImage') if os.access(p, os.X_OK)]
    return max(found, key=lambda p: p.stat().st_mtime, default=None)


def start_lmstudio(lms, user_bus):
    if execute(lms, 'server', 'start', '--port', '1234'):
        return True
    app = lmstudio_appimage()
    if not (app and user_bus):
        return False
    # Launch the app headless as a user service so it outlives this SSH command, then
    # start the API server in the background once the app accepts CLI connections.
    execute('systemctl', '--user', 'reset-failed', 'gcc-lmstudio-app.service', 'gcc-lmstudio-server.service')
    if not execute('systemctl', '--user', 'is-active', 'gcc-lmstudio-app.service') and not execute(
            'systemd-run', '--user', '--collect', '--unit=gcc-lmstudio-app', '--',
            str(app), '--run-as-service', '--no-sandbox'):
        return False
    return execute('systemd-run', '--user', '--collect', '--unit=gcc-lmstudio-server', '--', 'sh', '-c',
                   'for i in $(seq 45); do "$0" server start --port 1234 && exit 0; sleep 2; done; exit 1', lms)


def listening(port):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=.3):
            return True
    except OSError:
        return False


def inventory(action='', target='', registered=(), ports=None):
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
        local = listening((ports or {}).get(name, PORTS[name]))
        lms = name == 'lmstudio' and bool(command)
        runnable = lms or (user_bus and name in ('ollama', 'comfyui') and bool(command))
        state = 'active' if managed else 'listening' if local else 'installed'
        if key == target:
            if action == 'start' and runnable and not local and not managed:
                ok = start_lmstudio(command[0], user_bus) if lms else execute(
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
        result['load_avg_1m'] = round(os.getloadavg()[0], 2)
        disk = shutil.disk_usage('/')
        result['disk_percent'] = round(100 * disk.used / disk.total, 1)
    except (OSError, ZeroDivisionError):
        pass
    for sensor in Path('/sys/class/hwmon').glob('hwmon*'):
        try:
            if (sensor / 'name').read_text().strip() in ('coretemp', 'k10temp', 'zenpower'):
                result['cpu_temp_c'] = round(int((sensor / 'temp1_input').read_text()) / 1000, 1)
                break
        except (OSError, ValueError):
            continue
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
        result['ram_used_gb'] = round((mem['MemTotal:'] - mem['MemAvailable:']) / 1048576, 1)
        result['ram_percent'] = round(100*(1-mem['MemAvailable:']/mem['MemTotal:']), 1)
        time.sleep(.15)
        end, free = counters()
        if end > total:
            result['cpu_percent'] = round(100*(1-(free-idle)/(end-total)), 1)
    except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError):
        pass
    try:
        fields = 'index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw'
        def query(columns):
            return subprocess.check_output(['nvidia-smi', '--query-gpu='+columns, '--format=csv,noheader,nounits'],
                                           stderr=subprocess.PIPE, text=True, timeout=3)
        try:
            output = query(fields + ',power.limit,fan.speed,clocks.current.sm,clocks.current.memory,pstate')
        except subprocess.CalledProcessError:
            output = query(fields)
        for row in csv.reader(output.splitlines(), skipinitialspace=True):
            if len(row) not in (7, 12):
                continue
            gpu = {'index': int(row[0]), 'name': row[1], 'vendor': 'nvidia'}
            for key, value in zip(('memory_total_mb','memory_used_mb','utilization','temperature_c','power_w',
                                   'power_limit_w','fan_speed_pct','clock_sm_mhz','clock_mem_mhz'), row[2:], strict=False):
                try:
                    gpu[key] = float(value)
                except ValueError:
                    gpu[key] = None
            if len(row) == 12 and re.fullmatch(r'P[0-9]+', row[11]):
                gpu['pstate'] = row[11]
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
    ollama_env = os.getenv('OLLAMA_MODELS', '').strip()
    ollama_bases = (
        [Path(ollama_env)]
        if ollama_env
        else [home/'.ollama/models', Path('/usr/share/ollama/.ollama/models'), Path('/var/lib/ollama/models')]
    )
    for base in ollama_bases:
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
    ports = serving_ports()
    units = inventory(*sys.argv[1:3], registered=sys.argv[3:], ports=ports)
    key = lambda name: 'llamacpp' if name == 'llama-server' else name
    print(json.dumps({'units': units, 'models': lmstudio_models(HOME), 'hardware': hardware(),
                      'other_models': other_models(HOME),
                      'ports': {key(name): port for name, port in ports.items()},
                      'local': [key(name) for name, port in PORTS.items() if name in ports or listening(port)]},
                     ensure_ascii=False))
