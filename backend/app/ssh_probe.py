"""Fixed, read-only probes sent over SSH, with no remote package install."""

# This program uses only Python's standard library. No request values are inserted.
LINUX_PROBE = r'''
import csv, io, json, os, platform, re, shutil, subprocess, time
from pathlib import Path

if platform.system() != 'Linux':
    raise SystemExit(2)

def cpu():
    values = [int(v) for v in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
    return sum(values), values[3] + values[4]

a = cpu()
time.sleep(0.2)
b = cpu()
mem = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
total = mem['MemTotal']
available = mem.get('MemAvailable')
used = total - available if available is not None else None
metrics = dict(
    platform_os='linux', platform_arch=platform.machine(),
    cpu_percent=round(100 * (1 - (b[1]-a[1]) / (b[0]-a[0])), 1) if b[0] > a[0] else None,
    ram_total_gb=round(total / 1024**2, 3),
    ram_used_gb=round(used / 1024**2, 3) if used is not None else None,
    ram_available_gb=round(available / 1024**2, 3) if available is not None else None,
    ram_percent=round(100 * used / total, 1) if used is not None else None,
    swap_total_gb=round(mem.get('SwapTotal', 0) / 1024**2, 3),
    swap_used_gb=round((mem.get('SwapTotal', 0)-mem.get('SwapFree', 0)) / 1024**2, 3),
    load_avg_1m=os.getloadavg()[0], cpu_temp_c=None, memory_psi_some_avg10=None,
    disk_percent=None, disk_inode_percent=None, disk_volumes=[], gpus=[],
)
def _stat_volume(mount, device='', fstype='', is_system=False):
    st = os.statvfs(mount)
    total = st.f_blocks * st.f_frsize
    if total <= 0:
        return None
    free = st.f_bavail * st.f_frsize
    used = (st.f_blocks - st.f_bfree) * st.f_frsize
    usable = used + free
    pct = round(min(100.0, max(0.0, 100.0 * used / usable)), 1) if usable > 0 else round(100.0 * used / total, 1)
    entry = dict(mount=mount[:160], device=device[:120], fstype=fstype[:32],
                 total_bytes=int(total), used_bytes=int(used), free_bytes=int(free),
                 percent=pct, is_system=is_system)
    if st.f_files > 0:
        entry['inode_percent'] = round(min(100.0, max(0.0, 100.0 * max(0, st.f_files - st.f_ffree) / st.f_files)), 1)
    return entry

try:
    root_vol = _stat_volume('/', '', '', True)
    if root_vol:
        metrics['disk_percent'] = root_vol['percent']
        metrics['disk_inode_percent'] = root_vol.get('inode_percent')
        metrics.update(disk_total_bytes=root_vol['total_bytes'], disk_used_bytes=root_vol['used_bytes'], disk_free_bytes=root_vol['free_bytes'])
        seen_devs = {os.stat('/').st_dev}
        vols = [root_vol]
        DISK_FS = {'ext2', 'ext3', 'ext4', 'xfs', 'btrfs', 'zfs', 'ntfs', 'ntfs3', 'fuseblk', 'exfat', 'f2fs', 'jfs', 'bcachefs', 'nfs', 'nfs4', 'cifs', 'smb3'}
        SKIP_PFX = ('/snap/', '/run/', '/proc', '/sys', '/dev', '/boot/efi', '/var/lib/docker/', '/var/lib/containerd/')
        try:
            for line in Path('/proc/mounts').read_text(encoding='utf-8', errors='ignore').splitlines():
                parts = line.split()
                if len(parts) < 3:
                    continue
                dev, mp, ft = parts[0], parts[1].replace('\\040', ' '), parts[2].lower()
                if mp == '/':
                    root_vol['device'] = dev[:120]
                    root_vol['fstype'] = ft[:32]
                    continue
                if ft not in DISK_FS or any(mp == p.rstrip('/') or mp.startswith(p) for p in SKIP_PFX):
                    continue
                if len(vols) >= 12:
                    break
                try:
                    sd = os.stat(mp).st_dev
                    if sd in seen_devs:
                        continue
                    vol = _stat_volume(mp, dev, ft, False)
                    if vol and vol['total_bytes'] >= 2 * 1024**3:
                        seen_devs.add(sd)
                        vols.append(vol)
                except OSError:
                    continue
        except OSError:
            pass
        metrics['disk_volumes'] = vols
except OSError:
    pass
try:
    for line in Path('/proc/pressure/memory').read_text().splitlines():
        if line.startswith('some '):
            metrics['memory_psi_some_avg10'] = float(dict(v.split('=', 1) for v in line.split()[1:])['avg10'])
except (OSError, KeyError, ValueError):
    pass

def number(value):
    try:
        n = float(value)
        return n if n >= 0 and n < float('inf') else None
    except ValueError:
        return None

SAFE_TOK = re.compile(r'^[A-Za-z0-9._-]{1,48}$')
PORT_RE = re.compile(r'^\d{2,5}$')
GENERIC_DIRS = {'', '/', 'home', 'root', 'tmp', 'var', 'usr', 'opt', 'bin', 'sbin', 'app', 'src', '.venv', 'venv', 'env'}
PORT_FLAGS = {'--port', '-p', '--listenport', '--listen-port'}
COMFY_FOLDERS = {
    'diffusion_models', 'unet_gguf', 'unet', 'checkpoints', 'text_encoders',
    'clip', 'clip_gguf', 'loras', 'vae', 'vae_approx', 'controlnet', 'clip_vision', 'upscale_models',
}
MODEL_EXTS = ('.safetensors', '.gguf', '.ckpt', '.sft')

def extract_project(cwd, proc_name):
    if cwd:
        base = os.path.basename(cwd.rstrip('/'))
        parent = os.path.basename(os.path.dirname(cwd.rstrip('/')))
        if base and base.lower() not in GENERIC_DIRS and not base.startswith('.') and parent != 'home' and SAFE_TOK.fullmatch(base):
            return base
    if proc_name:
        parts = [p for p in proc_name.replace('\\', '/').split('/') if p]
        for idx, part in enumerate(parts):
            if part in ('.venv', 'venv', 'env') and idx > 0:
                cand = parts[idx - 1]
                if cand.lower() not in GENERIC_DIRS and SAFE_TOK.fullmatch(cand):
                    return cand
    return None

def parse_safe_meta(pid, proc_name):
    try:
        raw = Path(f'/proc/{pid}/cmdline').read_bytes()[:8192]
        tokens = [t.decode('utf-8', 'replace') for t in raw.split(b'\x00') if t]
    except OSError:
        tokens = []
    try:
        cwd = os.readlink(f'/proc/{pid}/cwd')
    except OSError:
        cwd = ''
    cmd_low = ' '.join(tokens).lower()
    cwd_low = cwd.lower()
    hint = None
    if 'systemresourcesworker' in cmd_low:
        hint = 'systemresourcesworker'
    elif 'llmworker' in cmd_low or ('.lmstudio/' in proc_name.replace('\\', '/').lower() and os.path.basename(proc_name).startswith('llama-server')):
        hint = 'llmworker'
    elif 'ollama' in cmd_low and 'runner' in cmd_low:
        hint = 'ollama runner'
    elif 'comfyui' in cmd_low or 'comfyui' in cwd_low or ('comfy' in cwd_low and 'main.py' in cmd_low):
        hint = 'comfyui'
    script = model = port = None
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low in PORT_FLAGS and i + 1 < len(tokens):
            val = tokens[i + 1].strip()
            if PORT_RE.fullmatch(val):
                port = val
            i += 2
            continue
        if any(low.startswith(f + '=') for f in PORT_FLAGS):
            val = tok.split('=', 1)[1].strip()
            if PORT_RE.fullmatch(val):
                port = val
            i += 1
            continue
        if low == '--model' and i + 1 < len(tokens):
            val = os.path.basename(tokens[i + 1].strip().rstrip('/'))
            if SAFE_TOK.fullmatch(val):
                model = val
            i += 2
            continue
        if low.startswith('--model='):
            val = os.path.basename(tok.split('=', 1)[1].strip().rstrip('/'))
            if SAFE_TOK.fullmatch(val):
                model = val
            i += 1
            continue
        if low == '-m' and i + 1 < len(tokens) and script is None:
            val = tokens[i + 1].strip()
            if SAFE_TOK.fullmatch(val):
                script = val
            i += 2
            continue
        if not tok.startswith('-') and script is None:
            base = os.path.basename(tok.rstrip('/'))
            if base and SAFE_TOK.fullmatch(base.replace(':', '.')):
                script = base
        i += 1
    meta = {}
    if hint:
        meta['hint'] = hint
    project = extract_project(cwd, proc_name)
    if project:
        meta['project'] = project
    if script:
        meta['script'] = script
    if model:
        meta['model'] = model
    if port:
        meta['port'] = port
    if hint in ('comfyui', 'llmworker'):
        found = []
        seen = set()
        paths = set()
        # New LM Studio backends run llama-server and can disable mmap or close
        # file descriptors after loading. The explicit model argument still
        # identifies the model even when /proc maps and fd contain no GGUF.
        if hint == 'llmworker':
            for idx, token in enumerate(tokens):
                if token in ('--model', '-m') and idx + 1 < len(tokens):
                    paths.add(tokens[idx + 1])
                elif token.startswith('--model='):
                    paths.add(token.split('=', 1)[1])
        try:
            for line in Path(f'/proc/{pid}/maps').read_text(encoding='utf-8', errors='ignore').splitlines():
                parts = line.split(None, 5)
                if len(parts) == 6 and parts[5].startswith('/'):
                    paths.add(parts[5].strip().removesuffix(' (deleted)'))
        except OSError:
            pass
        try:
            for entry in Path(f'/proc/{pid}/fd').iterdir():
                try:
                    t = os.readlink(entry)
                    if t.startswith('/'):
                        paths.add(t)
                except OSError:
                    pass
        except OSError:
            pass
        for p in sorted(paths):
            low_p = p.lower()
            if not low_p.endswith(MODEL_EXTS):
                continue
            segs = [s for s in p.split('/') if s]
            if hint == 'comfyui':
                for idx in range(len(segs) - 1):
                    if segs[idx].lower() in COMFY_FOLDERS:
                        rel = segs[idx].lower() + '/' + segs[-1]
                        if SAFE_TOK.fullmatch(segs[-1]) and rel not in seen:
                            seen.add(rel)
                            found.append(rel)
                        break
            else:
                fname = segs[-1]
                parent = segs[-2] if len(segs) >= 2 and SAFE_TOK.fullmatch(segs[-2]) and segs[-2].lower() not in GENERIC_DIRS else None
                if SAFE_TOK.fullmatch(fname):
                    rel = f'lmstudio/{parent}/{fname}' if parent else f'lmstudio/{fname}'
                    if rel not in seen:
                        seen.add(rel)
                        found.append(rel)
            if len(found) >= 24:
                break
        if found:
            meta['model_files'] = found
    return meta

try:
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
         '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=4, check=True)
    for row in csv.reader(io.StringIO(result.stdout)):
        if len(row) != 8:
            continue
        index, uuid, name, util, used, total, temp, power = [v.strip() for v in row]
        metrics['gpus'].append(dict(index=int(index), uuid=uuid, name=name, vendor='nvidia',
            unified_memory=False, utilization=number(util), memory_used_mb=number(used),
            memory_total_mb=number(total), temperature_c=number(temp), power_w=number(power)))
except (OSError, ValueError, subprocess.SubprocessError):
    pass
try:
    if metrics['gpus']:
        rows = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory',
             '--format=csv,noheader,nounits'], text=True, timeout=4)
        process_hints = {}
        process_meta = {}
        for row in csv.reader(io.StringIO(rows)):
            if len(row) != 4 or not row[1].strip().isdigit():
                continue
            pid = row[1].strip()
            if pid in process_meta:
                continue
            meta = parse_safe_meta(pid, row[2].strip())
            if meta:
                process_meta[pid] = meta
                if meta.get('hint') in ('systemresourcesworker', 'llmworker', 'ollama runner'):
                    process_hints[pid] = meta['hint']
        metrics['_compute_apps'] = rows[:24000]
        metrics['_process_hints'] = process_hints
        metrics['_process_meta'] = process_meta
except (OSError, ValueError, subprocess.SubprocessError):
    pass
print(json.dumps(metrics, allow_nan=False))
'''


MACOS_PROBE = r'''
import json, os, platform, re, shutil, subprocess

def read(*args):
    return subprocess.check_output(args, text=True, timeout=4)

total = int(read('/usr/sbin/sysctl', '-n', 'hw.memsize'))
available = cpu = None
try:
    vm = read('/usr/bin/vm_stat')
    page_size = int(re.search(r'page size of (\d+)', vm).group(1))
    pages = {name: int(count) for name, count in re.findall(r'^Pages ([^:]+):\s+(\d+)', vm, re.M)}
    available = min(total, page_size * sum(pages.get(k, 0) for k in ('free', 'inactive', 'speculative')))
except (AttributeError, OSError, ValueError, subprocess.SubprocessError):
    pass
try:
    samples = re.findall(r'CPU usage: .*?([\d.]+)% idle', read('/usr/bin/top', '-l', '2', '-s', '1', '-n', '0'))
    if samples:
        cpu = round(max(0, min(100, 100 - float(samples[-1]))), 1)
except (OSError, ValueError, subprocess.SubprocessError):
    pass
used = total - available if available is not None else None
def _mac_vol(mount, is_system=False):
    st = os.statvfs(mount)
    tot = st.f_blocks * st.f_frsize
    if tot <= 0:
        return None
    fr = st.f_bavail * st.f_frsize
    us = (st.f_blocks - st.f_bfree) * st.f_frsize
    usable = us + fr
    pct = round(min(100.0, max(0.0, 100.0 * us / usable)), 1) if usable > 0 else round(100.0 * us / tot, 1)
    entry = dict(mount=mount[:160], device='', fstype='apfs' if is_system else '',
                 total_bytes=int(tot), used_bytes=int(us), free_bytes=int(fr),
                 percent=pct, is_system=is_system)
    if st.f_files > 0:
        entry['inode_percent'] = round(min(100.0, max(0.0, 100.0 * max(0, st.f_files - st.f_ffree) / st.f_files)), 1)
    return entry

root_vol = _mac_vol('/', True)
vols = [root_vol] if root_vol else []
seen_devs = {os.stat('/').st_dev} if root_vol else set()
try:
    for name in sorted(os.listdir('/Volumes')):
        mp = os.path.join('/Volumes', name)
        if not os.path.isdir(mp) or os.path.islink(mp) or len(vols) >= 12:
            continue
        try:
            sd = os.stat(mp).st_dev
            if sd in seen_devs:
                continue
            v = _mac_vol(mp, False)
            if v and v['total_bytes'] >= 2 * 1024**3:
                seen_devs.add(sd)
                vols.append(v)
        except OSError:
            continue
except OSError:
    pass
metrics = dict(
    platform_os='darwin', platform_arch=platform.machine(), cpu_percent=cpu,
    ram_total_gb=round(total / 1024**3, 3), ram_used_gb=round(used / 1024**3, 3) if used is not None else None,
    ram_percent=round(100 * used / total, 1) if used is not None else None,
    disk_percent=root_vol['percent'] if root_vol else None,
    disk_inode_percent=root_vol.get('inode_percent') if root_vol else None,
    disk_volumes=vols,
    load_avg_1m=os.getloadavg()[0], gpus=[],
    disk_total_bytes=root_vol['total_bytes'] if root_vol else None,
    disk_used_bytes=root_vol['used_bytes'] if root_vol else None,
    disk_free_bytes=root_vol['free_bytes'] if root_vol else None,
)
# vm_stat approximates memory usage; leave scheduler RAM headroom unknown.
try:
    displays = json.loads(read('/usr/sbin/system_profiler', 'SPDisplaysDataType', '-json'))
    for entry in displays.get('SPDisplaysDataType', []):
        name = entry.get('sppci_model') or entry.get('_name')
        if not name:
            continue
        unified = platform.machine() == 'arm64' and 'apple' in (name + ' ' + entry.get('sppci_vendor', '')).lower()
        metrics['gpus'].append(dict(index=len(metrics['gpus']), name=name,
            vendor='apple' if unified else 'unknown', unified_memory=unified,
            utilization=None, temperature_c=None, power_w=None,
            memory_used_mb=round(used / 1024**2, 1) if unified and used is not None else None,
            memory_total_mb=round(total / 1024**2, 1) if unified else None))
except (OSError, ValueError, subprocess.SubprocessError):
    pass
print(json.dumps(metrics, allow_nan=False))
'''


WINDOWS_PROBE = r'''$ErrorActionPreference='Stop';[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$os=gcim Win32_OperatingSystem;$cs=@(gcim Win32_Processor|?{$null-ne$_.LoadPercentage})
$cpu=if($cs.Count){($cs|measure LoadPercentage -Av).Average}else{$null}
$t=[double]$os.TotalVisibleMemorySize;$f=[double]$os.FreePhysicalMemory;$u=$t-$f;$g=@();$at='';$ph=@{};$pm=@{};$rx='^[A-Za-z0-9._-]{1,48}$'
function R($v,$d){[Math]::Round($v,$d)}
function N($v){$n=0.0;if([double]::TryParse($v,511,[cultureinfo]'',[ref]$n)-and$n-ge 0-and$n-lt 1e300){$n}}
$ns='nvidia-smi.exe';$nf='--format=csv,noheader,nounits'
if(gcm $ns -EA 0){
$r=& $ns --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw $nf 2>$null
if(!$LASTEXITCODE){$g=@($r|ConvertFrom-Csv -H i,u,n,ut,us,to,te,po|%{@{index=[int]$_.i;uuid=$_.u.Trim();name=$_.n.Trim();vendor='nvidia';unified_memory=$false;utilization=(N $_.ut);memory_used_mb=(N $_.us);memory_total_mb=(N $_.to);temperature_c=(N $_.te);power_w=(N $_.po)}})}
if($g.Count){$ar=@(& $ns --query-compute-apps=gpu_uuid,pid,process_name,used_memory $nf 2>$null)
if(!$LASTEXITCODE-and$ar.Count){$at=$ar-join"`n";if($at.Length-gt 24000){$at=$at.Substring(0,24000)}
$pids=@($ar|%{$p=$_-split',';if($p.Length-ge 2-and$p[1].Trim()-match'^\d+$'){[int]$p[1].Trim()}}|select -u)
foreach($pv in $pids){$c='';try{$c=[string](gcim Win32_Process -Filter "ProcessId=$pv" -EA 0).CommandLine}catch{};if(!$c){continue}
$l=$c.ToLower();$m=@{};$h=if($l-match'systemresourcesworker'){'systemresourcesworker'}elseif($l-match'llmworker'){'llmworker'}elseif($l-match'ollama'-and$l-match'runner'){'ollama runner'}elseif($l-match'comfyui'){'comfyui'}
if($h){$m.hint=$h;if($h-ne'comfyui'){$ph["$pv"]=$h}}
if($c-match'(?:--port|-p|--listenport|--listen-port)[=\s]+(\d{2,5})\b'){$m.port=$Matches[1]}
if($c-match'--model[=\s]+"?([^"\s]+)"?'){$mb=[IO.Path]::GetFileName($Matches[1].TrimEnd('/','\'));if($mb-match$rx){$m.model=$mb}}
if($c-match'\s([A-Za-z0-9._\\/: -]+\.py)\b'){$sb=[IO.Path]::GetFileName($Matches[1].Trim());if($sb-match$rx){$m.script=$sb}}
if($m.Count){$pm["$pv"]=$m}}}}}
if(!$g.Count){$g=@(gcim Win32_VideoController -EA 0|%{$x=0}{@{index=$x;name=$_.Name;vendor='unknown';unified_memory=$false};$x++})}
$dt=$du=$df=$dp=$null;$dv=@()
try{gcim Win32_LogicalDisk -Filter DriveType=3 -EA 0|? Size|%{$s=[int64]$_.Size;$fr=[int64]$_.FreeSpace;$us=$s-$fr;$pc=R(100*$us/$s)1;$sy=$_.DeviceID-eq$env:SystemDrive;if($sy){$dt=$s;$du=$us;$df=$fr;$dp=$pc};if($dv.Count-lt 12){$dv+=@{mount="$($_.DeviceID)\";device=$_.DeviceID;fstype=$_.FileSystem;total_bytes=$s;used_bytes=$us;free_bytes=$fr;percent=$pc;is_system=$sy}}}}catch{}
@{platform_os='windows';platform_arch=$env:PROCESSOR_ARCHITECTURE;cpu_percent=$cpu;ram_total_gb=(R($t/1MB)3);ram_available_gb=(R($f/1MB)3);ram_used_gb=(R($u/1MB)3);ram_percent=(R(100*$u/$t)1);disk_total_bytes=$dt;disk_used_bytes=$du;disk_free_bytes=$df;disk_percent=$dp;disk_volumes=$dv;gpus=$g;_compute_apps=$at;_process_hints=$ph;_process_meta=$pm}|ConvertTo-Json -Compress -D 4
'''
