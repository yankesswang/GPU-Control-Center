"""Read-only hardware commands using built-in macOS and Windows utilities."""
import base64
import re

MAC = r"""
export LC_ALL=C
sysctl -n machdep.cpu.brand_string hw.logicalcpu hw.memsize
vm_stat | head -5
df -k / | tail -1 | awk '{print "Disk", $5}'
ioreg -r -c AGXAccelerator -d 1 | grep -o '"Device Utilization %"=[0-9]*' | head -1
top -l 2 -s 1 -n 0 | grep -E '^(Load Avg|CPU usage)' | tail -2
"""


def mac_sample(lines):
    cpu, cores, memory = lines[:3]
    total = int(memory)
    result = dict(cpu=cpu, cores=int(cores), ram_total_gb=round(total / 2**30, 1), gpus=[])
    text = '\n'.join(lines[3:])
    idle = re.search(r'([\d.]+)% idle', text)
    if idle:
        result['cpu_percent'] = round(100 - float(idle[1]), 1)
    for key, pattern in [('disk_percent', r'Disk (\d+)%'), ('load_avg_1m', r'Load Avg: ([\d.]+)')]:
        match = re.search(pattern, text)
        if match:
            result[key] = float(match[1])
    size = re.search(r'page size of (\d+)', text)
    pages = re.findall(r'Pages (?:free|inactive|speculative):\s+(\d+)', text)
    if size and len(pages) == 3 and total:
        used = total - int(size[1]) * sum(map(int, pages))
        result.update(ram_used_gb=round(used / 2**30, 1), ram_percent=round(100 * used / total, 1))
    gpu = re.search(r'"Device Utilization %"=(\d+)', text)
    if gpu:
        result['gpus'] = [dict(index=0, name=cpu, vendor='apple', utilization=int(gpu[1]), unified_memory=True)]
    return result


_WINDOWS = r"""
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$os = Get-CimInstance Win32_OperatingSystem
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$disk = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$env:SystemDrive'"
if (!$os.TotalVisibleMemorySize -or !$cpu) { exit 1 }
$used = $os.TotalVisibleMemorySize - $os.FreePhysicalMemory
$r = @{
 cpu=$cpu.Name; cores=[Environment]::ProcessorCount; cpu_percent=$cpu.LoadPercentage
 ram_total_gb=$os.TotalVisibleMemorySize/1MB; ram_used_gb=$used/1MB
 ram_percent=100*$used/$os.TotalVisibleMemorySize; gpus=@()
}
if ($disk.Size) { $r.disk_percent=100*(1-$disk.FreeSpace/$disk.Size) }
if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) {
 $rows = & nvidia-smi.exe '--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,power.limit,fan.speed,clocks.current.sm,clocks.current.memory,pstate' '--format=csv,noheader,nounits'
 $keys = 'index','name','memory_total_mb','memory_used_mb','utilization','temperature_c','power_w','power_limit_w','fan_speed_pct','clock_sm_mhz','clock_mem_mhz','pstate'
 if ($LASTEXITCODE -eq 0) {
  foreach ($row in ($rows | ConvertFrom-Csv -Header $keys)) {
   $g = @{vendor='nvidia';name=$row.name.Trim();index=[int]$row.index}
   foreach ($k in $keys[2..10]) { if ($row.$k -match '^\s*\d+(\.\d+)?\s*$') { $g[$k]=[double]$row.$k } }
   if ($row.pstate -match '^\s*P\d+\s*$') { $g.pstate=$row.pstate.Trim() }
   $r.gpus += $g
  }
 }
}
$r | ConvertTo-Json -Depth 4 -Compress
"""
WINDOWS = 'powershell.exe -NoProfile -NonInteractive -EncodedCommand ' + base64.b64encode(
    _WINDOWS.encode('utf-16le')).decode('ascii')
