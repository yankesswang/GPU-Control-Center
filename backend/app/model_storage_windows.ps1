# Fixed SSH model inventory/deletion program. Request data contains only a digest.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$raw = [Console]::In.ReadToEnd()
$request = if ($raw) { $raw | ConvertFrom-Json } else { @{} }
$homePath = [Environment]::GetFolderPath('UserProfile')
$lmRoots = @()
if ($env:LMSTUDIO_MODELS_DIR) { $lmRoots = @($env:LMSTUDIO_MODELS_DIR -split ';') }
else {
    $settings = Join-Path $homePath '.lmstudio\settings.json'
    if (Test-Path -LiteralPath $settings) {
        try { $downloads = (Get-Content -LiteralPath $settings -Raw | ConvertFrom-Json).downloadsFolder
              if ($downloads) { $lmRoots = @([string]$downloads) } } catch {}
    }
    if (-not $lmRoots.Count) { $lmRoots = @(Join-Path $homePath '.lmstudio\models') }
}
$roots = @($lmRoots | ForEach-Object { @{ provider='lmstudio'; path=$_ } })
$comfyRoot = if ($env:COMFYUI_MODELS_DIR) { $env:COMFYUI_MODELS_DIR } else { Join-Path $homePath 'ComfyUI\models' }
$roots += @{ provider='comfyui'; path=$comfyRoot }
$entries = [Collections.Generic.List[object]]::new()
$warnings = [Collections.Generic.List[string]]::new()
$seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
function Identity($file) {
    $value = '{0}:{1}:{2}:{3}' -f $file.FullName, $file.Length, $file.LastWriteTimeUtc.Ticks, $file.CreationTimeUtc.Ticks
    $hash = [Security.Cryptography.SHA256]::Create()
    try { ([BitConverter]::ToString($hash.ComputeHash([Text.Encoding]::UTF8.GetBytes($value)))).Replace('-','').ToLowerInvariant() }
    finally { $hash.Dispose() }
}
foreach ($root in $roots) {
    if (-not (Test-Path -LiteralPath $root.path -PathType Container)) { continue }
    $base = (Get-Item -LiteralPath $root.path).FullName.TrimEnd('\')
    $stack = [Collections.Generic.Stack[object]]::new()
    $stack.Push(@{path=$base; depth=0})
    while ($stack.Count -and $entries.Count -lt 5000) {
        $current = $stack.Pop()
        try { $children = @(Get-ChildItem -LiteralPath $current.path -ErrorAction Stop) }
        catch { $warnings.Add('Some model directories could not be read.'); continue }
        foreach ($file in $children) {
            if (($file.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $file.LinkType) { continue }
            if ($file.PSIsContainer) {
                if ($current.depth -lt 8 -and -not $file.Name.StartsWith('.')) {
                    $stack.Push(@{path=$file.FullName; depth=$current.depth+1})
                }
                continue
            }
            $ext = $file.Extension.ToLowerInvariant()
            $allowed = if ($root.provider -eq 'lmstudio') { @('.gguf') } else { @('.gguf','.safetensors','.ckpt','.pt','.pth','.bin','.onnx','.sft') }
            if ($ext -notin $allowed -or -not $seen.Add($file.FullName)) { continue }
            $entries.Add(@{id=(Identity $file); provider=$root.provider; name=$file.FullName.Substring($base.Length+1)
                path=$file.FullName; size_bytes=[long]$file.Length; kind='file'
                on_system_disk=([IO.Path]::GetPathRoot($file.FullName).TrimEnd('\') -eq $env:SystemDrive)})
            if ($entries.Count -ge 5000) { $warnings.Add('Inventory limited to 5000 files.'); break }
        }
    }
}
if ($request.delete_id) {
    $entry = $entries | Where-Object { $_.id -eq $request.delete_id } | Select-Object -First 1
    if (-not $entry) { throw 'Model file changed or disappeared. Refresh before deleting.' }
    $file = Get-Item -LiteralPath $entry.path -ErrorAction Stop
    if ($file.PSIsContainer -or $file.LinkType -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint) -or (Identity $file) -ne $entry.id) {
        throw 'Model file changed. Nothing deleted.'
    }
    Remove-Item -LiteralPath $entry.path -ErrorAction Stop
    $result = @{deleted=$entry.name; size_bytes=$entry.size_bytes}
} else {
    $result = @{entries=@($entries | Sort-Object -Property size_bytes -Descending); warnings=@($warnings | Select-Object -Unique)
                sampled_at=([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())}
}
$disk = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$env:SystemDrive'"
$result.disk = @{disk_total_bytes=[double]$disk.Size; disk_free_bytes=[double]$disk.FreeSpace; disk_used_bytes=[double]($disk.Size-$disk.FreeSpace)}
$result | ConvertTo-Json -Compress -Depth 6
