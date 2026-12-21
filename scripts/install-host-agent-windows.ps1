<#
.SYNOPSIS
    Install and run the GPU Control Center native host agent on Windows.
.DESCRIPTION
    Creates backend\.venv, installs backend\requirements.txt, writes an
    ACL-restricted .env.agent file, and either runs the agent in the foreground
    or registers the GPUControlCenterAgent Scheduled Task at user logon.
    Compatible with Windows PowerShell 5.1 and PowerShell 7+.
#>
[CmdletBinding()]
param(
    [string]$ApiUrl = 'http://127.0.0.1:8088',
    [string]$NodeId = $env:COMPUTERNAME,
    [string]$AgentToken = '',
    [switch]$Foreground
)

$ErrorActionPreference = 'Stop'

$RepoDir = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $RepoDir 'backend'
$VenvDir = Join-Path $BackendDir '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
$RequirementsFile = Join-Path $BackendDir 'requirements.txt'
$EnvFile = Join-Path $RepoDir '.env.agent'

function Assert-NoControlChars {
    param([string]$Name, [string]$Value)
    if ($Value -match '[\r\n\x00-\x1F]') {
        throw "Invalid ${Name}: control characters or newlines are not allowed."
    }
}

$ApiUrl = $ApiUrl.TrimEnd('/')
Assert-NoControlChars -Name 'ApiUrl' -Value $ApiUrl
if ($ApiUrl -notmatch '^https?://(\[[0-9a-fA-F:]+\]|[a-zA-Z0-9._-]+)(:[0-9]{1,5})?$') {
    throw "Invalid ApiUrl '$ApiUrl'. Use an http(s) origin without a path or credentials."
}

Assert-NoControlChars -Name 'NodeId' -Value $NodeId
$NodeId = ($NodeId -replace '[^a-zA-Z0-9._-]', '-')
if ([string]::IsNullOrWhiteSpace($NodeId) -or $NodeId -notmatch '^[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}$') {
    throw "Invalid NodeId '$NodeId'. Use 1-100 letters, numbers, dots, underscores, or hyphens."
}

if ([string]::IsNullOrEmpty($AgentToken) -and -not [string]::IsNullOrEmpty($env:AGENT_TOKEN)) {
    $AgentToken = $env:AGENT_TOKEN
}
if ([string]::IsNullOrEmpty($AgentToken) -and (Test-Path -LiteralPath $EnvFile)) {
    $existingLine = Get-Content -LiteralPath $EnvFile | Where-Object { $_ -match '^AGENT_TOKEN=' } | Select-Object -Last 1
    if ($existingLine) {
        $rawTok = $existingLine.Substring('AGENT_TOKEN='.Length).Trim()
        if (($rawTok.StartsWith("'") -and $rawTok.EndsWith("'")) -or ($rawTok.StartsWith('"') -and $rawTok.EndsWith('"'))) {
            $rawTok = $rawTok.Substring(1, $rawTok.Length - 2)
        }
        $AgentToken = $rawTok
    }
}
if ([string]::IsNullOrEmpty($AgentToken)) {
    $secure = Read-Host -Prompt 'Central AGENT_TOKEN' -AsSecureString
    $bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $AgentToken = [System.Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    } finally {
        [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}
Assert-NoControlChars -Name 'AgentToken' -Value $AgentToken
if ($AgentToken -notmatch '^[a-zA-Z0-9._-]+$') {
    throw 'AgentToken must contain only letters, numbers, dots, underscores, or hyphens.'
}

# Create virtual environment via uv (preferred) or Python venv.
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($uvCmd) {
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        & $uvCmd.Source venv --python 3.12 $VenvDir
        if ($LASTEXITCODE -ne 0) { throw 'uv venv failed.' }
    }
    & $uvCmd.Source pip install --python $VenvPython -r $RequirementsFile
    if ($LASTEXITCODE -ne 0) { throw 'uv pip install failed.' }
} else {
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        if ($pyLauncher) {
            & $pyLauncher.Source -3 -m venv $VenvDir
        } elseif ($pythonCmd) {
            & $pythonCmd.Source -m venv $VenvDir
        } else {
            throw 'Neither uv nor Python 3 was found on PATH. Install uv or Python 3.11+ first.'
        }
        if ($LASTEXITCODE -ne 0) { throw 'python -m venv failed.' }
    }
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }
    & $VenvPython -m pip install -r $RequirementsFile
    if ($LASTEXITCODE -ne 0) { throw 'pip install failed.' }
}

# Write .env.agent (UTF-8 without BOM) with restricted ACL applied BEFORE writing secrets.
function Validate-RuntimeUrl {
    param([string]$Name, [string]$Value)
    Assert-NoControlChars -Name $Name -Value $Value
    if ($Value -notmatch '^https?://(\[[0-9a-fA-F:]+\]|[a-zA-Z0-9._-]+)(:[0-9]{1,5})?(/[^\s"''`$\\;()|&<>]*)?$') {
        throw "Invalid $Name '$Value'. Must be a safe http(s) URL."
    }
}

$ollamaUrl = if ($env:OLLAMA_URL) { $env:OLLAMA_URL } else { 'http://127.0.0.1:11434' }
$lmstudioUrl = if ($env:LMSTUDIO_URL) { $env:LMSTUDIO_URL } else { 'http://127.0.0.1:1234' }
$comfyuiUrl = if ($env:COMFYUI_URL) { $env:COMFYUI_URL } else { 'http://127.0.0.1:8188' }
$vllmUrl = if ($env:VLLM_URL) { $env:VLLM_URL } else { 'http://127.0.0.1:8000' }
$llamacppUrl = if ($env:LLAMACPP_URL) { $env:LLAMACPP_URL } else { 'http://127.0.0.1:8080' }
$autoHandoff = if ($env:AUTO_VRAM_HANDOFF) { $env:AUTO_VRAM_HANDOFF } else { 'false' }

Validate-RuntimeUrl -Name 'OLLAMA_URL' -Value $ollamaUrl
Validate-RuntimeUrl -Name 'LMSTUDIO_URL' -Value $lmstudioUrl
Validate-RuntimeUrl -Name 'COMFYUI_URL' -Value $comfyuiUrl
Validate-RuntimeUrl -Name 'VLLM_URL' -Value $vllmUrl
Validate-RuntimeUrl -Name 'LLAMACPP_URL' -Value $llamacppUrl
Assert-NoControlChars -Name 'AUTO_VRAM_HANDOFF' -Value $autoHandoff
if ($autoHandoff -notmatch '^(true|false)$') {
    throw "Invalid AUTO_VRAM_HANDOFF '$autoHandoff'. Expected 'true' or 'false'."
}

$envLines = @(
    "API_URL=$ApiUrl"
    "NODE_ID=$NodeId"
    "AGENT_TOKEN=$AgentToken"
    "OLLAMA_URL=$ollamaUrl"
    "LMSTUDIO_URL=$lmstudioUrl"
    "COMFYUI_URL=$comfyuiUrl"
    "VLLM_URL=$vllmUrl"
    "LLAMACPP_URL=$llamacppUrl"
    "AUTO_VRAM_HANDOFF=$autoHandoff"
)
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$currentIdentity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

function Set-OwnerOnlyAcl {
    param([string]$TargetPath)
    $acl = Get-Acl -LiteralPath $TargetPath
    $acl.SetAccessRuleProtection($true, $false)
    foreach ($rule in @($acl.Access)) {
        [void]$acl.RemoveAccessRule($rule)
    }
    $userRule = New-Object System.Security.AccessControl.FileSystemAccessRule(
        $currentIdentity,
        'FullControl',
        'Allow'
    )
    $acl.SetAccessRule($userRule)
    Set-Acl -LiteralPath $TargetPath -AclObject $acl
}

$tmpEnvFile = Join-Path $RepoDir (".env.agent." + [System.Guid]::NewGuid().ToString('N') + ".tmp")
try {
    $fs = [System.IO.File]::Open($tmpEnvFile, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    $fs.Dispose()
    Set-OwnerOnlyAcl -TargetPath $tmpEnvFile
    [System.IO.File]::WriteAllLines($tmpEnvFile, $envLines, $utf8NoBom)
    Move-Item -LiteralPath $tmpEnvFile -Destination $EnvFile -Force
    Set-OwnerOnlyAcl -TargetPath $EnvFile
} finally {
    $AgentToken = $null
    if (Test-Path -LiteralPath $tmpEnvFile) {
        Remove-Item -LiteralPath $tmpEnvFile -Force -ErrorAction SilentlyContinue
    }
}

function Import-AgentEnvFile {
    param([string]$Path)
    foreach ($line in Get-Content -LiteralPath $Path) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith('#')) { continue }
        $idx = $trimmed.IndexOf('=')
        if ($idx -lt 1) { continue }
        $key = $trimmed.Substring(0, $idx).Trim()
        $val = $trimmed.Substring($idx + 1).Trim()
        [System.Environment]::SetEnvironmentVariable($key, $val, 'Process')
    }
}

if ($Foreground) {
    Write-Host "Starting GPU Control Center agent in foreground for NODE_ID=$NodeId -> $ApiUrl"
    Import-AgentEnvFile -Path $EnvFile
    Push-Location $BackendDir
    try {
        & $VenvPython -m app.agent --mode host
    } finally {
        Pop-Location
    }
    exit $LASTEXITCODE
}

# Create launcher script in %LOCALAPPDATA%\GPUControlCenter so AGENT_TOKEN stays only in .env.agent.
$AppDataDir = Join-Path $env:LOCALAPPDATA 'GPUControlCenter'
if (-not (Test-Path -LiteralPath $AppDataDir)) {
    New-Item -ItemType Directory -Path $AppDataDir -Force | Out-Null
}
$LauncherPath = Join-Path $AppDataDir 'run-agent.ps1'
$LogPath = Join-Path $AppDataDir 'agent.log'

$launcherScript = @"
`$ErrorActionPreference = 'Stop'
`$envFile = '$($EnvFile.Replace("'", "''"))'
`$backendDir = '$($BackendDir.Replace("'", "''"))'
`$venvPython = '$($VenvPython.Replace("'", "''"))'
`$logPath = '$($LogPath.Replace("'", "''"))'

foreach (`$line in Get-Content -LiteralPath `$envFile) {
    `$trimmed = `$line.Trim()
    if (-not `$trimmed -or `$trimmed.StartsWith('#')) { continue }
    `$idx = `$trimmed.IndexOf('=')
    if (`$idx -lt 1) { continue }
    `$key = `$trimmed.Substring(0, `$idx).Trim()
    `$val = `$trimmed.Substring(`$idx + 1).Trim()
    [System.Environment]::SetEnvironmentVariable(`$key, `$val, 'Process')
}

Set-Location -LiteralPath `$backendDir
& `$venvPython -m app.agent --mode host *>> `$logPath
"@
[System.IO.File]::WriteAllText($LauncherPath, $launcherScript, $utf8NoBom)

$psExe = if (Get-Command pwsh -ErrorAction SilentlyContinue) {
    (Get-Command pwsh).Source
} else {
    Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
}

$taskName = 'GPUControlCenterAgent'
$action = New-ScheduledTaskAction -Execute $psExe -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$LauncherPath`""
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $currentIdentity
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero)
$principal = New-ScheduledTaskPrincipal -UserId $currentIdentity -LogonType Interactive -RunLevel Limited

Register-ScheduledTask `
    -TaskName $taskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Principal $principal `
    -Description 'GPU Control Center native host agent' `
    -Force | Out-Null

Start-ScheduledTask -TaskName $taskName

Write-Host "Scheduled Task '$taskName' registered and started."
Write-Host "Config: $EnvFile (ACL restricted to $currentIdentity)"
Write-Host "Logs:   $LogPath"
Write-Host "Check the GPU Control Center host list for NODE_ID=$NodeId heartbeat."
