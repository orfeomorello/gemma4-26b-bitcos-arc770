#Requires -Version 5.1
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 gemma4-26b-bitcos-arc770 contributors
<#
.SYNOPSIS
    Setup and start of Gemma 4 26B-A4B BITCOS Ternary OpenVINO on Intel Arc A770 16 GB.

.DESCRIPTION
    Single, idempotent and resumable script. On each run it:
      1. checks Python 3.12, disk space and the Intel Arc GPU
      2. compares local files with the Hugging Face repo and shows progress
      3. creates or repairs the venv and installs dependencies (only inside the venv)
      4. downloads or RESUMES the model download (~9.93 GiB) into the data folder
      5. uses the OpenVINO runtime installed by scripts\build_openvino.ps1
         (OpenVINO 2026.4.1 from official source + build G patch, or the official
         wheel when the patch is already upstream)
      6. checks the OpenVINO runtime and devices
      7. starts the OpenAI-compatible server (server\gemma4_server.py)

    All runtime data (model, ops, venv, _openvino, caches, logs) lives in the
    data folder: -DataDir, default <repo>\runtime. Nothing is written outside
    the data folder and the repository: no registry, PATH, drivers or global
    site-packages.

    It can be run again at any time: downloads resume where they stopped and
    completed steps are skipped.

.PARAMETER Action
    auto (default) = do everything needed and start the server
    status         = show status only (download, venv, runtime)
    download       = model download / resume only
    setup          = prepare everything but do not start
    start          = start the server (assumes setup is done)
    test           = send a test request to the running server
    reset-cache    = delete the JIT kernel cache (the next start will be slow)

.PARAMETER DataDir
    Runtime data folder. Default: <repo>\runtime. May be absolute (for example
    D:\gemma4 to reuse an existing installation) or relative to the repo root.

.PARAMETER Ctx
    Maximum context in tokens. 0 (default) = IR maximum (262144 = 256k).

.PARAMETER Vision
    Device for the vision encoder: GPU.1 (default), GPU.0, off, CPU.
    With a single A770, GPU.0 and GPU.1 are mapped to the available GPU
    (usually 'GPU'); the warm cache is built for vision on + MTP
    (cache_mtp_vis). Use off only for maximum VRAM headroom (slow start:
    separate cache_mtp needs compilation).

.PARAMETER AllowBundledRuntime
    If the build G runtime is not installed (no _openvino\installed.json),
    fall back to the OpenVINO wheel and GPU plugin bundled in the Hugging Face
    snapshot instead of stopping. Not recommended: the model may produce wrong
    output or crash on a warm cache.

.EXAMPLE
    .\gemma4.ps1
.EXAMPLE
    .\gemma4.ps1 -Action status
.EXAMPLE
    .\gemma4.ps1 -Action start -Vision GPU.1 -Port 1234
.EXAMPLE
    .\gemma4.ps1 -Action status -DataDir D:\gemma4
.EXAMPLE
    .\gemma4.ps1 -Help
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "status", "download", "setup", "start", "test", "reset-cache")]
    [string]$Action = "auto",

    [string]$DataDir = "",

    [int]$Port = 1234,
    [string]$HostAddr = "127.0.0.1",
    [int]$Ctx = 0,
    [string]$Device = "GPU.0",

    [ValidateSet("off", "GPU.0", "GPU.1", "CPU")]
    [string]$Vision = "GPU.1",

    [switch]$NoMtp,
    [switch]$NoPld,
    [switch]$SkipDownload,
    [switch]$SkipStart,
    [switch]$Force,
    [switch]$UseStockPlugin,
    [switch]$AllowBundledRuntime,

    [string]$HfToken = "",

    [Alias("h")]
    [switch]$Help
)

if ($Help) {
    Get-Help $PSCommandPath -Detailed
    exit 0
}

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

# ---------------------------------------------------------------- constants ---
$RepoId     = "TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770"
$RepoRoot   = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
if (-not $DataDir) {
    $DataDir = Join-Path $RepoRoot "runtime"
} elseif (-not [System.IO.Path]::IsPathRooted($DataDir)) {
    $DataDir = Join-Path $RepoRoot $DataDir
}
if (Test-Path -LiteralPath $DataDir) { $DataDir = (Resolve-Path -LiteralPath $DataDir).Path }
$Root       = $DataDir
$ServerPy   = Join-Path $RepoRoot "server\gemma4_server.py"
$VenvDir    = Join-Path $Root "venv"
$VenvPy     = Join-Path $VenvDir "Scripts\python.exe"
$ModelXml   = Join-Path $Root "model\gemma4_26b_mixed_ternary.xml"
$CacheDir   = Join-Path $Root "cache"
$LogDir     = Join-Path $Root "logs"
$SetupDir   = Join-Path $Root "_setup"
$WheelGlob  = Join-Path $Root "wheels\openvino-*-cp312-cp312-win_amd64.whl"
$PluginSrc  = Join-Path $Root "plugin\openvino_intel_gpu_plugin.dll"
$PatchedPlugin = Join-Path $Root "_openvino\patched\openvino_intel_gpu_plugin.dll"
$SrcMarker  = Join-Path $Root "_openvino\installed.json"
$ExpectedOv = "2026.4.1-63022"
$ExpectedSrcPrefix = "2026.4.1-1-"
$MinFreeGB  = 25

New-Item -ItemType Directory -Force -Path $Root, $LogDir, $SetupDir | Out-Null
$script:LogFile = Join-Path $LogDir ("setup-{0}.log" -f (Get-Date -Format "yyyyMMdd"))
$script:StepNo = 0
$script:LastExitCode = 0

# ------------------------------------------------------------------ output ----
function Write-Log {
    param(
        [string]$Message,
        [ValidateSet("INFO", "OK", "WARN", "ERR")][string]$Level = "INFO"
    )
    $color = switch ($Level) {
        "OK"   { "Green" }
        "WARN" { "Yellow" }
        "ERR"  { "Red" }
        default { "Gray" }
    }
    $stamp = Get-Date -Format "HH:mm:ss"
    Write-Host $Message -ForegroundColor $color
    try {
        Add-Content -LiteralPath $script:LogFile -Encoding UTF8 `
            -Value ("[{0}] {1,-4} {2}" -f $stamp, $Level, $Message)
    } catch { }
}

function Write-Step {
    param([string]$Title)
    $script:StepNo++
    Write-Host ""
    Write-Host ("[{0}] {1}" -f $script:StepNo, $Title) -ForegroundColor Cyan
    try {
        Add-Content -LiteralPath $script:LogFile -Encoding UTF8 `
            -Value ("`n=== [{0}] {1}" -f $script:StepNo, $Title)
    } catch { }
}

function Write-KeyVal {
    param([string]$Key, [string]$Value, [string]$Color = "White")
    Write-Host ("  {0,-11}: " -f $Key) -NoNewline -ForegroundColor DarkGray
    Write-Host $Value -ForegroundColor $Color
}

function Format-Size {
    param([double]$Bytes)
    if ($Bytes -ge 1GB) { return ("{0:N2} GB" -f ($Bytes / 1GB)) }
    if ($Bytes -ge 1MB) { return ("{0:N1} MB" -f ($Bytes / 1MB)) }
    return ("{0:N0} KB" -f ($Bytes / 1KB))
}

# ------------------------------------------------------- esecuzione nativa -----
# PowerShell 5.1 treats stderr from native commands as a terminating error when
# $ErrorActionPreference = "Stop": these wrappers avoid that.
function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Exe @Arguments
        $script:LastExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $old
    }
}

function Invoke-Capture {
    param([string]$Exe, [string[]]$Arguments)
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = & $Exe @Arguments 2>$null
        return [pscustomobject]@{ ExitCode = $LASTEXITCODE; Output = @($out) }
    } catch {
        return [pscustomobject]@{ ExitCode = 1; Output = @() }
    } finally {
        $ErrorActionPreference = $old
    }
}

function Write-Embedded {
    param([string]$Name, [string]$Content)
    $p = Join-Path $SetupDir $Name
    Set-Content -LiteralPath $p -Value $Content -Encoding UTF8
    return $p
}

# ---------------------------------------------------- helper Python su file ---
# Written to files (not passed with -c) because PowerShell 5.1 strips double
# quotes from arguments passed to native commands, breaking inline code.
function Initialize-Helpers {
    $script:DepsProbePy = Write-Embedded "deps_probe.py" @'
import importlib

mods = ['numpy', 'tokenizers', 'openvino_telemetry', 'packaging', 'PIL', 'cv2', 'huggingface_hub']
missing = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception:
        missing.append(m)
try:
    import numpy
    if tuple(int(x) for x in numpy.__version__.split('.')[:2]) >= (2, 6):
        missing.append('numpy<2.6.0')
except Exception:
    pass
try:
    from tokenizers import Tokenizer as _Tok
    if not all(hasattr(_Tok, _a) for _a in ('encode', 'decode', 'get_vocab_size', 'id_to_token')):
        missing.append('tokenizers<1.0.0')
except Exception:
    pass
print(','.join(missing))
'@

    $script:OvInfoPy = Write-Embedded "ov_info.py" @'
import openvino as ov

print(ov.__version__)
print(';'.join(ov.Core().available_devices))
'@

    $script:HfFetchPy = Write-Embedded "hf_fetch.py" @'
import os
import sys

os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')

from huggingface_hub import snapshot_download

repo = sys.argv[1]
root = sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4

path = snapshot_download(
    repo_id=repo,
    local_dir=root,
    max_workers=workers,
    ignore_patterns=['.gitattributes'],
)
print('DOWNLOAD_OK ' + str(path))
'@
}

# -------------------------------------------------------------- preflight -----
function Find-Python312 {
    $candidates = @(
        "C:\Python312\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "$env:ProgramFiles\Python312\python.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $r = Invoke-Capture "py" @("-3.12", "-c", "import sys; print(sys.executable)")
        if ($r.ExitCode -eq 0 -and $r.Output.Count -gt 0) {
            return ("$($r.Output[0])").Trim()
        }
    }
    return $null
}

function Test-Preflight {
    $fail = $false

    $py = Find-Python312
    if ($py) {
        $r = Invoke-Capture $py @("-c", "import sys; print('%d.%d' % sys.version_info[:2])")
        $ver = if ($r.Output.Count -gt 0) { ("$($r.Output[0])").Trim() } else { "?" }
        if ($r.ExitCode -eq 0 -and $ver -eq "3.12") {
            Write-KeyVal "Python" "$py ($ver)" "Green"
            $script:Py312 = $py
        } else {
            Write-KeyVal "Python" "$py -> version $ver, 3.12 required" "Red"
            $fail = $true
        }
    } else {
        Write-KeyVal "Python" "Python 3.12 not found (required for the cp312 wheel)" "Red"
        $fail = $true
    }

    $driveLetter = (Split-Path -Qualifier $Root).TrimEnd(":")
    try {
        $free = (Get-PSDrive -Name $driveLetter -ErrorAction Stop).Free
    } catch {
        $free = 0
    }
    $freeGB = [math]::Round($free / 1GB, 1)
    if ($freeGB -ge $MinFreeGB) {
        Write-KeyVal "Disk" ("{0} GB free on {1}:" -f $freeGB, $driveLetter) "Green"
    } else {
        Write-KeyVal "Disk" ("only {0} GB free on {1}: ({2} GB recommended)" -f $freeGB, $driveLetter, $MinFreeGB) "Yellow"
    }

    $gpus = @()
    try {
        $gpus = @(Get-CimInstance Win32_VideoController -ErrorAction Stop |
            Where-Object { $_.Name -match "Intel|Arc" })
    } catch { }
    if ($gpus.Count -gt 0) {
        foreach ($g in $gpus) { Write-KeyVal "GPU" ("{0} (driver {1})" -f $g.Name, $g.DriverVersion) "Green" }
    } else {
        Write-KeyVal "GPU" "no Intel/Arc GPU detected" "Red"
        $fail = $true
    }

    $ramGB = 0
    try {
        $ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
    } catch { }
    if ($ramGB -gt 0) { Write-KeyVal "RAM" "$ramGB GB" "Green" }

    return (-not $fail)
}

# --------------------------------------------------------------- model state ---
function Get-RepoState {
    param([switch]$Quiet)

    $state = [pscustomobject]@{
        ApiOk   = $false
        Count   = 0
        Done    = 0
        Partial = 0
        Missing = 0
        Total   = [long]0
        Have    = [long]0
        Files   = @()
        Pending = @()
    }

    try {
        $uri = "https://huggingface.co/api/models/$RepoId`?blobs=true"
        $info = Invoke-RestMethod -Uri $uri -UseBasicParsing -TimeoutSec 60
        $state.ApiOk = $true
    } catch {
        if (-not $Quiet) { Write-Log "Hugging Face API unreachable: $($_.Exception.Message)" "WARN" }
        return $state
    }

    foreach ($s in $info.siblings) {
        $name = [string]$s.rfilename
        if ($name -eq ".gitattributes") { continue }

        $exp = [long]$s.size
        $localPath = Join-Path $Root ($name -replace "/", "\")
        $act = [long]0
        if (Test-Path -LiteralPath $localPath) {
            try { $act = (Get-Item -LiteralPath $localPath).Length } catch { $act = 0 }
        }

        $state.Count++
        $state.Total += $exp
        if ($act -ge $exp) {
            $state.Done++
            $state.Have += $exp
        } elseif ($act -gt 0) {
            $state.Partial++
            $state.Have += $act
            $state.Pending += [pscustomobject]@{ Name = $name; Expected = $exp; Actual = $act }
        } else {
            $state.Missing++
            $state.Pending += [pscustomobject]@{ Name = $name; Expected = $exp; Actual = 0 }
        }
    }
    return $state
}

function Show-RepoState {
    param($State)

    if (-not $State.ApiOk) {
        $present = Test-Path -LiteralPath $ModelXml
        Write-KeyVal "Model" ($(if ($present) { "main file present (state not verifiable offline)" } else { "NOT downloaded" })) `
            $(if ($present) { "Yellow" } else { "Red" })
        return
    }

    $pct = if ($State.Total -gt 0) { 100.0 * $State.Have / $State.Total } else { 0 }
    $color = if ($State.Missing -eq 0 -and $State.Partial -eq 0) { "Green" } elseif ($State.Have -gt 0) { "Yellow" } else { "Red" }

    Write-KeyVal "Repo" $RepoId
    Write-KeyVal "Folder" $Root
    Write-KeyVal "Files" ("{0} total - {1} complete, {2} partial, {3} missing" -f `
            $State.Count, $State.Done, $State.Partial, $State.Missing) $color
    Write-KeyVal "Data" ("{0} / {1}  ({2:N1}%)" -f (Format-Size $State.Have), (Format-Size $State.Total), $pct) $color
    if ($State.Have -lt $State.Total) {
        Write-KeyVal "Missing" (Format-Size ($State.Total - $State.Have)) "Yellow"
    }

    $shown = @($State.Pending | Sort-Object Expected -Descending | Select-Object -First 6)
    foreach ($p in $shown) {
        $detail = if ($p.Actual -gt 0) { "partial {0}/{1}" -f (Format-Size $p.Actual), (Format-Size $p.Expected) }
                  else { Format-Size $p.Expected }
        Write-Host ("    - {0}  [{1}]" -f $p.Name, $detail) -ForegroundColor DarkGray
    }
    if ($State.Pending.Count -gt $shown.Count) {
        Write-Host ("    ... and {0} more files" -f ($State.Pending.Count - $shown.Count)) -ForegroundColor DarkGray
    }
}

# ------------------------------------------------------------------- venv -----
function Ensure-Venv {
    if ($Force -and (Test-Path -LiteralPath $VenvDir)) {
        Write-Log "Removing existing venv (-Force)..." "WARN"
        Remove-Item -LiteralPath $VenvDir -Recurse -Force
    }

    if (-not (Test-Path -LiteralPath $VenvPy)) {
        Write-Log "Creating venv with Python 3.12 in $VenvDir ..."
        Invoke-Native $script:Py312 @("-m", "venv", $VenvDir)
        if ($script:LastExitCode -ne 0 -or -not (Test-Path -LiteralPath $VenvPy)) {
            throw "Failed to create the venv."
        }
        Write-Log "venv created (isolated: no system libraries modified)." "OK"
    } else {
        Write-Log "venv already present." "OK"
    }
}

function Ensure-Deps {
    $r = Invoke-Capture $VenvPy @($script:DepsProbePy)
    $missing = if ($r.ExitCode -eq 0 -and $r.Output.Count -gt 0) { ("$($r.Output[$r.Output.Count - 1])").Trim() } else { "" }

    if ($missing) {
        Write-Log "Missing or invalid packages: $missing"
        Write-Log "Installing Python dependencies in the venv (may take a few minutes)..."
        Invoke-Native $VenvPy @("-m", "pip", "install", "--upgrade", "pip", "--disable-pip-version-check", "--quiet")
        Invoke-Native $VenvPy @("-m", "pip", "install", "--disable-pip-version-check",
            "numpy<2.6.0", "tokenizers<1.0.0", "openvino-telemetry", "packaging", "pillow", "opencv-python-headless", "huggingface_hub")
        if ($script:LastExitCode -ne 0) { throw "Python dependency installation failed." }
        Write-Log "Dependencies installed in the venv." "OK"
    } else {
        Write-Log "Python dependencies already present in the venv." "OK"
    }
}

# --------------------------------------------------------------- download -----
function Invoke-Download {
    if ($SkipDownload) {
        Write-Log "Download skipped (-SkipDownload)." "WARN"
        return
    }

    $state = Get-RepoState -Quiet
    if ($state.ApiOk -and $state.Missing -eq 0 -and $state.Partial -eq 0) {
        Write-Log "Model already complete, no download needed." "OK"
        return
    }

    $env:HF_HUB_DISABLE_XET = "1"
    $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
    if ($HfToken) { $env:HF_TOKEN = $HfToken }

    $maxAttempts = 8
    $ok = $false
    for ($i = 1; $i -le $maxAttempts; $i++) {
        Write-Log ("Download / resume, attempt {0}/{1} ..." -f $i, $maxAttempts)
        Invoke-Native $VenvPy @($script:HfFetchPy, $RepoId, $Root, "4")
        if ($script:LastExitCode -eq 0) { $ok = $true; break }
        if ($i -lt $maxAttempts) {
            $wait = [Math]::Min(60, 5 * $i)
            Write-Log ("Download interrupted (exit {0}). Retrying in {1}s. Already downloaded files are reused." -f $script:LastExitCode, $wait) "WARN"
            Start-Sleep -Seconds $wait
        }
    }

    $state = Get-RepoState -Quiet
    if ($state.ApiOk) { Show-RepoState $state }

    if (-not $ok -or ($state.ApiOk -and ($state.Missing -gt 0 -or $state.Partial -gt 0))) {
        throw "Download incomplete. Run the script again: it will resume from where it stopped."
    }
    Write-Log "Download complete." "OK"
}

# ---------------------------------------------------------------- openvino ----
function Get-OvInfo {
    if (-not (Test-Path -LiteralPath $VenvPy)) { return $null }
    $r = Invoke-Capture $VenvPy @($script:OvInfoPy)
    if ($r.ExitCode -ne 0 -or $r.Output.Count -lt 2) { return $null }
    $ver = ("$($r.Output[0])").Trim()
    $dev = ("$($r.Output[1])").Trim()
    return [pscustomobject]@{
        Version = $ver
        Devices = @($dev -split ";" | Where-Object { $_ -ne "" })
    }
}

function Ensure-OpenVino {
    $srcMarker = $SrcMarker
    if (Test-Path -LiteralPath $srcMarker) {
        $ovSrc = Get-OvInfo
        if ($ovSrc) {
            if (-not $UseStockPlugin) {
                $markerInfo = $null
                try { $markerInfo = Get-Content -LiteralPath $srcMarker -Raw | ConvertFrom-Json } catch { }
                $srcDll = if (Test-Path -LiteralPath $PatchedPlugin) { $PatchedPlugin } else { $null }
                $dstDll = Join-Path $VenvDir "Lib\site-packages\openvino\libs\openvino_intel_gpu_plugin.dll"
                if ($srcDll) {
                    $srcSha = (Get-FileHash -LiteralPath $srcDll -Algorithm SHA256).Hash
                    if ($markerInfo -and $markerInfo.plugin_sha256 -and ($markerInfo.plugin_sha256 -ne $srcSha)) {
                        Write-Log ("WARNING: plugin in _openvino\patched ({0}...) differs from the marker one ({1}...)." -f $srcSha.Substring(0, 16), $markerInfo.plugin_sha256.Substring(0, 16)) "WARN"
                    }
                    $dstSha = if (Test-Path -LiteralPath $dstDll) { (Get-FileHash -LiteralPath $dstDll -Algorithm SHA256).Hash } else { "" }
                    if ($dstSha -ne $srcSha) {
                        Write-Log "Syncing the source-built build G GPU plugin into the venv..."
                        Copy-Item -LiteralPath $srcDll -Destination $dstDll -Force
                        Write-Log ("Build G GPU plugin synced (sha256 {0}...)." -f $srcSha.Substring(0, 16)) "OK"
                    } else {
                        Write-Log ("Build G GPU plugin matches (sha256 {0}...)." -f $dstSha.Substring(0, 16)) "OK"
                    }
                }
            } else {
                Write-Log "Using the GPU plugin bundled in the wheel (-UseStockPlugin): no copy." "WARN"
            }
            Write-Log ("OpenVINO from official source build: {0} (build G patch D+E+F+G)" -f $ovSrc.Version) "OK"
            return
        }
        Write-Log "Source build marker present but OpenVINO cannot be imported: falling back to the bundled wheel." "WARN"
    }

    if (-not $AllowBundledRuntime) {
        throw ("OpenVINO with the build G patch is not installed in {0} (missing {1}). Run scripts\build_openvino.ps1 -DataDir `"{0}`" first, or pass -AllowBundledRuntime to use the Hugging Face bundled runtime (not recommended)." -f $Root, $SrcMarker)
    }
    Write-Log "Build G runtime not installed: using the bundled runtime (-AllowBundledRuntime)." "WARN"

    $wheel = @(Get-Item -Path $WheelGlob -ErrorAction SilentlyContinue)
    if ($wheel.Count -eq 0) {
        throw "OpenVINO wheel not found in $Root\wheels\. Run the download again (-Action download)."
    }
    $wheelPath = $wheel[0].FullName

    $ov = Get-OvInfo
    if ($null -eq $ov) {
        Write-Log "OpenVINO not installed in the venv: installing $(Split-Path $wheelPath -Leaf)"
        Invoke-Native $VenvPy @("-m", "pip", "install", "--disable-pip-version-check", $wheelPath)
        if ($script:LastExitCode -ne 0) { throw "OpenVINO wheel installation failed." }
        $ov = Get-OvInfo
    } elseif ($ov.Version -notlike "$ExpectedOv*" -and $ov.Version -notlike "$ExpectedSrcPrefix*") {
        Write-Log ("OpenVINO version {0} differs from {1}: reinstalling the bundled wheel (avoids ABI crash)." -f $ov.Version, $ExpectedOv) "WARN"
        Invoke-Native $VenvPy @("-m", "pip", "install", "--force-reinstall", "--no-deps", "--disable-pip-version-check", $wheelPath)
        if ($script:LastExitCode -ne 0) { throw "OpenVINO wheel reinstallation failed." }
        $ov = Get-OvInfo
    }

    if ($null -eq $ov) { throw "OpenVINO cannot be imported after installation." }
    if ($ov.Version -notlike "$ExpectedOv*" -and $ov.Version -notlike "$ExpectedSrcPrefix*") {
        throw ("Unexpected OpenVINO version {0} (expected {1} or source build {2}*). The bundled wheel or source build is required." -f $ov.Version, $ExpectedOv, $ExpectedSrcPrefix)
    }
    Write-Log ("OpenVINO {0} OK" -f $ov.Version) "OK"

    if ($UseStockPlugin) {
        Write-Log "Using the original GPU plugin bundled in the wheel (-UseStockPlugin): no copy." "WARN"
        return
    }

    if (Test-Path -LiteralPath $PluginSrc) {
        $dst = Join-Path $VenvDir "Lib\site-packages\openvino\libs\openvino_intel_gpu_plugin.dll"
        $needCopy = $true
        if (Test-Path -LiteralPath $dst) {
            $h1 = (Get-FileHash -LiteralPath $PluginSrc -Algorithm SHA256).Hash
            $h2 = (Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash
            $needCopy = ($h1 -ne $h2)
        }
        if ($needCopy) {
            Write-Log "Syncing the patched GPU plugin (PR #39378) into the venv..."
            Copy-Item -LiteralPath $PluginSrc -Destination $dst -Force
            Write-Log "GPU plugin updated." "OK"
        } else {
            Write-Log "GPU plugin already up to date." "OK"
        }
    } else {
        Write-Log "plugin\openvino_intel_gpu_plugin.dll not found: using the wheel plugin." "WARN"
    }
}

function Test-Runtime {
    $ov = Get-OvInfo
    if ($null -eq $ov) { throw "OpenVINO runtime not working." }

    Write-KeyVal "OpenVINO" $ov.Version "Green"
    Write-KeyVal "Device" ($ov.Devices -join ", ") "Green"

    if ($ov.Devices -notcontains $Device) {
        $gpuDevs = @($ov.Devices | Where-Object { $_ -like "GPU*" })
        if ($gpuDevs.Count -gt 0) {
            if ($Device -eq "GPU.0" -and ($gpuDevs -contains "GPU")) {
                Write-Log "Device 'GPU.0' is exposed as 'GPU' on this machine: using 'GPU'." "OK"
                $script:Device = "GPU"
            } else {
                Write-Log ("Device '{0}' not available: using '{1}'." -f $Device, $gpuDevs[0]) "WARN"
                $script:Device = $gpuDevs[0]
            }
        } else {
            throw "No OpenVINO GPU device available. Check the Intel Arc drivers."
        }
    }

    if ($Vision -ne "off") {
        $gpuDevs = @($ov.Devices | Where-Object { $_ -like "GPU*" })
        if ($ov.Devices -contains $Vision) {
            # requested device is available as-is
        } elseif ($Vision -like "GPU*" -and $gpuDevs.Count -gt 0) {
            $mapped = if ($gpuDevs -contains "GPU") { "GPU" } elseif ($gpuDevs -contains "GPU.0") { "GPU.0" } else { $gpuDevs[0] }
            Write-Log ("Vision '{0}' is not exposed as such: using '{1}' (single GPU)." -f $Vision, $mapped) "OK"
            $script:Vision = $mapped
        } else {
            Write-Log ("Vision '{0}' not available on this machine: switching to 'off'." -f $Vision) "WARN"
            $script:Vision = "off"
        }
    }
    return $ov
}

# ------------------------------------------------------------------ server ----
function Test-PortFree {
    param([int]$P)
    $inUse = $false
    try {
        $conn = Get-NetTCPConnection -LocalPort $P -State Listen -ErrorAction Stop
        $inUse = ($null -ne $conn)
    } catch {
        try {
            $client = New-Object System.Net.Sockets.TcpClient
            $inUse = $client.ConnectAsync($HostAddr, $P).Wait(400)
            $client.Close()
        } catch { $inUse = $false }
    }
    return (-not $inUse)
}

function Ensure-ServerCompatPatch {
    # The GPU plugin on some machines exposes the device as "GPU" instead of
    # "GPU.0". The vision block must accept any GPU* name and map it to the
    # available GPU (on a single A770: GPU.1/GPU.0 -> GPU) instead of falling
    # back to the CPU. The repository copy of server\gemma4_server.py already
    # contains this patch; here we only verify it is present.
    if (-not (Test-Path -LiteralPath $ServerPy)) {
        throw "Server script not found: $ServerPy"
    }
    $txt = [System.IO.File]::ReadAllText($ServerPy)
    if ($txt.Contains("# gemma4-local-patch: gpu-name-alias-v2")) {
        Write-Log "GPU name compatibility patch (v2) present in server\gemma4_server.py." "OK"
        return
    }
    Write-Log "WARNING: server\gemma4_server.py does not contain the GPU name alias patch (v2)." "WARN"
}

function Ensure-OpsGuard {
    # Keep the upstream ops/*.py untouched when a JIT cache already exists:
    # cache_guard hashes every *.py in the ops folder, so any change would
    # invalidate the warm cache. Only install our cache_guard.py (with
    # plugin_guard) into a fresh runtime that has no cache yet.
    $repoGuard = Join-Path $RepoRoot "ops\cache_guard.py"
    if (-not (Test-Path -LiteralPath $repoGuard)) { return }
    $opsDir = Join-Path $Root "ops"
    if (-not (Test-Path -LiteralPath $opsDir)) { return }
    $dst = Join-Path $opsDir "cache_guard.py"
    $needCopy = $false
    if (-not (Test-Path -LiteralPath $dst)) {
        $needCopy = $true
    } else {
        $txt = [System.IO.File]::ReadAllText($dst)
        if (-not $txt.Contains("def plugin_guard")) { $needCopy = $true }
    }
    if (-not $needCopy) { return }
    $caches = @(Get-ChildItem -LiteralPath $Root -Directory -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "cache*" })
    if ($caches.Count -gt 0) {
        Write-Log "ops\cache_guard.py lacks plugin_guard but a JIT cache exists: leaving it untouched to keep the cache valid." "WARN"
        return
    }
    Copy-Item -LiteralPath $repoGuard -Destination $dst -Force
    Write-Log "Installed repository ops\cache_guard.py (with plugin_guard) in the runtime." "OK"
}

function Start-Server {
    if (-not (Test-Path -LiteralPath $VenvPy)) { throw "venv missing: run -Action setup first." }
    if (-not (Test-Path -LiteralPath $ModelXml)) { throw "Model missing: run -Action download first." }
    if (-not (Test-Path -LiteralPath $ServerPy)) { throw "Server script missing: $ServerPy" }

    if (-not (Test-PortFree -P $Port)) {
        throw "Port $Port is already in use. Close the other process or use -Port <number>."
    }

    Ensure-ServerCompatPatch
    Ensure-OpsGuard

    # Environment variables required by the Intel runtime (same as start_gemma4_server.bat)
    $env:PYTHONNOUSERSITE = "1"
    $env:PYTHONIOENCODING = "utf-8"
    $env:ZE_COMMAND_QUEUE_SYNCHRONIZATION_TYPE = "POLLING"
    $env:NEOReadDebugKeys = "1"
    $env:OverrideGpuAddressSpace = "48"

    $serverArgs = @(
        "-u", $ServerPy,
        "--model", $ModelXml,
        "--tokenizer", (Join-Path $Root "tokenizer.json"),
        "--ops", (Join-Path $Root "ops"),
        "--cache", $CacheDir,
        "--device", $script:Device,
        "--vision-device", $script:Vision,
        "--vision-tokens", "280",
        "--video-tokens", "70",
        "--host", $HostAddr,
        "--port", "$Port",
        "--ctx", "$Ctx",
        "--prefill-chunk", "128",
        "--think", "on"
    )

    if ($NoMtp) { $serverArgs += "--mtp=" } else { $serverArgs += @("--mtp=auto", "--mtp-k", "3") }
    if ($NoPld) { $serverArgs += @("--pld", "off") } else { $serverArgs += @("--pld", "auto", "--pld-k", "5", "--pld-ngram", "5", "--pld-min-ngram", "5") }
    $serverArgs += "--log"

    Write-Host ""
    Write-Host ("=" * 74) -ForegroundColor DarkGray
    Write-Log ("Server: http://{0}:{1}" -f $HostAddr, $Port) "OK"
    Write-KeyVal "Model" "gemma-4-26b-a4b-ternary-ov"
    Write-KeyVal "Device" ("{0}  |  vision: {1}" -f $script:Device, $script:Vision)
    Write-KeyVal "Context" ($(if ($Ctx -eq 0) { "0 = auto (262144 / 256k)" } else { "$Ctx" }))
    Write-KeyVal "Speculation" ("MTP={0}  PLD={1}" -f (-not $NoMtp), (-not $NoPld))
    Write-Host ("=" * 74) -ForegroundColor DarkGray
    Write-Host ""
    Write-Host "  First start (empty cache): JIT compilation ~4-17 minutes depending on CPU." -ForegroundColor Yellow
    Write-Host "  Subsequent starts (warm cache): ~25-60 seconds." -ForegroundColor DarkGray
    Write-Host "  If the GPU plugin changes, the cache is reset automatically (slow first start)." -ForegroundColor DarkGray
    Write-Host "  Ctrl+C to stop the server." -ForegroundColor DarkGray
    Write-Host ""

    Push-Location $Root
    try {
        Invoke-Native $VenvPy $serverArgs
    } finally {
        Pop-Location
        Write-Host ""
        Write-Log "Server stopped." "WARN"
    }
}

function Invoke-TestRequest {
    $uri = "http://{0}:{1}/v1/chat/completions" -f $HostAddr, $Port
    Write-Log "Sending test request to $uri ..."

    $body = @{
        model       = "gemma-4-26b-a4b-ternary-ov"
        messages    = @(@{ role = "user"; content = "Write an iterative binary search in Python and explain its complexity in two lines." })
        max_tokens  = 1024
        temperature = 0.0
        think       = $true
    } | ConvertTo-Json -Depth 6

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $resp = Invoke-RestMethod -Uri $uri -Method Post -ContentType "application/json" `
            -Body $body -TimeoutSec 900
    } catch {
        throw "Request failed: $($_.Exception.Message)"
    }
    $sw.Stop()

    $msg = $resp.choices[0].message
    $usage = $resp.usage
    $elapsed = $sw.Elapsed.TotalSeconds
    $tok = if ($usage -and $usage.completion_tokens) { [int]$usage.completion_tokens } else { 0 }

    Write-Host ""
    if ($msg.reasoning_content) {
        Write-Host "--- reasoning ---" -ForegroundColor DarkGray
        Write-Host $msg.reasoning_content -ForegroundColor DarkGray
    }
    Write-Host "--- answer ---" -ForegroundColor Cyan
    Write-Host $msg.content
    Write-Host ""
    if ($tok -gt 0) {
        Write-KeyVal "Token" ("{0} in {1:N2}s -> {2:N2} tok/s" -f $tok, $elapsed, ($tok / $elapsed)) "Green"
    } else {
        Write-KeyVal "Time" ("{0:N2}s" -f $elapsed) "Green"
    }
}

# -------------------------------------------------------------------- main ----
Write-Host ""
Write-Host "  Gemma 4 26B-A4B BITCOS Ternary - OpenVINO - Intel Arc A770" -ForegroundColor Magenta
Write-Host "  $RepoId" -ForegroundColor DarkGray
Write-Host "  Data: $Root" -ForegroundColor DarkGray
Write-Host "  Log: $script:LogFile" -ForegroundColor DarkGray

Initialize-Helpers

if ($Action -eq "reset-cache") {
    $cacheDirs = @(Get-ChildItem -LiteralPath $Root -Directory -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "cache*" -and $_.Name -match '^cache(_[A-Za-z0-9]+)*$' })
    if ($cacheDirs.Count -gt 0) {
        foreach ($cd in $cacheDirs) {
            Write-Log ("Removing JIT kernel cache in {0} ..." -f $cd.FullName) "WARN"
            Remove-Item -LiteralPath $cd.FullName -Recurse -Force
        }
        Write-Log ("Cache removed ({0} folders: {1}). The next start will recompile the kernels (~4-17 min)." -f $cacheDirs.Count, (($cacheDirs | ForEach-Object { $_.Name }) -join ", ")) "OK"
        Write-Log "Note: the cache is reset automatically anyway when the GPU plugin changes (_openvino\patched)." "INFO"
    } else {
        Write-Log "No cache to remove." "OK"
    }
    exit 0
}

if ($Action -eq "test") {
    Invoke-TestRequest
    exit 0
}

if ($Action -eq "status") {
    Write-Step "Status"
    $state = Get-RepoState
    Show-RepoState $state
    Write-KeyVal "venv" ($(if (Test-Path -LiteralPath $VenvPy) { "present" } else { "missing" })) `
        $(if (Test-Path -LiteralPath $VenvPy) { "Green" } else { "Yellow" })
    $ov = Get-OvInfo
    if ($ov) {
        $ovColor = if ($ov.Version -like "$ExpectedOv*" -or $ov.Version -like "$ExpectedSrcPrefix*" -or (Test-Path -LiteralPath $SrcMarker)) { "Green" } else { "Yellow" }
        Write-KeyVal "OpenVINO" $ov.Version $ovColor
        Write-KeyVal "Device" ($ov.Devices -join ", ") "White"
    } elseif (Test-Path -LiteralPath $VenvPy) {
        Write-KeyVal "OpenVINO" "not installed" "Yellow"
    }
    Write-KeyVal "Cache JIT" ($(if (Test-Path -LiteralPath $CacheDir) { "present" } else { "missing (slow first start)" })) "White"
    Write-Host ""
    exit 0
}

if ($Action -eq "start") {
    Write-Step "Starting server"
    Start-Server
    exit 0
}

# --- auto / setup / download actions -----------------------------------------
Write-Step "Checking prerequisites"
if (-not (Test-Preflight)) {
    throw "Prerequisites not met: fix the items above and run again."
}

Write-Step "Model state"
$state = Get-RepoState
Show-RepoState $state

if ($Action -eq "auto" -and $state.ApiOk -and $state.Missing -eq 0 -and $state.Partial -eq 0 `
        -and (Test-Path -LiteralPath $VenvPy) -and (Test-Path -LiteralPath $ModelXml)) {
    $ovNow = Get-OvInfo
    $ovNowMarker = Test-Path -LiteralPath $SrcMarker
    if ($ovNow -and ($ovNow.Version -like "$ExpectedOv*" -or $ovNow.Version -like "$ExpectedSrcPrefix*" -or $ovNowMarker)) {
        Write-Log "Everything is ready: skipping setup and starting the server directly." "OK"
        Write-Step "Starting server"
        Start-Server
        exit 0
    }
}

Write-Step "Python environment"
Ensure-Venv
Ensure-Deps

Write-Step "Model download"
Invoke-Download

if ($Action -eq "download") {
    Write-Log "Download complete. Run again with -Action auto (or setup) to prepare the runtime." "OK"
    exit 0
}

Write-Step "OpenVINO runtime"
Ensure-OpenVino
Ensure-OpsGuard

Write-Step "Runtime check"
$ov = Test-Runtime

if ($Action -eq "setup" -or $SkipStart) {
    Write-Log "Setup complete. Start with: .\gemma4.ps1 -Action start" "OK"
    exit 0
}

Write-Step "Starting server"
Start-Server
