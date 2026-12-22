#Requires -Version 5.1
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 gemma4-26b-bitcos-arc770 contributors
<#
.SYNOPSIS
    Build official OpenVINO 2026.4.1 from source (commit 1303842a6eb) + build G patch,
    or use the official wheel when the patch is already included upstream.

.DESCRIPTION
    Builds an OpenVINO wheel from the official openvinotoolkit/openvino source at
    commit 1303842a6eb96bdc24ae6f308f6576849a5accff (version 2026.4.1, the same
    build-63022 the Gemma 4 26B BITCOS model is tuned for), applying locally the
    consolidated "build G" patch (build D + E + F + G, 12 files: custom-op output
    shape rule from cache, u2 GEMV multi-row 2..4 for speculative verify/MTP,
    in-place state F/G, no host wait on in-order queues E). Without build G the
    model crashes on a warm cache or produces wrong output.
    No third-party prebuilt DLLs: the GPU plugin is compiled from official source
    (or comes from the official OpenVINO wheel when the patch is upstream).

    Resumable: every phase is skipped when its result already exists and is
    up to date.

.PARAMETER Action
    auto (default) = source, configure, build, install
    status         = show the build state
    check          = check whether an official OpenVINO version already includes the patch
    source         = clone / update submodules only
    configure      = CMake configure only
    build          = build only
    install        = install the already built wheel into the venv

.PARAMETER Mode
    auto (default) = use the official wheel if the patch is already upstream,
                     otherwise build from source
    source         = always build from source
    prebuilt       = official wheel only (error if the patch is not included,
                     unless -Force)

.PARAMETER OvRef
    OpenVINO tag/ref to check or install (default: latest GitHub release).

.PARAMETER DataDir
    Runtime data folder. Default: <repo>\runtime. Holds venv, _openvino, logs.
    May be absolute (for example D:\gemma4 to reuse an existing installation)
    or relative to the repo root.

.PARAMETER Jobs
    Build parallelism (default 12).

.PARAMETER Force
    Redo the requested phase from scratch (e.g. delete the build dir with
    -Action configure). With -Mode prebuilt accept a wheel without the patch
    (not recommended).

.EXAMPLE
    .\build_openvino.ps1
.EXAMPLE
    .\build_openvino.ps1 -Action status
.EXAMPLE
    .\build_openvino.ps1 -Action check
.EXAMPLE
    .\build_openvino.ps1 -Action status -DataDir D:\gemma4
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "status", "check", "source", "configure", "build", "install")]
    [string]$Action = "auto",

    [ValidateSet("auto", "source", "prebuilt")]
    [string]$Mode = "auto",

    [string]$OvRef = "",

    [string]$DataDir = "",

    [int]$Jobs = 12,
    [switch]$Force,

    [Alias("h")]
    [switch]$Help
)

if ($Help) {
    Get-Help $PSCommandPath -Detailed
    exit 0
}

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }

# ---------------------------------------------------------------- constants ---
$RepoRoot   = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
if (-not $DataDir) {
    $DataDir = Join-Path $RepoRoot "runtime"
} elseif (-not [System.IO.Path]::IsPathRooted($DataDir)) {
    $DataDir = Join-Path $RepoRoot $DataDir
}
if (Test-Path -LiteralPath $DataDir) { $DataDir = (Resolve-Path -LiteralPath $DataDir).Path }
$Root       = $DataDir

$OvHome     = Join-Path $Root "_openvino"
$SrcDir     = Join-Path $OvHome "src"
$BuildDir   = Join-Path $OvHome "build"
$Marker     = Join-Path $OvHome "installed.json"
$LogDir     = Join-Path $Root "logs"
$VenvDir    = Join-Path $Root "venv"
$VenvPy     = Join-Path $VenvDir "Scripts\python.exe"
$RepoUrl    = "https://github.com/openvinotoolkit/openvino.git"
$SetVarsBat = "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
$TargetCommit = "1303842a6eb96bdc24ae6f308f6576849a5accff"
$TargetLabel  = "2026.4.1 (commit 1303842a6eb + build G patch D+E+F+G)"
$PatchFile    = Join-Path $RepoRoot "patches\openvino_2026.4.1_buildG.patch"
if (-not (Test-Path -LiteralPath $PatchFile)) {
    $PatchFile = Join-Path $Root "_setup\openvino_2026.4.1_buildG.patch"
}
$TbbHelper    = Join-Path $RepoRoot "tools\patch_wheel_tbb.py"
if (-not (Test-Path -LiteralPath $TbbHelper)) {
    $TbbHelper = Join-Path $Root "_setup\patch_wheel_tbb.py"
}
$PatchedPlugin = Join-Path $OvHome "patched\openvino_intel_gpu_plugin.dll"
$MinFreeGB    = 45
$OgReleaseApi = "https://api.github.com/repos/openvinotoolkit/openvino/releases/latest"
$OgRawBase    = "https://raw.githubusercontent.com/openvinotoolkit/openvino"

# Build G patch markers: every entry is a file touched by the patch and a string
# that only appears after the patch. They are used both to verify the local
# source tree and to detect whether an official OpenVINO version already
# includes the patch (in that case the official wheel can be used without
# compiling).
$PatchMarkers = @(
    @{ Path = "src/plugins/intel_gpu/include/intel_gpu/primitives/custom_gpu_primitive.hpp"; Marker = "output_static_dims" },
    @{ Path = "src/plugins/intel_gpu/src/graph/fully_connected.cpp";                          Marker = "u2 && batch_size <= 4" },
    @{ Path = "src/plugins/intel_gpu/src/graph/graph_optimizer/prepare_buffer_fusing.cpp";    Marker = "is_type<assign>()" },
    @{ Path = "src/plugins/intel_gpu/src/graph/impls/cpu/assign.cpp";                        Marker = "is_the_same_buffer" },
    @{ Path = "src/plugins/intel_gpu/src/graph/impls/cpu/read_value.cpp";                    Marker = "has_other && !has_kv" },
    @{ Path = "src/plugins/intel_gpu/src/graph/include/custom_gpu_primitive_inst.h";         Marker = "output_shape_src" },
    @{ Path = "src/plugins/intel_gpu/src/graph/primitive_inst.cpp";                          Marker = "data_types::u2 && batch_size > 4" },
    @{ Path = "src/plugins/intel_gpu/src/kernel_selector/cl_kernels/fully_connected_gpu_gemv.cl"; Marker = "GEMV_M" },
    @{ Path = "src/plugins/intel_gpu/src/kernel_selector/kernels/fully_connected/fully_connected_kernel_gemv.cpp"; Marker = "gemv_u2_max_rows" },
    @{ Path = "src/plugins/intel_gpu/src/kernel_selector/kernels/fully_connected/fully_connected_kernel_selector.cpp"; Marker = "GetNaiveBestKernel(params, KernelType::FULLY_CONNECTED)" },
    @{ Path = "src/plugins/intel_gpu/src/plugin/ops/custom.cpp";                            Marker = "outStaticDims" }
)

New-Item -ItemType Directory -Force -Path $Root, $OvHome, $LogDir | Out-Null
$script:LogFile = Join-Path $LogDir ("openvino-build-{0}.log" -f (Get-Date -Format "yyyyMMdd"))
$script:StepNo = 0
$script:LastExitCode = 0

# ------------------------------------------------------------------ output ----
function Write-Log {
    param([string]$Message, [ValidateSet("INFO", "OK", "WARN", "ERR")][string]$Level = "INFO")
    $color = switch ($Level) { "OK" { "Green" } "WARN" { "Yellow" } "ERR" { "Red" } default { "Gray" } }
    Write-Host $Message -ForegroundColor $color
    try {
        Add-Content -LiteralPath $script:LogFile -Encoding UTF8 `
            -Value ("[{0}] {1,-4} {2}" -f (Get-Date -Format "HH:mm:ss"), $Level, $Message)
    } catch { }
}

function Write-Step {
    param([string]$Title)
    $script:StepNo++
    Write-Host ""
    Write-Host ("[{0}] {1}" -f $script:StepNo, $Title) -ForegroundColor Cyan
    try {
        Add-Content -LiteralPath $script:LogFile -Encoding UTF8 -Value ("`n=== [{0}] {1}" -f $script:StepNo, $Title)
    } catch { }
}

function Write-KeyVal {
    param([string]$Key, [string]$Value, [string]$Color = "White")
    Write-Host ("  {0,-12}: " -f $Key) -NoNewline -ForegroundColor DarkGray
    Write-Host $Value -ForegroundColor $Color
}

# ------------------------------------------------------- native execution -----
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

function Invoke-InOneApi {
    param([string]$Name, [string[]]$Lines)
    $bat = Join-Path $OvHome ("step_{0}.bat" -f $Name)
    $content = @(
        "@echo off",
        "call `"$SetVarsBat`" intel64 >nul",
        "if errorlevel 1 exit /b 1"
    ) + $Lines
    [System.IO.File]::WriteAllLines($bat, $content, (New-Object System.Text.ASCIIEncoding))
    Invoke-Native "cmd.exe" @("/c", $bat)
}

# ---------------------------------------------------------------- state -------
function Get-SourceCommit {
    if (-not (Test-Path -LiteralPath (Join-Path $SrcDir ".git"))) { return $null }
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try {
        $sha = & git -C $SrcDir rev-parse --short HEAD 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        $full = & git -C $SrcDir rev-parse HEAD 2>$null
        $dt = & git -C $SrcDir log -1 --format=%ci 2>$null
        return [pscustomobject]@{ Sha = ("$sha").Trim(); Full = ("$full").Trim(); Date = ("$dt").Trim() }
    } catch { return $null } finally { $ErrorActionPreference = $old }
}

function Test-FixApplied {
    $missing = @(Test-PatchMarkers -LocalDir $SrcDir)
    return ($missing.Count -eq 0)
}

# Check the patch markers on a local source tree or on a remote ref.
# Remote mode stops at the first missing marker (fast probe).
function Test-PatchMarkers {
    param(
        [string]$LocalDir = "",
        [string]$Ref = ""
    )
    $missing = @()
    foreach ($m in $PatchMarkers) {
        if ($Ref) {
            $url = "{0}/{1}/{2}" -f $OgRawBase, $Ref, $m.Path
            try {
                $t = (Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 20).Content
            } catch {
                $missing += ("{0} (fetch failed: {1})" -f $m.Path, $_.Exception.Message)
                return $missing
            }
            if ($t -notmatch [regex]::Escape($m.Marker)) {
                $missing += $m.Path
                return $missing
            }
        } else {
            $p = Join-Path $LocalDir ($m.Path -replace "/", "\")
            if (-not (Test-Path -LiteralPath $p)) { $missing += $m.Path; continue }
            if (-not (Select-String -LiteralPath $p -SimpleMatch -Pattern $m.Marker -Quiet -ErrorAction SilentlyContinue)) {
                $missing += $m.Path
            }
        }
    }
    return $missing
}

function Get-LatestOvReleaseTag {
    try {
        $r = Invoke-RestMethod -Uri $OgReleaseApi -TimeoutSec 20 `
            -Headers @{ "User-Agent" = "gemma4-build-script"; "Accept" = "application/vnd.github+json" }
        return [string]$r.tag_name
    } catch {
        return $null
    }
}

function Get-UpstreamPatchState {
    param([string]$Ref)
    $missing = @(Test-PatchMarkers -Ref $Ref)
    return [pscustomobject]@{
        Ref      = $Ref
        Complete = ($missing.Count -eq 0)
        Missing  = @($missing)
    }
}

function Show-UpstreamCheck {
    param([string]$Ref = "")
    Write-Step "Check whether official OpenVINO already includes the build G patch"
    $targets = @()
    $latest = Get-LatestOvReleaseTag
    if ($latest) { $targets += $latest } else { Write-Log "Latest release not readable (network/GitHub API)." "WARN" }
    $targets += "master"
    if ($Ref) { $targets = @($Ref) + $targets }
    $targets = @($targets | Select-Object -Unique)

    $complete = $null
    foreach ($r in $targets) {
        $st = Get-UpstreamPatchState -Ref $r
        if ($st.Complete) {
            Write-KeyVal $r "build G patch ALREADY INCLUDED" "Green"
            if (-not $complete) { $complete = $r }
        } else {
            Write-KeyVal $r ("patch incomplete: missing {0} (and possibly others)" -f $st.Missing[0]) "Yellow"
        }
    }
    if ($complete) {
        Write-Log ("Use the official wheel: .\build_openvino.ps1 -Mode prebuilt -OvRef {0}" -f $complete) "OK"
    } else {
        Write-Log "No official ref includes the whole patch: source build required (default)." "WARN"
    }
}

function Get-BuiltPlugin {
    $p = Join-Path $SrcDir "bin\intel64\Release\openvino_intel_gpu_plugin.dll"
    if (Test-Path -LiteralPath $p) { return (Get-Item -LiteralPath $p) }
    return $null
}

function Test-WheelCurrent {
    param($Wheel)
    $plugin = Get-BuiltPlugin
    if (-not $Wheel -or -not $plugin) { return $false }
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem -ErrorAction SilentlyContinue
        $zip = [System.IO.Compression.ZipFile]::OpenRead($Wheel.FullName)
        try {
            $entry = $zip.Entries | Where-Object { $_.FullName -eq "openvino/libs/openvino_intel_gpu_plugin.dll" } | Select-Object -First 1
            if (-not $entry) { return $false }
            $sha = [System.Security.Cryptography.SHA256]::Create()
            $stream = $entry.Open()
            try { $h = ([BitConverter]::ToString($sha.ComputeHash($stream))).Replace("-", "") }
            finally { $stream.Close(); $sha.Dispose() }
        } finally { $zip.Dispose() }
        $ph = (Get-FileHash -LiteralPath $plugin.FullName -Algorithm SHA256).Hash
        return ($h -eq $ph)
    } catch { return $false }
}

function Get-BuiltWheel {
    $dir = Join-Path $BuildDir "wheels"
    if (-not (Test-Path -LiteralPath $dir)) { return $null }
    $w = @(Get-ChildItem -Path $dir -Filter "openvino-*.whl" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending)
    if ($w.Count -eq 0) { return $null }
    return $w[0]
}

function Get-TbbRuntimeDirs {
    $dirs = New-Object System.Collections.Generic.List[string]
    $bp = @(Get-ChildItem -Path $SrcDir -Directory -Filter "build_python*" -ErrorAction SilentlyContinue)
    foreach ($b in $bp) {
        $rt = Join-Path $b.FullName "libs.tbb\runtime\3rdparty"
        if (Test-Path -LiteralPath $rt) {
            foreach ($v in @(Get-ChildItem -LiteralPath $rt -Directory -ErrorAction SilentlyContinue)) {
                $bin = Join-Path $v.FullName "bin"
                if (Test-Path -LiteralPath $bin) { $dirs.Add($bin) }
            }
        }
    }
    $rel = Join-Path $SrcDir "bin\intel64\Release"
    if (Test-Path -LiteralPath $rel) { $dirs.Add($rel) }
    return $dirs.ToArray()
}

function Find-TbbDll {
    param([string]$Name, [string[]]$Dirs)
    foreach ($d in $Dirs) {
        $p = Join-Path $d $Name
        if (Test-Path -LiteralPath $p) { return $p }
    }
    $hit = Get-ChildItem -Path $SrcDir -Recurse -Filter $Name -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Length -gt 0 } | Select-Object -First 1
    if ($hit) { return $hit.FullName }
    return $null
}

function Add-TbbRuntimeToWheel {
    param($Wheel)
    if (-not $Wheel) { return $Wheel }
    $patchPy = $TbbHelper
    if (-not (Test-Path -LiteralPath $patchPy)) { throw "Helper missing: $patchPy" }
    $dirs = @(Get-TbbRuntimeDirs)
    $foundDirs = New-Object System.Collections.Generic.List[string]
    foreach ($n in @("tbb12.dll", "tbbbind_2_5.dll", "tbbmalloc.dll", "tbbmalloc_proxy.dll")) {
        $p = Find-TbbDll -Name $n -Dirs $dirs
        if ($p) {
            $dn = Split-Path -Parent $p
            if (-not $foundDirs.Contains($dn)) { $foundDirs.Add($dn) }
        }
    }
    $argList = @($patchPy, $Wheel.FullName) + $foundDirs.ToArray()
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try {
        $out = @(& $VenvPy @argList 2>&1)
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $old }
    foreach ($l in $out) { Write-Log ("  TBB wheel: {0}" -f "$l") }
    if ($code -ne 0) { throw "Adding TBB runtime DLLs to the wheel failed (exit $code)." }
    return (Get-Item -LiteralPath $Wheel.FullName)
}

function Get-OvInstalled {
    if (-not (Test-Path -LiteralPath $VenvPy)) { return $null }
    $code = Join-Path $OvHome "ov_check.py"
    Set-Content -LiteralPath $code -Encoding UTF8 -Value @'
import sys, traceback
try:
    import openvino as ov
    devices = ';'.join(ov.Core().available_devices)
    print('VERSION=' + ov.__version__)
    print('DEVICES=' + devices)
except BaseException:
    traceback.print_exc()
    sys.exit(1)
'@
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $lines = @()
    try {
        $lines = @(& $VenvPy $code 2>$null)
        $exit = $LASTEXITCODE
    } catch {
        Write-Log ("OpenVINO import failed: {0}" -f $_.Exception.Message) "ERR"
        return $null
    } finally { $ErrorActionPreference = $old }
    $ver = $null; $dev = $null
    foreach ($l in $lines) {
        $s = "$l".Trim()
        if ($s.StartsWith("VERSION=")) { $ver = $s.Substring(8) }
        elseif ($s.StartsWith("DEVICES=")) { $dev = $s.Substring(8) }
    }
    if ($exit -ne 0 -or -not $ver -or -not $dev) {
        Write-Log ("OpenVINO import in the venv failed (exit {0}): {1}" -f $exit, (($lines | Select-Object -Last 6) -join " | ")) "ERR"
        return $null
    }
    return [pscustomobject]@{ Version = $ver; Devices = $dev }
}

function Show-Status {
    Write-Step "OpenVINO build state"
    $commit = Get-SourceCommit
    if ($commit) {
        $atTarget = ($commit.Full -eq $TargetCommit)
        Write-KeyVal "Source" ("present, commit {0} ({1})" -f $commit.Sha, $commit.Date) $(if ($atTarget) { "Green" } else { "Yellow" })
        Write-KeyVal "Target" ("{0} {1}" -f $TargetLabel, $(if ($atTarget) { "OK" } else { "DIFFERENT: need $($TargetCommit.Substring(0,11))" })) $(if ($atTarget) { "Green" } else { "Red" })
        $hasFix = Test-FixApplied
        Write-KeyVal "Build G patch" ($(if ($hasFix) { "PRESENT in the source (D+E+F+G)" } else { "missing" })) `
            $(if ($hasFix) { "Green" } else { "Red" })
    } else {
        Write-KeyVal "Source" "not downloaded" "Yellow"
    }

    $cache = Join-Path $BuildDir "CMakeCache.txt"
    Write-KeyVal "Configured" ($(if (Test-Path -LiteralPath $cache) { "yes ($BuildDir)" } else { "no" })) `
        $(if (Test-Path -LiteralPath $cache) { "Green" } else { "Yellow" })

    $whl = Get-BuiltWheel
    if ($whl) {
        Write-KeyVal "Wheel" ("{0} ({1:N1} MB, {2})" -f $whl.Name, ($whl.Length / 1MB), $whl.LastWriteTime.ToString("dd/MM HH:mm")) "Green"
        $whlCur = Test-WheelCurrent $whl
        Write-KeyVal "Wheel plugin" ($(if ($whlCur) { "build G matches the compiled plugin" } else { "NOT matching (run -Action build)" })) `
            $(if ($whlCur) { "Green" } else { "Yellow" })
    } else {
        Write-KeyVal "Wheel" "not built yet" "Yellow"
    }

    $plugin = Get-BuiltPlugin
    if ($plugin) {
        $ph = (Get-FileHash -LiteralPath $plugin.FullName -Algorithm SHA256).Hash
        Write-KeyVal "GPU plugin" ("compiled {0:N1} MB  sha256 {1}..." -f ($plugin.Length / 1MB), $ph.Substring(0, 16)) "Green"
    } else {
        Write-KeyVal "GPU plugin" "not compiled" "Yellow"
    }

    $ov = Get-OvInstalled
    if ($ov) { Write-KeyVal "Installed" ("{0}  [{1}]" -f $ov.Version, $ov.Devices) "White" }
    else { Write-KeyVal "Installed" "openvino not importable in the venv" "Yellow" }

    if (Test-Path -LiteralPath $Marker) {
        $m = Get-Content -LiteralPath $Marker -Raw | ConvertFrom-Json
        $isPrebuilt = ($m.PSObject.Properties.Name -contains "mode") -and ($m.mode -eq "prebuilt")
        if ($isPrebuilt) {
            Write-KeyVal "Marker" ("official wheel installed: {0} (ref {1}, patch upstream)" -f $m.wheel, $m.ref) "Green"
        } else {
            Write-KeyVal "Marker" ("source build installed: {0}" -f $m.wheel) "Green"
        }
    }
}

# ---------------------------------------------------------------- phases ------
function Ensure-Source {
    $isRepo = Test-Path -LiteralPath (Join-Path $SrcDir ".git")
    $isComplete = $isRepo -and (Test-Path -LiteralPath (Join-Path $SrcDir "CMakeLists.txt"))

    if ($Force -and (Test-Path -LiteralPath $SrcDir)) {
        Write-Log "Removing existing source (-Force)..." "WARN"
        Remove-Item -LiteralPath $SrcDir -Recurse -Force
        $isComplete = $false
    }

    if (-not $isComplete) {
        if (Test-Path -LiteralPath $SrcDir) {
            Write-Log "Previous source incomplete: removing and restarting." "WARN"
            Remove-Item -LiteralPath $SrcDir -Recurse -Force
        }
        Write-Log ("Fetching official OpenVINO commit {0} (2026.4.1)..." -f $TargetCommit)
        Write-Log "May take several minutes and ~1-2 GB of download."
        Invoke-Native "git" @("init", $SrcDir)
        if ($script:LastExitCode -ne 0) { throw "git init failed in $SrcDir" }
        Invoke-Native "git" @("-C", $SrcDir, "remote", "add", "origin", $RepoUrl)
        Invoke-Native "git" @("-C", $SrcDir, "fetch", "--depth", "1", "origin", $TargetCommit)
        if ($script:LastExitCode -ne 0) {
            Write-Log "Commit fetch failed. Run the script again to resume." "WARN"
        } else {
            Invoke-Native "git" @("-C", $SrcDir, "checkout", "--detach", "--force", "FETCH_HEAD")
            if ($script:LastExitCode -ne 0) { throw "Checkout of commit $TargetCommit failed." }
        }
    }

    if (-not (Test-Path -LiteralPath (Join-Path $SrcDir "CMakeLists.txt"))) {
        throw "OpenVINO source not available in $SrcDir. Run the script again."
    }

    $commit = Get-SourceCommit
    if ($commit.Full -ne $TargetCommit) {
        Write-Log ("Source at commit {0}, need {1}: fetch/checkout of the target commit..." -f $commit.Sha, $TargetCommit.Substring(0, 11)) "WARN"
        Invoke-Native "git" @("-C", $SrcDir, "fetch", "--depth", "1", "origin", $TargetCommit)
        if ($script:LastExitCode -ne 0) { throw "Fetch of commit $TargetCommit failed." }
        Invoke-Native "git" @("-C", $SrcDir, "checkout", "--detach", "--force", "FETCH_HEAD")
        if ($script:LastExitCode -ne 0) { throw "Checkout of commit $TargetCommit failed." }
    }

    Write-Log "Updating/resuming submodules..."
    Invoke-Native "git" @("-C", $SrcDir, "submodule", "sync", "--recursive")
    Invoke-Native "git" @("-C", $SrcDir, "submodule", "update", "--init", "--recursive", "--depth", "1")
    if ($script:LastExitCode -ne 0) {
        Write-Log "Shallow submodules failed, retrying without --depth..." "WARN"
        Invoke-Native "git" @("-C", $SrcDir, "submodule", "update", "--init", "--recursive")
    }
    if ($script:LastExitCode -ne 0) {
        throw "Submodules incomplete. Run the script again to resume."
    }

    if (-not (Test-FixApplied)) {
        if (-not (Test-Path -LiteralPath $PatchFile)) { throw "Build G patch missing: $PatchFile" }
        Write-Log "Applying build G patch (D+E+F+G: custom-op cache shape rule, u2 GEMV 2-4 rows, in-place state, in-order queue)..."
        Invoke-Native "git" @("-C", $SrcDir, "apply", "--check", "--whitespace=nowarn", $PatchFile)
        if ($script:LastExitCode -ne 0) {
            Write-Log "Build G patch not directly applicable: restoring tracked source files and retrying." "WARN"
            Invoke-Native "git" @("-C", $SrcDir, "checkout", "--", ".")
            Invoke-Native "git" @("-C", $SrcDir, "apply", "--check", "--whitespace=nowarn", $PatchFile)
        }
        if ($script:LastExitCode -eq 0) {
            Invoke-Native "git" @("-C", $SrcDir, "apply", "--whitespace=nowarn", $PatchFile)
        } else {
            Write-Log "git apply --check failed, retrying with --ignore-whitespace..." "WARN"
            Invoke-Native "git" @("-C", $SrcDir, "apply", "--ignore-whitespace", "--whitespace=nowarn", $PatchFile)
        }
        if ($script:LastExitCode -ne 0) {
            Write-Log "Applying the build G patch failed." "ERR"
        }
    }

    if (-not (Test-FixApplied)) {
        throw "Build G patch not present in $SrcDir after applying."
    }

    Write-Log "Build G patch check in the source: PRESENT." "OK"

    $commit = Get-SourceCommit
    Write-Log ("Source ready: commit {0} ({1})" -f $commit.Sha, $commit.Date) "OK"
}

function Invoke-Configure {
    if (-not (Test-Path -LiteralPath $VenvPy)) {
        throw "venv missing in $Root\venv. Run .\scripts\gemma4.ps1 -Action setup first (or create the venv)."
    }
    if ($Force -and (Test-Path -LiteralPath $BuildDir)) {
        Write-Log "Removing existing build dir (-Force)..." "WARN"
        Remove-Item -LiteralPath $BuildDir -Recurse -Force
    }
    if (Test-Path -LiteralPath (Join-Path $BuildDir "CMakeCache.txt")) {
        Write-Log "CMake configuration already present: skipping (use -Action configure -Force to redo)." "OK"
        return
    }

    $req = Join-Path $SrcDir "src\bindings\python\wheel\requirements-dev.txt"
    if (Test-Path -LiteralPath $req) {
        Write-Log "Installing Python wheel build requirements in the venv..."
        Invoke-Native $VenvPy @("-m", "pip", "install", "--disable-pip-version-check", "-r", $req)
        if ($script:LastExitCode -ne 0) { throw "Installing requirements-dev.txt failed." }
    }

    $pyFwd = ($VenvPy -replace "\\", "/")
    Write-Log "Configuring CMake (Visual Studio 17 2022 generator, x64)..."
    $lines = @(
        'cmake -S "' + $SrcDir + '" -B "' + $BuildDir + '" -G "Visual Studio 17 2022" -A x64 ^',
        '  -DENABLE_INTEL_GPU=ON ^',
        '  -DENABLE_INTEL_CPU=OFF ^',
        '  -DENABLE_INTEL_NPU=OFF ^',
        '  -DENABLE_OV_ONNX_FRONTEND=OFF ^',
        '  -DENABLE_OV_PADDLE_FRONTEND=OFF ^',
        '  -DENABLE_OV_PYTORCH_FRONTEND=OFF ^',
        '  -DENABLE_OV_TF_FRONTEND=OFF ^',
        '  -DENABLE_OV_TF_LITE_FRONTEND=OFF ^',
        '  -DENABLE_OV_JAX_FRONTEND=OFF ^',
        '  -DENABLE_OV_GGUF_FRONTEND=OFF ^',
        '  -DENABLE_PYTHON=ON ^',
        '  -DENABLE_WHEEL=ON ^',
        '  -DPython3_EXECUTABLE="' + $pyFwd + '" ^',
        '  -DENABLE_TESTS=OFF ^',
        '  -DENABLE_SAMPLES=OFF ^',
        '  -DENABLE_JS=OFF ^',
        '  -DENABLE_PROFILING_ITT=OFF'
    )
    Invoke-InOneApi "configure" $lines
    if ($script:LastExitCode -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $BuildDir "CMakeCache.txt"))) {
        throw "CMake configure failed (exit $($script:LastExitCode)). See log: $($script:LogFile)"
    }
    Write-Log "CMake configure completed." "OK"
}

function Invoke-Build {
    if (-not (Test-Path -LiteralPath (Join-Path $BuildDir "CMakeCache.txt"))) {
        throw "Build dir not configured. Run -Action configure first."
    }
    $whl = Get-BuiltWheel
    if ($whl -and -not $Force -and (Test-WheelCurrent $whl)) {
        $whl = Add-TbbRuntimeToWheel $whl
        Write-Log ("Wheel already built and matching the GPU plugin: {0} ({1:N1} MB). Skipping (use -Force to rebuild)." -f $whl.Name, ($whl.Length / 1MB)) "OK"
        return
    }

    if ($whl -and -not $Force) {
        Write-Log "Wheel present but with a different GPU plugin: regenerating the wheel (target ie_wheel)..."
        Remove-Item -LiteralPath $whl.FullName -Force
        # Single MSBuild node: the target starts nested MSBuild processes (pip wheel)
        # and with many parallel nodes may fail with MSB4166 even if the wheel is created.
        $lines = @(
            'cmake --build "' + $BuildDir + '" --config Release --target ie_wheel --parallel 1'
        )
        Invoke-InOneApi "wheel" $lines
        if ($script:LastExitCode -ne 0) {
            throw "Wheel regeneration failed (exit $($script:LastExitCode)). Run again: resumes from already built targets."
        }
    } else {
        Write-Log ("Release build with {0} jobs... (may take 20-60 minutes)" -f $Jobs)
        Write-Log "Full MSBuild logs are in $BuildDir."
        $lines = @(
            'cmake --build "' + $BuildDir + '" --config Release --parallel ' + $Jobs
        )
        Invoke-InOneApi "build" $lines
        if ($script:LastExitCode -ne 0) {
            throw "Build failed (exit $($script:LastExitCode)). Run again: resumes from already built targets."
        }
    }
    $whl = Get-BuiltWheel
    if (-not $whl) { throw "Build finished but no wheel found in $BuildDir\wheels." }
    $whl = Add-TbbRuntimeToWheel $whl
    if (-not (Test-WheelCurrent $whl)) {
        throw "The built wheel does not contain the GPU plugin just compiled (build G). Check the build."
    }
    Write-Log ("Wheel built: {0} ({1:N1} MB), build G GPU plugin included" -f $whl.Name, ($whl.Length / 1MB)) "OK"
}

function Invoke-Install {
    $whl = Get-BuiltWheel
    if (-not $whl) { throw "No compiled wheel to install. Run -Action build first." }
    if (-not (Test-Path -LiteralPath $VenvPy)) { throw "venv missing in $Root\venv." }
    $whl = Add-TbbRuntimeToWheel $whl

    Write-Log "Removing the OpenVINO wheel installed in the venv (if any)..."
    Invoke-Native $VenvPy @("-m", "pip", "uninstall", "-y", "openvino")
    Write-Log ("Installing the wheel built from source: {0}" -f $whl.Name)
    Invoke-Native $VenvPy @("-m", "pip", "install", "--force-reinstall", "--no-deps", "--disable-pip-version-check", $whl.FullName)
    if ($script:LastExitCode -ne 0) { throw "Installing the built wheel failed." }

    $ov = Get-OvInstalled
    if (-not $ov) { throw "Built OpenVINO not importable after installation." }

    # The CMake-generated wheel may not include the updated GPU plugin: always sync
    # the compiled build G plugin into the venv libs folder (same DLL verified above).
    $plugin = Get-BuiltPlugin
    if (-not $plugin) { throw "Compiled GPU plugin not found in $SrcDir\bin\intel64\Release." }
    $venvLibs = Join-Path $VenvDir "Lib\site-packages\openvino\libs"
    $dstPlugin = Join-Path $venvLibs "openvino_intel_gpu_plugin.dll"
    Copy-Item -LiteralPath $plugin.FullName -Destination $dstPlugin -Force
    $patchedDir = Split-Path -Parent $PatchedPlugin
    New-Item -ItemType Directory -Force -Path $patchedDir | Out-Null
    Copy-Item -LiteralPath $plugin.FullName -Destination $PatchedPlugin -Force
    $pluginSha = (Get-FileHash -LiteralPath $plugin.FullName -Algorithm SHA256).Hash
    Write-Log ("Build G GPU plugin installed in the venv: {0:N1} MB, sha256 {1}..." -f ($plugin.Length / 1MB), $pluginSha.Substring(0, 16)) "OK"

    $info = [pscustomobject]@{
        wheel          = $whl.Name
        sha256         = (Get-FileHash -LiteralPath $whl.FullName -Algorithm SHA256).Hash
        version        = $ov.Version
        devices        = $ov.Devices
        commit         = (Get-SourceCommit).Sha
        patch          = "build G (D+E+F+G)"
        plugin         = "openvino_intel_gpu_plugin.dll"
        plugin_sha256  = $pluginSha
        installed      = (Get-Date).ToString("s")
    }
    $info | ConvertTo-Json | Set-Content -LiteralPath $Marker -Encoding UTF8

    Write-Log ("OpenVINO from source installed: {0}  [{1}]" -f $ov.Version, $ov.Devices) "OK"
    Write-Log "From now on scripts\gemma4.ps1 uses this source build + build G GPU plugin (no third-party DLLs)." "OK"
}

function Install-PrebuiltRuntime {
    param([string]$Ref)
    Write-Step ("Official OpenVINO {0}: build G patch already included, no build needed" -f $Ref)
    if (-not (Test-Path -LiteralPath $VenvPy)) { throw "venv missing in $Root\venv (run scripts\gemma4.ps1 -Action setup first)." }
    $ver = $Ref -replace "^v", ""
    Write-Log ("Installing the official wheel openvino=={0} in the venv..." -f $ver)
    Invoke-Native $VenvPy @("-m", "pip", "install", "--force-reinstall", "--disable-pip-version-check", ("openvino==" + $ver))
    if ($script:LastExitCode -ne 0) { throw "Installing openvino==$ver failed." }
    $ov = Get-OvInstalled
    if (-not $ov) { throw "Official OpenVINO not importable after installation." }

    $plugin = Join-Path $VenvDir "Lib\site-packages\openvino\libs\openvino_intel_gpu_plugin.dll"
    if (-not (Test-Path -LiteralPath $plugin)) { throw "GPU plugin not found in the official wheel: $plugin" }
    $pluginSha = (Get-FileHash -LiteralPath $plugin -Algorithm SHA256).Hash
    $patchedDir = Split-Path -Parent $PatchedPlugin
    New-Item -ItemType Directory -Force -Path $patchedDir | Out-Null
    Copy-Item -LiteralPath $plugin -Destination $PatchedPlugin -Force
    Write-Log ("Official GPU plugin installed: {0} bytes, sha256 {1}..." -f (Get-Item -LiteralPath $plugin).Length, $pluginSha.Substring(0, 16)) "OK"

    $info = [pscustomobject]@{
        mode           = "prebuilt"
        ref            = $Ref
        wheel          = "openvino==$ver"
        version        = $ov.Version
        devices        = $ov.Devices
        patch          = "build G (D+E+F+G) included upstream"
        plugin         = "openvino_intel_gpu_plugin.dll"
        plugin_sha256  = $pluginSha
        installed      = (Get-Date).ToString("s")
    }
    $info | ConvertTo-Json | Set-Content -LiteralPath $Marker -Encoding UTF8

    Write-Log ("Official OpenVINO installed: {0}  [{1}]" -f $ov.Version, $ov.Devices) "OK"
    Write-Log "The build G patch is already in the official wheel: no third-party DLLs, no compilation." "OK"
}

# -------------------------------------------------------------------- main ----
Write-Host ""
Write-Host "  Official OpenVINO build: $TargetLabel" -ForegroundColor Magenta
Write-Host "  Source: $RepoUrl @ $TargetCommit" -ForegroundColor DarkGray
Write-Host "  Data: $Root" -ForegroundColor DarkGray
Write-Host "  Log: $script:LogFile" -ForegroundColor DarkGray

if ($Action -eq "status") {
    Show-Status
    exit 0
}

if ($Action -eq "check") {
    Show-UpstreamCheck -Ref $OvRef
    exit 0
}

if ($Action -eq "install") {
    Invoke-Install
    Show-Status
    exit 0
}

# Automatic detection: if an official OpenVINO version already includes the
# build G patch, use the official wheel and skip the compilation.
if ($Action -eq "auto" -and $Mode -ne "source") {
    $probeRef = if ($OvRef) { $OvRef } else { Get-LatestOvReleaseTag }
    $prebuiltRef = $null
    if ($probeRef) {
        Write-Step ("OpenVINO upstream check ({0})" -f $probeRef)
        $st = Get-UpstreamPatchState -Ref $probeRef
        if ($st.Complete) {
            Write-Log ("The build G patch is already included in {0}." -f $probeRef) "OK"
            $prebuiltRef = $probeRef
        } else {
            Write-Log ("Build G patch not included in {0}: missing {1}" -f $probeRef, $st.Missing[0]) "WARN"
        }
    } else {
        Write-Log "Cannot query GitHub: proceeding with the source build." "WARN"
    }
    if ($Mode -eq "prebuilt" -and -not $prebuiltRef) {
        if (-not $Force) {
            throw "No official version with the build G patch found. Use -Force to install an official wheel anyway (risk of wrong output) or -Mode source."
        }
        $prebuiltRef = $probeRef
        if (-not $prebuiltRef) { throw "Specify -OvRef with the version to install." }
    }
    if ($prebuiltRef) {
        Install-PrebuiltRuntime -Ref $prebuiltRef
        Show-Status
        exit 0
    }
}

# Preflight (source build only)
Write-Step "Checking prerequisites"
$fail = $false
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Write-Log "git not found" "ERR"; $fail = $true }
$cm = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $cm) { Write-Log "cmake not found" "ERR"; $fail = $true }
if (-not (Test-Path -LiteralPath $SetVarsBat)) { Write-Log "oneAPI setvars.bat not found in $SetVarsBat" "ERR"; $fail = $true }
if (-not (Test-Path -LiteralPath $VenvPy)) { Write-Log "venv Python not found in $VenvPy (run scripts\gemma4.ps1 -Action setup first)" "ERR"; $fail = $true }
$drive = (Split-Path -Qualifier $Root).TrimEnd(":")
$freeGB = [math]::Round((Get-PSDrive -Name $drive).Free / 1GB, 1)
Write-KeyVal "Disk" ("{0} GB free (need ~{1} GB)" -f $freeGB, $MinFreeGB) $(if ($freeGB -ge $MinFreeGB) { "Green" } else { "Red" })
if ($freeGB -lt $MinFreeGB) { $fail = $true }
if ($fail) { throw "Prerequisites not satisfied." }

if ($Action -eq "source") {
    Ensure-Source
    Show-Status
    exit 0
}
if ($Action -eq "configure") {
    Ensure-Source
    Invoke-Configure
    Show-Status
    exit 0
}
if ($Action -eq "build") {
    Ensure-Source
    Invoke-Configure
    Invoke-Build
    Show-Status
    exit 0
}

Ensure-Source
Invoke-Configure
Invoke-Build
Invoke-Install
Show-Status
