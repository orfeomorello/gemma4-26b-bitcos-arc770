#Requires -Version 5.1
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 gemma4-26b-bitcos-arc770 contributors
<#
.SYNOPSIS
    Diagnostic utility: analyze size, structure and largest files of a folder.

.DESCRIPTION
    Optional utility, not part of the server lifecycle. Walks the folder
    (without following junctions/symlinks, read-only) and reports:
      - total size, number of files and folders
      - size of first-level subfolders, sorted, with percentage
      - folder tree up to the chosen depth (with a minimum-size filter)
      - the largest files
      - size breakdown by extension
      - free space on the drive

    Nothing is modified or deleted.

.PARAMETER Path
    Folder to analyze. Default: the repository root (parent of tools\).

.PARAMETER Depth
    Maximum tree depth shown. Default 3.

.PARAMETER TopFiles
    How many largest files to show. Default 25.

.PARAMETER TreeMinMB
    Minimum size (MB) for a subfolder to appear in the tree. Smaller folders
    are summarized in one line. Default 20. Use 0 to show everything.

.PARAMETER ExportCsv
    Optional CSV path with every folder: relative path, bytes, GB, files.

.EXAMPLE
    .\tools\analyze-folder.ps1

.EXAMPLE
    .\tools\analyze-folder.ps1 -Path .\runtime -Depth 4 -TopFiles 40 -TreeMinMB 5

.EXAMPLE
    .\tools\analyze-folder.ps1 -Path D:\gemma4 -ExportCsv D:\gemma4\logs\folders.csv
#>
[CmdletBinding()]
param(
    [string]$Path = "",
    [int]$Depth = 3,
    [int]$TopFiles = 25,
    [double]$TreeMinMB = 20,
    [string]$ExportCsv = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

if (-not $Path) {
    $Path = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
}
if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
    throw "Folder not found: $Path"
}
$root = (Resolve-Path -LiteralPath $Path).Path.TrimEnd("\")

function Format-Size {
    param([double]$Bytes)
    if ($Bytes -ge 1TB) { return ("{0:N2} TB" -f ($Bytes / 1TB)) }
    if ($Bytes -ge 1GB) { return ("{0:N2} GB" -f ($Bytes / 1GB)) }
    if ($Bytes -ge 1MB) { return ("{0:N1} MB" -f ($Bytes / 1MB)) }
    if ($Bytes -ge 1KB) { return ("{0:N0} KB" -f ($Bytes / 1KB)) }
    return ("{0:N0} B" -f $Bytes)
}

function Write-Head {
    param([string]$Title)
    Write-Host ""
    Write-Host ("=" * 78) -ForegroundColor DarkGray
    Write-Host ("  " + $Title) -ForegroundColor Cyan
    Write-Host ("=" * 78) -ForegroundColor DarkGray
}

function Write-Row {
    param([string]$Name, [long]$Bytes, [long]$Files, [double]$Total, [int]$NameWidth = 34)
    $pct = if ($Total -gt 0) { 100.0 * $Bytes / $Total } else { 0 }
    $n = $Name
    if ($n.Length -gt $NameWidth) { $n = "..." + $n.Substring($n.Length - ($NameWidth - 3)) }
    Write-Host ("  {0} {1,10}  {2,6:N1}%  {3,9:N0} files" -f $n.PadRight($NameWidth), (Format-Size $Bytes), $pct, $Files)
}

# ------------------------------------------------------------------- scan -----
Write-Host ""
Write-Host "  Scanning $root ..." -ForegroundColor DarkGray
$sw = [System.Diagnostics.Stopwatch]::StartNew()

$dirBytes = @{}          # path -> bytes of files directly inside
$dirFiles = @{}          # path -> number of files directly inside
$dirChildren = @{}       # path -> child folders
$allFiles = New-Object System.Collections.Generic.List[System.IO.FileInfo]
$errors = 0
$stack = New-Object System.Collections.Generic.Stack[string]
$stack.Push($root)

while ($stack.Count -gt 0) {
    $cur = $stack.Pop()
    $di = [System.IO.DirectoryInfo]::new($cur)
    $ownBytes = [long]0
    $ownFiles = 0

    try {
        foreach ($f in $di.EnumerateFiles()) {
            $ownBytes += $f.Length
            $ownFiles++
            $allFiles.Add($f)
        }
    } catch {
        $errors++
    }

    $dirBytes[$cur] = $ownBytes
    $dirFiles[$cur] = $ownFiles

    $kids = New-Object System.Collections.Generic.List[string]
    try {
        foreach ($d in $di.EnumerateDirectories()) {
            # do not follow junctions / symlinks (avoids cycles and double counting)
            if (($d.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { continue }
            $kids.Add($d.FullName)
            $stack.Push($d.FullName)
        }
    } catch {
        $errors++
    }
    $dirChildren[$cur] = $kids
}

# recursive sum: longest paths (children) before parents
$subBytes = @{}
$subFiles = @{}
$paths = @($dirBytes.Keys) | Sort-Object { $_.Length } -Descending
foreach ($p in $paths) {
    $b = [long]$dirBytes[$p]
    $n = [long]$dirFiles[$p]
    foreach ($k in $dirChildren[$p]) {
        $b += [long]$subBytes[$k]
        $n += [long]$subFiles[$k]
    }
    $subBytes[$p] = $b
    $subFiles[$p] = $n
}

$sw.Stop()
$totalBytes = [long]$subBytes[$root]
$totalFiles = [long]$subFiles[$root]
$totalDirs = @($dirBytes.Keys).Count - 1
$rootFiles = [long]$dirFiles[$root]
$rootFileBytes = [long]$dirBytes[$root]

# ------------------------------------------------------------------ report ----
$driveLetter = (Split-Path -Qualifier $root).TrimEnd(":")
$freeGB = 0
try { $freeGB = (Get-PSDrive -Name $driveLetter -ErrorAction Stop).Free } catch { }

Write-Host ""
Write-Host "  Gemma 4 26B BITCOS Arc770 - Disk usage report" -ForegroundColor Magenta
Write-Host ("  Path   : {0}" -f $root)
Write-Host ("  Date   : {0}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
Write-Host ("  Total  : {0}  ({1:N0} bytes)" -f (Format-Size $totalBytes), $totalBytes) -ForegroundColor Green
Write-Host ("  Files  : {0:N0}   Folders: {1:N0}" -f $totalFiles, $totalDirs)
Write-Host ("  Root   : {0:N0} files, {1}" -f $rootFiles, (Format-Size $rootFileBytes))
if ($errors -gt 0) {
    Write-Host ("  Warnings: {0} unreadable folders (permissions)" -f $errors) -ForegroundColor Yellow
}
Write-Host ("  Scan time: {0:N1} s" -f $sw.Elapsed.TotalSeconds) -ForegroundColor DarkGray
if ($freeGB -gt 0) {
    Write-Host ("  Drive {0}: {1} free" -f $driveLetter, (Format-Size $freeGB)) -ForegroundColor DarkGray
}

Write-Head "FIRST-LEVEL SUBFOLDERS"
$topDirs = @($dirChildren[$root]) | Sort-Object { [long]$subBytes[$_] } -Descending
foreach ($d in $topDirs) {
    $name = Split-Path -Leaf $d
    Write-Row -Name $name -Bytes ([long]$subBytes[$d]) -Files ([long]$subFiles[$d]) -Total $totalBytes
}
if ($topDirs.Count -eq 0) {
    Write-Host "  (no subfolders)"
}

Write-Head ("TREE (depth {0}, folders >= {1:N0} MB)" -f $Depth, $TreeMinMB)
Write-Host ("  {0}  {1}" -f $root, (Format-Size $totalBytes)) -ForegroundColor White

function Show-Tree {
    param([string]$Dir, [string]$Indent, [int]$Level)
    $kids = @($dirChildren[$Dir]) | Sort-Object { [long]$subBytes[$_] } -Descending
    $omitted = 0
    $omittedBytes = [long]0
    foreach ($k in $kids) {
        $kb = [long]$subBytes[$k]
        if ($TreeMinMB -gt 0 -and ($kb / 1MB) -lt $TreeMinMB) {
            $omitted++
            $omittedBytes += $kb
            continue
        }
        $name = Split-Path -Leaf $k
        Write-Host ("  {0}+-- {1}  [{2}, {3:N0} files]" -f $Indent, $name, (Format-Size $kb), [long]$subFiles[$k])
        if ($Level -lt $Depth) {
            Show-Tree -Dir $k -Indent ($Indent + "    ") -Level ($Level + 1)
        }
    }
    if ($omitted -gt 0) {
        Write-Host ("  {0}+-- ... {1} smaller folders ({2})" -f $Indent, $omitted, (Format-Size $omittedBytes)) -ForegroundColor DarkGray
    }
}
Show-Tree -Dir $root -Indent "" -Level 1

Write-Head ("LARGEST FILES (top {0})" -f $TopFiles)
$top = @($allFiles | Sort-Object Length -Descending | Select-Object -First $TopFiles)
$i = 0
foreach ($f in $top) {
    $i++
    $rel = $f.FullName
    if ($rel.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase)) {
        $rel = $rel.Substring($root.Length).TrimStart("\")
    }
    Write-Host ("  {0,2}. {1,10}  {2}" -f $i, (Format-Size $f.Length), $rel)
}

Write-Head "SIZE BY EXTENSION (top 15)"
$byExt = $allFiles | Group-Object {
    $e = [System.IO.Path]::GetExtension($_.FullName)
    if ([string]::IsNullOrEmpty($e)) { "(no extension)" } else { $e.ToLowerInvariant() }
} | ForEach-Object {
    $sum = [long]0
    foreach ($x in $_.Group) { $sum += $x.Length }
    [pscustomobject]@{ Ext = $_.Name; Bytes = $sum; Files = $_.Count }
} | Sort-Object Bytes -Descending | Select-Object -First 15
foreach ($e in $byExt) {
    Write-Row -Name $e.Ext -Bytes $e.Bytes -Files $e.Files -Total $totalBytes -NameWidth 26
}

if ($ExportCsv) {
    $rows = foreach ($p in ($dirBytes.Keys | Sort-Object)) {
        $rel = $p
        if ($rel.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase)) {
            $rel = $rel.Substring($root.Length).TrimStart("\")
        }
        if (-not $rel) { $rel = "." }
        [pscustomobject]@{
            Folder = $rel
            Bytes  = [long]$subBytes[$p]
            GB     = [math]::Round($subBytes[$p] / 1GB, 3)
            Files  = [long]$subFiles[$p]
        }
    }
    $dir = Split-Path -Parent $ExportCsv
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $rows | Export-Csv -LiteralPath $ExportCsv -NoTypeInformation -Encoding UTF8
    Write-Host ""
    Write-Host ("  Folder CSV written: {0}" -f $ExportCsv) -ForegroundColor Green
}

Write-Host ""
Write-Host ("  End of report - {0} in {1}" -f (Format-Size $totalBytes), $root) -ForegroundColor DarkGray
Write-Host ""
