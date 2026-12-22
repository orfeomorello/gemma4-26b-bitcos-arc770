#Requires -Version 5.1
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 gemma4-26b-bitcos-arc770 contributors
<#
.SYNOPSIS
    Smoke test for a running Gemma 4 server (OpenAI-compatible endpoint).

.DESCRIPTION
    Checks, against an already running server:
      1. GET  /health                 status ok, model, context_length, vision
      2. GET  /v1/models              model id, context metadata, max_output_tokens
      3. GET  /api/v0/models          LM Studio format: state loaded, type
      4. POST /v1/chat/completions    non-streaming answer (thinking off)
      5. POST /v1/chat/completions    streaming SSE with reasoning_content and usage
      6. POST /v1/chat/completions    tool call, non-streaming (finish_reason tool_calls)
      7. POST /v1/chat/completions    tool call, streaming SSE (delta.tool_calls)
    Exits with code 0 if every check passes, 1 otherwise.

.PARAMETER BaseUrl
    Server base URL. Default http://127.0.0.1:1234.

.PARAMETER Model
    Model id to request. Default gemma-4-26b-a4b-ternary-ov.

.PARAMETER TimeoutSec
    Per-request timeout in seconds. Default 300.

.EXAMPLE
    .\tests\smoke.ps1

.EXAMPLE
    .\tests\smoke.ps1 -BaseUrl http://127.0.0.1:1234 -TimeoutSec 600
#>
[CmdletBinding()]
param(
    [string]$BaseUrl = "http://127.0.0.1:1234",
    [string]$Model = "gemma-4-26b-a4b-ternary-ov",
    [int]$TimeoutSec = 300
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$BaseUrl = $BaseUrl.TrimEnd("/")

$script:Results = New-Object System.Collections.Generic.List[object]

function Add-Result {
    param([string]$Name, [bool]$Ok, [string]$Detail)
    $script:Results.Add([pscustomobject]@{ Check = $Name; Ok = $Ok; Detail = $Detail })
    $color = if ($Ok) { "Green" } else { "Red" }
    $tag = if ($Ok) { "PASS" } else { "FAIL" }
    Write-Host ("  [{0}] {1,-28} {2}" -f $tag, $Name, $Detail) -ForegroundColor $color
}

function Invoke-ChatJson {
    param([hashtable]$Body)
    $json = $Body | ConvertTo-Json -Depth 8
    $resp = Invoke-RestMethod -Uri "$BaseUrl/v1/chat/completions" -Method Post `
        -ContentType "application/json; charset=utf-8" `
        -Body ([System.Text.Encoding]::UTF8.GetBytes($json)) -TimeoutSec $TimeoutSec
    return $resp
}

Write-Host ""
Write-Host "  Gemma 4 smoke test - $BaseUrl" -ForegroundColor Magenta
Write-Host ""

# 1. /health
try {
    $h = Invoke-RestMethod -Uri "$BaseUrl/health" -TimeoutSec 15
    $ok = ($h.status -eq "ok") -and $h.model -and ([int]$h.context_length -gt 0)
    Add-Result "health" $ok ("status={0} model={1} device={2} ctx={3} vision={4}" -f $h.status, $h.model, $h.device, $h.context_length, $h.vision)
} catch {
    Add-Result "health" $false $_.Exception.Message
}

# 2. /v1/models
try {
    $m = Invoke-RestMethod -Uri "$BaseUrl/v1/models" -TimeoutSec 15
    $entry = @($m.data | Where-Object { $_.id -eq $Model }) | Select-Object -First 1
    if (-not $entry) { $entry = @($m.data)[0] }
    $ok = ($null -ne $entry) -and ($entry.id -eq $Model) -and ([int]$entry.max_context_length -gt 0)
    Add-Result "v1/models" $ok ("id={0} type={1} ctx={2} max_output={3} vision={4}" -f $entry.id, $entry.type, $entry.max_context_length, $entry.max_output_tokens, $entry.vision)
} catch {
    Add-Result "v1/models" $false $_.Exception.Message
}

# 3. /api/v0/models
try {
    $v0 = Invoke-RestMethod -Uri "$BaseUrl/api/v0/models" -TimeoutSec 15
    $entry = @($v0.data | Where-Object { $_.id -eq $Model }) | Select-Object -First 1
    if (-not $entry) { $entry = @($v0.data)[0] }
    $ok = ($null -ne $entry) -and ($entry.state -eq "loaded") -and ([int]$entry.loaded_context_length -gt 0)
    Add-Result "api/v0/models" $ok ("id={0} state={1} type={2} loaded_ctx={3} max_output={4}" -f $entry.id, $entry.state, $entry.type, $entry.loaded_context_length, $entry.max_output_tokens)
} catch {
    Add-Result "api/v0/models" $false $_.Exception.Message
}

# 4. chat completions, non-streaming, thinking off
try {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $r = Invoke-ChatJson @{
        model       = $Model
        messages    = @(@{ role = "user"; content = "What is 17 * 23? Answer with the number only." })
        max_tokens  = 48
        temperature = 0.0
        think       = $false
    }
    $sw.Stop()
    $ch = $r.choices[0]
    $content = [string]$ch.message.content
    $ok = ($ch.finish_reason -eq "stop") -and ($content.Trim().Length -gt 0) -and ($r.usage.completion_tokens -gt 0)
    Add-Result "chat non-streaming" $ok ("fin={0} tokens={1} in {2:N2}s answer={3}" -f $ch.finish_reason, $r.usage.completion_tokens, $sw.Elapsed.TotalSeconds, ($content.Trim() -replace "\s+", " "))
} catch {
    Add-Result "chat non-streaming" $false $_.Exception.Message
}

# 5. chat completions, streaming SSE, thinking on
try {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $body = @{
        model       = $Model
        messages    = @(@{ role = "user"; content = "What is 17 * 23? Answer briefly." })
        max_tokens  = 128
        temperature = 0.0
        think       = $true
        stream      = $true
    } | ConvertTo-Json -Depth 8
    $req = [System.Net.HttpWebRequest]::Create("$BaseUrl/v1/chat/completions")
    $req.Method = "POST"
    $req.ContentType = "application/json; charset=utf-8"
    $req.Timeout = $TimeoutSec * 1000
    $req.ReadWriteTimeout = $TimeoutSec * 1000
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
    $req.ContentLength = $bytes.Length
    $rs = $req.GetRequestStream(); $rs.Write($bytes, 0, $bytes.Length); $rs.Close()
    $resp = $req.GetResponse()
    $sr = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
    $raw = $sr.ReadToEnd()
    $sr.Close(); $resp.Close()
    $sw.Stop()

    $events = 0
    $content = New-Object System.Text.StringBuilder
    $reasoning = New-Object System.Text.StringBuilder
    $finish = $null
    $usage = $null
    $done = $false
    foreach ($line in ($raw -split "`n")) {
        $l = $line.Trim()
        if (-not $l.StartsWith("data:")) { continue }
        $p = $l.Substring(5).Trim()
        if ($p -eq "[DONE]") { $done = $true; continue }
        $ev = $p | ConvertFrom-Json
        $events++
        $c = @($ev.choices) | Select-Object -First 1
        if ($c) {
            if ($c.delta.reasoning_content) { [void]$reasoning.Append([string]$c.delta.reasoning_content) }
            if ($c.delta.content) { [void]$content.Append([string]$c.delta.content) }
            if ($c.finish_reason) { $finish = $c.finish_reason }
        }
        if ($ev.usage) { $usage = $ev.usage }
    }
    $rt = 0
    if ($usage -and $usage.completion_tokens_details) { $rt = [int]$usage.completion_tokens_details.reasoning_tokens }
    $ok = $done -and $events -gt 1 -and ($finish -ne $null) -and $usage -and ([int]$usage.completion_tokens -gt 0) -and ($content.Length -gt 0)
    Add-Result "chat streaming" $ok ("events={0} done={1} fin={2} tokens={3} reasoning={4} in {5:N2}s answer={6}" -f $events, $done, $finish, $usage.completion_tokens, $rt, $sw.Elapsed.TotalSeconds, (($content.ToString().Trim() -replace "\s+", " ")))
} catch {
    Add-Result "chat streaming" $false $_.Exception.Message
}

# 6-7. tool calling checks: one simple echo tool, thinking off
$echoTool = @{
    type     = "function"
    function = @{
        name        = "echo"
        description = "Return the given text unchanged."
        parameters  = @{
            type       = "object"
            properties = @{
                text = @{ type = "string"; description = "Text to echo back." }
            }
            required   = @("text")
        }
    }
}
$toolMessages = @(
    @{ role = "system"; content = "You are a tool-using assistant. You MUST call the echo tool; never answer directly." },
    @{ role = "user"; content = "Call the echo tool with text 'ping'." }
)

# 6. tool call, non-streaming
try {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $r = Invoke-ChatJson @{
        model       = $Model
        messages    = $toolMessages
        tools       = @($echoTool)
        max_tokens  = 192
        temperature = 0.0
        think       = $false
    }
    $sw.Stop()
    $ch = $r.choices[0]
    $tc = @($ch.message.tool_calls) | Select-Object -First 1
    $name = ""
    $text = ""
    if ($tc) {
        $name = [string]$tc.function.name
        try {
            $parsed = ([string]$tc.function.arguments) | ConvertFrom-Json
            $text = [string]$parsed.text
        } catch { }
    }
    $rawContent = [string]$ch.message.content
    $ok = ($ch.finish_reason -eq "tool_calls") -and ($name -eq "echo") -and ($text -eq "ping") -and ($rawContent -notmatch "<\|tool_call")
    Add-Result "tool call JSON" $ok ("fin={0} name={1} text={2} in {3:N2}s" -f $ch.finish_reason, $name, $text, $sw.Elapsed.TotalSeconds)
} catch {
    Add-Result "tool call JSON" $false $_.Exception.Message
}

# 7. tool call, streaming SSE
try {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $body = @{
        model          = $Model
        messages       = $toolMessages
        tools          = @($echoTool)
        max_tokens     = 192
        temperature    = 0.0
        think          = $false
        stream         = $true
        stream_options = @{ include_usage = $true }
    } | ConvertTo-Json -Depth 12
    $req = [System.Net.HttpWebRequest]::Create("$BaseUrl/v1/chat/completions")
    $req.Method = "POST"
    $req.ContentType = "application/json; charset=utf-8"
    $req.Timeout = $TimeoutSec * 1000
    $req.ReadWriteTimeout = $TimeoutSec * 1000
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
    $req.ContentLength = $bytes.Length
    $rs = $req.GetRequestStream(); $rs.Write($bytes, 0, $bytes.Length); $rs.Close()
    $resp = $req.GetResponse()
    $sr = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
    $raw = $sr.ReadToEnd()
    $sr.Close(); $resp.Close()
    $sw.Stop()

    $finish = $null
    $done = $false
    $content = New-Object System.Text.StringBuilder
    $calls = @{}
    foreach ($line in ($raw -split "`n")) {
        $l = $line.Trim()
        if (-not $l.StartsWith("data:")) { continue }
        $p = $l.Substring(5).Trim()
        if ($p -eq "[DONE]") { $done = $true; continue }
        $ev = $p | ConvertFrom-Json
        $c = @($ev.choices) | Select-Object -First 1
        if (-not $c) { continue }
        if ($c.delta.content) { [void]$content.Append([string]$c.delta.content) }
        foreach ($d in @($c.delta.tool_calls)) {
            if (-not $d) { continue }
            $key = [string]$d.index
            if (-not $calls.ContainsKey($key)) { $calls[$key] = @{ name = ""; arguments = "" } }
            if ($d.function.name) { $calls[$key].name += [string]$d.function.name }
            if ($d.function.arguments) { $calls[$key].arguments += [string]$d.function.arguments }
        }
        if ($c.finish_reason) { $finish = [string]$c.finish_reason }
    }
    $name = ""
    $text = ""
    if ($calls.ContainsKey("0")) {
        $name = [string]$calls["0"].name
        try {
            $parsed = ([string]$calls["0"].arguments) | ConvertFrom-Json
            $text = [string]$parsed.text
        } catch { }
    }
    $ok = $done -and ($finish -eq "tool_calls") -and ($name -eq "echo") -and ($text -eq "ping") -and ($content.ToString() -notmatch "<\|tool_call")
    Add-Result "tool call streaming" $ok ("fin={0} name={1} text={2} in {3:N2}s" -f $finish, $name, $text, $sw.Elapsed.TotalSeconds)
} catch {
    Add-Result "tool call streaming" $false $_.Exception.Message
}

$failed = @($script:Results | Where-Object { -not $_.Ok }).Count
Write-Host ""
if ($failed -eq 0) {
    Write-Host ("  All {0} checks passed." -f $script:Results.Count) -ForegroundColor Green
    exit 0
} else {
    Write-Host ("  {0} of {1} checks FAILED." -f $failed, $script:Results.Count) -ForegroundColor Red
    exit 1
}
