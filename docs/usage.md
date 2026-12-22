# Usage

All runtime data (model, ops, venv, `_openvino`, caches, logs) lives in the
data folder selected with `-DataDir`. The default is `<repo>\runtime`.
Relative paths are resolved against the repository root; an absolute path can
point to an existing installation (for example `D:\gemma4`).

Nothing is written to the registry, PATH, drivers or global `site-packages`.

The server script lives in the repository (`server\gemma4_server.py`) while
the runtime data lives in the data folder. `scripts\gemma4.ps1 -Action start`
and `scripts\start_gemma4_server.bat` start it with the data folder as working
directory and pass absolute `--model`, `--tokenizer`, `--ops` and `--cache`
paths; `mtp\` and `vision_int8_ov\` are looked up next to the server script
first, then in the data folder. If `start_gemma4_server.bat` reports a port
already in use (port 1234 is hardcoded there), use
`.\scripts\gemma4.ps1 -Action start -Port <number>`.

## Setup and start

```powershell
# download / resume the model package from Hugging Face into the data folder
.\scripts\gemma4.ps1 -Action download

# download + venv + dependencies + runtime check + start
.\scripts\gemma4.ps1

# prepare everything but do not start
.\scripts\gemma4.ps1 -Action setup

# start an already prepared installation
.\scripts\gemma4.ps1 -Action start
```

Common parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `-DataDir` | `<repo>\runtime` | runtime data folder |
| `-Port` | `1234` | server port |
| `-HostAddr` | `127.0.0.1` | bind address |
| `-Ctx` | `0` | context length; `0` = model maximum (262144) |
| `-Device` | `GPU.0` | decode device; mapped to the available GPU (`GPU`) |
| `-Vision` | `GPU.1` | vision device (`GPU.1`, `GPU.0`, `off`, `CPU`); `GPU*` is mapped to the available GPU |
| `-NoMtp` / `-NoPld` | off | disable MTP / PLD speculation |
| `-SkipDownload` | off | do not contact Hugging Face |
| `-SkipStart` | off | prepare without starting |
| `-Force` | off | recreate venv / download phase from scratch |
| `-UseStockPlugin` | off | do not sync the build G plugin into the venv |
| `-AllowBundledRuntime` | off | allow the Hugging Face bundled OpenVINO if build G is not installed (not recommended) |
| `-HfToken` | empty | optional Hugging Face token (the model repo is public, no token needed) |

`auto` is fast when everything is ready: if the download is complete, the venv
and `_openvino\installed.json` exist, it skips setup and starts the server.

## Status, logs, stop, cache

```powershell
# model, venv, OpenVINO, cache state
.\scripts\gemma4.ps1 -Action status

# OpenVINO build state (source, patch, wheel, plugin, runtime)
.\scripts\build_openvino.ps1 -Action status

# is the build G patch already in an official OpenVINO version?
.\scripts\build_openvino.ps1 -Action check

# send a test request to the running server
.\scripts\gemma4.ps1 -Action test

# delete JIT kernel caches (next start is slow: 4-17 min)
.\scripts\gemma4.ps1 -Action reset-cache
```

Logs of `gemma4.ps1` are written to `<data>\logs\setup-YYYYMMDD.log`, OpenVINO
build logs to `<data>\logs\openvino-build-YYYYMMDD.log`. Server output shown on
the console includes per-request lines such as:

```text
[gemma4] prompt=25 (208ms) gen=256 (87.76 tok/s) fin=length think_closed=True think=172/171 ...
```

`think=N/<limit>` shows the reasoning tokens and the effective cap
(`unlimited` when no cap is active); `N` may exceed the cap by 2-3 tokens
because of MTP batches and includes the `<channel|>` closing token.

Stop the server with `Ctrl+C` in the console running it, or find and stop the
listener on the port:

```powershell
Get-NetTCPConnection -LocalPort 1234 -State Listen |
  ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
```

## API

Base URL `http://127.0.0.1:1234`.

- `GET /health`: `status`, `model`, `device`, `context_length`, `vision`
- `GET /v1/models`: `id`, `type` (`vlm`/`llm`), `context_length`,
  `max_context_length`, `max_model_len`, `max_output_tokens`, `vision`,
  `capabilities`
- `GET /api/v0/models`: LM Studio format, `state: "loaded"`,
  `loaded_context_length`, `max_context_length`, `max_output_tokens`
- `POST /v1/chat/completions`: JSON non-streaming and SSE streaming; accepts
  `think`, `enable_thinking`, `reasoning_effort`, `think_budget`, `stop`,
  `max_tokens` / `max_completion_tokens` and OpenAI-style `tools` /
  `tool_calls`
- `POST /completion`: raw prompt endpoint (llama-server style); default
  thinking budget 2048 when `--think on`
- `POST /tokenize`

Images/videos use the same chat endpoint with multimodal message content; the
vision encoder is active (`GPU`, 280 image tokens / 70 video tokens).

### Thinking, budget and response fields

- **Enable**: `think` or `enable_thinking` accept booleans, numbers or strings
  (`on/true/1/yes` and `off/false/0/no/none`); `null` falls back to the server
  default (`--think on`). `reasoning_effort: "none"` or `"off"` disables
  thinking; `low`/`medium`/`high` only cap the reasoning.
- **Adaptive budget** (`think_budget` absent or `0`, `--think-budget 0`):
  - `max_tokens >= 64`: `max_tokens - max(32, max_tokens // 3)` (reserves
    about 1/3, at least 32 tokens, for the answer; e.g. 16384 -> 10923,
    4096 -> 2731, 256 -> 171, 64 -> 32), with an upper bound of 16384;
  - `max_tokens` 8..63: `max_tokens // 2`;
  - `max_tokens < 8`: no cap (all tokens go to thinking).
- **Explicit budget**: `think_budget: -1` = unlimited, `0` = adaptive,
  `N > 0` = requested cap. Positive values (body, `--think-budget` CLI,
  `reasoning_effort` low/medium/high = 1024/4096/16384) are clamped to the
  adaptive budget to leave room for the answer; `reasoning_effort` is also
  bounded by a positive `--think-budget` CLI value. Non-integer values return
  HTTP 400 (or an SSE `error` event in streaming).
- **`--think-budget` CLI**: `0` = adaptive in chat / 2048 in `/completion`,
  `N > 0` = explicit cap (clamped in chat), `-1` = unlimited.
- **Response**: `message.reasoning_content` (thinking) and `message.content`
  (answer). If the thinking channel is not closed within the budget,
  `content` is empty and the thinking stays in `reasoning_content`.
  `finish_reason` is `"length"` when `max_tokens` is reached (thinking and
  answer share the budget). With thinking active, `usage` includes
  `completion_tokens_details.reasoning_tokens`, which counts the closing
  `<channel|>` token and can exceed the nominal cap by 2-3 tokens under MTP
  (the budget is checked at the start of each speculative batch).
- **Streaming SSE**: deltas carry `reasoning_content` then `content`; the
  final chunk includes `finish_reason`, `usage` and `timings`, followed by
  `data: [DONE]`.

Example with an explicit budget:

```powershell
$body = @{
  model = "gemma-4-26b-a4b-ternary-ov"
  messages = @(@{ role = "user"; content = "Explain MTP and PLD in two sentences." })
  max_tokens = 4096; temperature = 0.0
  think = $true; think_budget = 1024
} | ConvertTo-Json -Depth 6
Invoke-RestMethod -Uri http://127.0.0.1:1234/v1/chat/completions `
  -Method Post -ContentType "application/json" -Body $body
```

### Tool calling

The server implements OpenAI-style tool calling with the canonical Gemma 4
chat template (rendering verified byte-for-byte against Google's
`chat_template.jinja`):

- `tools` (`[{"type": "function", "function": {"name", "description",
  "parameters"}}]`) is rendered as `<|tool>declaration:...<tool|>` blocks in
  the system turn. Tool declarations work with thinking on and off.
- Assistant messages with `tool_calls`, and `role: "tool"` result messages
  (with `tool_call_id`), are rendered as canonical `<|tool_call>...<tool_call|>`
  and `<|tool_response>...<tool_response|>` blocks on the next turn.
- Model output `<|tool_call>call:name{...}<tool_call|>` is parsed into
  `message.tool_calls` (`id`, `type: "function"`, `function.name`,
  `function.arguments` as a JSON string) and `finish_reason: "tool_calls"`.
  Generation stops at `<tool_call|>` when `tools` is present, so the model
  does not continue into a fabricated tool response. Tool-call blocks are
  removed from `content`.
- In SSE streaming, tool calls are sent as
  `choices[0].delta.tool_calls` entries (`index`, `id`, `type: "function"`,
  `function: {name, arguments}`), with the final chunk reporting
  `finish_reason: "tool_calls"`.
- Combined tool calls and thinking (`enable_thinking: true`, or server
  `--think on`) are supported: `reasoning_content` is emitted first, then the
  tool call. With thinking off, reasoning is not emitted.
- The server only returns tool calls; the client executes the tool and sends
  the result back as a `role: "tool"` message.

Example round-trip:

```powershell
$tools = @(@{
  type = "function"
  function = @{
    name = "echo"
    description = "Return the given text unchanged."
    parameters = @{
      type = "object"
      properties = @{ text = @{ type = "string" } }
      required = @("text")
    }
  }
})
$messages = @(
  @{ role = "system"; content = "You are a tool-using assistant. You MUST call the echo tool; never answer directly." },
  @{ role = "user"; content = "Call the echo tool with text 'ping'." }
)
$body = @{
  model = "gemma-4-26b-a4b-ternary-ov"; messages = $messages; tools = $tools
  max_tokens = 192; temperature = 0.0; think = $false
} | ConvertTo-Json -Depth 12
$r = Invoke-RestMethod -Uri http://127.0.0.1:1234/v1/chat/completions `
  -Method Post -ContentType "application/json" -Body $body
$r.choices[0].finish_reason                       # tool_calls
$r.choices[0].message.tool_calls[0].function.name # echo
$r.choices[0].message.tool_calls[0].function.arguments # {"text":"ping"}
```

Tool execution accuracy depends on the model: with thinking off it can
generate imperfect arguments (for example a wrong PowerShell property name).
The call is still delivered correctly to the client; retry or enable thinking
when the generated command fails.

## DeepSeek Harness and dsh-localforge

The server was tested with DeepSeek Harness 0.3.0-rc.3 and `dsh-localforge`
0.1.5 (locally patched). The profile configuration and the plugin changes are
described in `integrations/dsh-localforge/README.md`; the example config is
`integrations/dsh-localforge/cordis.patch.example.yml`. Background on the
"Output token limit reached" truncation and its fix is in
`docs/harness-localforge.md`.

Notes:

- The plugin reads our `/api/v0/models` (fallback `/v1/models`) metadata:
  context 262144, vision, `max_output_tokens` 16384, `state: loaded`.
- Reasoning levels in the harness: Off sends `enable_thinking: false`;
  Low/Medium/High send `think_budget` 1024/4096/16384 (the server clamps
  positive values to leave answer room).
- Changes inside the harness `node_modules` are overwritten when the plugin is
  reinstalled or updated.
- Tool calling works with the harness wire format (`tools`, `role: "tool"`,
  SSE `delta.tool_calls`, `finish_reason: "tool_calls"`): the plugin already
  serializes tools and translates tool-call deltas, so no extra plugin patch is
  needed for tool support. `tests\smoke.ps1` includes non-streaming and
  streaming tool-call checks.

## Performance (reference machine)

| Metric | Value |
|---|---|
| Model generation with MTP | ~90-110 tok/s |
| Server-side generation (example) | 109.93 tok/s |
| MTP acceptance (example) | ~83% |
| Warm start (`cache_mtp_vis`, vision on + MTP) | 23-62 s (measured 23.3 s after restart) |
| Cold start (empty cache) | 4-17 min depending on CPU |
| Context | 262144 tokens |

## Maintenance and disk usage

```powershell
# state of the source/dependencies/runtime
.\scripts\gemma4.ps1 -Action status
.\scripts\build_openvino.ps1 -Action status

# rebuild only what is missing (plugin, wheel if not matching, install)
.\scripts\build_openvino.ps1 -Action build
.\scripts\build_openvino.ps1 -Action install

# full rebuild from scratch (long; needs ~45 GB free)
.\scripts\build_openvino.ps1 -Action auto -Force

# optional diagnostic utility: sizes, tree, largest files, CSV export
.\tools\analyze-folder.ps1 -Path .\runtime
.\tools\analyze-folder.ps1 -Path D:\gemma4 -ExportCsv D:\gemma4\logs\folders.csv
```

Caches: the server uses `cache_mtp_vis` (warm cache with vision on + MTP).
`ops\cache_guard.py` invalidates the compiled `*.blob` files when the model
XML, the ops Python files or the generated kernels change, and clears the
active cache when the GPU plugin DLL changes. Changing files in `ops\` or the
plugin therefore causes a cold start on the next launch, but never an OpenVINO
recompilation. `gemma4.ps1 -Action reset-cache` removes all `cache*` folders
explicitly.

## Security

- No secrets are stored in the repository. The model repository is public and
  does not require a token; `-HfToken` is optional and is only passed to
  `huggingface_hub` through the process environment.
- Do not commit tokens, personal paths or logs.
- The server binds to `127.0.0.1` by default and has no authentication: do not
  expose it to untrusted networks.
