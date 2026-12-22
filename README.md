# gemma4-26b-bitcos-arc770

Reproducible setup, runtime and OpenAI-compatible server for
`TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770` on Windows with an
Intel Arc A770 16 GB.

The repository contains only scripts, documentation, patches and the modified
server source. **No binaries, no model weights and no prebuilt third-party
DLLs are distributed here**: the model package is downloaded from Hugging
Face, and OpenVINO is either installed from the official wheel (when the
required patch is already upstream) or compiled from the official source with
`patches/openvino_2026.4.1_buildG.patch`.

## Requirements

- Windows 10/11 x64, Intel Arc A770 16 GB with a recent driver
- Python 3.12 (64-bit) for the `cp312` OpenVINO wheel
- ~35 GB free disk for the runtime (model ~9.93 GiB, OpenVINO source/build
  ~14 GB, wheel, caches), ~45 GB for a source build from scratch
- Source build only: Visual Studio 2022 Build Tools (MSVC/MSBuild), CMake,
  Intel oneAPI Base Toolkit (`setvars.bat`)
- No changes to the registry, PATH, drivers or global `site-packages`: the
  venv and all data stay in the data folder

## Quick start

All commands are PowerShell 5.1+ scripts, idempotent and resumable. Runtime
data lives in `-DataDir` (default `<repo>\runtime`).

```powershell
# 1. download the model package into runtime\ (model, ops, tokenizer, ~9.93 GiB)
.\scripts\gemma4.ps1 -Action download

# 2. install OpenVINO: official wheel if the build G patch is upstream,
#    otherwise compile official OpenVINO 2026.4.1 from source + build G patch
.\scripts\build_openvino.ps1

# 3. prepare venv/dependencies and start the server on http://127.0.0.1:1234
.\scripts\gemma4.ps1

# 4. optional smoke test against the running server
.\tests\smoke.ps1
```

To reuse an existing installation (for example `D:\gemma4`) without moving
anything, pass `-DataDir D:\gemma4` to `scripts\gemma4.ps1` and
`scripts\build_openvino.ps1`; `tests\smoke.ps1` only needs `-BaseUrl` (default
`http://127.0.0.1:1234`).

Simple launcher with an interactive thinking prompt:
`scripts\start_gemma4_server.bat` (set `GEMMA4_DATA_DIR` to override the data
folder).

Expected times on the reference machine (A770 16 GB):

| Phase | Time |
|---|---|
| Model download | depends on connection (~9.93 GiB) |
| OpenVINO source build (first time) | 20-60 min, ~12 min to rebuild only the GPU plugin |
| Server start, warm cache (`cache_mtp_vis`) | ~25-60 s |
| Server start, cold cache (JIT compilation) | 4-17 min |
| Chat generation | ~90-110 tok/s with MTP |

## Repository layout

```text
docs/                 usage, OpenVINO build, harness notes, troubleshooting, upstream notes
scripts/              gemma4.ps1, build_openvino.ps1, start_gemma4_server.bat
server/               gemma4_server.py (OpenAI-compatible server, modified)
ops/                  cache_guard.py (compile-cache guards)
patches/              openvino_2026.4.1_buildG.patch
integrations/         dsh-localforge example config and notes
tools/                analyze-folder.ps1 (disk report utility), patch_wheel_tbb.py
tests/                smoke.ps1
runtime/              created at setup, gitignored (model, venv, _openvino, caches, logs)
```

## API

OpenAI-compatible on `http://127.0.0.1:1234`:

- `GET /health` - status, model, device, `context_length`, `vision`
- `GET /v1/models` - id, type, context metadata, `max_output_tokens`, vision
- `GET /api/v0/models` - LM Studio-compatible model list (`state: loaded`)
- `POST /v1/chat/completions` - JSON and SSE streaming; supports `think`,
  `enable_thinking`, `reasoning_effort`, `think_budget`, `stop`,
  `max_tokens` / `max_completion_tokens` and OpenAI-style tool calling
  (`tools`, `tool_calls`, `role: "tool"`); separates `reasoning_content` from
  `content` and reports `usage.completion_tokens_details.reasoning_tokens`
- `POST /completion` - raw prompt endpoint (llama-server style)
- `POST /tokenize`

Thinking budgets are adaptive by default and explicit positive budgets are
clamped to leave room for the answer. See `docs/usage.md` for details and
examples.

Tool calling follows the canonical Gemma 4 chat template (rendering verified
byte-for-byte against Google's `chat_template.jinja`): tool declarations and
round-trips are placed in the prompt, `<|tool_call>...</tool_call|>` output is
parsed into `tool_calls` wire format, and generation stops at `<tool_call|>`
when tools are supplied. The server returns tool calls; the client executes
the tools and sends the results back as `role: "tool"` messages. Accuracy of
the generated arguments depends on the model and improves with thinking on.

## Model limitations (tool calling & agentic harnesses)

While the OpenAI-compatible protocol and Gemma 4 tool-calling bridge work
end-to-end, `Gemma-4-26B-A4B-BITCOS-Ternary` has intrinsic model-capacity
limits when used inside full agentic harnesses such as DeepSeek Harness (`dsh`):

- **Best suited for:** chat, summarization, document/PDF/vision analysis, and
  simple single-step JSON tool calls (`read`, `glob`, or explicit `pwsh` shell
  commands).
- **4B active parameters in mixed-ternary:** Gemma 4 26B-A4B activates only ~4B
  parameters per token, quantized to mixed-ternary (BITCOS). Against heavy
  agentic harnesses (e.g. 36 tools and >15k-token system prompts), reliability
  drops on multi-line payloads and long autonomous tool chains.
- **Proprietary patch DSLs (`apply_patch`):** harnesses like `dsh` steer the
  model toward `apply_patch` using a custom multi-line patch syntax
  (`*** Begin Patch` / `*** Move to:` / `*** End Patch`) that Gemma 4 was not
  trained on. Even for simple file renames or copies, the model often picks
  `apply_patch` over shell tools, invents directives (`*** Rename to:`), echoes
  schema descriptions, and falls into repetition loops (which the server's
  loop breaker terminates safely, without executing on disk).
- **`--think off` vs `--think on`:** with thinking disabled, the model must
  commit to tool choice and arguments on token 1 without planning, which
  further reduces accuracy on non-trivial calls. Enabling `--think on` improves
  tool selection at higher latency, but this quantized 4B-active model is still
  **not recommended as an autonomous coding agent**.
- **Practical tip:** if you use it in `dsh` for simple file tasks, ask
  explicitly for a shell tool (e.g. *"use `pwsh` to rename ..."*), or switch to
  a stronger coding model for autonomous patching.

## Tested with

| Component | Version |
|---|---|
| OpenVINO | 2026.4.1 (commit `1303842a6eb`) + build G patch D+E+F+G, plugin SHA-256 `7F8855825612ED6E0D990F1D260CE93A21CB15FDF95DEFD7CB8D2A357E846BE0` |
| Model package | `TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770` (52 files, 9.93 GB) |
| GPU | Intel Arc A770 16 GB (device `GPU`, vision on GPU, 280 image / 70 video tokens) |
| Server | `server/gemma4_server.py`, port 1234, `--think on`, `--think-budget 0` (adaptive) |
| Harness | DeepSeek Harness 0.3.0-rc.3 + dsh-localforge 0.1.5 (local patch), see `integrations/dsh-localforge/` |

Validation performed on 21-22 December 2026:

- API: `/health`, `/v1/models`, `/api/v0/models`, chat non-streaming and
  streaming, `/completion`, thinking off/on, budget clamp, error handling
  (HTTP 400 for invalid `think_budget`), streaming/non-streaming equivalence.
- Harness: multi-turn session with `maxTokens: 16384` and `contextWindow:
  262144`, turns completed without token-limit truncation.
- Tool calling: canonical prompt rendering matched Google's
  `chat_template.jinja` byte-for-byte for all 36 tools used by the harness
  (thinking on/off, tool declarations, tool calls, tool responses and
  multimodal messages). Live tests covered non-streaming and SSE tool calls,
  a full `tool_calls` -> `role: "tool"` round-trip with real command output,
  thinking on with tools, and the full harness context (~14.2k prompt tokens)
  ending with `finish_reason: "tool_calls"`.
- Warm cache: `cache_mtp_vis` reused on restart, generation ~90-110 tok/s.

## Documentation

- [`docs/usage.md`](docs/usage.md) - commands, API, thinking budget, harness, maintenance
- [`docs/build-openvino.md`](docs/build-openvino.md) - OpenVINO build, patch, upstream auto-detection
- [`docs/harness-localforge.md`](docs/harness-localforge.md) - harness truncation diagnosis and fix
- [`docs/troubleshooting.md`](docs/troubleshooting.md) - common issues and recovery
- [`docs/upstream-notes.md`](docs/upstream-notes.md) - status of the patch in upstream OpenVINO

## License and credits

Apache-2.0 (see `LICENSE` and `NOTICE`). Derived from the Apache-2.0 work of
TheSanchezian (model package, server, ops, patch) and compatible with
OpenVINO (Apache-2.0, Intel) and the Gemma 4 base model (Apache-2.0, Google
DeepMind). DeepSeek Harness and dsh-localforge are referenced, not
redistributed.
