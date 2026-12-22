# Changelog

All notable changes to this project are documented in this file.
The format loosely follows Keep a Changelog and the project uses semantic
versioning for its own scripts and documentation.

## [0.1.1] - 2026-12-22

### Added

- `server/gemma4_server.py`: canonical Gemma 4 tool calling for
  `/v1/chat/completions`:
  - `tools` declarations rendered as `<|tool>declaration:...<tool|>` blocks in
    the system turn (`enable_thinking` on and off);
  - assistant `tool_calls` and `role: "tool"` results rendered as
    `<|tool_call>` / `<|tool_response>` blocks, including the multimodal
    prompt path;
  - parsing of `<|tool_call>call:name{...}<tool_call|>` into
    `message.tool_calls` with JSON arguments and `finish_reason:
    "tool_calls"`, and SSE `delta.tool_calls` chunks in streaming mode;
  - generation stops at `<tool_call|>` when `tools` is supplied (normal, MTP
    and PLD/EAGLE3 decoding), preventing fabricated tool responses;
  - rendering verified byte-for-byte against Google's Gemma 4
    `chat_template.jinja` for all 36 tools used by the harness, with and
    without thinking, tool round-trips and multimodal messages.
- `tests/smoke.ps1`: non-streaming and streaming tool-call checks with a
  small `echo` tool.
- Docs: tool calling sections in `README.md`, `docs/usage.md`,
  `docs/harness-localforge.md`, `docs/troubleshooting.md` and
  `integrations/dsh-localforge/README.md`.

### Fixed

- Tool requests were ignored by the server: the `tools` array was dropped,
  `role: "tool"` messages were skipped, and tool-call output stayed as raw
  `<|tool_call>...` text in `content` (generation continued into invented
  `<|tool_response>` text). This affected every tool, including `write`,
  `edit`, `read`, `pwsh` and `cua_run_code`.

### Verified

- Live tests on Intel Arc A770 16 GB with the current server: non-streaming
  and streaming `tool_calls` with JSON arguments, a full `pwsh` tool-call ->
  real result -> answer round-trip, thinking on with tools, the full harness
  context (~14.2k prompt tokens, 36 tools) ending in `tool_calls`, and
  `tests/smoke.ps1` (7 checks passed).
- Tool execution accuracy still depends on the model: with thinking off it
  may generate imperfect commands or arguments; retry or enable thinking.

## [0.1.0] - 2026-12-22

First public source release. No binaries, model weights or prebuilt
third-party DLLs are included; everything is downloaded or built from official
sources at setup time.

### Added

- `scripts/gemma4.ps1`: idempotent, resumable setup and launcher (model
  download/resume from Hugging Face, venv in the data folder, dependency
  install, runtime check, server start, test request, cache reset). New
  `-DataDir` parameter (default `<repo>\runtime`; can point to an existing
  installation), `-AllowBundledRuntime` guard, ops guard that keeps a warm
  cache valid.
- `scripts/build_openvino.ps1`: builds official OpenVINO 2026.4.1 (commit
  `1303842a6eb`) from source and applies the consolidated build G patch
  (D+E+F+G), injects oneTBB runtime DLLs into the wheel, installs the wheel
  and the compiled GPU plugin in the venv. Adds `-DataDir`, `-Action check`,
  `-Mode auto|source|prebuilt`, `-OvRef` and automatic upstream detection:
  when an official OpenVINO version already includes all patch markers, the
  official wheel is installed with no compilation.
- `scripts/start_gemma4_server.bat`: simple launcher on port 1234 with an
  interactive thinking prompt; `GEMMA4_DATA_DIR` / `GEMMA4_PYTHON` overrides.
- `server/gemma4_server.py`: OpenAI-compatible server (modified from
  TheSanchezian's upstream): GPU device-name alias (GPU.0/GPU.1 -> available
  GPU) with CPU fallback, compile-cache guards (`plugin_guard` / `guard`),
  adaptive thinking budget with answer-room clamp for explicit positive
  budgets, robust `think` / `enable_thinking` / `reasoning_effort` parsing,
  `reasoning_content` separated from `content`, forced closing of the
  thinking channel, `usage.completion_tokens_details.reasoning_tokens`,
  `/api/v0/models`, enriched `/health` and `/v1/models`, default port 1234.
- `ops/cache_guard.py`: `guard()` (hash of model XML, ops Python files and
  generated kernels) and `plugin_guard()` (clears the active cache when the
  GPU plugin DLL changes).
- `patches/openvino_2026.4.1_buildG.patch`: consolidated build D+E+F+G patch
  for OpenVINO 2026.4.1 (12 files).
- `tools/patch_wheel_tbb.py`: adds the oneTBB runtime DLLs to a source-built
  OpenVINO wheel and updates `RECORD`.
- `tools/analyze-folder.ps1`: read-only disk usage utility (subfolders, tree,
  largest files, extensions, optional CSV export).
- `tests/smoke.ps1`: checks `/health`, `/v1/models`, `/api/v0/models`, chat
  non-streaming (thinking off) and chat streaming SSE (thinking on).
- `integrations/dsh-localforge/`: notes and example profile patch for DeepSeek
  Harness 0.3.0-rc.3 with dsh-localforge 0.1.5 (local patch); no harness code
  is distributed.
- Documentation in English: `README.md`, `docs/usage.md`,
  `docs/build-openvino.md`, `docs/harness-localforge.md`,
  `docs/troubleshooting.md`, `docs/upstream-notes.md`, `NOTICE`, `LICENSE`
  (Apache-2.0).

### Verified

- API and generation tested on an Intel Arc A770 16 GB with OpenVINO
  2026.4.1 + build G and a warm `cache_mtp_vis` cache (~90-110 tok/s with
  MTP).
- Harness tested with DeepSeek Harness 0.3.0-rc.3 + dsh-localforge 0.1.5
  (local patch) with `maxTokens: 16384` and `contextWindow: 262144`.
- Upstream check on 22 December 2026: latest release 2026.5.1 does not
  include the patch; `master` includes only build E.
