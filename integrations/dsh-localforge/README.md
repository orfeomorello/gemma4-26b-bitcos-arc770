# DeepSeek Harness + dsh-localforge integration

This folder documents how the server was tested with DeepSeek Harness and the
`dsh-localforge` plugin. No third-party code is redistributed here.

Tested configuration:

- DeepSeek Harness `0.3.0-rc.3`
- `dsh-localforge` `0.1.5` (with the local changes listed below)
- Server: `http://127.0.0.1:1234`, model `gemma-4-26b-a4b-ternary-ov`

## Why the plugin was patched

With the stock plugin the harness sent `max_tokens=4096` (default), so the
thinking channel plus the answer shared a 4096-token budget. On longer turns
the reasoning alone consumed most of it and the reply stopped with
`finish_reason="length"`, shown by the harness as "Output token limit reached".
The background analysis is summarized in `docs/harness-localforge.md`.

Local fixes applied to the plugin inside the harness profile
(`<profile>/node_modules/dsh-localforge`, package version still 0.1.5):

1. `lib/config/schema.js`: default max output tokens raised from 4096 to 16384
   (`DEFAULT_MAX_TOKENS = 16384`).
2. `lib/discovery/fetcher.js`: read model metadata (`readModelMetadata`) from
   `/api/v0/models` and from the `/v1/models` fallback; reads context
   (`loaded_context_length` when `state == "loaded"`, then `max_context_length`,
   `context_length`, `max_model_len`), vision and max output tokens
   (`max_output_tokens`, `max_completion_tokens`, `max_tokens`).
3. `lib/lifecycle/reasoning.js`: `THINK_BUDGET_PATTERNS` matches `/gemma-?4/i`;
   `applyReasoningBudget` sends `think_budget` for Gemma 4
   (Low=1024, Medium=4096, High=16384) and `enable_thinking: false` for Off.
4. `lib/adapter/chat-completions.js`: uses the discovered metadata for
   `contextWindow`, `defaultMaxTokens`, vision and reasoning budget.

Because the files live in `node_modules`, they are overwritten by any plugin
reinstall or update. After an update check that:

- `fetcher.js` contains `readModelMetadata`;
- `reasoning.js` contains `THINK_BUDGET_PATTERNS` and `/gemma-?4/i`;
- `schema.js` has a default max output of 16384 or the profile override below
  is present.

If the checks fail, reapply the changes or rely on the profile override in
`cordis.patch.example.yml`, which pins `maxTokens: 16384` and
`contextWindow: 262144` for `gemma-4-26b-a4b-ternary-ov` independently of the
plugin defaults.

## Profile configuration

`cordis.patch.example.yml` contains the `llm-localforge` entries used during
testing (default context 262144, default max output 16384, per-model override
with `vision: true`, and `agent-default-model` pointing to localforge).

The server clamps positive reasoning budgets to leave room for the answer, so
even if the plugin sends `think_budget=16384` with a smaller `max_tokens`, the
answer still fits (see `docs/usage.md`).

## Server-side compatibility

The server exposes:

- `GET /health` with `status`, `model`, `device`, `context_length`, `vision`;
- `GET /v1/models` with `context_length`, `max_context_length`,
  `max_model_len`, `max_output_tokens`, `vision`, `capabilities`;
- `GET /api/v0/models` in LM Studio format, with `state: "loaded"` and
  `loaded_context_length` so the plugin's `ensureLoaded` does not try to load
  the model again;
- `reasoning_content` separated from `content`,
  `usage.completion_tokens_details.reasoning_tokens`, and
  `think_budget` / `enable_thinking` / `reasoning_effort` handling;
- canonical Gemma 4 tool calling: `tools` declarations in the prompt,
  `tool_calls` and `role: "tool"` round-trips, SSE `delta.tool_calls` and
  `finish_reason: "tool_calls"`, with generation stopped at `<tool_call|>`.

The plugin already serializes `tools` and translates `delta.tool_calls`, so
tool calling works without additional plugin changes. Tested with the full
36-tool harness context (~14.2k prompt tokens) and with a complete
tool-call -> tool-result -> answer round-trip. `tests\smoke.ps1` includes
non-streaming and streaming tool-call checks.

The server returns tool calls; the harness executes the tools. With thinking
off the model can generate imperfect arguments (for example wrong PowerShell
property names); the call is still delivered and the harness reports the tool
error, so the model can retry.

## Practical limitations with Gemma 4 26B-A4B BITCOS

- **`dsh-localforge` `0.1.6+`** includes the required plugin fixes natively
  (16,384 `defaultMaxTokens`, Gemma 4 `think_budget` / `capabilities.thinking`
  discovery, SSE `: keepalive` pulsing with real `idleWatchdog` enforcement,
  and `\n\n` joining for multi-block `system` prompts).
- **What works:** simple single-step tool round-trips (`read`, `glob`,
  explicit `pwsh` commands) and document/PDF/vision analysis work end-to-end.
- **What does not work reliably:** `apply_patch` and autonomous multi-step
  coding workflows. Because `dsh` steers the model toward `apply_patch` with a
  custom patch DSL (`*** Begin Patch` / `*** Move to:` / `*** End Patch`),
  this 4B-active mixed-ternary model frequently invents directives or echoes
  schema text into a repetition loop (especially with `--think off`).
- For file operations in `dsh`, explicitly ask for `pwsh` or use a larger
  coding-oriented model for autonomous edits.
