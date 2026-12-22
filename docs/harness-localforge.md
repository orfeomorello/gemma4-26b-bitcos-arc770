# DeepSeek Harness + dsh-localforge: truncation diagnosis and fix

The server was tested with **DeepSeek Harness 0.3.0-rc.3** and
**`dsh-localforge` 0.1.5** (locally patched). No DeepSeek Harness or
dsh-localforge code is distributed in this repository; `integrations/dsh-localforge/`
contains only notes and an example profile configuration.

## Symptom

With the stock plugin, multi-turn sessions on Gemma 4 ended with:

- `finish_reason="length"` on the server;
- "Output token limit reached" in the harness UI;
- an empty `content` with all text in `reasoning_content` when the thinking
  channel did not close before the token limit.

## Root cause

Two independent limits combined:

1. **Harness side**: the plugin sent `max_tokens=4096` by default
   (`DEFAULT_MAX_TOKENS = 4096` in `lib/config/schema.js`) and did not read
   the model's maximum output or context from the server metadata. With
   thinking on, reasoning plus answer share `max_tokens`; long turns spent
   most of the 4096 tokens thinking and were cut off with `finish_reason="length"`.
2. **Server side**: the upstream server used a fixed thinking budget and did
   not clamp it to leave room for the answer, and returned thinking and answer
   in the same `content` field, so the harness could not see how many tokens
   went to reasoning.

## Server-side changes (in `server/gemma4_server.py`)

- `reasoning_content` is separated from `content` in both non-streaming and
  streaming responses; `usage.completion_tokens_details.reasoning_tokens`
  reports the reasoning tokens.
- Adaptive thinking budget by default (`--think-budget 0`): with
  `max_tokens >= 64` the cap is `max_tokens - max(32, max_tokens // 3)`,
  leaving about one third (at least 32 tokens) for the answer; capped at
  16384. Explicit positive budgets (body `think_budget`, `--think-budget`,
  and `reasoning_effort` low/medium/high = 1024/4096/16384) are clamped to
  the same adaptive budget in chat requests.
- `think` / `enable_thinking` accept booleans, numbers and strings;
  `reasoning_effort: "none"`/`"off"` disables thinking; non-integer budgets
  return HTTP 400 (or an SSE `error` event).
- Model metadata endpoints used by the plugin: `GET /health`,
  `GET /v1/models` (`context_length`, `max_context_length`, `max_model_len`,
  `max_output_tokens`, `vision`, `capabilities`) and `GET /api/v0/models`
  (LM Studio format: `state: "loaded"`, `loaded_context_length`,
  `max_context_length`, `max_output_tokens`, `type: "vlm"`).
- Canonical Gemma 4 tool calling: `tools` declarations rendered as
  `<|tool>declaration:...<tool|>` blocks, assistant `tool_calls` and
  `role: "tool"` results rendered as `<|tool_call>` / `<|tool_response>`
  blocks, model `<|tool_call>...<tool_call|>` output parsed into
  `message.tool_calls` (JSON arguments) and SSE `delta.tool_calls`, with
  `finish_reason: "tool_calls"` and generation stopped at `<tool_call|>`.
  The prompt rendering matches Google's Gemma 4 `chat_template.jinja`
  byte-for-byte. The harness already serializes `tools` and translates
  `delta.tool_calls`, so no extra plugin patch is needed for tools.

Details of the budget rules and tool calling are in `docs/usage.md`.

## Local changes applied to dsh-localforge 0.1.5

These changes were made in the harness profile's
`node_modules/dsh-localforge` (the package version still reports 0.1.5):

| File | Change |
|---|---|
| `lib/config/schema.js` | `DEFAULT_MAX_TOKENS` raised from 4096 to **16384** |
| `lib/discovery/fetcher.js` | `readModelMetadata` reads model metadata from `/api/v0/models` with `/v1/models` fallback: context (`loaded_context_length` when `state == "loaded"`, then `max_context_length`, `context_length`, `max_model_len`), `vision`, max output (`max_output_tokens`, `max_completion_tokens`, `max_tokens`) |
| `lib/lifecycle/reasoning.js` | `THINK_BUDGET_PATTERNS` includes `/gemma-?4/i`; `applyReasoningBudget` sends `think_budget` for Gemma 4 (Low=1024, Medium=4096, High=16384) and `enable_thinking: false` for Off |
| `lib/adapter/chat-completions.js` | uses the discovered metadata for `contextWindow`, `defaultMaxTokens`, vision and reasoning budget |

## Profile configuration

`integrations/dsh-localforge/cordis.patch.example.yml` shows the entries
added to the profile patch layer (for example `<profile>/cordis.patch.yml`):

- `llm-localforge`: `defaultContextWindow: 262144`, `defaultMaxTokens: 16384`;
  model override for `gemma-4-26b-a4b-ternary-ov` with `contextWindow: 262144`,
  `maxTokens: 16384`, `vision: true`;
- `agent-default-model`: `provider: localforge`,
  `model: gemma-4-26b-a4b-ternary-ov`.

The profile override is enough to pin `maxTokens` and `contextWindow` even if
the `node_modules` changes are overwritten by a plugin update. The
`fetcher.js` and `reasoning.js` changes are needed for automatic metadata
discovery and for the reasoning-level button to send `think_budget` /
`enable_thinking`.

## Upgrade notes

Changes inside `node_modules` are lost on every plugin reinstall or update.
After an update check that:

- `lib/discovery/fetcher.js` contains `readModelMetadata`;
- `lib/lifecycle/reasoning.js` contains `THINK_BUDGET_PATTERNS` and `/gemma-?4/i`;
- `lib/config/schema.js` has the 16384 default or the profile override above
  is present.

If the checks fail, reapply the changes in your local copy or keep using the
profile override. Do not commit `node_modules` or profile files containing
personal paths or secrets.

## Verification

1. Start the server (`scripts\start_gemma4_server.bat` or
   `scripts\gemma4.ps1 -Action start`).
2. `GET /api/v0/models` returns `state: "loaded"` and
   `loaded_context_length: 262144`; `GET /v1/models` returns
   `max_output_tokens: 16384` and `vision: true`.
3. In the harness, verify the model shows context 262144 and max output 16384.
4. A long multi-turn session (for example a coding task with thinking on)
   completes without "Output token limit reached"; server log lines show
   `fin = stop` and `think=N/10923` for `max_tokens=16384`.
5. Tool calling: ask the model to inspect a file; the harness shows a tool
   call (not raw `<|tool_call>` text), executes it and sends the result back.
   Server log lines show `fin=tool_calls`, and the client receives
   `delta.tool_calls` in streaming mode. `tests\smoke.ps1` checks this with a
   small `echo` tool.

## Checking that Off really disables thinking

The composer's model menu lists `Default` before the reasoning levels when the
model declares no default effort. `Default` means "send no reasoning control",
so the server keeps its startup `--think on` behavior and thinking stays on.
Pick `Off` explicitly (the selector then shows `<model> - Off`): the plugin
sends `enable_thinking: false` and the server ends the model turn with an empty
`<|channel>thought<channel|>` block.

How to verify:

- Server log: with thinking off the line has `think_closed=True` and no
  `think=N/<limit>` part; SSE deltas contain only `content`, with no
  `reasoning_content` chunks and no `reasoning_tokens` in `usage`.
- Session log: the `request/header` event for a step started with `Off` has
  `"reasoningEffort":"none"` in `config`. If `reasoningEffort` is absent, the
  step used `Default` (thinking on).
- The choice applies to the next step; reasoning blocks already stored in the
  transcript for earlier turns remain visible as history. Selecting a level
  also saves it as the default for new sessions (`agent-default-model` in the
  profile patch), selecting `Default` removes it.

Tested against the server with non-streaming and streaming requests, with and
without the harness system prompt: `enable_thinking: false`, `think: false`
and `reasoning_effort: "none"` all return no `reasoning_content` and no
reasoning tokens.

## Known limitations

- Tool calls are generated by the model: the server renders, parses and
  returns them correctly, but the client executes them. With thinking off the
  model can produce imperfect arguments (for example a wrong PowerShell
  property or command), especially with the full 36-tool harness prompt; the
  call is still delivered and the error is surfaced by the harness. Retrying
  or enabling thinking usually helps.
- Reasoning tokens count the closing `<channel|>` token and can exceed the
  nominal cap by 2-3 tokens under MTP (the budget is checked at the start of
  each speculative batch); the log marks this with `+`.
