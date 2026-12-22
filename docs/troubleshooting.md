# Troubleshooting

All paths are relative to the data folder (`-DataDir`, default
`<repo>\runtime`; use `-DataDir D:\gemma4` for an existing installation).

## Server

### "Port 1234 is already in use"

Another server instance is running. Stop it or use another port:

```powershell
Get-NetTCPConnection -LocalPort 1234 -State Listen |
  Select-Object LocalAddress, LocalPort, OwningProcess
Get-NetTCPConnection -LocalPort 1234 -State Listen |
  ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }

.\scripts\gemma4.ps1 -Action start -Port 1235
```

### "OpenVINO with the build G patch is not installed" (missing `_openvino\installed.json`)

`gemma4.ps1` refuses to use the OpenVINO wheel and GPU plugin bundled in the
Hugging Face snapshot because the model can produce wrong output or crash on a
warm cache. Install the patched runtime first:

```powershell
.\scripts\build_openvino.ps1 -DataDir <data>
```

For a quick experiment only, `-AllowBundledRuntime` uses the bundled runtime
(not recommended).

### Server starts but generation is gibberish or crashes with 0xc0000005

The loaded GPU plugin does not contain the full build G patch (usually the
bundled plugin or a stock wheel). Check and reinstall:

```powershell
.\scripts\build_openvino.ps1 -Action status -DataDir <data>
.\scripts\build_openvino.ps1 -Action install -DataDir <data>
```

Compare `plugin_sha256` in `<data>\_openvino\installed.json` with the plugin
reported by `-Action status`. The reference plugin SHA-256 is
`7F8855825612ED6E0D990F1D260CE93A21CB15FDF95DEFD7CB8D2A357E846BE0`.

### First start takes 4-17 minutes

The JIT kernel cache is cold. This is expected: the first start with an empty
cache compiles GPU kernels for the backbone, MTP and vision. Warm starts
(`cache_mtp_vis` present) take ~25-60 s. Do not interrupt the first start.

If the start is cold again after a change, see "Cache was cleared after an
update" below.

### Cache was cleared after an update

The cache guard (`ops\cache_guard.py`) intentionally invalidates compiled
blobs:

- `guard()` deletes `*.blob` when the model XML, the `ops\*.py` files or the
  generated kernels in `cache\_kernels` change (`cache\.ops_sha256`);
- `plugin_guard()` clears the whole active cache directory when the GPU
  plugin DLL hash changes (`cache\.plugin_sha256`).

Reinstalling OpenVINO changes the plugin DLL, so the first start afterwards is
cold. `gemma4.ps1` does not overwrite `ops\*.py` in a runtime that already has
a cache folder, to avoid invalidating a warm cache.

To reset the caches explicitly (next start cold):

```powershell
.\scripts\gemma4.ps1 -Action reset-cache -DataDir <data>
```

### "vision IR not found at ...; disabling vision"

The server looks for `vision_int8_ov\vision_encoder_int8.xml` next to the
server script and in the data folder (working directory). This warning means
the file is missing from the data folder (an incomplete download, or the
server was started outside `gemma4.ps1` / `start_gemma4_server.bat` without
the data folder as working directory). Run `.\scripts\gemma4.ps1 -Action download`
or start the server from the data folder with the provided scripts. Without
vision the server uses the separate `cache` folder instead of the warm
`cache_mtp_vis`, so the first generation is also slower.

### Vision falls back to CPU or `GPU.1` is not found

On some machines OpenVINO exposes the single Arc A770 as `GPU` instead of
`GPU.0`/`GPU.1`. The server maps any unavailable `GPU*` name to the available
GPU (`GPU`, `GPU.0` or the first GPU device) and falls back to CPU only when no
GPU exists. Check `/health` (`vision` field) and the server banner
(`vision=GPU(280/70,f16)`).

### `--vision-device off` gives a slow start

With vision off the server uses a separate cache folder (`cache_mtp`), which
is compiled separately. The default (`GPU.1`, mapped to `GPU`) uses the warm
`cache_mtp_vis`.

### Empty `content` with `finish_reason="length"`

The thinking channel did not close within `max_tokens`; the reasoning is in
`reasoning_content`. Increase `max_tokens`, lower `think_budget`, or disable
thinking (`think: false`, `enable_thinking: false`, `reasoning_effort: "none"`).
With adaptive budgets the server already reserves about one third of
`max_tokens` for the answer. See `docs/usage.md`.

### `think=N/<limit>` and `N` slightly above the limit

The closing `<channel|>` token and MTP speculative batches can add 2-3 tokens
over the nominal cap; the log adds `+` in this case. This is expected.

### HTTP 400 for `think_budget` or `reasoning_effort`

`think_budget` must be an integer (`-1` unlimited, `0` adaptive, `N > 0` cap).
Non-integer values (for example `"abc"` or `1.5`) return HTTP 400, or an SSE
`error` event in streaming mode.

### Harness shows "Output token limit reached"

Use the updated profile override (`maxTokens: 16384`) and the patched
dsh-localforge; see `docs/harness-localforge.md`.

### Tool calls appear as raw `<|tool_call>` text or are not executed

The server version in this repository implements `tools` / `tool_calls`. If
the harness shows the model printing `<|tool_call>call:...` as plain text and
nothing is executed, an older `gemma4_server.py` (without tool support) is
probably running: it ignored `tools`, dropped `role: "tool"` messages and did
not parse tool-call blocks. Update `server\gemma4_server.py` (and the copy in
the data folder if you run the server from there), restart the server and
check with `.\tests\smoke.ps1`, which includes non-streaming and streaming
tool-call checks.

In the server log the request ends with `fin=tool_calls`; clients receive
`message.tool_calls` (JSON) or SSE `delta.tool_calls`, then send the result
back as a `role: "tool"` message.

If the tool is called but fails or the arguments look wrong (for example a
non-existent PowerShell property or cmdlet), the server side is working: the
model generated imperfect arguments. Retry the request or enable thinking
(`--think on` or `enable_thinking: true`); with thinking off reasoning quality
is lower. The raw `<|tool_call>` text never reaches the harness when the
current server is running.

## Setup and download

### `-HfToken` rejected or download fails

The model repository is public: no token is needed. If `HF_TOKEN` is set in
the environment with an invalid or expired token, remove it for the session
(`Remove-Item Env:HF_TOKEN`) or pass a valid one with `-HfToken`. Never store
tokens in scripts or commit them.

### Download interrupted

Run `.\scripts\gemma4.ps1 -Action download` (or `-Action auto`) again: it
compares local files with the Hugging Face repository and resumes the partial
files. Sizes and hashes are verified against the remote metadata.

### "Python 3.12" not found or venv broken

Install 64-bit Python 3.12 (the wheel is `cp312`) and ensure `py -3.12` or
`python` works. To rebuild the venv: `.\scripts\gemma4.ps1 -Action setup -Force`
(recreates the venv inside the data folder only).

### Not enough disk space

| Folder | Typical size |
|---|---|
| `<data>\_openvino\build` | ~11.5 GB (only needed to rebuild) |
| `<data>\_openvino\src` | ~2.5 GB |
| `<data>\model` | ~9-10 GB (required) |
| `<data>\cache_mtp_vis` | ~9 GB (warm cache; required for fast start) |
| `<data>\vision_int8_ov` + `mtp` | ~0.8 GB (required for vision/MTP) |
| `<data>\venv` | ~0.4 GB |

If you do not plan to rebuild, `_openvino\build` can be removed; the installed
runtime keeps working. Use `tools\analyze-folder.ps1 -Path <data>` for a full
breakdown. A source build from scratch needs ~45 GB free.

## OpenVINO build

### "DLL load failed while importing _pyopenvino" after a source build

The wheel is missing the oneTBB runtime DLLs. The script adds them with
`tools\patch_wheel_tbb.py`; re-run `.\scripts\build_openvino.ps1 -Action install`.
If the DLLs are not found, check that the build produced
`tbb12.dll`, `tbbbind_2_5.dll`, `tbbmalloc.dll`, `tbbmalloc_proxy.dll` under
`_openvino\src\bin\intel64\Release` or `_openvino\src\build_python*\libs.tbb\runtime\3rdparty`.

### Wheel regeneration fails with MSB4166

The `ie_wheel` target starts a nested MSBuild for `pip wheel`; it is run with
`--parallel 1` by the script. Re-run `-Action build`: it resumes from already
built targets.

### "Prerequisites not satisfied"

The source path checks git, CMake, oneAPI `setvars.bat`, the venv Python and
at least 45 GB free. Install the missing tool or free space, then re-run. The
`-Mode prebuilt` path needs none of them.

### Patch not applied / `git apply` fails

The script tries `git apply --check`, then restores tracked files and retries,
then `--ignore-whitespace`. If it still fails, the source tree is not at the
pinned commit: run `-Action source -Force` to re-fetch it. Check
`-Action status` for the expected commit `1303842a6eb`.

### Build interrupted

Re-run `.\scripts\build_openvino.ps1`. Completed phases (source, configure,
build targets, wheel, install) are skipped or resumed.

### `-Mode prebuilt` errors

`prebuilt` only accepts an official wheel when all patch markers are present
upstream (see `docs/upstream-notes.md`). Use the default `-Mode auto` or
`-Mode source` to build from source.

## Logs and diagnostics

- `<data>\logs\setup-YYYYMMDD.log`: `gemma4.ps1` steps
- `<data>\logs\openvino-build-YYYYMMDD.log`: OpenVINO build steps
- `<data>\logs\server.out.log`, `<data>\logs\server.err.log`: server output
- `.\tools\analyze-folder.ps1 -Path <data>` or
  `-Path <data> -ExportCsv <data>\logs\folders.csv`: disk usage report
- `.\tests\smoke.ps1 -BaseUrl http://127.0.0.1:1234`: endpoint and chat checks
