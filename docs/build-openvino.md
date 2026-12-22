# OpenVINO build (official source + build G patch)

`scripts/build_openvino.ps1` prepares the OpenVINO runtime used by the server.
It never downloads third-party prebuilt DLLs: it either installs the official
OpenVINO wheel from PyPI (when the build G patch is already included upstream)
or compiles the official `openvinotoolkit/openvino` source at the pinned commit
and applies `patches/openvino_2026.4.1_buildG.patch` locally.

## Why a patched build is needed

The stock OpenVINO 2026.4.1 GPU plugin is not enough for the Gemma 4 26B BITCOS
Mixed-Ternary model:

| Part | Content | Effect if missing |
|---|---|---|
| build D | custom-op: output shape rule from the cache/program sharing; u2 GEMV multi-row 2..4 (`GEMV_M`) for speculative verify/MTP; selector/FC/bf_tiled | wrong output (gibberish), crashes or slowness |
| build E | `assign.cpp` / `read_value.cpp`: no host wait on in-order queues (upstream PR openvino#39378) | serialization/stalls |
| build F | `prepare_buffer_fusing.cpp`: allows Assign and skips in-place copies | wrong in-place state |
| build G | `read_value`: marks the in-place state | wrong output with MTP / recurrent state |

Without the complete build D the model produces wrong output; without F/G the
in-place state is wrong; without the custom-op fix the warm cache crashes
(`0xc0000005`).

The consolidated patch `patches/openvino_2026.4.1_buildG.patch` (D+E+F+G, 12
files) is applied to the source tree by the script:

```text
src/plugins/intel_gpu/include/intel_gpu/primitives/custom_gpu_primitive.hpp
src/plugins/intel_gpu/src/graph/fully_connected.cpp
src/plugins/intel_gpu/src/graph/graph_optimizer/prepare_buffer_fusing.cpp
src/plugins/intel_gpu/src/graph/impls/cpu/assign.cpp
src/plugins/intel_gpu/src/graph/impls/cpu/read_value.cpp
src/plugins/intel_gpu/src/graph/include/custom_gpu_primitive_inst.h
src/plugins/intel_gpu/src/graph/primitive_inst.cpp
src/plugins/intel_gpu/src/kernel_selector/cl_kernels/fully_connected_gpu_gemv.cl
src/plugins/intel_gpu/src/kernel_selector/kernels/fully_connected/fully_connected_kernel_bf_tiled.cpp
src/plugins/intel_gpu/src/kernel_selector/kernels/fully_connected/fully_connected_kernel_gemv.cpp
src/plugins/intel_gpu/src/kernel_selector/kernels/fully_connected/fully_connected_kernel_selector.cpp
src/plugins/intel_gpu/src/plugin/ops/custom.cpp
```

## Requirements

| Item | Notes |
|---|---|
| git | clones the pinned commit and the submodules |
| CMake 3.26+ | on PATH |
| Visual Studio 2022 Build Tools | MSVC v143 + MSBuild, generator `Visual Studio 17 2022` |
| Intel oneAPI Base Toolkit | `C:\Program Files (x86)\Intel\oneAPI\setvars.bat` |
| Python 3.12 venv | `<data>\venv`, created by `scripts/gemma4.ps1 -Action setup` |
| Disk | ~45 GB free for a source build from scratch (source ~2.5 GB, build ~11.5 GB) |
| Internet | GitHub (source + upstream check), PyPI (wheel build requirements / official wheel) |

The `prebuilt` path needs only the venv and Internet access (no compiler,
no oneAPI, no 45 GB).

## Usage

```powershell
# default: auto-detect, then build from source + install
.\scripts\build_openvino.ps1

# everything inside an existing installation folder
.\scripts\build_openvino.ps1 -DataDir D:\gemma4
```

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `-Action` | `auto` | `auto`, `status`, `check`, `source`, `configure`, `build`, `install` |
| `-Mode` | `auto` | `auto` = official wheel if the patch is upstream, else source; `source` = always compile; `prebuilt` = official wheel only (error if the patch is missing, unless `-Force`) |
| `-OvRef` | latest GitHub release | OpenVINO tag/ref to check or install |
| `-DataDir` | `<repo>\runtime` | data folder (venv, `_openvino`, logs) |
| `-Jobs` | `12` | build parallelism |
| `-Force` | off | redo the phase from scratch; with `-Mode prebuilt` accept a wheel without the patch (not recommended) |

### Actions

| Action | What it does |
|---|---|
| `status` | source commit, patch presence in the source, CMake configure state, built wheel and whether it matches the compiled plugin, plugin SHA-256, installed OpenVINO version/devices, `installed.json` marker |
| `check` | probes the latest GitHub release, `master` (and `-OvRef` if given) for the 11 patch markers and reports whether an official version already includes build G |
| `source` | fetch commit `1303842a6eb96bdc24ae6f308f6576849a5accff`, submodules, apply the patch |
| `configure` | install wheel build requirements and run CMake configure |
| `build` | MSBuild Release build, wheel regeneration if the plugin differs, TBB DLL injection |
| `install` | install the built wheel in the venv, sync the compiled GPU plugin, write `_openvino\installed.json` |
| `auto` | upstream check (unless `-Mode source`), then `source` -> `configure` -> `build` -> `install` |

Every phase is skipped when its result already exists and is up to date, so
the script can be re-run at any time after an interruption.

## What the source build does

1. **source**: `git init` + shallow fetch of the pinned commit into
   `<data>\_openvino\src`, `git submodule update --init --recursive --depth 1`
   (retried without `--depth` if needed). If the patch is not yet present, the
   patch is applied with `git apply --check` / `git apply` (with a
   `--ignore-whitespace` fallback). The script verifies all patch markers after
   applying.
2. **configure**: installs `src\bindings\python\wheel\requirements-dev.txt`
   in the venv, then configures CMake inside oneAPI `setvars.bat`:
   `ENABLE_INTEL_GPU=ON`, `ENABLE_PYTHON=ON`, `ENABLE_WHEEL=ON`, all other
   devices and frontends off, tests/samples/JS/ITT off.
3. **build**: `cmake --build ... --config Release --parallel <Jobs>` (20-60
   minutes the first time; the GPU plugin alone takes ~12 minutes on 12 jobs).
   If a wheel exists but its `openvino_intel_gpu_plugin.dll` differs from the
   compiled plugin, only the `ie_wheel` target is rebuilt with `--parallel 1`
   (the nested MSBuild/pip-wheel step can fail with MSB4166 with more nodes).
4. **TBB DLLs**: the CMake wheel ships TBB `.lib` files but not the runtime
   DLLs (`tbb12.dll`, `tbbbind_2_5.dll`, `tbbmalloc.dll`,
   `tbbmalloc_proxy.dll`), so `openvino.dll` would fail to load. The helper
   `tools\patch_wheel_tbb.py` inserts the 4 runtime DLLs produced by the build
   into the wheel and updates `RECORD` (SHA-256 + size).
5. **install**: removes any `openvino` package from the venv, installs the
   built wheel (`--force-reinstall --no-deps`), copies the compiled
   `openvino_intel_gpu_plugin.dll` into
   `venv\Lib\site-packages\openvino\libs\` and into
   `<data>\_openvino\patched\`, checks `import openvino`, and writes
   `<data>\_openvino\installed.json` (wheel name, SHA-256, version, devices,
   commit, patch, plugin SHA-256, install time).

`scripts/gemma4.ps1` uses the source build only when
`_openvino\installed.json` exists and OpenVINO is importable; otherwise it
stops with an error unless `-AllowBundledRuntime` is given.

## Upstream auto-detection

`-Mode auto` (default) follows this logic:

1. read the latest OpenVINO release tag from the GitHub API (or use `-OvRef`);
2. fetch the 11 patch marker files from `raw.githubusercontent.com/<ref>/...`
   and check that each contains the marker string (see `docs/upstream-notes.md`
   for the list); the probe stops at the first missing marker;
3. if every marker is present, install the official wheel
   `openvino==<version>` from PyPI, copy its GPU plugin to
   `_openvino\patched\`, and write `installed.json` with `mode: prebuilt`,
   `ref`, `version`, `plugin_sha256`;
4. otherwise (or if GitHub is unreachable) continue with the source build.

`-Mode prebuilt` refuses to install when the probe fails, unless `-Force` is
given (an official wheel without build G may produce wrong output or crash).

`-Mode source` always compiles, ignoring the upstream probe.

## Manual rebuild of the GPU plugin only

From a oneAPI environment:

```bat
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
cmake --build <data>\_openvino\build --config Release --target openvino_intel_gpu_plugin --parallel 12
```

then re-run `.\scripts\build_openvino.ps1 -Action auto` (or `build` +
`install`) to regenerate the wheel if needed and reinstall. A changed plugin
DLL makes the next server start cold: the cache guard clears the active cache
when the plugin hash changes.

## Re-applying the patch to a source tree

```powershell
git -C <data>\_openvino\src checkout -- .
git -C <data>\_openvino\src apply <repo>\patches\openvino_2026.4.1_buildG.patch
```

## Disk usage

`_openvino` takes ~14 GB (build ~11.5 GB + source ~2.5 GB). If you do not plan
to rebuild, `_openvino\build` can be removed and the installed runtime keeps
working; a later rebuild recreates it from the source. Do not delete
`_openvino\installed.json` or `_openvino\patched\` if you want `gemma4.ps1` to
keep using the source build without re-running this script.

## Logs

`<data>\logs\openvino-build-YYYYMMDD.log`; full MSBuild logs are in
`<data>\_openvino\build`.
