# Upstream notes: status of the build G patch in OpenVINO

Last checked: 22 December 2026.

## Summary

| Ref | Build G patch | Notes |
|---|---|---|
| Latest GitHub release (`2026.5.1`) | **not included** | the fix is not in the release branch |
| `master` | **partial** | only build E (no host wait on in-order queues) is merged |
| `releases/2026/5` branch | not included | no build E either |

The follow-up changes needed for the model (custom-op output shape rule from
the cache, u2 multi-row GEMV for speculative verify/MTP) were still under
review or closed unmerged at the time of writing, so a source build remains
necessary.

Related upstream activity (status at the time of writing):

- PR openvino#39378 (build E: skip host wait on in-order queues) was merged
  into `master` on 26 November 2026 (merge commit `651875ea...`).
- PR openvino#39346 and openvino#39347 are still open.
- PR openvino#39059 and openvino#39058 were closed without merge.

Because upstream history changes, treat these numbers as a snapshot and check
with the script:

```powershell
.\scripts\build_openvino.ps1 -Action check
```

## How detection works

`scripts/build_openvino.ps1` keeps a list of patch markers: for each file
touched by the patch, a string that only exists after the patch is applied.
Eleven markers cover the 12 files of the consolidated patch
(`fully_connected_kernel_bf_tiled.cpp` is covered by the GEMV/selector checks):

| File | Marker |
|---|---|
| `.../primitives/custom_gpu_primitive.hpp` | `output_static_dims` |
| `.../graph/fully_connected.cpp` | `u2 && batch_size <= 4` |
| `.../graph/graph_optimizer/prepare_buffer_fusing.cpp` | `is_type<assign>()` |
| `.../graph/impls/cpu/assign.cpp` | `is_the_same_buffer` |
| `.../graph/impls/cpu/read_value.cpp` | `has_other && !has_kv` |
| `.../graph/include/custom_gpu_primitive_inst.h` | `output_shape_src` |
| `.../graph/primitive_inst.cpp` | `data_types::u2 && batch_size > 4` |
| `.../kernel_selector/cl_kernels/fully_connected_gpu_gemv.cl` | `GEMV_M` |
| `.../kernels/fully_connected/fully_connected_kernel_gemv.cpp` | `gemv_u2_max_rows` |
| `.../kernels/fully_connected/fully_connected_kernel_selector.cpp` | `GetNaiveBestKernel(params, KernelType::FULLY_CONNECTED)` |
| `.../plugin/ops/custom.cpp` | `outStaticDims` |

For each ref the script fetches the raw files from
`raw.githubusercontent.com/openvinotoolkit/openvino/<ref>/<path>`. The remote
probe stops at the first missing marker (fast check); the local probe (used for
the source tree) checks every marker with `Select-String`.

`-Action check` tests the latest GitHub release and `master` (plus `-OvRef` if
given) and reports per ref whether the patch is complete or which file is
missing first.

`-Mode auto` (default) tests only the latest release tag (or `-OvRef`).

## When upstream includes the patch

No change to the scripts is needed:

1. `.\scripts\build_openvino.ps1 -Action check` reports
   `build G patch ALREADY INCLUDED` for the ref.
2. `.\scripts\build_openvino.ps1` (`-Mode auto`) or
   `-Mode prebuilt` installs the official wheel `openvino==<version>` from
   PyPI into the venv, copies its
   `openvino_intel_gpu_plugin.dll` to `<data>\_openvino\patched\`, verifies
   `import openvino`, and writes `<data>\_openvino\installed.json` with
   `mode: "prebuilt"`, `ref`, `version` and `plugin_sha256`.
3. `.\scripts\gemma4.ps1` keeps using the installed runtime: the marker file
   exists, so no source build is required and no compilation is needed.

Note: the first server start after switching to a different plugin DLL is
cold, because `plugin_guard` clears the active cache when the plugin hash
changes.

If the official wheel version does not exist on PyPI yet (for example the
patch is only on `master`), pass an explicit released `-OvRef` or wait for the
release; `-Mode prebuilt -OvRef <tag>` installs `openvino==<tag-without-v>`.

## Caveats of the marker heuristic

- Markers are plain strings; an upstream refactor can change them and make
  the probe report a false negative (the script then falls back to the source
  build, which is safe but slower).
- A false positive is unlikely but possible if upstream includes only part of
  a change that contains the marker; after switching to an official wheel run
  `tests\smoke.ps1` and a longer generation to confirm output quality on a
  warm cache.
- If upstream changes the marker strings, update the `$PatchMarkers` list in
  `scripts/build_openvino.ps1` together with the docs.

## Why not a third-party prebuilt plugin

The Hugging Face model package ships an OpenVINO wheel and a GPU plugin
compiled by the author from official source with the same build G patch. They
are kept only as a fallback (`-AllowBundledRuntime`) and for reference; the
default path compiles from official source (or uses the official wheel once
the patch lands upstream), so no third-party prebuilt DLL is required.

## Licenses

- OpenVINO: Apache-2.0, Copyright (c) Intel Corporation.
- Model package, server, ops and patch: Apache-2.0, TheSanchezian.
- Gemma 4 base model: Apache-2.0, Google DeepMind.

See `NOTICE` for the full attribution.
