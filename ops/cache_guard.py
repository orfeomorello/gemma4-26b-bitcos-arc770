# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 gemma4-26b-bitcos-arc770 contributors
# Based on ops/cache_guard.py from
# TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770 (Apache-2.0).
# Local modification: plugin_guard() clears the active cache when the GPU
# plugin DLL changes (the compiled blobs are tied to the plugin build).
"""Compile-cache guard.  The OpenVINO GPU cache key ignores custom kernel (.cl) source, so a blob built from older kernels would be loaded silently.
guard(cache_dir, xml_path, py_files, kernels_dir) hashes: the model XML, every ops .py, every generated *.cl and the generated layer-config *.xml in kernels_dir
and compares with <cache_dir>\\.ops_sha256.  Missing file or mismatch -> delete ONLY *.blob in cache_dir, log one line, write the new hash.
Call it after ops.register() (kernels written) and before compile_model().

plugin_guard(base_cache, actual_cache, plugin_dll) stores the SHA-256 of the loaded GPU plugin DLL in <actual_cache>\\.plugin_sha256.
When the plugin DLL changes (or the cache has no stamp yet), the whole active cache dir is cleared (blobs, OpenCL kernel cache,
generated MTP kernels): compiled GPU blobs are tied to the plugin build (author's README: use a new, empty CACHE_DIR whenever
you change the plugin DLL).  Call it before compile_model()."""
from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path


def compute_hash(xml_path, py_files, kernels_dir=None) -> str:
    h = hashlib.sha256()

    def add(label, p):
        h.update(label.encode("utf-8") + b"\0")
        h.update(Path(p).read_bytes())
        h.update(b"\0")

    add("xml:" + Path(xml_path).name, xml_path)
    for p in sorted({str(Path(x)) for x in py_files}, key=lambda s: Path(s).name):
        add("py:" + Path(p).name, p)
    if kernels_dir and Path(kernels_dir).is_dir():
        for p in sorted(Path(kernels_dir).glob("*.cl")) + sorted(Path(kernels_dir).glob("*.xml")):
            add("k:" + p.name, p)
    return h.hexdigest()


def guard(cache_dir, xml_path, py_files, kernels_dir=None, log=print) -> int:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    new = compute_hash(xml_path, py_files, kernels_dir)
    f = cache / ".ops_sha256"
    old = f.read_text().strip() if f.exists() else None
    wiped = 0
    if old != new:
        for b in cache.glob("*.blob"):
            os.chmod(b, stat.S_IWRITE | stat.S_IREAD)  # OV writes blobs ReadOnly on Windows; unlink fails otherwise
            b.unlink()
            wiped += 1
        if wiped:
            log(f"[cache-guard] ops/XML/kernel hash changed ({(old or 'none')[:12]} -> {new[:12]}): deleted {wiped} stale *.blob in {cache}")
        f.write_text(new + "\n")
    return wiped


def _wipe_path(path: Path) -> int:
    """Delete a file or directory tree, clearing the read-only bit OpenVINO sets on Windows blobs."""
    if path.is_dir():
        n = 0
        for child in list(path.iterdir()):
            n += _wipe_path(child)
        try:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
        try:
            path.rmdir()
        except OSError:
            pass
        return n
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    except OSError:
        pass
    try:
        path.unlink()
        return 1
    except OSError:
        return 0


def plugin_guard(base_cache, actual_cache, plugin_dll, log=print) -> int:
    """Clear the active cache dir when the GPU plugin DLL differs from the one that built it."""
    plugin = Path(plugin_dll)
    if not plugin.is_file():
        return 0
    digest = hashlib.sha256(plugin.read_bytes()).hexdigest()
    actual = Path(actual_cache)
    actual.mkdir(parents=True, exist_ok=True)
    stamp = actual / ".plugin_sha256"
    old = stamp.read_text().strip().lower() if stamp.exists() else None
    if old == digest.lower():
        return 0
    removed = 0
    if old is not None or any(actual.iterdir()):
        for entry in list(actual.iterdir()):
            if entry.name == ".plugin_sha256":
                continue
            removed += _wipe_path(entry)
        log(f"[cache-guard] GPU plugin changed ({(old or 'unknown')[:12]} -> {digest[:12]}): cleared {removed} cache entries in {actual}")
    stamp.write_text(digest.lower() + "\n")
    return removed
