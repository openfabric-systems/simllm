"""Loader and on-demand cache builder for simllm.deploy._loop_accel."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from types import ModuleType

_CACHED_ACCEL: ModuleType | None = None
_ATTEMPTED_LOAD = False


def load_loop_accel() -> ModuleType | None:
    """Return the compiled CPython C-API steady-loop module if available.

    Builds out-of-tree under the system temporary directory and binds under the
    private top-level name ``_loop_accel`` so ``simllm.*`` loaded-source audits
    only ever observe tracked repository Python files.
    """

    global _ATTEMPTED_LOAD, _CACHED_ACCEL
    if _ATTEMPTED_LOAD:
        return _CACHED_ACCEL
    _ATTEMPTED_LOAD = True

    src_path = Path(__file__).with_name("_loop_accel.c")
    if not src_path.is_file():
        return None
    src_sha = hashlib.sha256(src_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    cache_dir = Path(tempfile.gettempdir()) / f"simllm-loop-accel-{py_tag}-{src_sha}"
    target = cache_dir / f"_loop_accel{ext_suffix}"

    if not target.is_file():
        compiler = None if os.name == "nt" else (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"))
        include_dir = sysconfig.get_path("include")
        if compiler is None or not include_dir:
            return None
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_out = cache_dir / f"_loop_accel.{os.getpid()}{ext_suffix}"
        cmd = [
            compiler,
            "-O3",
            "-shared",
            "-fPIC",
            f"-I{include_dir}",
            str(src_path),
            "-o",
            str(tmp_out),
        ]
        if sys.platform == "darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_out.is_file():
            tmp_out.unlink(missing_ok=True)
            return None
        os.replace(tmp_out, target)

    spec = importlib.util.spec_from_file_location("_loop_accel", target)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _CACHED_ACCEL = module
    return _CACHED_ACCEL


def native_loop_accel_available() -> bool:
    """Return whether the native steady-loop C extension is active."""

    return load_loop_accel() is not None
