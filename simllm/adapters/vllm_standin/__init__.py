"""Run the vLLM adapter from end to end without vLLM.

The adapter plugs into vLLM: its executor derives from a vLLM class, fills in
vLLM types, and is driven by vLLM's engine loop. This package holds stand-ins
for those parts, transcribed from vLLM 0.27.1, so the same adapter code runs on
a machine with neither vLLM nor torch nor a GPU::

    with standin_vllm() as adapter:
        adapter.configure(config=adapter.SimExecutorConfig(gpu="b100"))
        engine = StandinEngine(
            standin_config(tensor_parallel_size=4), adapter.SimExecutor
        )
        engine.add_request("req-0", prompt_token_ids=range(64), max_tokens=3)
        engine.run()
        records = engine.model_executor.step_records

The stand-ins cover what an executor and a stat logger can observe: the
initialization calls, the schedule of every step, the order of execute, sample
and update calls with one or several pipeline stages, and the statistics handed
to a logger. They are for tests and for development. Nothing in the adapter
imports this package, and a deployment always runs on vLLM itself.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from types import ModuleType
from typing import Any

from simllm.adapters.vllm_standin import transcribed
from simllm.adapters.vllm_standin.config import small_llama, standin_config
from simllm.adapters.vllm_standin.engine import StandinEngine

__all__ = ["StandinEngine", "small_llama", "standin_config", "standin_vllm"]

_ADAPTER = "simllm.adapters.vllm"

#: where the adapter looks for each transcribed name
_CONTENTS: dict[str, tuple[str, ...]] = {
    "vllm.distributed.utils": ("get_pp_indices",),
    "vllm.v1.core.sched.output": (
        "CachedRequestData",
        "NewRequestData",
        "SchedulerOutput",
    ),
    "vllm.v1.executor.abstract": ("Executor",),
    "vllm.v1.kv_cache_interface": ("FullAttentionSpec", "KVQuantMode"),
    "vllm.v1.metrics.loggers": ("StatLoggerBase",),
    "vllm.v1.metrics.stats": (
        "FinishedRequestStats",
        "IterationStats",
        "PrefixCacheStats",
        "PromptTokenStats",
        "SchedulerStats",
    ),
    "vllm.v1.outputs": ("ModelRunnerOutput",),
    "vllm.v1.worker.worker_base": ("CompilationTimes",),
}


@contextmanager
def standin_vllm() -> Iterator[ModuleType]:
    """Put the stand-ins in place of vLLM and yield the adapter bound to them.

    The adapter picks its base classes when it is imported, so it is imported
    afresh here, and the yielded package is a different one from the
    ``simllm.adapters.vllm`` outside. Take every adapter name from it, or import
    the adapter inside the ``with`` block. An installed vLLM is hidden meanwhile.
    On exit every module is the object it was before. Other threads must not
    import the adapter while the block runs.
    """

    parent = importlib.import_module("simllm.adapters")
    missing = object()
    outer_adapter = vars(parent).get("vllm", missing)
    outer_modules = {name: sys.modules[name] for name in _replaced_module_names()}
    try:
        _drop_replaced_modules()
        sys.modules.update(_standin_modules())
        yield importlib.import_module(_ADAPTER)
    finally:
        _drop_replaced_modules()
        sys.modules.update(outer_modules)
        if outer_adapter is missing:
            vars(parent).pop("vllm", None)
        else:
            parent.vllm = outer_adapter


def _replaced_module_names() -> list[str]:
    return [
        name
        for name in sys.modules
        if name in ("vllm", _ADAPTER) or name.startswith(("vllm.", f"{_ADAPTER}."))
    ]


def _drop_replaced_modules() -> None:
    for name in _replaced_module_names():
        del sys.modules[name]


def _standin_modules() -> dict[str, ModuleType]:
    from simllm.adapters.vllm._version import PINNED_VLLM_VERSION

    # a record that names its framework must not pass for one from vLLM itself
    modules = {"vllm": _module("vllm", {"__version__": f"{PINNED_VLLM_VERSION}+standin"})}
    for name, contents in _CONTENTS.items():
        parts = name.split(".")
        for depth in range(2, len(parts) + 1):
            path = ".".join(parts[:depth])
            if path not in modules:
                modules[path] = _module(path, {})
                setattr(modules[".".join(parts[: depth - 1])], parts[depth - 1], modules[path])
        vars(modules[name]).update({key: getattr(transcribed, key) for key in contents})
    return modules


def _module(name: str, contents: Mapping[str, Any]) -> ModuleType:
    # a package without a search path: any other submodule is reported missing
    module = module_from_spec(ModuleSpec(name, None, is_package=True))
    vars(module).update(contents)
    return module
