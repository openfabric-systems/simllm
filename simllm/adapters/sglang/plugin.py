"""SGLang plugin that installs :class:`SimTpModelWorker` without a fork.

SGLang discovers setuptools entry points in the ``sglang.srt.plugins`` group
and runs them inside ``run_scheduler_process`` before the ``Scheduler`` is
constructed, exactly so a plugin can override scheduler dependencies.
SimLLM declares :func:`register` as that entry point (see pyproject.toml),
and it applies a ``REPLACE`` hook on ``Scheduler.init_tp_model_worker``, the
same construction point where SGLang swaps in its MLX worker.

Two independent gates keep this inert unless explicitly requested:

- ``SIMLLM_SGLANG_ENABLE=1`` must be set, because SGLang loads *every*
  discovered plugin when its own ``SGLANG_PLUGINS`` allowlist is unset;
  without this gate, merely having simllm installed in an SGLang venv would
  hijack every real run.
- SGLang's ``SGLANG_PLUGINS=simllm`` allowlist works as an additional
  opt-in when other plugins are present.
- ``SIMLLM_SGLANG_ORACLE_CAPTURE=1`` installs observation-only KV hooks and
  never replaces the stock worker. It is mutually exclusive with the
  simulated-worker gate.

:func:`install` is the in-process alternative for drivers that construct
the scheduler themselves (tests, notebooks): it applies the same
replacement directly.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from simllm.core.precision import (
    FrameworkLevel,
    PrecisionConfig,
    RequestOutcomeLevel,
    check_precision_selection,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ENABLE_ENV",
    "ORACLE_ENABLE_ENV",
    "install",
    "register",
    "selected_plugin_precision_levels",
]

ENABLE_ENV = "SIMLLM_SGLANG_ENABLE"
ORACLE_ENABLE_ENV = "SIMLLM_SGLANG_ORACLE_CAPTURE"

#: dotted path of the method the plugin replaces, at the pinned commit
HOOK_TARGET = "sglang.srt.managers.scheduler.Scheduler.init_tp_model_worker"


def _init_sim_tp_model_worker(scheduler: Any) -> None:
    """Replacement for ``Scheduler.init_tp_model_worker``.

    Mirrors the original's ``worker_kwargs`` exactly (verified at the
    pinned commit) and sets the one attribute the original sets. Only a
    worker with a KV service by layers then follows the scheduler.
    """
    from simllm.adapters.sglang.worker import SimTpModelWorker

    scheduler.tp_worker = SimTpModelWorker(
        server_args=scheduler.server_args,
        gpu_id=scheduler.ps.gpu_id,
        ps=scheduler.ps,
        nccl_port=scheduler.nccl_port,
    )
    scheduler.tp_worker.follow(scheduler)


def enabled(env: Any = None) -> bool:
    """Whether the activation gate is set."""
    env = os.environ if env is None else env
    return env.get(ENABLE_ENV, "") == "1"


def selected_plugin_precision_levels(
    env: Any = None,
    precision: PrecisionConfig | None = None,
) -> dict[str, Any]:
    """Report the seams selected by SGLang plugin activation environment flags."""

    env = os.environ if env is None else env
    oracle_active = env.get(ORACLE_ENABLE_ENV, "") == "1"
    simulation_active = enabled(env)
    if oracle_active and simulation_active:
        raise RuntimeError(
            f"{ORACLE_ENABLE_ENV}=1 is mutually exclusive with {ENABLE_ENV}=1"
        )
    return check_precision_selection(
        precision,
        framework=FrameworkLevel.MODEL_RUNNER if simulation_active else None,
        request_outcome=(
            RequestOutcomeLevel.FRAMEWORK_CPU_ORACLE if oracle_active else None
        ),
        selection_source="sglang.plugin",
    )


def register(*, precision: PrecisionConfig | None = None) -> None:
    """Entry point for SGLang's ``sglang.srt.plugins`` group.

    A no-op unless exactly one explicit simulation or oracle gate is active,
    so an installed simllm never changes a real deployment by accident.
    """
    selected_plugin_precision_levels(os.environ, precision=precision)
    oracle_active = os.environ.get(ORACLE_ENABLE_ENV, "") == "1"
    simulation_active = enabled()
    if oracle_active and simulation_active:
        raise RuntimeError(
            f"{ORACLE_ENABLE_ENV}=1 is mutually exclusive with {ENABLE_ENV}=1"
        )
    if oracle_active:
        from simllm.adapters.sglang.oracle import register_oracle_hooks

        register_oracle_hooks()
        logger.info("simllm SGLang framework-oracle observation hooks active")
        return
    if not simulation_active:
        logger.info(
            "simllm SGLang plugin present but inactive (%s and %s != 1)",
            ENABLE_ENV,
            ORACLE_ENABLE_ENV,
        )
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(HOOK_TARGET, _init_sim_tp_model_worker, HookType.REPLACE)
    logger.info("simllm SGLang plugin active: %s replaced", HOOK_TARGET)


def install(*, precision: PrecisionConfig | None = None) -> None:
    """Apply the replacement directly, for in-process scheduler drivers.

    Unlike :func:`register` this ignores the environment gate: calling it
    is itself the explicit opt-in.
    """
    check_precision_selection(
        precision,
        framework=FrameworkLevel.MODEL_RUNNER,
        selection_source="sglang.plugin",
    )
    from sglang.srt.managers.scheduler import Scheduler

    Scheduler.init_tp_model_worker = _init_sim_tp_model_worker
    logger.info("simllm SGLang worker installed on Scheduler directly")
