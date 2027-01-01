"""SGLang TP model worker that replaces model execution with a simulated GPU.

Pinned to SGLang main at commit ``bfeae4e`` (2026-08-24). The seam is the TP
worker: the scheduler constructs it in ``Scheduler.init_tp_model_worker``,
the same point where SGLang swaps in its MLX worker on Apple Silicon, and
SGLang's plugin framework can replace that method without a fork (see
:mod:`simllm.adapters.sglang.plugin`)::

    SIMLLM_SGLANG_ENABLE=1 SIMLLM_SGLANG_MODE=virtual SIMLLM_SGLANG_GPU=b100 \\
    SIMLLM_SGLANG_STEP_RECORDS=... \\
    python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B \\
        --disable-overlap-schedule --max-total-tokens 32768

The scheduler, RadixCache prefix matching, token/request pool accounting and
retraction logic all run for real; only model execution is fabricated. Every
``forward_batch_generation`` call becomes one
:class:`simllm.core.StepRecord`, handed to an injected sink, accumulated on
the worker, and streamed to the configured JSONL.

This module must stay importable without SGLang: the ``sglang`` imports live
in a guarded block and inside methods.

==============================  ==============================================
Environment variable            Meaning (default)
==============================  ==============================================
``SIMLLM_SGLANG_ENABLE``        ``1`` activates the plugin hook that installs
                                this worker; any other value leaves SGLang
                                untouched (unset). Read by the plugin, listed
                                here for completeness.
``SIMLLM_SGLANG_MODE``          ``virtual`` returns immediately and reports
                                sim-native timings; ``paced`` sleeps the
                                estimated step latency so SGLang's own
                                wall-clock metrics stay meaningful
                                (``virtual``).
``SIMLLM_SGLANG_GPU``           GPU envelope for the default roofline
                                estimate: ``a100``, ``h100``, ``h200``,
                                ``b100`` or ``b200`` (``b100``).
``SIMLLM_SGLANG_PEAK_FLOPS``    override the envelope's dense FLOP/s (unset).
``SIMLLM_SGLANG_MEM_BANDWIDTH`` override the envelope's HBM bytes/s (unset).
``SIMLLM_SGLANG_EFFICIENCY``    roofline derate in (0, 1] (``0.7``).
``SIMLLM_SGLANG_HOST_INIT_PS``  per-step host initiation delay in ps (``0``).
``SIMLLM_SGLANG_TOKEN_ID``      token id fabricated for every generated token
                                (``vocab_size // 2``).
``SIMLLM_SGLANG_SAMPLE_IDENTITY``
                                ``0`` selects the compatibility path in which
                                ``StepRecord.num_sampled`` and
                                ``sampled_request_ids`` stay absent, so every
                                scheduled row is read as having produced a
                                token; any other value keeps the exact
                                sampled identity (``1``).
``SIMLLM_SGLANG_REPLAY_RUN``    joined pre-play replay run (JSON) whose
                                predefined token IDs are served instead of the
                                fabricated one; unset keeps the fabricated
                                path exactly (unset).
``SIMLLM_SGLANG_STEP_RECORDS``  JSONL path for the step records; each record
                                is appended the moment its step completes
                                (unset).
``SIMLLM_SGLANG_COMMUNICATOR_TP_SIZE``
                                logical TP group size for the optional
                                zero-time communicator observation; unset
                                preserves the existing worker exactly.
``SIMLLM_SGLANG_COMMUNICATOR_EVENTS``
                                JSONL path for communicator events from the
                                scheduler process; requires the logical TP
                                size (unset).
``SIMLLM_SGLANG_PROJECT_COMMUNICATOR``
                                ``1`` projects each simulated communicator
                                ``CollectiveWork`` (with provider step compute)
                                through an attached observation step sink;
                                ``0`` keeps zero-time communicator events
                                untouched (``0``).
``SIMLLM_SGLANG_REQUIRE_TP_SHARD_MATCH``
                                ``1`` requires the worker's executed SGLang
                                ``tp_size`` to match the attached step sink's
                                declared ``tp_ranks`` width and per-rank
                                ``ModelDims`` head/FFN shard; ``0`` keeps the
                                diagnostic compatibility path (``0``).
``SIMLLM_SGLANG_KV_SERVICE``    ``per-layer`` reports what the scheduler does
                                to its KV slots, and the KV reads and writes
                                of every layer, to a step sink that serves
                                them; ``in-kernel`` leaves the reads in the
                                time of the kernels and has no writes
                                (``in-kernel``, see
                                :mod:`simllm.adapters.sglang.layer_kv`).
==============================  ==============================================

The simulated KV pool size comes from SGLang's own ``--max-total-tokens``
flag (falling back to the model context length), so KV pressure, radix
eviction and retraction respond to it exactly as in production.

Configurations the fabricated token would silently corrupt are refused
loudly instead: a batch with ``return_logprob`` raises (the fabricated
``LogitsProcessorOutput`` has no logprobs and SGLang dereferences them
unguarded), and speculative decoding never reaches this worker because the
scheduler only routes ``spec_algorithm.is_none()`` runs through the plain TP
worker (SGL-5 in docs/modules/adapters-sglang.md).

Completion visibility: the worker never sees finish decisions (SGLang
applies EOS / ``max_new_tokens`` in ``process_batch_result`` after the
forward returns), so ``finished_request_ids`` is always empty and a record
consumer infers a request's completion from the last record that schedules
it, the same convention as the vLLM adapter's in-process path.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Protocol, runtime_checkable

from simllm.adapters.layer_kv import (
    KV_SERVICE_IN_KERNEL,
    KV_SERVICE_PER_LAYER,
    KvServiceStepSink,
)
from simllm.adapters.sglang._version import PINNED_SGLANG_COMMIT
from simllm.adapters.sglang.communicator import (
    FLOAT32,
    SGLANG_TP_PAYLOAD_BYTES,
    GroupCoordinatorEvent,
    GroupCoordinatorEventStream,
    GroupCoordinatorObserver,
    ShapeTensor,
    SimGroupCoordinator,
)
from simllm.adapters.sglang.layer_kv import LayerKvObserver, require_observable_engine
from simllm.adapters.sglang.paged_pool import paged_allocator
from simllm.adapters.sglang.replay import SglReplayTokenSource, sample_adapter_tokens
from simllm.backends.communicator_step_sink import (
    observations_from_coordinator_events,
)
from simllm.compute import (
    GPU_ENVELOPES,
    PS_PER_SECOND,
    ComputeProvider,
    GpuSpec,
    HostInitiationModel,
    ModelDims,
    NcclStackConfig,
    RooflineProvider,
    estimate_step_latency_ps,
    with_routed_layers,
)
from simllm.core import (
    ExecutionObservations,
    FrameworkLevel,
    PrecisionConfig,
    RequestOutcomeLevel,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    StepRecordStream,
    StepResult,
    VirtualClock,
    check_precision_selection,
)
from simllm.traffic import MoeActivationPrecision

logger = logging.getLogger(__name__)

__all__ = [
    "PINNED_SGLANG_COMMIT",
    "BatchRow",
    "ObservationStepSink",
    "SglReplayTokenSource",
    "SglStepTranslator",
    "SimTpModelWorker",
    "SimWorkerConfig",
    "SimWorkerHooks",
    "active_sample_identity",
    "configure",
    "latest_worker",
    "model_dims_from_sglang",
    "moe_activation_precision_from_sglang",
    "observe_schedule_batch",
    "reset_configuration",
    "sglang_is_available",
    "validate_tp_shard_alignment",
]

@runtime_checkable
class ObservationStepSink(Protocol):
    """Consume a step plus its framework execution observations."""

    def bind_clock(self, clock: VirtualClock) -> None: ...

    def __call__(
        self,
        record: StepRecord,
        observations: ExecutionObservations | None,
    ) -> StepResult: ...


#: A step sink consumes one record and may return the simulated outcome; a
#: sink that returns ``None`` leaves the estimate to the compute provider.
StepSink = Callable[[StepRecord], "StepResult | None"] | ObservationStepSink


def _validate_host_model_selection(
    host_model: HostInitiationModel,
    gpu: GpuSpec,
    step_sink: StepSink | None,
) -> None:
    """Require one device-compatible host model across adapter and sink."""

    if not isinstance(host_model, HostInitiationModel):
        raise TypeError("host_model must be a HostInitiationModel")
    host_model.validate_device(gpu)
    if step_sink is None:
        return
    sink_model = getattr(step_sink, "host_model", None)
    if sink_model is None:
        if not host_model.is_ideal:
            raise RuntimeError(
                "a nonideal adapter host model requires a host-model-aware step sink"
            )
        return
    if sink_model != host_model:
        raise RuntimeError("adapter and step sink must select the same host model")


def _resolve_dims_override(
    hook_dims: ModelDims | None,
    sim_config: SimWorkerConfig,
    step_sink: StepSink | None,
) -> ModelDims | None:
    """Resolve and validate any explicit per-rank ModelDims override across hooks and sink."""

    if hook_dims is not None and not isinstance(hook_dims, ModelDims):
        raise TypeError("dims must be a ModelDims or None")
    config_dims = sim_config.model_dims_override
    if hook_dims is not None and config_dims is not None and hook_dims != config_dims:
        raise ValueError(
            "configure(dims=...) and SimWorkerConfig.model_dims_override must select the same ModelDims"
        )
    explicit = hook_dims if hook_dims is not None else config_dims
    if explicit is not None and step_sink is not None:
        sink_dims = getattr(step_sink, "dims", None)
        if sink_dims is None:
            sink_dims = getattr(getattr(step_sink, "config", None), "dims", None)
        if isinstance(sink_dims, ModelDims) and sink_dims != explicit:
            raise ValueError(
                "adapter dims override and step sink must select the same ModelDims"
            )
    return explicit


def validate_tp_shard_alignment(
    model_config: Any,
    executed_tp_size: int,
    dims: ModelDims,
    step_sink: StepSink | None,
) -> None:
    """Require SGLang's executed TP width to match the declared sink shard and ModelDims."""

    if isinstance(executed_tp_size, bool) or not isinstance(executed_tp_size, Integral):
        raise TypeError("executed_tp_size must be a positive integer")
    tp_width = int(executed_tp_size)
    if tp_width <= 0:
        raise ValueError(f"executed_tp_size must be positive, got {tp_width}")
    if not isinstance(dims, ModelDims):
        raise TypeError("dims must be a ModelDims")

    if step_sink is not None:
        raw_tp_ranks = getattr(step_sink, "tp_ranks", None)
        if raw_tp_ranks is None:
            raw_tp_ranks = getattr(getattr(step_sink, "config", None), "tp_ranks", None)
        if raw_tp_ranks is not None:
            declared_ranks = tuple(raw_tp_ranks)
            if len(declared_ranks) != tp_width:
                raise ValueError(
                    f"SGLang executed tp_size={tp_width} disagrees with declared "
                    f"step-sink tp_ranks width {len(declared_ranks)} ({declared_ranks})"
                )
        sink_dims = getattr(step_sink, "dims", None)
        if sink_dims is None:
            sink_dims = getattr(getattr(step_sink, "config", None), "dims", None)
        if isinstance(sink_dims, ModelDims) and sink_dims != dims:
            raise ValueError(
                "worker ModelDims and step sink ModelDims must match under "
                "require_tp_shard_match"
            )

    hf = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    raw_heads = getattr(model_config, "num_attention_heads", None)
    if raw_heads is None and hf is not None:
        raw_heads = getattr(hf, "num_attention_heads", None)
    if raw_heads is not None:
        total_heads = int(raw_heads)
        if total_heads % tp_width != 0:
            raise ValueError(
                f"model num_attention_heads={total_heads} is not divisible by "
                f"executed tp_size={tp_width}"
            )
        expected_heads = total_heads // tp_width
        if dims.num_heads != expected_heads:
            raise ValueError(
                f"ModelDims.num_heads={dims.num_heads} disagrees with executed "
                f"tp_size={tp_width} shard {expected_heads} (total {total_heads})"
            )

    kv_getter = getattr(model_config, "get_num_kv_heads", None)
    expected_kv: int | None = None
    if callable(kv_getter):
        maybe_kv = kv_getter(tp_width)
        if maybe_kv is not None:
            expected_kv = int(maybe_kv)
    else:
        raw_kv = (
            getattr(hf, "num_key_value_heads", None)
            if hf is not None
            else getattr(model_config, "num_key_value_heads", None)
        )
        if raw_kv is None:
            raw_kv = getattr(model_config, "num_key_value_heads", None)
        if raw_kv is not None:
            total_kv = int(raw_kv)
            if total_kv >= tp_width and total_kv % tp_width != 0:
                raise ValueError(
                    f"model num_key_value_heads={total_kv} is not divisible by "
                    f"executed tp_size={tp_width}"
                )
            if total_kv < tp_width and tp_width % total_kv != 0:
                raise ValueError(
                    f"executed tp_size={tp_width} is not divisible by "
                    f"model num_key_value_heads={total_kv}"
                )
            expected_kv = max(total_kv // tp_width, 1)
    if expected_kv is not None and dims.num_kv_heads != expected_kv:
        raise ValueError(
            f"ModelDims.num_kv_heads={dims.num_kv_heads} disagrees with executed "
            f"tp_size={tp_width} shard {expected_kv}"
        )

    raw_inter = getattr(hf, "intermediate_size", None) if hf is not None else None
    if raw_inter is None:
        raw_inter = getattr(model_config, "intermediate_size", None)
    if raw_inter is not None:
        expected_inter = max(int(raw_inter) // tp_width, 1)
        if dims.intermediate_size != expected_inter:
            raise ValueError(
                f"ModelDims.intermediate_size={dims.intermediate_size} disagrees "
                f"with executed tp_size={tp_width} shard {expected_inter}"
            )


def _missing_sglang_error() -> ImportError:
    detail = f" ({_SGLANG_IMPORT_ERROR})" if _SGLANG_IMPORT_ERROR is not None else ""
    return ImportError(
        f"simllm.adapters.sglang requires SGLang (pinned commit "
        f"{PINNED_SGLANG_COMMIT}) installed in the same environment{detail}. "
        "The worker is constructed inside SGLang's scheduler process via the "
        "simllm plugin hook, so it is only constructible there."
    )


try:
    from sglang.srt.managers.tp_worker import TpModelWorker as _TpWorkerBase
    from sglang.srt.model_executor.model_runner import ModelRunner as _ModelRunnerBase

    _SGLANG_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # SGLang absent: keep the module importable
    _SGLANG_IMPORT_ERROR = exc

    class _TpWorkerBase:  # type: ignore[no-redef]
        """Stand-in for SGLang's ``TpModelWorker`` without SGLang installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise _missing_sglang_error()

    class _ModelRunnerBase:  # type: ignore[no-redef]
        """Stand-in for SGLang's ``ModelRunner`` without SGLang installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise _missing_sglang_error()


def sglang_is_available() -> bool:
    """Whether the SGLang base classes imported successfully."""
    return _SGLANG_IMPORT_ERROR is None


# Configuration

def _env_str(env: Mapping[str, str], name: str, default: str | None) -> str | None:
    value = env.get(name)
    return value if value else default


def _env_int(env: Mapping[str, str], name: str, default: int | None) -> int | None:
    value = env.get(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _env_float(env: Mapping[str, str], name: str, default: float | None) -> float | None:
    value = env.get(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc


#: spellings of an explicitly disabled flag; anything else keeps the default
_FALSE_SPELLINGS = frozenset({"0", "false", "no", "off"})


def _env_flag(env: Mapping[str, str], name: str, default: bool) -> bool:
    value = env.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in _FALSE_SPELLINGS


@dataclass(frozen=True)
class SimWorkerConfig:
    """Worker settings that have no SGLang CLI flag.

    Constructed from ``SIMLLM_SGLANG_*`` environment variables; see the
    module docstring for the full table.
    """

    precision_framework_level = FrameworkLevel.MODEL_RUNNER

    mode: str = "virtual"
    gpu: str = "b100"
    peak_flops: float | None = None
    mem_bandwidth: float | None = None
    efficiency: float = 0.7
    host_initiation_ps: int = 0
    token_id: int | None = None
    #: emit the exact sampled count and identity on every step record; False
    #: is the explicit compatibility path whose records keep both fields
    #: absent, so every consumer reads the whole scheduled batch as sampled
    sample_identity: bool = True
    step_records_path: str | None = None
    replay_run_path: str | None = None
    communicator_tp_size: int | None = None
    communicator_events_path: str | None = None
    project_communicator: bool = False
    model_dims_override: ModelDims | None = None
    require_tp_shard_match: bool = False
    directional_moe_precision: bool = True
    kv_service: str = KV_SERVICE_IN_KERNEL

    def __post_init__(self) -> None:
        if not isinstance(self.sample_identity, bool):
            raise TypeError("sample_identity must be a bool")
        if not isinstance(self.project_communicator, bool):
            raise TypeError("project_communicator must be a bool")
        if not isinstance(self.require_tp_shard_match, bool):
            raise TypeError("require_tp_shard_match must be a bool")
        if not isinstance(self.directional_moe_precision, bool):
            raise TypeError("directional_moe_precision must be a bool")
        if self.model_dims_override is not None and not isinstance(
            self.model_dims_override,
            ModelDims,
        ):
            raise TypeError("model_dims_override must be a ModelDims or None")
        if self.mode not in ("virtual", "paced"):
            raise ValueError(
                f"SIMLLM_SGLANG_MODE must be virtual or paced, got {self.mode!r}"
            )
        if self.communicator_tp_size is not None:
            if self.communicator_tp_size <= 0:
                raise ValueError("SIMLLM_SGLANG_COMMUNICATOR_TP_SIZE must be positive")
            if SGLANG_TP_PAYLOAD_BYTES % self.communicator_tp_size:
                raise ValueError(
                    "SIMLLM_SGLANG_COMMUNICATOR_TP_SIZE must divide the fixed "
                    f"{SGLANG_TP_PAYLOAD_BYTES}-byte TP observation"
                )
        if self.communicator_events_path and self.communicator_tp_size is None:
            raise ValueError(
                "SIMLLM_SGLANG_COMMUNICATOR_EVENTS requires "
                "SIMLLM_SGLANG_COMMUNICATOR_TP_SIZE"
            )
        if self.project_communicator and self.communicator_tp_size is None:
            raise ValueError(
                "SIMLLM_SGLANG_PROJECT_COMMUNICATOR requires "
                "SIMLLM_SGLANG_COMMUNICATOR_TP_SIZE"
            )
        if self.kv_service not in (KV_SERVICE_IN_KERNEL, KV_SERVICE_PER_LAYER):
            raise ValueError(
                f"SIMLLM_SGLANG_KV_SERVICE must be {KV_SERVICE_IN_KERNEL} or "
                f"{KV_SERVICE_PER_LAYER}, got {self.kv_service!r}"
            )
        if self.kv_service == KV_SERVICE_PER_LAYER and self.project_communicator:
            raise ValueError(
                f"kv_service={KV_SERVICE_PER_LAYER!r} observes the KV operations of a step on "
                "one rank; project_communicator=True observes another step"
            )

    def selected_precision_levels(
        self,
        precision: PrecisionConfig | None = None,
    ) -> dict[str, Any]:
        """Report the SGLang worker's framework seam and non-replay outcome seam."""

        return check_precision_selection(
            precision,
            framework=FrameworkLevel.MODEL_RUNNER,
            request_outcome=(
                RequestOutcomeLevel.FABRICATED
                if self.replay_run_path is None
                else None
            ),
            selection_source="SimWorkerConfig",
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> SimWorkerConfig:
        env = os.environ if env is None else env
        return cls(
            mode=_env_str(env, "SIMLLM_SGLANG_MODE", "virtual") or "virtual",
            gpu=(_env_str(env, "SIMLLM_SGLANG_GPU", "b100") or "b100").lower(),
            peak_flops=_env_float(env, "SIMLLM_SGLANG_PEAK_FLOPS", None),
            mem_bandwidth=_env_float(env, "SIMLLM_SGLANG_MEM_BANDWIDTH", None),
            efficiency=_env_float(env, "SIMLLM_SGLANG_EFFICIENCY", 0.7) or 0.7,
            host_initiation_ps=_env_int(env, "SIMLLM_SGLANG_HOST_INIT_PS", 0) or 0,
            token_id=_env_int(env, "SIMLLM_SGLANG_TOKEN_ID", None),
            sample_identity=_env_flag(env, "SIMLLM_SGLANG_SAMPLE_IDENTITY", True),
            step_records_path=_env_str(env, "SIMLLM_SGLANG_STEP_RECORDS", None),
            replay_run_path=_env_str(env, "SIMLLM_SGLANG_REPLAY_RUN", None),
            communicator_tp_size=_env_int(
                env, "SIMLLM_SGLANG_COMMUNICATOR_TP_SIZE", None
            ),
            communicator_events_path=_env_str(
                env, "SIMLLM_SGLANG_COMMUNICATOR_EVENTS", None
            ),
            project_communicator=_env_flag(
                env, "SIMLLM_SGLANG_PROJECT_COMMUNICATOR", False
            ),
            require_tp_shard_match=_env_flag(
                env, "SIMLLM_SGLANG_REQUIRE_TP_SHARD_MATCH", False
            ),
            directional_moe_precision=(
                _env_flag(env, "SIMLLM_MOE_DIRECTIONAL_PRECISION", True)
                and _env_flag(env, "SIMLLM_SGLANG_MOE_DIRECTIONAL_PRECISION", True)
            ),
            kv_service=(
                _env_str(env, "SIMLLM_SGLANG_KV_SERVICE", None) or KV_SERVICE_IN_KERNEL
            ).lower(),
        )

    def gpu_spec(self) -> GpuSpec:
        """GPU envelope with the per-field environment overrides applied."""
        base = GPU_ENVELOPES.get(self.gpu)
        if base is None:
            known = ", ".join(sorted(GPU_ENVELOPES))
            raise ValueError(f"unknown SIMLLM_SGLANG_GPU {self.gpu!r}; known: {known}")
        return GpuSpec(
            name=base.name,
            peak_flops=self.peak_flops or base.peak_flops,
            mem_bandwidth=self.mem_bandwidth or base.mem_bandwidth,
        )


@dataclass
class SimWorkerHooks:
    """Process-wide injection point for objects no CLI flag can carry.

    SGLang constructs the worker inside its scheduler process, so a caller
    that drives the scheduler in this process sets the hooks first with
    :func:`configure`.
    """

    step_sink: StepSink | None = None
    compute_provider: ComputeProvider | None = None
    gpu: GpuSpec | None = None
    host_model: HostInitiationModel | None = None
    config: SimWorkerConfig | None = None
    precision: PrecisionConfig | None = None
    dims: ModelDims | None = None


_HOOKS = SimWorkerHooks()
#: at most one entry, the worker most recently built in this process
_LATEST: list[SimTpModelWorker] = []


def configure(
    *,
    step_sink: StepSink | None = None,
    compute_provider: ComputeProvider | None = None,
    gpu: GpuSpec | None = None,
    host_model: HostInitiationModel | None = None,
    config: SimWorkerConfig | None = None,
    precision: PrecisionConfig | None = None,
    dims: ModelDims | None = None,
) -> SimWorkerHooks:
    """Set the hooks the next :class:`SimTpModelWorker` in this process uses.

    Only arguments that are not ``None`` are applied, so repeated calls
    accumulate. Returns the live hook object.
    """
    if dims is not None and not isinstance(dims, ModelDims):
        raise TypeError("dims must be a ModelDims or None")
    if step_sink is not None:
        _HOOKS.step_sink = step_sink
    if compute_provider is not None:
        _HOOKS.compute_provider = compute_provider
    if gpu is not None:
        _HOOKS.gpu = gpu
    if host_model is not None:
        _HOOKS.host_model = host_model
    if config is not None:
        _HOOKS.config = config
    if precision is not None:
        _HOOKS.precision = precision
    if dims is not None:
        _HOOKS.dims = dims
    return _HOOKS


def reset_configuration() -> SimWorkerHooks:
    """Clear every process-wide worker injection hook.

    This is the explicit boundary between independent in-process scheduler
    runs, with the same semantics as the vLLM adapter's reset. Without it a
    driver that runs several cells in one process leaks the first cell's sink,
    provider, device or replay configuration into the next one, which would
    silently attribute one cell's fabric and timing to another.
    """

    _HOOKS.step_sink = None
    _HOOKS.compute_provider = None
    _HOOKS.gpu = None
    _HOOKS.host_model = None
    _HOOKS.config = None
    _HOOKS.precision = None
    _HOOKS.dims = None
    return _HOOKS


def latest_worker() -> SimTpModelWorker | None:
    """The most recently constructed worker in this process, if any."""
    return _LATEST[-1] if _LATEST else None


def active_sample_identity() -> bool:
    """Whether the emitted records carry the sampled count and identity.

    The constructed worker is the authority. It resolves the hooks and the
    environment once, in its own constructor, and latches the result into its
    :class:`SglStepTranslator`, so re-deriving from the hooks or the
    environment afterwards can disagree with what the translator actually
    does: a later `configure` call or environment change never reaches a
    worker that already exists. This therefore reads the built worker's own
    :class:`SimWorkerConfig` when one exists in this process, and falls back to
    the hook-or-environment derivation, which is what the next worker would
    latch, only when none does.

    The in-process pump reads it to decide whether chunked prefill is safe:
    with the identity emitted a mid-prompt extend row carries a sampled count
    that excludes it, while on the compatibility path both fields stay absent
    and every scheduled row is read as having produced a token.
    """

    worker = latest_worker()
    if worker is not None:
        return bool(worker.sim_config.sample_identity)
    config = _HOOKS.config or SimWorkerConfig.from_env()
    return bool(config.sample_identity)


# Batch translation (pure: no SGLang types cross this boundary)

@dataclass(frozen=True)
class BatchRow:
    """One request's share of a batch, in framework-neutral terms."""

    rid: str
    is_decode: bool
    num_new_tokens: int
    #: total KV context length after this step
    context_length: int
    #: cumulative radix-cache hit of this request (``Req.cached_tokens``);
    #: the translator reports it once, on the request's first record
    cached_tokens: int = 0
    #: whether SGLang consumes this row's generated token (see
    #: :func:`observe_schedule_batch`); a mid-prompt chunked-prefill row does
    #: not, and its fabricated token is discarded by the scheduler
    produces_token: bool = True
    #: tokens this request has already generated (``len(Req.output_ids)``),
    #: which is the output index of the token this row would produce
    num_output_tokens: int = 0


def _context_length(batch: Any, index: int, req: Any) -> int:
    """Post-step context of one request, preferring the batch tensor.

    ``seq_lens_cpu`` is authoritative on both extend and decode batches
    (``prepare_for_decode`` has already added this step's token); the
    per-request ``kv_committed_len`` is the fallback for stub batches.
    """
    seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
    if seq_lens_cpu is not None:
        try:
            return int(seq_lens_cpu[index])
        except (IndexError, TypeError, ValueError):
            pass
    committed = getattr(req, "kv_committed_len", None)
    if isinstance(committed, int) and committed > 0:
        return committed
    origin = getattr(req, "origin_input_ids", ()) or ()
    output = getattr(req, "output_ids", ()) or ()
    return len(origin) + len(output)


def _output_index(req: Any) -> int:
    """Tokens this request has already generated (``len(Req.output_ids)``)."""

    output = getattr(req, "output_ids", ()) or ()
    try:
        return len(output)
    except TypeError:
        return 0


def _extend_row_produces_token(req: Any) -> bool:
    """Whether SGLang consumes this extend or mixed row's generated token.

    Transcribed from ``process_batch_result_prefill`` at the pinned commit:
    the row is skipped when ``(req.finished() and req.inflight_middle_chunks
    <= 0) or req.is_retracted``, and the token is appended only inside
    ``if req.inflight_middle_chunks <= 0``. The three fields are read here, at
    forward time, which is the same non-overlap scheduler iteration in which
    the result path reads them (``recv_requests`` cannot run between
    ``run_batch`` and ``process_batch_result``).
    """

    chunks = getattr(req, "inflight_middle_chunks", 0)
    try:
        if int(chunks) > 0:
            return False
    except (TypeError, ValueError):
        return True
    if bool(getattr(req, "is_retracted", False)):
        return False
    finished = getattr(req, "finished", None)
    if callable(finished):
        try:
            return not bool(finished())
        except Exception as exc:  # noqa: BLE001 - a stub may not model finishing
            logger.debug("SGLang Req.finished() failed: %s", exc)
            return True
    return True


def observe_schedule_batch(batch: Any) -> list[BatchRow]:
    """Read one ``ScheduleBatch`` into plain rows, in ``reqs`` order.

    Every field is read with getattr so a stub with the same attribute
    names works. Facts this encodes (verified at the pinned commit):

    - ``forward_mode.is_extend()`` covers EXTEND and MIXED; a MIXED batch
      appends its running decode requests *after* the prefill requests and
      lists them in ``decoding_reqs``, with an ``extend_lens`` entry of 1.
      Those rows are logically decode and their ``prefix_lens`` entry is
      synthetic, never a radix hit.
    - ``extend_lens`` and ``prefix_lens`` are host-side ``List[int]`` on the
      ScheduleBatch (the tensor twins with other names live on
      ``ForwardBatch``, which this adapter never builds).
    - On a decode batch ``extend_lens`` holds stale values and must not be
      read; every row computes exactly one token.
    - ``Req.cached_tokens`` is final by forward time (``prepare_for_extend``
      accounts the admission-time radix hit before ``run_batch``).
    - Every row of a decode batch consumes its generated token; an extend or
      mixed row consumes one only under :func:`_extend_row_produces_token`,
      so a mid-prompt chunk is not a token (SGL-12).
    """
    reqs = list(getattr(batch, "reqs", ()) or ())
    if not reqs:
        return []
    mode = getattr(batch, "forward_mode", None)

    def _mode_is(name: str) -> bool:
        probe = getattr(mode, name, None)
        return bool(probe()) if callable(probe) else False

    rows: list[BatchRow] = []
    if _mode_is("is_decode"):
        for index, req in enumerate(reqs):
            rows.append(
                BatchRow(
                    rid=str(getattr(req, "rid", index)),
                    is_decode=True,
                    num_new_tokens=1,
                    context_length=_context_length(batch, index, req),
                    produces_token=True,
                    num_output_tokens=_output_index(req),
                )
            )
        return rows
    if not _mode_is("is_extend"):
        # IDLE and the speculative/dLLM modes never reach this worker.
        return []

    decoding_rids = {
        str(getattr(req, "rid", id(req)))
        for req in (getattr(batch, "decoding_reqs", None) or ())
    }
    extend_lens = list(getattr(batch, "extend_lens", ()) or ())
    for index, req in enumerate(reqs):
        rid = str(getattr(req, "rid", index))
        num_new = int(extend_lens[index]) if index < len(extend_lens) else 1
        is_decode_row = rid in decoding_rids
        rows.append(
            BatchRow(
                rid=rid,
                is_decode=is_decode_row,
                num_new_tokens=max(num_new, 1),
                context_length=_context_length(batch, index, req),
                cached_tokens=(
                    0 if is_decode_row else int(getattr(req, "cached_tokens", 0) or 0)
                ),
                produces_token=_extend_row_produces_token(req),
                num_output_tokens=_output_index(req),
            )
        )
    return rows


class SglStepTranslator:
    """Batch rows to :class:`~simllm.core.StepRecord`.

    Tracks which request ids already reported their radix hit so
    ``num_cached_tokens`` appears exactly once per request (on its first
    record), matching the vLLM adapter's convention. The id set grows with
    the total number of requests seen; there is no finish signal at this
    seam to prune on (see the module docstring).

    ``sample_identity`` (the default) stamps the exact sampled count and the
    identity of the rows that produced a token, so a mid-prompt chunked
    prefill is not counted as a token and a request's TTFT lands on the step
    that actually generated its first token. Both fields are emitted
    together: a partial count with no identity list is refused as ambiguous
    by :func:`simllm.core.sampled_request_ids` whenever the sampling rows are
    not exactly the scheduled decode set, which a MIXED batch or two
    concurrent prefills can violate. ``sample_identity=False`` is the
    explicit compatibility path: both fields stay absent and every consumer
    reads the whole scheduled batch as sampled, byte for byte as before
    SGL-12.
    """

    def __init__(self, *, sample_identity: bool = True) -> None:
        self._cached_reported: set[str] = set()
        self._remote_prefix_tokens: dict[str, int] = {}
        self.sample_identity = bool(sample_identity)

    def __len__(self) -> int:
        return len(self._cached_reported)

    def register_remote_prefix(self, request_id: str, num_tokens: int) -> None:
        """Bind one immutable driver-owned prefix to a pool-local request.

        The prefix changes only the logical context projected to compute
        pricing. It does not report a radix hit, allocate cache pages, or add
        tokens to the framework request seen by the scheduler.
        """

        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a nonblank string")
        if isinstance(num_tokens, bool) or type(num_tokens) is not int:
            raise TypeError("num_tokens must be an integer")
        if num_tokens < 1:
            raise ValueError("num_tokens must be positive")
        existing = self._remote_prefix_tokens.get(request_id)
        if existing is not None and existing != num_tokens:
            raise ValueError("remote prefix length is immutable for one request")
        self._remote_prefix_tokens[request_id] = num_tokens

    def translate(
        self, *, step_index: int, virtual_time_ps: int, rows: list[BatchRow]
    ) -> StepRecord:
        scheduled: list[ScheduledRequest] = []
        sampled: list[str] = []
        for row in rows:
            if row.produces_token:
                sampled.append(row.rid)
            report_cache = (
                not row.is_decode
                and row.cached_tokens > 0
                and row.rid not in self._cached_reported
            )
            if not row.is_decode:
                # Only a prefill appearance consumes the one-time report: a
                # mixed-batch decode row must not eat the hit of a request
                # that later resumes as a prefill after retraction.
                self._cached_reported.add(row.rid)
            scheduled.append(
                ScheduledRequest(
                    request_id=row.rid,
                    phase=RequestPhase.DECODE if row.is_decode else RequestPhase.PREFILL,
                    num_new_tokens=row.num_new_tokens,
                    num_cached_tokens=row.cached_tokens if report_cache else 0,
                    context_length=(
                        row.context_length
                        + self._remote_prefix_tokens.get(row.rid, 0)
                    ),
                )
            )
        if not self.sample_identity:
            return StepRecord(
                step_index=step_index,
                virtual_time_ps=virtual_time_ps,
                scheduled=scheduled,
            )
        return StepRecord(
            step_index=step_index,
            virtual_time_ps=virtual_time_ps,
            scheduled=scheduled,
            num_sampled=len(sampled),
            sampled_request_ids=sampled,
        )


# Geometry

_MOE_SENTINEL_FIELDS = (
    "num_local_experts",
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "n_routed_experts",
    "moe_num_experts",
    "moe_top_k",
    "moe_k",
    "ffn_config",
)

_UNSUPPORTED_MOE_MODEL_TYPES = {
    "afmoe",
    "bailing_moe",
    "cohere2_moe",
    "dbrx",
    "deepseek_v2",
    "deepseek_v3",
    "exaone_moe",
    "gpt_oss",
    "hunyuan_moe",
    "kimi_linear",
    "lfm2_moe",
}

_UNSUPPORTED_MOE_ARCHITECTURES = {
    "quantmixtralforcausallm",
    "deepseekv2forcausallm",
    "deepseekv3forcausallm",
    "dbrxforcausallm",
}


@dataclass(frozen=True)
class _MoeFamily:
    """How one model class of SGLang reads its expert layers.

    ``width_fields`` are the names of the width of an expert. ``routes`` says whether a
    layer is routed, and ``shared_width`` how wide its shared experts are together. A
    class may put them into the kernel of the routed ones, which changes neither their
    width nor what they hold. ``reads`` names the fields that
    :func:`_reject_unsupported_moe_mechanisms` lets pass, because the class uses them or
    because they change nothing in the model that it builds.
    """

    model_type: str
    architecture: str
    width_fields: tuple[str, ...] = ("moe_intermediate_size",)
    routes: Callable[[Any, int], bool] = lambda hf, layer: True
    shared_width: Callable[[Any], int] = lambda hf: 0
    reads: frozenset[str] = frozenset()


def _layer_field(hf: Any, name: str, default: int | None = None) -> int:
    value = getattr(hf, name, None)
    return _strict_nonnegative_int(name, default if value is None else value)


def _several_shared_experts(count: str) -> Callable[[Any], int]:
    """Shared experts that are each as wide as a routed one."""

    return lambda hf: _layer_field(hf, "moe_intermediate_size") * _layer_field(hf, count, 0)


def _ernie_routes(hf: Any, layer: int) -> bool:
    """``ernie4.py:182-192``. The interval counts from the first routed layer."""

    # without a first layer the class routes none
    first = _layer_field(hf, "moe_layer_start_index", layer + 1)
    last = _layer_field(hf, "moe_layer_end_index", layer)
    return first <= layer <= last and (layer - first) % _layer_field(hf, "moe_layer_interval") == 0


#: The model classes whose expert layers were read. ``qwen2_moe.py:844`` and
#: ``qwen3_moe.py:761`` route every layer whatever the configuration says.
_MOE_FAMILIES = (
    _MoeFamily(
        "granitemoe",
        "GraniteMoeForCausalLM",
        width_fields=("intermediate_size", "moe_intermediate_size"),
    ),
    _MoeFamily(
        "mixtral",
        "MixtralForCausalLM",
        width_fields=("intermediate_size", "moe_intermediate_size"),
    ),
    _MoeFamily("qwen3_moe", "Qwen3MoeForCausalLM"),
    _MoeFamily(
        "qwen2_moe",
        "Qwen2MoeForCausalLM",
        shared_width=lambda hf: _layer_field(hf, "shared_expert_intermediate_size", 0),
        reads=frozenset({"shared_expert_intermediate_size"}),
    ),
    _MoeFamily(
        "glm4_moe",
        "Glm4MoeForCausalLM",
        # glm4_moe.py:902-906
        routes=lambda hf, layer: layer >= _layer_field(hf, "first_k_dense_replace"),
        shared_width=_several_shared_experts("n_shared_experts"),
        # the layers that predict further tokens belong to a draft model
        reads=frozenset({"first_k_dense_replace", "n_shared_experts", "num_nextn_predict_layers"}),
    ),
    _MoeFamily(
        "ernie4_5_moe",
        "Ernie4_5_MoeForCausalLM",
        routes=_ernie_routes,
        shared_width=_several_shared_experts("moe_num_shared_experts"),
        reads=frozenset({"num_nextn_predict_layers"}),
    ),
)


def _config_field_values(model_config: Any, hf: Any, name: str) -> tuple[Any, ...]:
    """Read one config field without counting a mirrored wrapper twice."""

    values: list[Any] = []
    sources = (hf,) if hf is model_config else (hf, model_config)
    for source in sources:
        if source is None:
            continue
        try:
            value = getattr(source, name, None)
        except Exception as exc:  # noqa: BLE001 - framework config accessors move
            logger.debug("SGLang config accessor for %s failed: %s", name, exc)
            continue
        if value is not None:
            values.append(value)
    return tuple(values)


def _strict_positive_int(name: str, values: tuple[Any, ...]) -> int:
    if not values:
        raise ValueError(f"SGLang MoE config is missing required field {name}")
    normalized: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(  # noqa: TRY004 - frozen public validation contract
                f"SGLang MoE field {name} must be an integer, got {value!r}"
            )
        number = int(value)
        if number <= 0:
            raise ValueError(f"SGLang MoE field {name} must be positive, got {number}")
        normalized.append(number)
    if len(set(normalized)) != 1:
        raise ValueError(f"SGLang MoE aliases for {name} disagree: {normalized}")
    return normalized[0]


def _strict_nonnegative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"SGLang MoE field {name} must be an integer, got {value!r}")
    result = int(value)
    if result < 0:
        raise ValueError(f"SGLang MoE field {name} must be nonnegative, got {result}")
    return result


def _matching_moe_family(model_config: Any, hf: Any) -> _MoeFamily | str | None:
    model_types = {
        str(value).strip().lower().replace("-", "_")
        for value in _config_field_values(model_config, hf, "model_type")
        if str(value).strip()
    }
    architectures: set[str] = set()
    for value in _config_field_values(model_config, hf, "architectures"):
        if isinstance(value, str):
            architectures.add(value.strip().lower())
        else:
            try:
                architectures.update(str(item).strip().lower() for item in value)
            except TypeError as exc:
                raise ValueError("SGLang model architectures must be a string sequence") from exc

    supported = [
        family
        for family in _MOE_FAMILIES
        if family.model_type in model_types or family.architecture.lower() in architectures
    ]
    if len(supported) > 1:
        raise ValueError(
            "SGLang model config identifies conflicting MoE families: "
            f"{[family.model_type for family in supported]}"
        )
    explicit_unsupported = bool(
        model_types.intersection(_UNSUPPORTED_MOE_MODEL_TYPES)
        or architectures.intersection(_UNSUPPORTED_MOE_ARCHITECTURES)
    )
    architecture_identifies_moe = any(
        "moe" in name or "mixtral" in name or "dbrx" in name for name in architectures
    )
    qwen35_dense = "qwen3_5_text" in model_types
    if qwen35_dense and (supported or explicit_unsupported or architecture_identifies_moe):
        raise ValueError(
            "SGLang qwen3_5_text config conflicts with a routed MoE identity"
        )
    if supported and explicit_unsupported:
        raise ValueError(
            "SGLang model_type and architectures identify conflicting MoE families: "
            f"model_types={sorted(model_types)}, architectures={sorted(architectures)}"
        )
    if supported:
        return supported[0]
    if qwen35_dense:
        return "dense"
    return "unsupported" if explicit_unsupported or architecture_identifies_moe else None


def _sglang_moe_parallel_sizes(
    tp_size: Any, moe_ep_size: Any, moe_dp_size: Any
) -> tuple[int, int, int]:
    """Derive SGLang's implicit MoE TP width from declared parallel sizes."""

    tp = _strict_positive_int("tp_size", (tp_size,))
    ep = _strict_positive_int("moe_ep_size", (moe_ep_size,))
    dp = _strict_positive_int("moe_dp_size", (moe_dp_size,))
    denominator = ep * dp
    if tp % denominator:
        raise ValueError(
            f"SGLang tp_size {tp} must be divisible by moe_ep_size * moe_dp_size "
            f"({ep} * {dp})"
        )
    return ep, tp // denominator, dp


def _has_moe_sentinel(model_config: Any, hf: Any) -> bool:
    return any(
        _config_field_values(model_config, hf, name) for name in _MOE_SENTINEL_FIELDS
    )


def _reject_unsupported_moe_mechanisms(
    model_config: Any, hf: Any, reads: frozenset[str] = frozenset()
) -> None:
    positive_fields = (
        "n_shared_experts",
        "shared_expert_intermediate_size",
        "moe_shared_expert_intermediate_size",
        "first_k_dense_replace",
        "num_dense_layers",
        "num_nextn_predict_layers",
        "kv_lora_rank",
        "q_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
    )
    for name in positive_fields:
        if name in reads:
            continue
        for value in _config_field_values(model_config, hf, name):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(
                    f"SGLang MoE mechanism field {name} must be an integer, got {value!r}"
                )
            if int(value) > 0:
                raise NotImplementedError(
                    f"SGLang MoE field {name}={int(value)} needs shared, hybrid, or MLA "
                    "geometry that ModelDims cannot represent; tracked by SGL-18"
                )

    for name in ("use_mla", "quantization", "quantization_config"):
        for value in _config_field_values(model_config, hf, name):
            if value and str(value).strip().lower() not in {"none", "false"}:
                raise NotImplementedError(
                    f"SGLang MoE field {name} needs MLA or quantized-weight geometry "
                    "that this reader cannot represent; tracked by SGL-18"
                )

    for value in _config_field_values(model_config, hf, "moe_layer_freq"):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(
                f"SGLang MoE mechanism field moe_layer_freq must be an integer, got {value!r}"
            )
        if int(value) != 1:
            raise NotImplementedError(
                "SGLang mixed dense/routed layer schedules need per-layer geometry; "
                "tracked by SGL-18"
            )
    for value in _config_field_values(model_config, hf, "decoder_sparse_step"):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(
                "SGLang MoE mechanism field decoder_sparse_step must be an integer, "
                f"got {value!r}"
            )
        if int(value) != 1:
            raise NotImplementedError(
                "SGLang mixed dense/routed layer schedules need per-layer geometry; "
                "tracked by SGL-18"
            )
    for value in _config_field_values(model_config, hf, "mlp_only_layers"):
        if value:
            raise NotImplementedError(
                "SGLang mixed dense/routed layer schedules need per-layer geometry; "
                "tracked by SGL-18"
            )


def _moe_geometry(
    model_config: Any,
    hf: Any,
    *,
    tp_size: Any,
    moe_ep_size: Any,
    moe_tp_size: Any,
    moe_dp_size: Any,
    ep_num_redundant_experts: Any,
) -> tuple[_MoeFamily, int, int, int] | None:
    """The family of a mixture, with its experts, those of a token and their width."""

    family = _matching_moe_family(model_config, hf)
    if family == "dense":
        return None
    has_sentinel = _has_moe_sentinel(model_config, hf)
    if family is None and not has_sentinel:
        return None
    is_multimodal = any(
        bool(value)
        for value in _config_field_values(model_config, hf, "is_multimodal")
    )
    outer_hf = getattr(model_config, "hf_config", None)
    outer_architectures = _config_field_values(outer_hf, outer_hf, "architectures")
    text_config = getattr(outer_hf, "text_config", None) or getattr(
        outer_hf, "llm_config", None
    )
    wrapped_text_backbone = bool(
        outer_hf is not None
        and outer_hf is not hf
        and outer_architectures
        and text_config is hf
    )
    if family is not None and (is_multimodal or wrapped_text_backbone):
        raise NotImplementedError(
            "SGLang multimodal MoE wrappers need vision and text geometry; "
            "tracked by SGL-18"
        )
    if not isinstance(family, _MoeFamily):
        label = "unknown" if family is None else "shared or hybrid"
        raise NotImplementedError(
            f"SGLang {label} MoE config cannot be projected as dense; tracked by SGL-18"
        )

    tp_value = _strict_positive_int("tp_size", (tp_size,))
    ep_size = _strict_positive_int("moe_ep_size", (moe_ep_size,))
    dp_size = _strict_positive_int("moe_dp_size", (moe_dp_size,))
    if (tp_value, ep_size, dp_size) != (1, 1, 1):
        raise NotImplementedError(
            "SGLang MoE geometry currently requires TP=EP=MoE-DP=1; "
            f"got tp_size={tp_value}, moe_ep_size={ep_size}, "
            f"moe_dp_size={dp_size}; tracked by SGL-18"
        )
    _, derived_tp_size, _ = _sglang_moe_parallel_sizes(
        tp_value, ep_size, dp_size
    )
    parallel = {
        "tp_size": tp_value,
        "moe_ep_size": ep_size,
        "moe_tp_size": derived_tp_size
        if moe_tp_size is None
        else _strict_positive_int("moe_tp_size", (moe_tp_size,)),
        "moe_dp_size": dp_size,
    }
    if set(parallel.values()) != {1}:
        raise NotImplementedError(
            "SGLang MoE geometry currently requires TP=EP=MoE-DP=1; "
            f"got {parallel}; tracked by SGL-18"
        )
    _reject_unsupported_moe_mechanisms(model_config, hf, family.reads)
    redundant_experts = _strict_nonnegative_int(
        "ep_num_redundant_experts", ep_num_redundant_experts
    )
    if redundant_experts:
        raise NotImplementedError(
            "SGLang redundant expert copies need explicit physical ownership "
            "geometry; tracked by SGL-18"
        )

    expert_aliases = tuple(
        value
        for name in ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts")
        for value in _config_field_values(model_config, hf, name)
    )
    num_experts = _strict_positive_int("num_experts", expert_aliases)
    top_k = _strict_positive_int(
        "num_experts_per_tok",
        tuple(
            value
            for name in ("num_experts_per_tok", "moe_top_k", "moe_k")
            for value in _config_field_values(model_config, hf, name)
        ),
    )
    if top_k > num_experts:
        raise ValueError(
            f"SGLang MoE top-k {top_k} exceeds global expert count {num_experts}"
        )
    expert_width = _strict_positive_int(
        "moe_intermediate_size",
        tuple(
            value
            for name in family.width_fields
            for value in _config_field_values(model_config, hf, name)
        ),
    )
    return family, num_experts, top_k, expert_width


def model_dims_from_sglang(
    model_config: Any,
    tp_size: int = 1,
    *,
    moe_ep_size: int = 1,
    moe_tp_size: int | None = None,
    moe_dp_size: int = 1,
    ep_num_redundant_experts: int = 0,
) -> ModelDims:
    """Read the per-rank geometry off an SGLang ``ModelConfig``.

    The geometry class itself is framework-neutral
    (:class:`simllm.compute.ModelDims`); this reader knows SGLang's accessor
    names. Every accessor has a Llama-8B-shaped fallback so a renamed
    internal degrades the estimate instead of taking the run down, but a
    fallback is never silent: the defaulted field names are warned once and
    stamped on ``ModelDims.defaulted_fields``.

    A mixture is read by the rule of its model class. One with dense and routed
    layers or with a shared expert gets :class:`simllm.compute.MixedModelDims`.
    """
    raw_tp_size = tp_size
    tp_size = max(int(tp_size or 1), 1)
    defaulted: list[str] = []

    def geom(name: str, getter: Callable[[], Any], default: Any) -> Any:
        try:
            value = getter()
        except Exception as exc:  # noqa: BLE001 - SGLang internals move quickly
            logger.debug("SGLang accessor for %s failed: %s", name, exc)
            value = None
        if value is None:
            defaulted.append(name)
            return default
        return value

    hf = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    moe = _moe_geometry(
        model_config,
        hf,
        tp_size=raw_tp_size,
        moe_ep_size=moe_ep_size,
        moe_tp_size=moe_tp_size,
        moe_dp_size=moe_dp_size,
        ep_num_redundant_experts=ep_num_redundant_experts,
    )
    family, num_experts, top_k, expert_width = moe or (None, 0, 0, None)
    hidden_size = int(geom("hidden_size", lambda: getattr(hf, "hidden_size", None), 4096))
    num_heads_total = int(
        geom(
            "num_heads",
            lambda: getattr(model_config, "num_attention_heads", None)
            or getattr(hf, "num_attention_heads", None),
            32,
        )
    )

    def _kv_heads() -> Any:
        getter = getattr(model_config, "get_num_kv_heads", None)
        if callable(getter):
            return getter(tp_size)
        total = getattr(hf, "num_key_value_heads", None)
        return None if total is None else max(int(total) // tp_size, 1)

    dtype = getattr(model_config, "dtype", None)
    dims = ModelDims(
        num_layers=int(
            geom(
                "num_layers",
                lambda: getattr(model_config, "num_hidden_layers", None)
                or getattr(hf, "num_hidden_layers", None),
                32,
            )
        ),
        hidden_size=hidden_size,
        intermediate_size=max(
            int(
                geom(
                    "intermediate_size",
                    lambda: getattr(hf, "intermediate_size", None),
                    4 * hidden_size,
                )
            )
            // tp_size,
            1,
        ),
        num_heads=max(num_heads_total // tp_size, 1),
        num_kv_heads=int(geom("num_kv_heads", _kv_heads, 8)),
        head_size=int(
            geom(
                "head_size",
                lambda: getattr(model_config, "head_dim", None)
                or getattr(hf, "head_dim", None)
                or (hidden_size // num_heads_total if num_heads_total else None),
                128,
            )
        ),
        vocab_size=int(
            geom(
                "vocab_size",
                lambda: getattr(model_config, "vocab_size", None)
                or getattr(hf, "vocab_size", None),
                128256,
            )
        ),
        dtype_bytes=int(geom("dtype_bytes", lambda: getattr(dtype, "itemsize", None), 2)),
        defaulted_fields=tuple(defaulted),
        num_experts=num_experts,
        top_k=top_k,
        moe_intermediate_size=expert_width,
        local_num_experts=num_experts,
    )
    if family is not None:
        dims = with_routed_layers(
            dims,
            [layer for layer in range(dims.num_layers) if family.routes(hf, layer)],
            shared_expert_intermediate_size=family.shared_width(hf),
        )
    if defaulted:
        logger.warning(
            "ModelDims: geometry fields defaulted to Llama-8B-shaped values: %s. "
            "Latency terms driven by them describe a phantom geometry.",
            ", ".join(defaulted),
        )
    return dims


def _dtype_bytes_from_sglang_dtype(dtype: Any, *, default: int = 2) -> int:
    itemsize = getattr(dtype, "itemsize", None)
    if type(itemsize) is int and itemsize > 0:
        return itemsize
    text = str(dtype or "").strip().lower()
    if text in {"", "auto", "none"}:
        return default
    if text in {"bfloat16", "torch.bfloat16", "bf16", "float16", "torch.float16", "fp16", "half"}:
        return 2
    if text in {"float32", "torch.float32", "fp32", "float"}:
        return 4
    if text in {"fp8", "float8_e4m3fn", "torch.float8_e4m3fn", "float8_e4m3fnuz", "fp8_e4m3"}:
        return 1
    raise ValueError(f"unrecognized SGLang activation dtype {dtype!r}")


def _sglang_moe_quant_kind(model_config: Any, hf: Any, server_args: Any) -> str:
    candidates: list[Any] = []
    if server_args is not None:
        candidates.append(getattr(server_args, "quantization", None))
    candidates.extend(_config_field_values(model_config, hf, "quantization"))
    for raw in _config_field_values(model_config, hf, "quantization_config"):
        if isinstance(raw, Mapping):
            if raw.get("input_global_scale") is not None:
                return "nvfp4"
            candidates.append(raw.get("quant_method"))
            candidates.append(raw.get("weight_dtype"))
        elif raw is not None:
            if getattr(raw, "input_global_scale", None) is not None:
                return "nvfp4"
            candidates.append(getattr(raw, "quant_method", None))
            candidates.append(getattr(raw, "weight_dtype", None))
    for item in candidates:
        if item is None:
            continue
        text = str(item).strip().lower()
        if text in {"", "none", "false"}:
            continue
        if "nvfp4" in text or "fp4" in text or "float4" in text or "mxfp4" in text:
            return "nvfp4"
        if "mxfp8" in text:
            return "mxfp8"
        if "fp8" in text or "float8" in text:
            return "fp8"
        if "int8" in text or "w8a8" in text:
            return "int8"
        if any(k in text for k in ("awq", "gptq", "marlin", "gguf", "bitsandbytes")):
            return "weight_only"
        return text
    return "none"


def moe_activation_precision_from_sglang(
    model_config: Any,
    server_args: Any = None,
    *,
    env: Mapping[str, str] | None = None,
    directional_enabled: bool = True,
) -> MoeActivationPrecision | None:
    """Resolve directional MoE dispatch and combine element widths off SGLang config.

    Returns ``None`` for dense models, single-rank ``ep_size < 2``,
    ``moe_a2a_backend="none"``, or when directional precision is explicitly
    bypassed. Under pinned SGLang ``bfeae4e``
    (``srt/layers/moe/utils.py:227-290``, ``token_dispatcher/deepep.py:436-468,854-865``,
    and ``token_dispatcher/moriep.py:296-303,443-525``):

    - ``deepep``, ``mooncake``, and ``nixl`` combine in ``model_dtype_bytes``
      (``2`` bytes for BF16) while dispatching in ``1`` byte under FP8
      (default ``deepep_dispatcher_output_dtype="auto"`` on non-CUTLASS/CuTeDSL
      runners, or explicit ``"fp8"``/``"int8"``/``"mxfp8"``) and ``2`` bytes
      under ``deepep_dispatcher_output_dtype="bf16"`` or
      ``SGLANG_DEEPEP_BF16_DISPATCH=1`` / ``SGLANG_NIXL_EP_BF16_DISPATCH=1``;
    - ``mori`` defaults to ``(1, 2)`` on FP8 checkpoints and ``(2, 2)`` on
      unquantized BF16 checkpoints, and switches to ``1``-byte combine when
      low-precision combine is explicitly enabled via
      ``SGLANG_MORI_COMBINE_DTYPE`` (``fp8`` or ``fp8_direct_cast``) or
      ``SGLANG_MORI_FP8_COMB=1``.

    Sub-byte ``nvfp4``/``fp4`` modes and unknown dtype spellings fail closed.
    """

    env_map = os.environ if env is None else env
    if (
        not directional_enabled
        or not _env_flag(env_map, "SIMLLM_MOE_DIRECTIONAL_PRECISION", True)
        or not _env_flag(env_map, "SIMLLM_SGLANG_MOE_DIRECTIONAL_PRECISION", True)
    ):
        return None
    hf = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    family = _matching_moe_family(model_config, hf)
    if family == "dense" or (family is None and not _has_moe_sentinel(model_config, hf)):
        return None
    if server_args is None:
        return None
    raw_ep = (
        getattr(server_args, "ep_size", None)
        or getattr(server_args, "moe_ep_size", None)
        or 1
    )
    if isinstance(raw_ep, bool) or not isinstance(raw_ep, Integral):
        raise TypeError(f"SGLang ep_size must be an integer, got {raw_ep!r}")
    if int(raw_ep) < 2:
        return None
    backend = str(getattr(server_args, "moe_a2a_backend", "none") or "none").strip().lower()
    if backend in {"", "none"}:
        return None

    model_dtype_bytes = _dtype_bytes_from_sglang_dtype(
        getattr(model_config, "dtype", None),
        default=2,
    )
    quant_kind = _sglang_moe_quant_kind(model_config, hf, server_args)

    if backend in {"deepep", "mooncake", "nixl"}:
        if _env_flag(env_map, "SGLANG_MOE_NVFP4_DISPATCH", False):
            raise NotImplementedError(
                "SGLang SGLANG_MOE_NVFP4_DISPATCH selects sub-byte 4-bit dispatch "
                "that MoeActivationPrecision cannot represent as whole element bytes"
            )
        output_dtype = str(
            getattr(server_args, "deepep_dispatcher_output_dtype", "auto") or "auto"
        ).strip().lower()
        if output_dtype in {"nvfp4", "fp4"}:
            raise NotImplementedError(
                f"SGLang deepep_dispatcher_output_dtype={output_dtype!r} is sub-byte "
                "and cannot be represented as whole element bytes"
            )
        if output_dtype not in {"auto", "bf16", "fp8", "int8", "mxfp8"}:
            raise ValueError(
                f"unrecognized SGLang deepep_dispatcher_output_dtype {output_dtype!r}"
            )
        if output_dtype == "bf16":
            dispatch_bytes = model_dtype_bytes
        elif output_dtype in {"fp8", "int8", "mxfp8"}:
            dispatch_bytes = 1
        elif (
            (backend == "deepep" and _env_flag(env_map, "SGLANG_DEEPEP_BF16_DISPATCH", False))
            or (backend == "nixl" and _env_flag(env_map, "SGLANG_NIXL_EP_BF16_DISPATCH", False))
        ):
            dispatch_bytes = model_dtype_bytes
        else:
            if quant_kind == "nvfp4":
                raise NotImplementedError(
                    "SGLang NVFP4 DeepEP dispatch is sub-byte and cannot be "
                    "represented as whole element bytes"
                )
            if quant_kind not in {"none", "weight_only", "fp8", "int8", "mxfp8"}:
                raise NotImplementedError(
                    f"SGLang MoE quantization {quant_kind!r} has no classified "
                    "DeepEP dispatch precision"
                )
            runner_backend = str(
                getattr(server_args, "moe_runner_backend", "auto") or "auto"
            ).strip().lower()
            if runner_backend in {"flashinfer_cutedsl", "cutlass", "humming"}:
                dispatch_bytes = model_dtype_bytes
            else:
                dispatch_bytes = 1
        return MoeActivationPrecision(
            dispatch_bytes_per_element=dispatch_bytes,
            combine_bytes_per_element=model_dtype_bytes,
        )

    if backend == "mori":
        if quant_kind in {"fp8", "mxfp8"}:
            dispatch_kind = "fp8"
            combine_kind = "bf16"
        elif quant_kind == "nvfp4":
            dispatch_kind = "fp4"
            combine_kind = "fp8"
        elif quant_kind in {"none", "weight_only"}:
            dispatch_kind = "bf16"
            combine_kind = "bf16"
        else:
            raise NotImplementedError(
                f"SGLang MoRI quantization {quant_kind!r} has no classified "
                "activation precision"
            )

        if "SGLANG_MORI_DISPATCH_DTYPE" in env_map:
            override_disp = env_map["SGLANG_MORI_DISPATCH_DTYPE"].strip().lower()
            if override_disp != "auto":
                if override_disp not in {"bf16", "fp8", "fp4"}:
                    raise ValueError(
                        "unrecognized SGLANG_MORI_DISPATCH_DTYPE "
                        f"{env_map['SGLANG_MORI_DISPATCH_DTYPE']!r}"
                    )
                dispatch_kind = override_disp
        else:
            if _env_flag(env_map, "SGLANG_MORI_FP8_DISP", False):
                dispatch_kind = "fp8"
            if _env_flag(env_map, "SGLANG_MORI_FP4_DISP", False):
                dispatch_kind = "fp4"

        if "SGLANG_MORI_COMBINE_DTYPE" in env_map:
            override_comb = env_map["SGLANG_MORI_COMBINE_DTYPE"].strip().lower()
            if override_comb != "auto":
                if override_comb not in {"bf16", "fp8", "fp8_direct_cast", "fp4"}:
                    raise ValueError(
                        "unrecognized SGLANG_MORI_COMBINE_DTYPE "
                        f"{env_map['SGLANG_MORI_COMBINE_DTYPE']!r}"
                    )
                combine_kind = override_comb
        elif _env_flag(env_map, "SGLANG_MORI_FP8_COMB", False):
            combine_kind = "fp8"

        if dispatch_kind == "fp4" or combine_kind == "fp4":
            raise NotImplementedError(
                "SGLang MoRI fp4 dispatch or combine is sub-byte and cannot be "
                "represented as whole element bytes"
            )
        dispatch_bytes = 1 if dispatch_kind == "fp8" else model_dtype_bytes
        combine_bytes = (
            1
            if combine_kind in {"fp8", "fp8_direct_cast"}
            else model_dtype_bytes
        )
        return MoeActivationPrecision(
            dispatch_bytes_per_element=dispatch_bytes,
            combine_bytes_per_element=combine_bytes,
        )

    raise NotImplementedError(
        f"SGLang moe_a2a_backend {backend!r} has no classified directional "
        "activation precision"
    )


def _worker_model_dims(
    sim_config: SimWorkerConfig,
    model_config: Any,
    tp_size: Any,
    *,
    moe_ep_size: Any,
    moe_dp_size: Any,
    ep_num_redundant_experts: Any,
    dims_override: ModelDims | None = None,
) -> ModelDims:
    """Use an explicit study projection or retain the strict config reader."""

    if dims_override is not None:
        return dims_override
    if sim_config.model_dims_override is not None:
        return sim_config.model_dims_override
    return model_dims_from_sglang(
        model_config,
        tp_size,
        moe_ep_size=moe_ep_size,
        moe_dp_size=moe_dp_size,
        ep_num_redundant_experts=ep_num_redundant_experts,
    )


# The runner stub and the worker (SGLang required beyond this point)

class SimModelRunnerStub(_ModelRunnerBase):
    """``ModelRunner`` that loads no weights and allocates no KV tensors.

    Modeled on SGLang's own ``MlxModelRunnerStub`` (the in-tree proof that
    the scheduler runs against fabricated pools): ``__init__`` is inherited,
    so device selection, ``init_torch_distributed`` (gloo on CPU) and the
    ``forward_stream`` the scheduler adopts all happen for real; only
    ``initialize`` and ``load_model`` are replaced with metadata-only
    versions, and ``alloc_memory_pool`` becomes a no-op because
    ``initialize`` already built the pools.
    """

    #: The base runner installs these in its full ``initialize``; the
    #: scheduler reads both (``canary_manager`` guarded, ``prefill_aware_swa``
    #: unconditionally on every prefill admission), so pin them here.
    canary_manager = None
    prefill_aware_swa = False
    precision_framework_level = FrameworkLevel.MODEL_RUNNER

    def bind_simulated_tp_group(
        self,
        group: SimGroupCoordinator,
        *,
        event_stream: GroupCoordinatorEventStream | None = None,
    ) -> None:
        """Bind the optional logical TP group after base runner construction."""

        if not isinstance(group, SimGroupCoordinator):
            raise TypeError("group must be an SGLang SimGroupCoordinator")
        self.simulated_tp_group = group
        self._coordinator_event_stream = event_stream

    @property
    def coordinator_events(self) -> tuple[GroupCoordinatorEvent, ...]:
        group = getattr(self, "simulated_tp_group", None)
        return () if group is None else group.events

    def observe_tp_step(self) -> GroupCoordinatorEvent | None:
        """Emit the fixed shape-only TP boundary for one model step."""

        group = getattr(self, "simulated_tp_group", None)
        if group is None:
            return None
        tensor = ShapeTensor(
            (1, SGLANG_TP_PAYLOAD_BYTES // FLOAT32.itemsize),
            dtype=FLOAT32,
            element_size_bytes=FLOAT32.itemsize,
        )
        group.all_reduce(tensor)
        event = group.events[-1]
        stream = getattr(self, "_coordinator_event_stream", None)
        if stream is not None:
            stream.append(event)
        return event

    def load_model(self) -> None:
        """Metadata only; no weights. ``support_pp`` probes the forward
        signature, so a stand-in model with a no-arg ``forward`` resolves it
        to False, which matches the adapter's PP stance."""

        class _SimModel:
            @staticmethod
            def forward() -> None:
                return None

        self.model = _SimModel()
        self.sliding_window_size = None
        chunk = getattr(self.model_config, "attention_chunk_size", None)
        if getattr(self.model_config, "is_hybrid_swa", False) and getattr(
            self.model_config, "sliding_window_size", None
        ):
            self.sliding_window_size = self.model_config.sliding_window_size
        elif chunk is not None:
            self.sliding_window_size = chunk
        self.dtype = self.model_config.dtype
        self.weight_load_time = 0.0

    def _schedule_ctx(self) -> Any:
        try:
            from sglang.srt.runtime_context import get_schedule

            return get_schedule()
        except Exception:  # noqa: BLE001 - context bag is newer than some trees
            return self.server_args

    def initialize(self) -> None:
        from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
        from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
        from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

        class _SimKVCache(KVCache):
            """KV cache that owns no buffers; every accessor raises.

            Bypasses ``KVCache.__init__`` (which may touch CUDA memory
            pools) and hand-sets the attributes the allocator and scheduler
            read, exactly as SGLang's ``_DummyKVCache`` does.
            """

            def __init__(
                self,
                size: int,
                dtype: Any,
                device: str,
                *,
                head_num: int = 1,
                page_size: int = 1,
            ) -> None:
                self.size = size
                self.page_size = page_size
                self.dtype = dtype
                self.store_dtype = dtype
                self.device = device
                self.head_num = max(int(head_num), 1)
                self.layer_num = 0
                self.start_layer = 0
                self.end_layer = 0
                self.mem_usage = 0
                self.cpu_offloading_chunk_size = 8192
                self.layer_transfer_counter = None
                self.enable_custom_mem_pool = False
                self.custom_mem_pool = None

            def get_key_buffer(self, layer_id: int) -> Any:
                raise RuntimeError("SimModelRunnerStub owns no KV buffers")

            def get_value_buffer(self, layer_id: int) -> Any:
                raise RuntimeError("SimModelRunnerStub owns no KV buffers")

            def get_kv_buffer(self, layer_id: int) -> Any:
                raise RuntimeError("SimModelRunnerStub owns no KV buffers")

            def set_kv_buffer(self, layer: Any, loc: Any, cache_k: Any, cache_v: Any) -> None:
                raise RuntimeError("SimModelRunnerStub owns no KV buffers")

            def get_kv_size_bytes(self) -> tuple[int, int]:
                return 0, 0

            def get_contiguous_buf_infos(self) -> tuple[list[int], list[int], list[int]]:
                return [], [], []

            def maybe_get_custom_mem_pool(self) -> None:
                return None

        try:
            from sglang.srt.runtime_context import get_exec

            memory_saver = bool(get_exec().features.enable_memory_saver)
        except Exception:  # noqa: BLE001 - context bag is newer than some trees
            memory_saver = bool(getattr(self.server_args, "enable_memory_saver", False))
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=memory_saver)

        self.sampler = None
        self.load_model()

        num_layers = int(
            getattr(self.model_config, "num_hidden_layers", 0)
            or getattr(self.model_config, "num_attention_layers", 0)
            or 1
        )
        try:
            from sglang.srt.model_executor.model_runner_components.layer_setup import (
                ModelLayerInfo,
            )

            self.layer_info = ModelLayerInfo(
                start_layer=0, end_layer=num_layers, num_effective_layers=num_layers
            )
        except ImportError:
            from types import SimpleNamespace

            self.layer_info = SimpleNamespace(
                start_layer=0, end_layer=num_layers, num_effective_layers=num_layers
            )

        self.kv_cache_dtype = self.dtype
        configure_kv_dtype = getattr(self, "configure_kv_cache_dtype", None)
        if callable(configure_kv_dtype):
            try:
                configure_kv_dtype()
            except Exception:  # noqa: BLE001 - fall back when global context is absent
                self.kv_cache_dtype = self.dtype
        if not getattr(self, "kv_cache_dtype_str", None):
            self.kv_cache_dtype_str = str(
                getattr(self.server_args, "kv_cache_dtype", "auto") or "auto"
            )
        schedule = self._schedule_ctx()
        pool_size = getattr(schedule, "max_total_tokens", None)
        self.max_total_num_tokens = int(pool_size or self.model_config.context_len)
        # get_tokens_per_layer_info reads these unconditionally; SGLang's own
        # MLX stub forgets them (latent AttributeError upstream).
        self.full_max_total_num_tokens = self.max_total_num_tokens
        self.swa_max_total_num_tokens = self.max_total_num_tokens
        self.is_hybrid_swa = False

        capacity_cap = max(self.max_total_num_tokens // 2, 1)
        requested = getattr(schedule, "max_running_requests", None)
        if requested is None:
            self.max_running_requests = min(capacity_cap, 4096)
        else:
            per_worker = max(
                int(requested) // max(int(getattr(self.ps, "attn_dp_size", 1) or 1), 1), 1
            )
            self.max_running_requests = min(per_worker, capacity_cap)

        disagg_mode = str(
            getattr(self.server_args, "disaggregation_mode", "null") or "null"
        ).strip().lower()
        if disagg_mode == "decode":
            extra_slots = max(
                0,
                int(
                    getattr(self.server_args, "disaggregation_decode_extra_slots", 0)
                    or 0
                ),
            )
            pool_req_slots = self.max_running_requests + extra_slots
            pool_max_context_len = int(self.model_config.context_len) + 4
        else:
            pool_req_slots = self.max_running_requests
            pool_max_context_len = int(self.model_config.context_len)

        self.req_to_token_pool = ReqToTokenPool(
            size=pool_req_slots,
            max_context_len=pool_max_context_len,
            device="cpu",
            enable_memory_saver=False,
        )
        attn_tp_size = max(int(getattr(self.ps, "attn_tp_size", 1) or 1), 1)
        get_kv_heads = getattr(self.model_config, "get_num_kv_heads", None)
        if callable(get_kv_heads):
            kv_head_num = max(1, int(get_kv_heads(attn_tp_size)))
        else:
            kv_head_num = max(
                1,
                int(getattr(self.model_config, "num_key_value_heads", 1) or 1),
            )
        page_size = int(getattr(schedule, "page_size", None) or 1)
        sim_kv = _SimKVCache(
            size=self.max_total_num_tokens,
            dtype=self.kv_cache_dtype,
            device="cpu",
            head_num=kv_head_num,
            page_size=page_size,
        )
        self.token_to_kv_pool = sim_kv
        if page_size == 1:
            self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
                size=self.max_total_num_tokens,
                dtype=self.kv_cache_dtype,
                device="cpu",
                kvcache=sim_kv,
                need_sort=False,
            )
        else:
            self.token_to_kv_pool_allocator = paged_allocator(
                size=self.max_total_num_tokens,
                page_size=page_size,
                dtype=self.kv_cache_dtype,
                device="cpu",
                kvcache=sim_kv,
            )

        self.decode_cuda_graph_runner = None
        self.graph_memory_usage = {}
        self.graph_time_usage = {}
        self.attn_backend = None
        self.init_ngram_embedding_manager()
        logger.info(
            "SimModelRunnerStub: pools fabricated (max_total_num_tokens=%d, "
            "max_running_requests=%d, zero KV allocation)",
            self.max_total_num_tokens,
            self.max_running_requests,
        )

    def alloc_memory_pool(self, *args: Any, **kwargs: Any) -> None:
        """No-op: ``initialize`` already built the fabricated pools."""

    def init_attention_backends(self, *args: Any, **kwargs: Any) -> None:
        """No-op: there is no attention to back."""

    def init_cuda_graphs(self, *args: Any, **kwargs: Any) -> None:
        """No-op: nothing to capture."""

    def init_threads_binding(self, *args: Any, **kwargs: Any) -> None:
        """No-op: simulated forward passes execute no host OpenMP kernels."""
        self.local_omp_cpuid = "all"

    def init_torch_distributed(self) -> None:
        """Initialize distributed groups without opening PyNccl on CPU workers."""
        if str(getattr(self, "device", "")) == "cpu":
            previous = os.environ.get("SGLANG_NCCL_SO_PATH")
            os.environ["SGLANG_NCCL_SO_PATH"] = "/simllm-cpu-mode-no-nccl.so"
            try:
                super().init_torch_distributed()
            finally:
                if previous is None:
                    os.environ.pop("SGLANG_NCCL_SO_PATH", None)
                else:
                    os.environ["SGLANG_NCCL_SO_PATH"] = previous
            return
        super().init_torch_distributed()


class SimTpModelWorker(_TpWorkerBase):
    """SGLang TP worker whose forward passes are simulated, not run.

    Installed by :mod:`simllm.adapters.sglang.plugin` (a ``REPLACE`` hook on
    ``Scheduler.init_tp_model_worker``). Inherits ``TpModelWorker`` for all
    scheduler bookkeeping, the same pattern as SGLang's MLX worker, and
    overrides model-runner construction and the forward itself.
    """

    precision_framework_level = FrameworkLevel.MODEL_RUNNER

    def __init__(
        self,
        server_args: Any,
        gpu_id: int,
        ps: Any,
        nccl_port: int,
        is_draft_worker: bool = False,
        req_to_token_pool: Any = None,
        token_to_kv_pool_allocator: Any = None,
        memory_pool_config: Any = None,
        is_multi_layer_eagle: bool = False,
        context_length: int | None = None,
        draft_attention_backend: str | None = None,
    ) -> None:
        if _SGLANG_IMPORT_ERROR is not None:
            raise _missing_sglang_error()
        if (
            is_draft_worker
            or is_multi_layer_eagle
            or draft_attention_backend is not None
        ):
            raise RuntimeError(
                "SimTpModelWorker serves only the plain target-model worker; "
                "draft workers and multi-layer EAGLE require speculative state "
                "that the stub does not fabricate (SGL-5)."
            )
        self.sim_config = _HOOKS.config or SimWorkerConfig.from_env()
        self.precision = _HOOKS.precision
        self.selected_precision_levels = check_precision_selection(
            self.precision,
            framework=FrameworkLevel.MODEL_RUNNER,
            request_outcome=(
                RequestOutcomeLevel.FABRICATED
                if self.sim_config.replay_run_path is None
                else None
            ),
            selection_source="SimTpModelWorker",
        )
        self.require_tp_shard_match = self.sim_config.require_tp_shard_match
        self.sim_gpu = _HOOKS.gpu or self.sim_config.gpu_spec()
        self.compute_provider: ComputeProvider = (
            _HOOKS.compute_provider or RooflineProvider(efficiency=self.sim_config.efficiency)
        )
        self.host_model = _HOOKS.host_model or (
            HostInitiationModel(
                initiation_delay_ps=self.sim_config.host_initiation_ps
            )
            if self.sim_config.host_initiation_ps
            else HostInitiationModel.ideal()
        )
        self.step_sink: StepSink | None = _HOOKS.step_sink
        _validate_host_model_selection(
            self.host_model,
            self.sim_gpu,
            self.step_sink,
        )
        explicit_dims = _resolve_dims_override(
            _HOOKS.dims,
            self.sim_config,
            self.step_sink,
        )
        self.step_records: list[StepRecord] = []
        self.step_results: list[StepResult] = []
        self._record_stream = (
            StepRecordStream(self.sim_config.step_records_path)
            if self.sim_config.step_records_path
            else None
        )
        self.clock = VirtualClock()
        if self.sim_config.project_communicator:
            if not isinstance(self.step_sink, ObservationStepSink):
                raise TypeError(
                    "project_communicator=True requires an ObservationStepSink"
                )
            self.step_sink.bind_clock(self.clock)
        serves_kv = self.sim_config.kv_service == KV_SERVICE_PER_LAYER
        if serves_kv:
            require_observable_engine(server_args)
            if (
                not isinstance(self.step_sink, ObservationStepSink)
                or not isinstance(self.step_sink, KvServiceStepSink)
                or self.step_sink.kv_pool is None
            ):
                raise TypeError(
                    f"kv_service={KV_SERVICE_PER_LAYER!r} requires a KvServiceStepSink with a "
                    "pool, such as a DeviceRuntimeStepSink with kv_service_rate_bps"
                )
            self.step_sink.bind_clock(self.clock)
        self.latest_observations: ExecutionObservations | None = None
        self.translator = SglStepTranslator(
            sample_identity=self.sim_config.sample_identity
        )
        self.step_index = 0
        self.simulated_tp_group: SimGroupCoordinator | None = None
        self.coordinator_observer: GroupCoordinatorObserver | None = None
        self._coordinator_event_stream: GroupCoordinatorEventStream | None = None
        super().__init__(
            server_args=server_args,
            gpu_id=gpu_id,
            ps=ps,
            nccl_port=nccl_port,
            is_draft_worker=is_draft_worker,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            memory_pool_config=memory_pool_config,
            is_multi_layer_eagle=is_multi_layer_eagle,
            context_length=context_length,
            draft_attention_backend=draft_attention_backend,
        )
        tp_size = int(getattr(self.server_args, "tp_size", 1) or 1)
        self.executed_tp_size = int(
            getattr(self.ps, "attn_tp_size", None)
            or getattr(self.ps, "tp_size", None)
            or tp_size
        )
        self.dims = _worker_model_dims(
            self.sim_config,
            self.model_config,
            tp_size,
            moe_ep_size=getattr(self.ps, "moe_ep_size", 1) or 1,
            moe_dp_size=getattr(self.ps, "moe_dp_size", 1) or 1,
            ep_num_redundant_experts=int(
                getattr(self.server_args, "ep_num_redundant_experts", 0) or 0
            ),
            dims_override=explicit_dims,
        )
        self.moe_activation_precision = moe_activation_precision_from_sglang(
            self.model_config,
            self.server_args,
            directional_enabled=self.sim_config.directional_moe_precision,
        )
        if self.moe_activation_precision is not None and self.step_sink is not None:
            binder = getattr(self.step_sink, "bind_moe_activation_precision", None)
            if callable(binder):
                binder(self.moe_activation_precision)
        if self.require_tp_shard_match:
            validate_tp_shard_alignment(
                self.model_config,
                self.executed_tp_size,
                self.dims,
                self.step_sink,
            )
        self.token_id = self._resolve_token_id()
        self.replay = (
            SglReplayTokenSource.from_path(
                self.sim_config.replay_run_path,
                max_context_len=int(self.model_config.context_len),
            )
            if self.sim_config.replay_run_path
            else None
        )
        if self.replay is not None:
            self.selected_precision_levels = check_precision_selection(
                self.precision,
                framework=FrameworkLevel.MODEL_RUNNER,
                request_outcome=self.replay.precision_request_outcome_level,
                selection_source="SimTpModelWorker",
            )
        self._configure_simulated_communicator()
        self._layer_kv = (
            LayerKvObserver(self.dims.num_layers, self.step_sink, self.clock)
            if serves_kv
            else None
        )
        _LATEST[:] = [self]
        logger.info(
            "SimTpModelWorker: mode=%s, gpu=%s, pinned SGLang commit %s",
            self.sim_config.mode,
            self.sim_gpu.name,
            PINNED_SGLANG_COMMIT,
        )

    def _configure_simulated_communicator(self) -> None:
        logical_size = self.sim_config.communicator_tp_size
        if logical_size is None:
            return
        logical_rank = int(getattr(self.ps, "tp_rank", 0) or 0)
        if logical_rank >= logical_size:
            raise ValueError(
                f"SGLang TP rank {logical_rank} is outside simulated TP size "
                f"{logical_size}"
            )
        self.coordinator_observer = GroupCoordinatorObserver(self.clock)
        self.simulated_tp_group = SimGroupCoordinator(
            group_name="tp",
            ranks=tuple(range(logical_size)),
            rank=logical_rank,
            local_rank=int(getattr(self.ps, "gpu_id", self.gpu_id) or 0),
            clock=self.clock,
            observer=self.coordinator_observer,
            stack_config=NcclStackConfig(
                channel_count=1,
                chunk_bytes=SGLANG_TP_PAYLOAD_BYTES // logical_size,
                fifo_slots_per_channel=2,
            ),
        )
        if self.sim_config.communicator_events_path:
            self._coordinator_event_stream = GroupCoordinatorEventStream(
                self.sim_config.communicator_events_path
            )
        self._model_runner.bind_simulated_tp_group(
            self.simulated_tp_group,
            event_stream=self._coordinator_event_stream,
        )

    @property
    def coordinator_events(self) -> tuple[GroupCoordinatorEvent, ...]:
        return self._model_runner.coordinator_events

    def _init_model_runner(self) -> None:
        try:
            from sglang.srt.runtime_context import get_schedule

            mem_fraction = get_schedule().mem_fraction_static
        except Exception:  # noqa: BLE001 - context bag is newer than some trees
            mem_fraction = getattr(self.server_args, "mem_fraction_static", 0.9)
        self._model_runner = SimModelRunnerStub(
            model_config=self.model_config,
            mem_fraction_static=mem_fraction,
            gpu_id=self.gpu_id,
            ps=self.ps,
            nccl_port=self.nccl_port,
            server_args=self.server_args,
            is_draft_worker=self.is_draft_worker,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            memory_pool_config=self.memory_pool_config,
            draft_attention_backend=self.draft_attention_backend,
        )

    def get_pad_input_ids_func(self) -> None:
        """The stub runner has no real model to take a pad function from."""
        return

    def init_attention_backends(self, *args: Any, **kwargs: Any) -> None:
        """No-op: the base would rebuild real backends over the stub."""

    def init_cuda_graphs(self, *args: Any, **kwargs: Any) -> None:
        """No-op: nothing to capture."""

    def init_threads_binding(self, *args: Any, **kwargs: Any) -> None:
        """No-op: simulated forward passes execute no host OpenMP kernels."""
        self.local_omp_cpuid = "all"

    def init_torch_distributed(self) -> None:
        """Initialize distributed groups without opening PyNccl on CPU workers."""
        if str(getattr(self, "device", "")) == "cpu":
            previous = os.environ.get("SGLANG_NCCL_SO_PATH")
            os.environ["SGLANG_NCCL_SO_PATH"] = "/simllm-cpu-mode-no-nccl.so"
            try:
                super().init_torch_distributed()
            finally:
                if previous is None:
                    os.environ.pop("SGLANG_NCCL_SO_PATH", None)
                else:
                    os.environ["SGLANG_NCCL_SO_PATH"] = previous
            return
        super().init_torch_distributed()

    def _resolve_token_id(self) -> int:
        """Fabricated token id: mid-vocabulary, never a stop token."""
        vocab_size = max(self.dims.vocab_size, 2)
        if self.sim_config.token_id is not None:
            return max(0, min(self.sim_config.token_id, vocab_size - 1))
        return vocab_size // 2

    def register_remote_prefix(self, request_id: str, num_tokens: int) -> None:
        """Carry a driver-owned prefix into logical request-shape pricing."""

        self.translator.register_remote_prefix(request_id, num_tokens)

    def follow(self, scheduler: Any) -> None:
        """Let a KV service by layers see what the scheduler does to its slots.

        Without one nothing of the scheduler changes. The plugin calls this for the scheduler
        that it gives this worker to.
        """

        if self._layer_kv is not None:
            self._layer_kv.follow(scheduler)

    def drain(self) -> None:
        """Tell the sink what has happened to the KV slots since the last step.

        Requests give their slots back after their last step, and the next step takes that to
        the sink. This is for the end of a run, when no step follows. It computes nothing,
        takes no time and adds no step record. A step that follows all the same leaves one
        number out.
        """

        if self._layer_kv is None or not self._layer_kv.pending:
            return
        record = StepRecord(
            step_index=self.step_index,
            virtual_time_ps=self.clock.now_ps,
            num_sampled=0,
            sampled_request_ids=[],
        )
        self.step_index += 1
        self._observe_kv(record)

    def forward_batch_generation(
        self,
        batch: Any,
        forward_batch: Any = None,
        pp_proxy_tensors: Any = None,
        is_verify: bool = False,
        skip_attn_backend_init: Any = None,
        *,
        capture_hidden_mode: Any = None,
    ) -> Any:
        """Simulate one step and fabricate its ``GenerationBatchResult``.

        ``next_token_ids`` must be an int64 tensor on the batch device: the
        scheduler's FutureMap relay checks ``isinstance(..., torch.Tensor)``
        and writes into a scheduler-device buffer without a device cast, so
        a list (or a wrong-device tensor) silently corrupts the next decode
        step's inputs.
        """
        import torch
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.managers.utils import GenerationBatchResult

        if capture_hidden_mode is not None:
            raise NotImplementedError(
                "SimTpModelWorker fabricates no hidden states; hidden-state "
                "capture is unsupported (SGL-5)."
            )

        if batch is None:
            raise RuntimeError(
                "SimTpModelWorker only serves the ScheduleBatch path; a bare "
                "ForwardBatch call means the engine loop changed shape."
            )
        if getattr(batch, "return_logprob", False):
            raise NotImplementedError(
                "SimTpModelWorker fabricates no logprobs and SGLang "
                "dereferences them unguarded; remove logprob sampling "
                "params (SGL-5)."
            )
        rows = observe_schedule_batch(batch)
        if not rows:
            return GenerationBatchResult(
                logits_output=LogitsProcessorOutput(next_token_logits=None),
                can_run_cuda_graph=False,
            )

        record = self.translator.translate(
            step_index=self.step_index,
            virtual_time_ps=self.clock.now_ps,
            rows=rows,
        )
        self.step_index += 1
        event_start = len(self.coordinator_events)
        self._model_runner.observe_tp_step()
        step_events = (
            self.coordinator_events[event_start:]
            if self.sim_config.project_communicator
            else ()
        )
        num_sampled = (
            len(rows) if record.num_sampled is None else record.num_sampled
        )
        self._settle(
            record,
            num_sampled=num_sampled,
            coordinator_events=step_events,
        )

        device = getattr(batch, "device", None) or "cpu"
        if self.replay is None:
            # The fabricated identity off path keeps its accepted construction.
            next_token_ids = torch.full(
                (len(rows),), self.token_id, dtype=torch.long, device=device
            )
        else:
            next_token_ids = torch.tensor(
                sample_adapter_tokens(self.replay, batch, rows, self.token_id),
                dtype=torch.long,
                device=device,
            )
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=next_token_ids,
            can_run_cuda_graph=False,
        )

    def _observe_kv(self, record: StepRecord) -> StepResult | None:
        """Give the sink a step with its KV operations."""

        self.latest_observations = self._layer_kv.observe(record)
        result = self.step_sink(record, self.latest_observations)
        self._layer_kv.check_pool()
        return result

    def _settle(
        self,
        record: StepRecord,
        num_sampled: int,
        *,
        coordinator_events: tuple[GroupCoordinatorEvent, ...] = (),
    ) -> StepResult:
        """Record the step, ask the sink or the provider for its duration."""
        _validate_host_model_selection(
            self.host_model,
            self.sim_gpu,
            self.step_sink,
        )
        if self.require_tp_shard_match:
            validate_tp_shard_alignment(
                self.model_config,
                self.executed_tp_size,
                self.dims,
                self.step_sink,
            )
        if self.sim_config.project_communicator:
            if not isinstance(self.step_sink, ObservationStepSink):
                raise TypeError(
                    "project_communicator=True requires an ObservationStepSink"
                )
            assert self.sim_config.communicator_tp_size is not None
            compute_latency_ps = estimate_step_latency_ps(
                self.dims,
                record,
                num_sampled,
                self.compute_provider,
                self.sim_gpu,
                self.host_model,
            )
            if self.host_model.is_calibrated:
                compute_latency_ps = ((compute_latency_ps + 999) // 1000) * 1000
            observations = observations_from_coordinator_events(
                record,
                coordinator_events,
                step_compute_ps=compute_latency_ps,
                participant_ranks=tuple(
                    range(self.sim_config.communicator_tp_size)
                ),
            )
            self.latest_observations = observations
            result = self.step_sink(record, observations)
            if result is None:
                raise RuntimeError(
                    "ObservationStepSink must return a StepResult under "
                    "project_communicator=True"
                )
        elif self._layer_kv is not None:
            result = self._observe_kv(record)
        else:
            self.latest_observations = None
            result = self.step_sink(record) if self.step_sink is not None else None
        if result is None:
            if not self.host_model.is_ideal and self.step_sink is not None:
                fallback = getattr(
                    self.step_sink,
                    "noncollective_step_latency_ps",
                    None,
                )
                if not callable(fallback):
                    raise RuntimeError(
                        "a nonideal step sink that returns None must implement "
                        "noncollective_step_latency_ps"
                    )
                latency_ps = fallback(record)
            else:
                latency_ps = estimate_step_latency_ps(
                    self.dims,
                    record,
                    num_sampled,
                    self.compute_provider,
                    self.sim_gpu,
                    self.host_model,
                )
                if self.host_model.is_calibrated:
                    latency_ps = ((latency_ps + 999) // 1000) * 1000
            result = StepResult(
                step_index=record.step_index,
                step_latency_ps=latency_ps,
                completed_at_ps=self.clock.now_ps + latency_ps,
            )
        self.step_records.append(record)
        self.step_results.append(result)
        if self._record_stream is not None:
            self._record_stream.append(record)
        self.clock.advance_to(max(result.completed_at_ps, self.clock.now_ps))
        if self.sim_config.mode == "paced" and result.step_latency_ps > 0:
            time.sleep(result.step_latency_ps / PS_PER_SECOND)
        return result
