"""In-process vLLM prefill/decode session over simulated GPUs.

One driver constructs role-declared engine pools, resetting process-wide
adapter hooks before each engine. All executors receive the same core virtual
clock. vLLM owns scheduling inside each pool; this driver only joins a
finished producer request to a consumer request through one core KV-handoff
event.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from simllm.adapters.vllm.executor import (
    SimExecutor,
    SimExecutorConfig,
    configure,
    latest_executor,
    reset_configuration,
)
from simllm.backends import HtsimStepSink, HtsimStepSinkConfig
from simllm.compute import (
    GPU_ENVELOPES,
    ComputeProvider,
    GpuSpec,
    HostInitiationModel,
    ModelDims,
    RooflineProvider,
)
from simllm.core import (
    KV_HANDOFF_AUTHORITY,
    CancellationResolution,
    DeclaredKvHandoffPolicy,
    DisaggregatedRequestTimeline,
    EngineCancellationAuthority,
    EngineFailureRecoveryRecord,
    IndependentCompositionPolicy,
    KvHandoffEvent,
    KvHandoffGeometry,
    KvHandoffJoin,
    KvHandoffPolicy,
    PendingKvHandoff,
    PendingKvHandoffPolicy,
    ServingPoolRole,
    StepRecord,
    VirtualClock,
)
from simllm.placement import PlacementManifest, declared_manifest

PD_CONNECTOR_NAME = "SimPdConnector"
PD_CONNECTOR_MODULE = "simllm.adapters.vllm.pd_connector"
PD_KV_PARAMS_SCHEMA = "simllm-pd-kv-params-v1"
PS_PER_SECOND = 1_000_000_000_000
DEPLOYMENT_CURVE_SCHEMA = "simllm-deployment-curve-v1"
DEPLOYMENT_CURVE_POINT_SCHEMA = "simllm-deployment-curve-point-v1"
PD_REQUEST_COMPARISON_SCHEMA = "simllm-vllm-pd-request-comparison-v1"
PD_REQUEST_OPAQUE_ROOT_FIELDS = (
    "prefill_internal_request_id",
    "decode_internal_request_id",
)


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _nonnegative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _fraction_json(value: Fraction) -> dict[str, int]:
    return {"numerator": value.numerator, "denominator": value.denominator}


def _engine_local_placement(role: ServingPoolRole, width: int) -> PlacementManifest:
    placement = declared_manifest(tp=width, nodes=1, gpus_per_node=width)
    for rank in placement.ranks:
        rank.pool_role = role.value
        rank.gpu_uuid = f"sim-{role.value}-gpu-{rank.global_rank}"
        rank.pci_bus_id = f"0000:00:{rank.local_rank:02x}.0"
    return placement


@dataclass(frozen=True)
class VllmPdSessionConfig:
    """Construction and pricing inputs for one vLLM P/D session."""

    model: str
    workdir: Path
    dims: ModelDims
    handoff_geometry: KvHandoffGeometry
    handoff_policy: KvHandoffPolicy | PendingKvHandoffPolicy
    model_revision: str | None = None
    prefill_engines: int = 1
    decode_engines: int = 1
    tensor_parallel_size: int = 8
    max_model_len: int = 64
    num_gpu_blocks_override: int = 64
    max_num_seqs: int = 8
    token_id: int = 512
    provider: ComputeProvider = field(
        default_factory=lambda: RooflineProvider(efficiency=0.7)
    )
    prefill_provider: ComputeProvider | None = None
    decode_provider: ComputeProvider | None = None
    gpu: GpuSpec = GPU_ENVELOPES["b100"]
    host_model: HostInitiationModel = field(default_factory=HostInitiationModel.ideal)
    engine_timing: str = "serialized"
    composition: IndependentCompositionPolicy | None = None
    prefill_num_gpu_blocks_override: int | None = None
    executor_mode: str = "virtual"
    replay_run_paths: Mapping[str, str] | None = None
    shared_collective_fabric: Any = None
    shared_peer_packet: Any = None
    shared_registration: Any = None
    collective_registration: Any = None
    enable_request_metric_reducer: bool = False
    emit_packet_breakdown: bool = False
    sink_profile: str = "rnic-nn-fluid"
    sink_linkspeed_bps: int = 400_000_000_000

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonblank string")
        if not isinstance(self.workdir, Path):
            raise TypeError("workdir must be a Path")
        if not isinstance(self.dims, ModelDims):
            raise TypeError("dims must be ModelDims")
        if not isinstance(self.handoff_geometry, KvHandoffGeometry):
            raise TypeError("handoff_geometry must be KvHandoffGeometry")
        shared = isinstance(self.handoff_policy, PendingKvHandoffPolicy)
        if not isinstance(self.handoff_policy, KvHandoffPolicy) and not shared:
            raise TypeError("handoff_policy must implement a synchronous or pending handoff capability")
        if shared and isinstance(self.handoff_policy, KvHandoffPolicy):
            raise ValueError("handoff policy cannot enable both timing authorities")
        for name in (
            "prefill_engines",
            "decode_engines",
            "tensor_parallel_size",
            "max_model_len",
            "num_gpu_blocks_override",
            "max_num_seqs",
            "token_id",
        ):
            _positive_int(name, getattr(self, name))
        if not isinstance(self.provider, ComputeProvider):
            raise TypeError("provider must implement ComputeProvider")
        for name in ("prefill_provider", "decode_provider"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, ComputeProvider):
                raise TypeError(f"{name} must implement ComputeProvider or be None")
        if not isinstance(self.gpu, GpuSpec):
            raise TypeError("gpu must be GpuSpec")
        if not isinstance(self.host_model, HostInitiationModel):
            raise TypeError("host_model must be HostInitiationModel")
        self.host_model.validate_device(self.gpu)
        if self.engine_timing not in ("serialized", "independent"):
            raise ValueError("engine_timing must be serialized or independent")
        if self.composition is not None and not isinstance(
            self.composition, IndependentCompositionPolicy
        ):
            raise TypeError(
                "composition must be IndependentCompositionPolicy or None"
            )
        if self.prefill_num_gpu_blocks_override is not None:
            _positive_int(
                "prefill_num_gpu_blocks_override",
                self.prefill_num_gpu_blocks_override,
            )
        if self.executor_mode not in ("virtual", "paced"):
            raise ValueError("executor_mode must be virtual or paced")
        if type(self.enable_request_metric_reducer) is not bool or type(
            self.emit_packet_breakdown
        ) is not bool:
            raise TypeError("reducer and packet-breakdown flags must be booleans")
        if self.composition is None:
            if (
                self.executor_mode != "virtual"
                or self.replay_run_paths is not None
                or self.shared_collective_fabric is not None
                or self.shared_peer_packet is not None
                or self.shared_registration is not None
                or self.collective_registration is not None
                or self.enable_request_metric_reducer
                or self.emit_packet_breakdown
                or self.sink_profile != "rnic-nn-fluid"
            ):
                raise NotImplementedError(
                    "independent shared composition options require IndependentCompositionPolicy (CORE-70)"
                )
            if self.engine_timing == "independent" and (
                self.max_num_seqs != 1
                or (
                    type(self.handoff_policy) is not DeclaredKvHandoffPolicy
                    and not shared
                )
            ):
                raise NotImplementedError(
                    "independent sessions require one sequence per engine and declared handoff (CORE-70)"
                )
        else:
            if self.engine_timing != "independent":
                raise ValueError(
                    "IndependentCompositionPolicy requires engine_timing='independent'"
                )
            if self.max_num_seqs != 1 and not self.composition.allow_multi_sequence:
                raise NotImplementedError(
                    "independent sessions require one sequence per engine unless allow_multi_sequence=True (CORE-70)"
                )
            if (
                type(self.handoff_policy) is not DeclaredKvHandoffPolicy
                and not shared
            ):
                raise NotImplementedError(
                    "independent sessions require declared or shared pending handoff (CORE-70)"
                )
            if self.composition.retain_producer_kv_blocks and not shared:
                raise NotImplementedError(
                    "native producer-buffer retention requires a shared PendingKvHandoffPolicy (CORE-70)"
                )
            if self.executor_mode == "paced" and not self.composition.allow_paced:
                raise NotImplementedError(
                    "independent paced mode requires allow_paced=True (CORE-70)"
                )
            if self.replay_run_paths is not None and not self.composition.allow_replay:
                raise NotImplementedError(
                    "independent replay mode requires allow_replay=True (CORE-70)"
                )
            if (
                self.shared_collective_fabric is not None
                and not self.composition.allow_shared_collective_fabric
            ):
                raise NotImplementedError(
                    "shared collective fabric requires allow_shared_collective_fabric=True (CORE-70)"
                )
            if (
                self.shared_peer_packet is not None
                and not self.composition.allow_peer_packet
            ):
                raise NotImplementedError(
                    "shared peer-packet service requires allow_peer_packet=True (CORE-70)"
                )
            if (
                self.shared_registration is not None
                or self.collective_registration is not None
            ) and not self.composition.allow_collective_registration:
                raise NotImplementedError(
                    "collective registration requires allow_collective_registration=True (CORE-70)"
                )
            if (
                self.enable_request_metric_reducer or self.emit_packet_breakdown
            ) and not self.composition.allow_request_metric_reducer:
                raise NotImplementedError(
                    "request-metric sink reducer requires allow_request_metric_reducer=True (CORE-70)"
                )
        if shared:
            if self.engine_timing != "independent":
                raise NotImplementedError("shared packet handoff requires independent engine timing (CORE-71)")
            self.handoff_policy.validate_engines(
                tuple(f"simllm-prefill-{index}" for index in range(self.prefill_engines)),
                tuple(f"simllm-decode-{index}" for index in range(self.decode_engines)),
                self.tensor_parallel_size,
            )

    def provider_for_role(self, role: ServingPoolRole) -> ComputeProvider:
        """Resolve an optional pool-specific provider without changing defaults."""

        if role is ServingPoolRole.PREFILL:
            return self.prefill_provider or self.provider
        if role is ServingPoolRole.DECODE:
            return self.decode_provider or self.provider
        raise ValueError(f"unsupported serving pool role {role!r}")


@dataclass(frozen=True)
class VllmPoolEngine:
    """One role-declared frontend instance and its SimLLM projections."""

    role: ServingPoolRole
    ordinal: int
    engine_id: str
    llm: Any
    executor: SimExecutor
    step_sink: HtsimStepSink
    placement: PlacementManifest
    construction_seconds: float

    @property
    def simulated_worker_count(self) -> int:
        return self.executor.world_size


@dataclass(frozen=True)
class VllmPdRequestResult:
    """Live frontend output plus the framework-neutral session timeline."""

    timeline: DisaggregatedRequestTimeline
    prefill_engine_id: str
    decode_engine_id: str
    prefill_internal_request_id: str
    decode_internal_request_id: str
    bootstrap_token_id: int
    decode_token_ids: tuple[int, ...]
    kv_transfer_params: dict[str, Any]
    prefill_records: tuple[StepRecord, ...]
    decode_records: tuple[StepRecord, ...]
    compute_pricing: dict[str, Any] | None = None

    def to_json(self) -> dict[str, object]:
        value = self.timeline.to_json()
        value.update(
            {
                "prefill_engine_id": self.prefill_engine_id,
                "decode_engine_id": self.decode_engine_id,
                "prefill_internal_request_id": self.prefill_internal_request_id,
                "decode_internal_request_id": self.decode_internal_request_id,
                "bootstrap_token_id": self.bootstrap_token_id,
                "decode_token_ids": list(self.decode_token_ids),
                "kv_transfer_params": dict(self.kv_transfer_params),
                "prefill_step_count": len(self.prefill_records),
                "decode_step_count": len(self.decode_records),
            }
        )
        if self.compute_pricing is not None:
            value["compute_pricing"] = dict(self.compute_pricing)
        return value

    def to_comparison_json(self) -> dict[str, object]:
        """Preserve the complete result except two opaque native request IDs."""

        value = self.to_json()
        for name in PD_REQUEST_OPAQUE_ROOT_FIELDS:
            identifier = value.get(name)
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError(f"comparison requires a nonblank {name}")
        request = deepcopy(value)
        for name in PD_REQUEST_OPAQUE_ROOT_FIELDS:
            del request[name]
        return {
            "schema": PD_REQUEST_COMPARISON_SCHEMA,
            "excluded_root_fields": list(PD_REQUEST_OPAQUE_ROOT_FIELDS),
            "request": request,
        }


@dataclass(frozen=True)
class VllmPdRequest:
    """One stable session request admitted to the concurrent driver."""

    request_id: str
    prompt_token_ids: tuple[int, ...]
    decode_output_tokens: int
    admitted_at_ps: int

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a nonblank string")
        prompt = tuple(self.prompt_token_ids)
        if not prompt:
            raise ValueError("prompt_token_ids must not be empty")
        if any(
            isinstance(token, bool) or type(token) is not int or token < 0
            for token in prompt
        ):
            raise ValueError("prompt_token_ids must be nonnegative integers")
        object.__setattr__(self, "prompt_token_ids", prompt)
        _positive_int("decode_output_tokens", self.decode_output_tokens)
        _nonnegative_int("admitted_at_ps", self.admitted_at_ps)


@dataclass(frozen=True)
class VllmPdCurvePoint:
    """One exact throughput-versus-delay point from completed requests."""

    offered_load_requests_per_second: Fraction
    aggregated_output_throughput_tokens_per_second: Fraction
    per_token_request_delay_ps: Fraction
    request_count: int
    output_token_count: int
    first_admitted_at_ps: int
    last_completed_at_ps: int

    def __post_init__(self) -> None:
        for name in (
            "offered_load_requests_per_second",
            "aggregated_output_throughput_tokens_per_second",
            "per_token_request_delay_ps",
        ):
            value = getattr(self, name)
            if not isinstance(value, Fraction):
                raise TypeError(f"{name} must be a Fraction")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        _positive_int("request_count", self.request_count)
        _positive_int("output_token_count", self.output_token_count)
        _nonnegative_int("first_admitted_at_ps", self.first_admitted_at_ps)
        _positive_int("last_completed_at_ps", self.last_completed_at_ps)
        if self.last_completed_at_ps <= self.first_admitted_at_ps:
            raise ValueError("curve observation interval must be positive")

    @classmethod
    def from_requests(
        cls,
        offered_load_requests_per_second: Fraction,
        requests: Sequence[VllmPdRequestResult],
    ) -> VllmPdCurvePoint:
        """Reduce terminal request timelines to the frozen exact curve axes."""

        rows = tuple(requests)
        if not rows:
            raise ValueError("requests must not be empty")
        if len({row.timeline.request_id for row in rows}) != len(rows):
            raise ValueError("curve requests must have unique stable identities")
        first = min(row.timeline.admitted_at_ps for row in rows)
        last = max(row.timeline.decode_token_completed_at_ps[-1] for row in rows)
        output_tokens = sum(len(row.decode_token_ids) for row in rows)
        delay = sum(
            (
                Fraction(
                    row.timeline.decode_token_completed_at_ps[-1]
                    - row.timeline.admitted_at_ps,
                    len(row.decode_token_ids),
                )
                for row in rows
            ),
            start=Fraction(),
        ) / len(rows)
        return cls(
            offered_load_requests_per_second=offered_load_requests_per_second,
            aggregated_output_throughput_tokens_per_second=Fraction(
                output_tokens * PS_PER_SECOND,
                last - first,
            ),
            per_token_request_delay_ps=delay,
            request_count=len(rows),
            output_token_count=output_tokens,
            first_admitted_at_ps=first,
            last_completed_at_ps=last,
        )

    def to_json(self) -> dict[str, object]:
        return {
            "schema": DEPLOYMENT_CURVE_POINT_SCHEMA,
            "offered_load_requests_per_second": _fraction_json(
                self.offered_load_requests_per_second
            ),
            "aggregated_output_throughput_tokens_per_second": _fraction_json(
                self.aggregated_output_throughput_tokens_per_second
            ),
            "per_token_request_delay_ps": _fraction_json(
                self.per_token_request_delay_ps
            ),
            "request_count": self.request_count,
            "output_token_count": self.output_token_count,
            "first_admitted_at_ps": self.first_admitted_at_ps,
            "last_completed_at_ps": self.last_completed_at_ps,
        }


@dataclass(frozen=True)
class VllmPdCurveRecord:
    """Machine-readable offered-load curve for one deployment configuration."""

    configuration_id: str
    prefill_engines: int
    decode_engines: int
    prompt_tokens: int
    points: tuple[VllmPdCurvePoint, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.configuration_id, str)
            or not self.configuration_id.strip()
        ):
            raise ValueError("configuration_id must be a nonblank string")
        _positive_int("prefill_engines", self.prefill_engines)
        _positive_int("decode_engines", self.decode_engines)
        _positive_int("prompt_tokens", self.prompt_tokens)
        points = tuple(self.points)
        if not points:
            raise ValueError("points must not be empty")
        if any(not isinstance(point, VllmPdCurvePoint) for point in points):
            raise TypeError("points must contain VllmPdCurvePoint values")
        loads = [point.offered_load_requests_per_second for point in points]
        if loads != sorted(loads) or len(loads) != len(set(loads)):
            raise ValueError("curve offered loads must be unique and increasing")
        object.__setattr__(self, "points", points)

    def to_json(self) -> dict[str, object]:
        return {
            "schema": DEPLOYMENT_CURVE_SCHEMA,
            "configuration_id": self.configuration_id,
            "prefill_engines": self.prefill_engines,
            "decode_engines": self.decode_engines,
            "prompt_tokens": self.prompt_tokens,
            "orientation": {
                "x": "aggregated-output-throughput-rightward",
                "y": "inverse-per-token-request-delay-upward",
            },
            "points": [point.to_json() for point in self.points],
        }


@dataclass(frozen=True)
class VllmPdConcurrentResult:
    """Completed requests and scheduler-authored batch observations."""

    requests: tuple[VllmPdRequestResult, ...]
    prefill_batches: tuple[tuple[str, ...], ...]
    decode_batches: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        requests = tuple(self.requests)
        if not requests:
            raise ValueError("requests must not be empty")
        request_ids = tuple(row.timeline.request_id for row in requests)
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("concurrent results must have unique request identities")
        for name in ("prefill_batches", "decode_batches"):
            batches = tuple(tuple(batch) for batch in getattr(self, name))
            if not batches or any(not batch for batch in batches):
                raise ValueError(f"{name} must contain nonempty scheduler batches")
            unknown = sorted(
                {request_id for batch in batches for request_id in batch}
                - set(request_ids)
            )
            if unknown:
                raise ValueError(f"{name} contains unknown requests: {unknown}")
            object.__setattr__(self, name, batches)
        object.__setattr__(self, "requests", requests)

    @property
    def maximum_prefill_batch_size(self) -> int:
        return max(map(len, self.prefill_batches))

    @property
    def maximum_decode_batch_size(self) -> int:
        return max(map(len, self.decode_batches))

    def curve_point(self, offered_load_requests_per_second: Fraction) -> VllmPdCurvePoint:
        return VllmPdCurvePoint.from_requests(
            offered_load_requests_per_second,
            self.requests,
        )


@dataclass(frozen=True)
class VllmPdCancelledRequestResult:
    """Terminal projection for one cancelled disaggregated session request."""

    request_id: str
    admitted_at_ps: int
    prefill_engine_id: str
    decode_engine_id: str
    prefill_internal_request_id: str | None
    decode_internal_request_id: str | None
    prefill_completed_at_ps: int | None
    handoff: KvHandoffEvent | KvHandoffJoin | None
    emitted_decode_token_ids: tuple[int, ...]
    emitted_decode_token_completed_at_ps: tuple[int, ...]
    resolution: CancellationResolution


@dataclass(frozen=True)
class VllmPdSessionRunOutcome:
    """Mixed completed and cancelled request outcome for an active P/D session run."""

    completed_requests: tuple[VllmPdRequestResult, ...]
    cancelled_requests: tuple[VllmPdCancelledRequestResult, ...]
    prefill_batches: tuple[tuple[str, ...], ...]
    decode_batches: tuple[tuple[str, ...], ...]
    completed_at_ps: int


@dataclass
class _ConcurrentRequestState:
    request: VllmPdRequest
    prefill: VllmPoolEngine
    decode: VllmPoolEngine
    prefill_internal_id: str | None = None
    decode_internal_id: str | None = None
    prefill_record_start: int | None = None
    prefill_record_stop: int | None = None
    decode_record_start: int | None = None
    decode_record_stop: int | None = None
    prefill_eligible_at_ps: int | None = None
    prefill_completed_at_ps: int | None = None
    handoff: KvHandoffEvent | KvHandoffJoin | None = None
    pending_handoff: PendingKvHandoff | None = None
    bootstrap_token_id: int | None = None
    kv_transfer_params: dict[str, Any] | None = None
    decode_token_ids: tuple[int, ...] = ()
    decode_token_completed_at_ps: list[int] = field(default_factory=list)
    cancel_owner_engine_id: str | None = None
    cancel_requested: bool = False
    cancelled_terminal: bool = False
    cancellation_resolution: CancellationResolution | None = None
    handoff_joined_awaiting_producer_release: bool = False


class VllmDisaggregatedSession:
    """Construct and drive separate vLLM prefill and decode engine pools."""

    def __init__(
        self,
        config: VllmPdSessionConfig,
        *,
        clock: VirtualClock | None = None,
        construction_observer: Callable[[VllmPoolEngine], None] | None = None,
        completion_observer: Callable[[str, VllmPoolEngine, dict], None] | None = None,
    ) -> None:
        if not isinstance(config, VllmPdSessionConfig):
            raise TypeError("config must be VllmPdSessionConfig")
        if clock is not None and not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        if completion_observer is not None and config.engine_timing != "independent":
            raise ValueError("completion_observer requires independent engine timing")
        self.config = config
        self.clock = VirtualClock() if clock is None else clock
        self.construction_observer = construction_observer
        self.prefill_engines: list[VllmPoolEngine] = []
        self.decode_engines: list[VllmPoolEngine] = []
        self.handoffs: list[KvHandoffEvent | KvHandoffJoin] = []
        self._shared_handoff = config.handoff_policy if isinstance(config.handoff_policy, PendingKvHandoffPolicy) else None
        self._request_ids: set[str] = set()
        self._next_prefill = 0
        self._next_decode = 0
        self._closed = False
        self.engine_runtime = None
        self._completion_bridges = {}
        self.request_metric_reducers: dict[str, Any] = {}
        self._producer_retentions: dict[str, Any] = {}
        self._registered_producer_engines: set[str] = set()
        self._known_session_states: dict[str, _ConcurrentRequestState] = {}
        self._aborted_failure_record: EngineFailureRecoveryRecord | None = None
        if self.config.engine_timing == "independent":
            from simllm.core.engine_steps import EngineStepRuntime

            # Reserve the sole clock authority before allocating native pools.
            self.engine_runtime = EngineStepRuntime(
                self.clock,
                composition=self.config.composition,
                paced=(self.config.executor_mode == "paced"),
            )
            if self.config.composition is not None:
                try:
                    for authority in (
                        self.config.shared_registration,
                        self.config.shared_collective_fabric,
                        self.config.shared_peer_packet,
                    ):
                        if authority is not None:
                            self.engine_runtime.register_shared_authority(authority)
                except BaseException:
                    self._shutdown_after_failure()
                    raise
        self._build_pools()
        if self.engine_runtime is not None:
            from simllm.adapters.vllm.independent import NativeEngineCompletion

            try:
                for engine in (*self.prefill_engines, *self.decode_engines):
                    tp_ranks = engine.placement.group_ranks(0, "tp")
                    if self.config.shared_collective_fabric is not None:
                        self.config.shared_collective_fabric.validate_engine(
                            engine.engine_id, tp_ranks
                        )
                    if self.config.shared_peer_packet is not None:
                        self.config.shared_peer_packet.validate_engine(
                            engine.engine_id, tp_ranks
                        )
                    self._completion_bridges[engine.engine_id] = NativeEngineCompletion(
                        engine,
                        self.engine_runtime,
                        observer=completion_observer,
                        composition=self.config.composition,
                        shared_fabric=self.config.shared_collective_fabric,
                        shared_peer=self.config.shared_peer_packet,
                        shared_registration=self.config.shared_registration,
                        producer_retention=self._producer_retentions.get(
                            engine.engine_id
                        ),
                    )
                if self._shared_handoff is not None:
                    self._shared_handoff.bind(self.clock, {
                        engine.engine_id: tuple(rank.local_rank for rank in engine.placement.ranks)
                        for engine in (*self.prefill_engines, *self.decode_engines)
                    })
            except BaseException:
                self._shutdown_after_failure()
                raise

    def _unregister_all_producer_retentions(self) -> None:
        registered = getattr(self, "_registered_producer_engines", None)
        if not registered:
            return
        from simllm.adapters.vllm.pd_connector import unregister_producer_retention

        for engine_id in tuple(registered):
            unregister_producer_retention(engine_id)
            registered.discard(engine_id)

    def _shutdown_after_failure(self) -> None:
        self._unregister_all_producer_retentions()
        if self._shared_handoff is None and self.engine_runtime is None:
            self.shutdown()
            return
        failures = []
        if self._shared_handoff is not None:
            try:
                self._shared_handoff.abort()
            except BaseException as error:  # noqa: BLE001, preserve the original failure.
                failures.append(str(error))
        if self.engine_runtime is not None:
            try:
                self.engine_runtime.invalidate("session setup or execution failed")
            except BaseException as error:  # noqa: BLE001
                failures.append(str(error))
        try:
            self.shutdown()
        except BaseException as error:  # noqa: BLE001, retain cleanup failure without replacing the original.
            failures.append(str(error))
        if failures:
            self._shared_cleanup_error = "; ".join(failures)

    @property
    def timing_authority(self) -> str:
        from simllm.core.engine_steps import (
            INDEPENDENT_ENGINE_AUTHORITY,
            SERIALIZED_ENGINE_AUTHORITY,
        )

        return INDEPENDENT_ENGINE_AUTHORITY if self.engine_runtime is not None else SERIALIZED_ENGINE_AUTHORITY

    @property
    def cancellation_authority(self) -> EngineCancellationAuthority | None:
        return (
            None
            if self.engine_runtime is None
            else self.engine_runtime.cancellation_authority
        )

    def _build_pools(self) -> None:
        try:
            for role, count in (
                (ServingPoolRole.PREFILL, self.config.prefill_engines),
                (ServingPoolRole.DECODE, self.config.decode_engines),
            ):
                for ordinal in range(count):
                    engine = self._construct_engine(role, ordinal)
                    target = (
                        self.prefill_engines
                        if role is ServingPoolRole.PREFILL
                        else self.decode_engines
                    )
                    target.append(engine)
                    if self.construction_observer is not None:
                        self.construction_observer(engine)
        except BaseException:
            self._shutdown_after_failure()
            raise
        finally:
            reset_configuration()

    def _construct_engine(
        self,
        role: ServingPoolRole,
        ordinal: int,
    ) -> VllmPoolEngine:
        from vllm import LLM
        from vllm.config import KVTransferConfig

        reset_configuration()
        engine_id = f"simllm-{role.value}-{ordinal}"
        provider = self.config.provider_for_role(role)
        placement = _engine_local_placement(
            role, self.config.tensor_parallel_size
        )
        engine_workdir = self.config.workdir / engine_id
        blocks_override = (
            self.config.prefill_num_gpu_blocks_override
            if (
                role is ServingPoolRole.PREFILL
                and self.config.prefill_num_gpu_blocks_override is not None
            )
            else self.config.num_gpu_blocks_override
        )
        if self.config.composition is None:
            sink = HtsimStepSink(
                HtsimStepSinkConfig(
                    profile="rnic-nn-fluid",
                    tp_ranks=placement.group_ranks(0, "tp"),
                    dims=self.config.dims,
                    workdir=engine_workdir / "steps",
                    provider=provider,
                    gpu=self.config.gpu,
                    host_model=self.config.host_model,
                    placement_manifest=placement,
                    collective_fixed_cost_envelope="intra-node-fixed-cost-v1",
                    collective_fixed_cost_arm="lower",
                )
            )
            executor_config = SimExecutorConfig(
                mode="virtual",
                gpu=self.config.gpu.name,
                token_id=self.config.token_id,
                step_records_path=(engine_workdir / "step-records.jsonl").as_posix(),
                pool_role=role.value,
            )
        else:
            reducer = None
            if self.config.enable_request_metric_reducer:
                from simllm.backends.step_attribution import HtsimRequestMetricReducer

                reducer = HtsimRequestMetricReducer({})
                self.request_metric_reducers[engine_id] = reducer
            use_shared_fabric = self.config.shared_collective_fabric is not None
            use_shared_peer = self.config.shared_peer_packet is not None
            use_fluid_envelope = (
                self.config.sink_profile == "rnic-nn-fluid"
                and not use_shared_fabric
                and not use_shared_peer
            )
            sink = HtsimStepSink(
                HtsimStepSinkConfig(
                    profile=self.config.sink_profile,
                    linkspeed_bps=self.config.sink_linkspeed_bps,
                    tp_ranks=placement.group_ranks(0, "tp"),
                    dims=self.config.dims,
                    workdir=engine_workdir / "steps",
                    provider=provider,
                    gpu=self.config.gpu,
                    host_model=self.config.host_model,
                    placement_manifest=(None if use_shared_fabric else placement),
                    collective_fixed_cost_envelope=(
                        "intra-node-fixed-cost-v1" if use_fluid_envelope else None
                    ),
                    collective_fixed_cost_arm=(
                        "lower" if use_fluid_envelope else "off"
                    ),
                    collective_registration=self.config.collective_registration,
                    emit_packet_breakdown=self.config.emit_packet_breakdown,
                ),
                request_metric_reducer=reducer,
            )
            replay_path = (
                None
                if self.config.replay_run_paths is None
                else self.config.replay_run_paths.get(engine_id)
            )
            executor_config = SimExecutorConfig(
                mode=self.config.executor_mode,
                gpu=self.config.gpu.name,
                token_id=self.config.token_id,
                replay_run_path=replay_path,
                step_records_path=(engine_workdir / "step-records.jsonl").as_posix(),
                pool_role=role.value,
            )
            if (
                role is ServingPoolRole.PREFILL
                and self.config.composition.retain_producer_kv_blocks
            ):
                from simllm.adapters.vllm.pd_connector import (
                    SimPdProducerRetentionHandle,
                    register_producer_retention,
                )

                handle = SimPdProducerRetentionHandle(
                    engine_id, lambda: self.clock.now_ps
                )
                register_producer_retention(engine_id, handle)
                self._registered_producer_engines.add(engine_id)
                self._producer_retentions[engine_id] = handle
        configure(
            step_sink=sink,
            compute_provider=provider,
            gpu=self.config.gpu,
            host_model=self.config.host_model,
            config=executor_config,
            clock=self.clock,
        )
        kv_role = (
            "kv_producer"
            if role is ServingPoolRole.PREFILL
            else "kv_consumer"
        )
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "skip_tokenizer_init": True,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "dtype": "bfloat16",
            "enforce_eager": True,
            "distributed_executor_backend": (
                "simllm.adapters.vllm.SimExecutor"
            ),
            "max_model_len": self.config.max_model_len,
            "max_num_seqs": self.config.max_num_seqs,
            "num_gpu_blocks_override": blocks_override,
            "disable_log_stats": True,
            "enable_chunked_prefill": False,
            "enable_prefix_caching": False,
            "async_scheduling": False,
            "disable_hybrid_kv_cache_manager": True,
            "kv_transfer_config": KVTransferConfig(
                kv_connector=PD_CONNECTOR_NAME,
                kv_connector_module_path=PD_CONNECTOR_MODULE,
                kv_role=kv_role,
                kv_buffer_device="cpu",
                engine_id=engine_id,
            ),
        }
        if self.config.model_revision is not None:
            kwargs["revision"] = self.config.model_revision
        started = time.perf_counter()
        llm = LLM(**kwargs)
        construction_seconds = time.perf_counter() - started
        executor = latest_executor()
        if executor is None:
            raise RuntimeError("vLLM did not construct SimExecutor")
        if executor.clock is not self.clock:
            raise RuntimeError("pool executor did not receive the session clock")
        if executor.config.pool_role != role.value:
            raise RuntimeError("pool executor role disagrees with the session")
        if executor.world_size != self.config.tensor_parallel_size:
            raise RuntimeError("pool engine constructed the wrong simulated width")
        live_kv = llm.llm_engine.vllm_config.kv_transfer_config
        if live_kv is None or live_kv.kv_role != kv_role:
            raise RuntimeError("pool connector role disagrees with the session")
        return VllmPoolEngine(
            role=role,
            ordinal=ordinal,
            engine_id=engine_id,
            llm=llm,
            executor=executor,
            step_sink=sink,
            placement=placement,
            construction_seconds=construction_seconds,
        )

    @staticmethod
    def _first_release(records: Sequence[StepRecord], request_id: str) -> int:
        for record in records:
            if any(row.request_id == request_id for row in record.scheduled):
                return record.virtual_time_ps
        raise RuntimeError(f"scheduler never released request {request_id!r}")

    @staticmethod
    def _compute_pricing(
        prefill: VllmPoolEngine,
        decode: VllmPoolEngine,
    ) -> dict[str, Any] | None:
        prefill_provenance = prefill.executor.compute_provider.pricing_provenance()
        decode_provenance = decode.executor.compute_provider.pricing_provenance()
        if prefill_provenance is None and decode_provenance is None:
            return None
        return {
            "prefill": prefill_provenance,
            "decode": decode_provenance,
        }

    def _drive_request(
        self,
        engine: VllmPoolEngine,
        request_id: str,
    ) -> tuple[tuple[int, ...], tuple[int, ...], Any]:
        token_ids: tuple[int, ...] = ()
        token_times: list[int] = []
        final_output: Any | None = None
        while engine.llm.llm_engine.has_unfinished_requests():
            before_records = len(engine.executor.step_records)
            outputs = engine.llm.llm_engine.step()
            if len(engine.executor.step_records) != before_records + 1:
                raise RuntimeError("one vLLM step did not emit one SimLLM record")
            for output in outputs:
                if output.request_id != request_id:
                    raise RuntimeError("pool emitted a foreign request identity")
                current = tuple(output.outputs[0].token_ids)
                if current[: len(token_ids)] != token_ids:
                    raise RuntimeError("vLLM changed an already emitted token")
                token_times.extend(
                    self.clock.now_ps for _ in range(len(current) - len(token_ids))
                )
                token_ids = current
                if output.finished:
                    final_output = output
        if final_output is None:
            raise RuntimeError("vLLM request ended without a finished output")
        return token_ids, tuple(token_times), final_output

    @staticmethod
    def _prefill_sampling_params(request_id: str) -> Any:
        from vllm import SamplingParams

        return SamplingParams(
            temperature=0.0,
            max_tokens=1,
            min_tokens=1,
            ignore_eos=True,
            detokenize=False,
            extra_args={
                "kv_transfer_params": {
                    "schema": PD_KV_PARAMS_SCHEMA,
                    "session_request_id": request_id,
                }
            },
        )

    @staticmethod
    def _decode_sampling_params(
        output_tokens: int,
        kv_transfer_params: dict[str, Any],
    ) -> Any:
        from vllm import SamplingParams

        return SamplingParams(
            temperature=0.0,
            max_tokens=output_tokens,
            min_tokens=output_tokens,
            ignore_eos=True,
            detokenize=False,
            extra_args={"kv_transfer_params": dict(kv_transfer_params)},
        )

    @staticmethod
    def _stable_batch(
        engine: VllmPoolEngine,
        states: Sequence[_ConcurrentRequestState],
        record: StepRecord,
    ) -> tuple[str, ...]:
        if engine.role is ServingPoolRole.PREFILL:
            by_internal = {
                state.prefill_internal_id: state.request.request_id
                for state in states
                if state.prefill is engine and state.prefill_internal_id is not None
            }
        else:
            by_internal = {
                state.decode_internal_id: state.request.request_id
                for state in states
                if state.decode is engine and state.decode_internal_id is not None
            }
        batch = []
        for scheduled in record.scheduled:
            stable = by_internal.get(scheduled.request_id)
            if stable is None:
                raise RuntimeError(
                    f"{engine.engine_id} scheduled an unknown pool-local identity"
                )
            batch.append(stable)
        if not batch:
            raise RuntimeError("a driven vLLM step emitted an empty scheduler batch")
        if len(batch) != len(set(batch)):
            raise RuntimeError("a scheduler batch duplicated a stable request identity")
        return tuple(batch)

    def _admit_prefill(self, state: _ConcurrentRequestState) -> None:
        request = state.request
        state.prefill_record_start = len(state.prefill.executor.step_records)
        internal_id = state.prefill.llm.llm_engine.add_request(
            request.request_id,
            list(request.prompt_token_ids),
            self._prefill_sampling_params(request.request_id),
            arrival_time=request.admitted_at_ps / PS_PER_SECOND,
        )
        if not isinstance(internal_id, str) or not internal_id:
            raise RuntimeError("prefill scheduler did not assign an internal identity")
        reducers = getattr(self, "request_metric_reducers", {})
        if state.prefill.engine_id in reducers:
            reducers[state.prefill.engine_id].register_arrival(
                internal_id, request.admitted_at_ps
            )
        state.prefill_internal_id = internal_id

    def _finish_prefill(
        self,
        state: _ConcurrentRequestState,
        output: Any,
        policy: KvHandoffPolicy,
    ) -> None:
        tokens = tuple(output.outputs[0].token_ids)
        if len(tokens) != 1 or not output.finished:
            raise RuntimeError("prefill pool did not finish with one bootstrap token")
        kv_params = output.kv_transfer_params
        if not isinstance(kv_params, dict):
            raise TypeError("prefill connector did not publish KV parameters")
        request = state.request
        expected = {
            "schema": PD_KV_PARAMS_SCHEMA,
            "remote_request_id": request.request_id,
            "session_request_id": request.request_id,
            "remote_num_tokens": len(request.prompt_token_ids),
            "bootstrap_token_id": tokens[0],
        }
        disagreements = {
            key: (kv_params.get(key), value)
            for key, value in expected.items()
            if kv_params.get(key) != value
        }
        if disagreements:
            raise RuntimeError(
                f"prefill connector parameters disagree: {disagreements}"
            )
        state.prefill_completed_at_ps = self.clock.now_ps
        state.prefill_record_stop = len(state.prefill.executor.step_records)
        state.prefill_eligible_at_ps = self._first_release(
            state.prefill.executor.step_records[
                state.prefill_record_start : state.prefill_record_stop
            ],
            state.prefill_internal_id,
        )
        state.bootstrap_token_id = tokens[0]
        state.kv_transfer_params = dict(kv_params)
        handoff_inputs = {"submitted_at_ps": self.clock.now_ps, "request_id": request.request_id,
                          "kv_bytes": self.config.handoff_geometry.bytes_for_prompt(len(request.prompt_token_ids))}
        if self._shared_handoff is not None:
            state.pending_handoff = self._shared_handoff.submit(
                **handoff_inputs, source_engine_id=state.prefill.engine_id,
                destination_engine_id=state.decode.engine_id)
            return
        self._publish_handoff(state, policy.schedule(**handoff_inputs))

    def _publish_handoff(self, state: _ConcurrentRequestState, handoff: KvHandoffEvent | KvHandoffJoin) -> None:
        if state.handoff is not None or handoff.request_id != state.request.request_id:
            raise RuntimeError("request handoff publication is foreign or duplicated")
        state.handoff = handoff
        if state.handoff.authority != KV_HANDOFF_AUTHORITY:
            state.kv_transfer_params.update(
                {
                    "timing_authority": state.handoff.authority,
                    "pricing_arm": state.handoff.pricing_arm,
                    "handoff_completed_at_ps": state.handoff.completed_at_ps,
                }
            )
        self.handoffs.append(state.handoff)
        if sum(
            event.request_id == state.request.request_id for event in self.handoffs
        ) != 1:
            raise RuntimeError("request emitted other than one KV handoff")

    @staticmethod
    def _pending_handoffs(states: Sequence[_ConcurrentRequestState]) -> tuple[PendingKvHandoff, ...]:
        return tuple(state.pending_handoff for state in states if state.pending_handoff is not None)

    def _complete_handoffs(self, states: Sequence[_ConcurrentRequestState]) -> None:
        if self._shared_handoff is None:
            return
        by_id = {state.request.request_id: state for state in states}
        joins = self._shared_handoff.complete_due(self._pending_handoffs(states))
        for join in joins:
            state = by_id.get(join.request_id)
            if state is None or state.pending_handoff is not join.submission:
                raise RuntimeError("shared handoff join changed its private request binding")
            if (join.completed_at_ps != self.clock.now_ps
                    or join.submission.source_engine_id != state.prefill.engine_id
                    or join.submission.destination_engine_id != state.decode.engine_id):
                raise RuntimeError("shared handoff join changed engine binding or completion visibility")
            state.pending_handoff = None
            retentions = getattr(self, "_producer_retentions", {})
            if state.prefill.engine_id in retentions:
                retentions[state.prefill.engine_id].mark_handoff_completed(
                    join.request_id, self.clock.now_ps
                )
            if getattr(state, "cancel_requested", False):
                state.handoff_joined_awaiting_producer_release = (
                    state.prefill.engine_id in retentions
                )
            self._publish_handoff(state, join)

    def _admit_decode(self, state: _ConcurrentRequestState) -> None:
        request = state.request
        if state.handoff is None or state.bootstrap_token_id is None:
            raise RuntimeError("decode admission requires a completed producer handoff")
        if state.kv_transfer_params is None:
            raise RuntimeError("decode admission requires connector parameters")
        state.decode_record_start = len(state.decode.executor.step_records)
        decode_prompt = [*request.prompt_token_ids, state.bootstrap_token_id]
        internal_id = state.decode.llm.llm_engine.add_request(
            request.request_id,
            decode_prompt,
            self._decode_sampling_params(
                request.decode_output_tokens,
                state.kv_transfer_params,
            ),
            arrival_time=state.handoff.completed_at_ps / PS_PER_SECOND,
        )
        if not isinstance(internal_id, str) or not internal_id:
            raise RuntimeError("decode scheduler did not assign an internal identity")
        if internal_id == state.prefill_internal_id:
            raise RuntimeError("separate pools reused one internal request identity")
        reducers = getattr(self, "request_metric_reducers", {})
        if state.decode.engine_id in reducers:
            reducers[state.decode.engine_id].register_arrival(
                internal_id, state.handoff.completed_at_ps
            )
        state.decode_internal_id = internal_id

    def _step_concurrent_engine(
        self,
        engine: VllmPoolEngine,
        states: Sequence[_ConcurrentRequestState],
        policy: KvHandoffPolicy,
    ) -> tuple[str, ...]:
        before_records = len(engine.executor.step_records)
        outputs = engine.llm.llm_engine.step()
        if len(engine.executor.step_records) != before_records + 1:
            raise RuntimeError("one vLLM step did not emit one SimLLM record")
        record = engine.executor.step_records[-1]
        batch = self._stable_batch(engine, states, record)
        self._consume_concurrent_outputs(engine, states, policy, outputs)
        return batch

    def _consume_concurrent_outputs(
        self,
        engine: VllmPoolEngine,
        states: Sequence[_ConcurrentRequestState],
        policy: KvHandoffPolicy,
        outputs: Sequence[Any],
    ) -> None:
        state_by_id = {state.request.request_id: state for state in states}
        for output in outputs:
            state = state_by_id.get(output.request_id)
            if state is None:
                raise RuntimeError("pool emitted a foreign request identity")
            if engine.role is ServingPoolRole.PREFILL:
                if state.prefill is not engine:
                    raise RuntimeError("prefill output came from the wrong pool engine")
                if output.finished:
                    self._finish_prefill(state, output, policy)
                continue
            if state.decode is not engine:
                raise RuntimeError("decode output came from the wrong pool engine")
            current = tuple(output.outputs[0].token_ids)
            previous = state.decode_token_ids
            if current[: len(previous)] != previous:
                raise RuntimeError("vLLM changed an already emitted decode token")
            state.decode_token_completed_at_ps.extend(
                self.clock.now_ps for _ in range(len(current) - len(previous))
            )
            state.decode_token_ids = current
            if output.finished:
                state.decode_record_stop = len(engine.executor.step_records)

    @staticmethod
    def _ready_time_candidates(
        states: Sequence[_ConcurrentRequestState],
        now_ps: int,
    ) -> tuple[int, ...]:
        candidates = []
        for state in states:
            if getattr(state, "cancelled_terminal", False) or getattr(
                state, "cancel_requested", False
            ):
                continue
            if state.prefill_internal_id is None:
                candidates.append(state.request.admitted_at_ps)
            elif state.handoff is not None and state.decode_internal_id is None:
                candidates.append(state.handoff.completed_at_ps)
        return tuple(value for value in candidates if value > now_ps)

    def _sync_cancelled_states(
        self, states: Sequence[_ConcurrentRequestState]
    ) -> None:
        authority = self.cancellation_authority
        if authority is None:
            return
        retentions = getattr(self, "_producer_retentions", {})
        for state in states:
            if not getattr(state, "cancel_requested", False) or getattr(
                state, "cancelled_terminal", False
            ):
                continue
            if state.decode_record_stop is not None:
                # Completed naturally (e.g. completed_at_due_race on final token).
                if state.cancel_owner_engine_id is not None:
                    state.cancellation_resolution = authority.resolution_for(
                        state.cancel_owner_engine_id, state.request.request_id
                    )
                continue
            req_id = state.request.request_id
            owner_eng = state.cancel_owner_engine_id
            if owner_eng is None:
                continue
            staged = authority.staged_cancellation_for(owner_eng, req_id)
            if staged is not None and staged.stage_kind == "kv_handoff":
                if state.handoff is not None and state.pending_handoff is None:
                    handle = retentions.get(state.prefill.engine_id)
                    still_retained = False
                    if handle is not None:
                        still_retained = (
                            req_id in handle._in_flight
                            or req_id in handle._pending_release
                        )
                    if not still_retained:
                        popped = authority.pop_staged_for_engine(
                            owner_eng, due_race=None, stage_kind="kv_handoff"
                        )
                        kept = [p for p in popped if p.request_id != req_id]
                        for item in kept:
                            authority._staged_cancellations[
                                (item.engine_id, item.request_id)
                            ] = item
                        matched = [p for p in popped if p.request_id == req_id]
                        if matched:
                            res = authority.commit_staged_resolution(
                                matched[0],
                                outcome="cancelled_during_handoff",
                                resolved_at_ps=self.clock.now_ps,
                                cache_released_at_ps=(
                                    self.clock.now_ps
                                    if state.handoff_joined_awaiting_producer_release
                                    else None
                                ),
                            )
                            state.cancellation_resolution = res
                            state.cancelled_terminal = True
                continue
            res = authority.resolution_for(owner_eng, req_id)
            if res is not None:
                state.cancellation_resolution = res
                if res.outcome != "completed_at_due_race":
                    state.cancelled_terminal = True

    def cancel_requests(
        self, request_ids: str | Iterable[str]
    ) -> tuple[CancellationResolution | None, ...]:
        """Cancel one or more session requests across prefill, handoff, or decode."""
        if self._closed:
            raise RuntimeError("session is closed")
        if getattr(self, "_aborted_failure_record", None) is not None:
            raise RuntimeError(
                "cannot cancel requests after unrecovered session failure abort (CORE-69)"
            )
        authority = self.cancellation_authority
        if authority is None:
            if self.engine_runtime is not None and self.engine_runtime.has_pending_work:
                self.engine_runtime.invalidate(
                    "pending session work cannot cancel requests (CORE-69)"
                )
                raise RuntimeError(
                    "pending session work cannot cancel requests (CORE-69)"
                )
            raise NotImplementedError(
                "session request cancellation requires IndependentCompositionPolicy(allow_pending_cancellation=True) (CORE-69)"
            )
        if isinstance(request_ids, str):
            raw_ids = [request_ids]
        elif isinstance(request_ids, Iterable):
            raw_ids = list(request_ids)
        else:
            raise TypeError(
                "request_ids must be a string or iterable of strings (CORE-69)"
            )
        if not raw_ids:
            raise ValueError(
                "cancellation request_ids must contain at least one request_id (CORE-69)"
            )

        targets: list[_ConcurrentRequestState] = []
        for item in raw_ids:
            EngineCancellationAuthority.validate_request_id(item)
            known_states = getattr(self, "_known_session_states", {})
            state = known_states.get(item)
            if state is None:
                raise ValueError(
                    f"unknown session cancellation request_id {item!r} (CORE-69)"
                )
            targets.append(state)

        outcomes: list[CancellationResolution | None] = []
        for state in targets:
            req_id = state.request.request_id
            if state.cancel_owner_engine_id is not None:
                authority.check_or_record_duplicate(
                    state.cancel_owner_engine_id, req_id
                )
                res = authority.resolution_for(state.cancel_owner_engine_id, req_id)
                if res is not None:
                    state.cancellation_resolution = res
                outcomes.append(res)
                continue

            # Phase A: Already naturally completed decode
            if state.decode_record_stop is not None:
                state.cancel_owner_engine_id = state.decode.engine_id
                res = self._completion_bridges[
                    state.decode.engine_id
                ].cancel_requests([req_id])[0]
                state.cancellation_resolution = res
                outcomes.append(res)
                continue

            # Phase B: Admitted to decode
            if state.decode_internal_id is not None:
                state.cancel_owner_engine_id = state.decode.engine_id
                state.cancel_requested = True
                res = self._completion_bridges[
                    state.decode.engine_id
                ].cancel_requests([req_id])[0]
                if res is not None:
                    state.cancellation_resolution = res
                    if res.outcome != "completed_at_due_race":
                        state.cancelled_terminal = True
                outcomes.append(res)
                continue

            # Phase C: Completed prefill, in-flight or waiting handoff before decode admission
            if state.prefill_completed_at_ps is not None:
                state.cancel_owner_engine_id = state.prefill.engine_id
                state.cancel_requested = True
                retentions = getattr(self, "_producer_retentions", {})
                handle = retentions.get(state.prefill.engine_id)
                still_retained = handle is not None and (
                    req_id in handle._in_flight or req_id in handle._pending_release
                )
                if state.pending_handoff is not None or still_retained:
                    if state.handoff is not None and still_retained:
                        state.handoff_joined_awaiting_producer_release = True
                    authority.stage_cancellation(
                        engine_id=state.prefill.engine_id,
                        request_id=req_id,
                        internal_request_id=state.prefill_internal_id,
                        step_index=None,
                        due_race=False,
                        is_scheduled_in_step=False,
                        stage_kind="kv_handoff",
                    )
                    outcomes.append(None)
                else:
                    res = authority.resolve_immediate(
                        engine_id=state.prefill.engine_id,
                        request_id=req_id,
                        internal_request_id=state.prefill_internal_id,
                        outcome="cancelled_during_handoff",
                        step_index=None,
                        cache_released_at_ps=None,
                    )
                    state.cancellation_resolution = res
                    state.cancelled_terminal = True
                    outcomes.append(res)
                continue

            # Phase D: Admitted to prefill, prefill not yet finished
            if state.prefill_internal_id is not None:
                state.cancel_owner_engine_id = state.prefill.engine_id
                state.cancel_requested = True
                res = self._completion_bridges[
                    state.prefill.engine_id
                ].cancel_requests([req_id])[0]
                if res is not None:
                    state.cancellation_resolution = res
                    state.cancelled_terminal = True
                outcomes.append(res)
                continue

            # Phase E: Not yet admitted to prefill
            state.cancel_owner_engine_id = state.prefill.engine_id
            state.cancel_requested = True
            state.cancelled_terminal = True
            res = authority.resolve_immediate(
                engine_id=state.prefill.engine_id,
                request_id=req_id,
                internal_request_id=None,
                outcome="cancelled_before_admission",
                step_index=None,
                cache_released_at_ps=None,
            )
            state.cancellation_resolution = res
            outcomes.append(res)

        return tuple(outcomes)

    def abort_on_failure(self, reason: str) -> EngineFailureRecoveryRecord:
        """Fail-closed pending-step abort across all pools and shared fabric/handoff children."""
        aborted_rec = getattr(self, "_aborted_failure_record", None)
        if aborted_rec is not None:
            return aborted_rec
        authority = self.cancellation_authority
        if authority is None:
            if self.engine_runtime is not None:
                self.engine_runtime.invalidate(reason)
            if self._shared_handoff is not None:
                try:
                    self._shared_handoff.abort()
                except BaseException:  # noqa: BLE001, S110
                    pass
            raise RuntimeError(
                "pending-step failure abort requires allow_pending_cancellation=True (CORE-69)"
            )
        record = authority.abort_pending_on_failure(reason)
        if self._shared_handoff is not None:
            self._shared_handoff.abort()
        for bridge in self._completion_bridges.values():
            bridge.abort_on_failure(record.reason)
        self._unregister_all_producer_retentions()
        self._aborted_failure_record = record
        return record

    def _build_completed_request_result(
        self, state: _ConcurrentRequestState
    ) -> VllmPdRequestResult:
        if None in (
            state.prefill_internal_id,
            state.decode_internal_id,
            state.prefill_record_start,
            state.prefill_record_stop,
            state.decode_record_start,
            state.decode_record_stop,
            state.prefill_eligible_at_ps,
            state.prefill_completed_at_ps,
            state.handoff,
            state.bootstrap_token_id,
            state.kv_transfer_params,
        ):
            raise RuntimeError("completed concurrent request is missing state")
        request = state.request
        if len(state.decode_token_ids) != request.decode_output_tokens:
            raise RuntimeError("decode pool emitted the wrong token count")
        prefill_records = tuple(
            state.prefill.executor.step_records[
                state.prefill_record_start : state.prefill_record_stop
            ]
        )
        decode_records = tuple(
            state.decode.executor.step_records[
                state.decode_record_start : state.decode_record_stop
            ]
        )
        decode_eligible = self._first_release(
            decode_records,
            state.decode_internal_id,
        )
        timeline = DisaggregatedRequestTimeline(
            request_id=request.request_id,
            admitted_at_ps=request.admitted_at_ps,
            prefill_eligible_at_ps=state.prefill_eligible_at_ps,
            prefill_completed_at_ps=state.prefill_completed_at_ps,
            handoff=state.handoff,
            decode_eligible_at_ps=decode_eligible,
            decode_token_completed_at_ps=tuple(state.decode_token_completed_at_ps),
        )
        return VllmPdRequestResult(
            timeline=timeline,
            prefill_engine_id=state.prefill.engine_id,
            decode_engine_id=state.decode.engine_id,
            prefill_internal_request_id=state.prefill_internal_id,
            decode_internal_request_id=state.decode_internal_id,
            bootstrap_token_id=state.bootstrap_token_id,
            decode_token_ids=state.decode_token_ids,
            kv_transfer_params=dict(state.kv_transfer_params),
            prefill_records=prefill_records,
            decode_records=decode_records,
            compute_pricing=self._compute_pricing(
                state.prefill,
                state.decode,
            ),
        )

    def _build_cancelled_request_result(
        self, state: _ConcurrentRequestState
    ) -> VllmPdCancelledRequestResult:
        if state.cancellation_resolution is None:
            raise RuntimeError(
                f"cancelled request {state.request.request_id!r} is missing its resolution"
            )
        return VllmPdCancelledRequestResult(
            request_id=state.request.request_id,
            admitted_at_ps=state.request.admitted_at_ps,
            prefill_engine_id=state.prefill.engine_id,
            decode_engine_id=state.decode.engine_id,
            prefill_internal_request_id=state.prefill_internal_id,
            decode_internal_request_id=state.decode_internal_id,
            prefill_completed_at_ps=state.prefill_completed_at_ps,
            handoff=state.handoff,
            emitted_decode_token_ids=state.decode_token_ids,
            emitted_decode_token_completed_at_ps=tuple(
                state.decode_token_completed_at_ps
            ),
            resolution=state.cancellation_resolution,
        )

    def _drive_independent_until(
        self,
        states: Sequence[_ConcurrentRequestState],
        policy: KvHandoffPolicy,
        prefill_batches: list[tuple[str, ...]],
        decode_batches: list[tuple[str, ...]],
        *,
        target_ps: int | None = None,
        retire_due_at_target: bool = True,
    ) -> bool:
        """Advance independent session until quiescent (returns True) or target_ps (returns False)."""
        runtime = self.engine_runtime
        if runtime is None:
            raise RuntimeError("independent engine authority is absent")
        if target_ps is not None and (
            type(target_ps) is not int or target_ps < self.clock.now_ps
        ):
            runtime._reject("target_ps must be an integer >= current session clock")
        driver_order = (*self.prefill_engines, *self.decode_engines)
        try:
            while True:
                if (
                    target_ps is not None
                    and self.clock.now_ps == target_ps
                    and not retire_due_at_target
                ):
                    return False
                runtime.complete_due()
                self._complete_handoffs(states)
                self._sync_cancelled_states(states)

                all_terminal = all(
                    state.decode_record_stop is not None
                    or getattr(state, "cancelled_terminal", False)
                    for state in states
                )
                if (
                    all_terminal
                    and not runtime.has_pending_work
                    and not any(
                        bridge.has_work
                        for bridge in self._completion_bridges.values()
                    )
                ):
                    if any(
                        handle.has_unreleased_blocks
                        for handle in getattr(
                            self, "_producer_retentions", {}
                        ).values()
                    ):
                        raise RuntimeError(
                            "completed or cancelled requests leave unreleased retained producer KV blocks"
                        )
                    if target_ps is not None and self.clock.now_ps < target_ps:
                        runtime.advance_to(target_ps)
                    return True

                for state in states:
                    if (
                        not getattr(state, "cancel_requested", False)
                        and not getattr(state, "cancelled_terminal", False)
                        and state.prefill_internal_id is None
                        and state.request.admitted_at_ps <= self.clock.now_ps
                    ):
                        self._admit_prefill(state)
                for state in states:
                    if (
                        not getattr(state, "cancel_requested", False)
                        and not getattr(state, "cancelled_terminal", False)
                        and state.handoff is not None
                        and state.decode_internal_id is None
                        and state.handoff.completed_at_ps <= self.clock.now_ps
                    ):
                        self._admit_decode(state)
                for engine in driver_order:
                    bridge = self._completion_bridges[engine.engine_id]
                    if bridge.pending is not None or not bridge.has_work:
                        continue

                    def consume(outputs, record, engine=engine):
                        self._consume_concurrent_outputs(
                            engine, states, policy, outputs
                        )

                    bridge.submit(consume)
                    record = engine.executor.step_records[-1]
                    if record.scheduled:
                        batch = self._stable_batch(engine, states, record)
                        target = (
                            prefill_batches
                            if engine.role is ServingPoolRole.PREFILL
                            else decode_batches
                        )
                        target.append(batch)
                    if runtime.next_completion_ps == self.clock.now_ps:
                        break
                due = runtime.next_completion_ps
                if due == self.clock.now_ps:
                    continue
                if target_ps is not None and self.clock.now_ps == target_ps:
                    return False

                ready = list(self._ready_time_candidates(states, self.clock.now_ps))
                if target_ps is not None and target_ps > self.clock.now_ps:
                    ready.append(target_ps)
                if runtime.composition is not None:
                    ext_deadline = min(ready) if ready else None
                    shared_due = runtime.progress_shared(
                        external_deadline_ps=ext_deadline
                    )
                    if shared_due == self.clock.now_ps:
                        continue
                    candidates = list(ready)
                    if shared_due is not None:
                        candidates.append(shared_due)
                else:
                    candidates = list(ready)
                    if due is not None:
                        candidates.append(due)
                local = min(candidates) if candidates else None
                if self._shared_handoff is not None:
                    pending = self._pending_handoffs(states)
                    if pending:
                        completion = self._shared_handoff.progress(
                            pending,
                            through_ps=None if local is None else local - 1,
                        )
                        if completion is not None:
                            if completion <= self.clock.now_ps:
                                raise RuntimeError(
                                    "shared packet progress did not advance its causal frontier"
                                )
                            candidates.append(completion)
                if not candidates:
                    raise RuntimeError("independent native session made no progress")
                runtime.advance_to(min(candidates))
        except Exception as error:
            runtime.invalidate(str(error))
            if self._shared_handoff is not None:
                try:
                    self._shared_handoff.abort()
                except BaseException as cleanup_error:  # noqa: BLE001, retain the driver failure.
                    self._shared_cleanup_error = str(cleanup_error)
            raise

    def _drive_independent(
        self, states: Sequence[_ConcurrentRequestState], policy: KvHandoffPolicy,
        prefill_batches: list[tuple[str, ...]], decode_batches: list[tuple[str, ...]],
    ) -> None:
        self._drive_independent_until(
            states,
            policy,
            prefill_batches,
            decode_batches,
            target_ps=None,
            retire_due_at_target=True,
        )

    def _prepare_session_states(
        self,
        requests: Sequence[VllmPdRequest],
        *,
        handoff_policy: KvHandoffPolicy | PendingKvHandoffPolicy | None = None,
    ) -> tuple[tuple[_ConcurrentRequestState, ...], Any]:
        if self._closed:
            raise RuntimeError("session is closed")
        aborted_rec = getattr(self, "_aborted_failure_record", None)
        if aborted_rec is not None:
            raise RuntimeError(
                "cannot run requests on failed mutated session (CORE-69): "
                + aborted_rec.reason
            )
        rows = tuple(requests)
        if not rows:
            raise ValueError("requests must not be empty")
        if any(not isinstance(request, VllmPdRequest) for request in rows):
            raise TypeError("requests must contain VllmPdRequest values")
        request_ids = tuple(request.request_id for request in rows)
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("requests must have unique stable identities")
        duplicate = sorted(set(request_ids) & self._request_ids)
        if duplicate:
            raise ValueError(f"duplicate session request IDs: {duplicate}")
        if min(request.admitted_at_ps for request in rows) < self.clock.now_ps:
            raise ValueError("request admission cannot precede the session clock")
        policy = (
            self.config.handoff_policy if handoff_policy is None else handoff_policy
        )
        if self._shared_handoff is not None:
            if (
                policy is not self._shared_handoff
                or self.config.handoff_policy is not self._shared_handoff
            ):
                raise ValueError("shared handoff policy replacement is not supported")
        elif isinstance(policy, PendingKvHandoffPolicy):
            raise ValueError(
                "shared handoff requires its original session policy owner"
            )
        elif not isinstance(policy, KvHandoffPolicy):
            raise TypeError("handoff_policy must implement KvHandoffPolicy")
        if (
            self.engine_runtime is not None
            and self._shared_handoff is None
            and type(policy) is not DeclaredKvHandoffPolicy
        ):
            raise NotImplementedError(
                "independent packet handoff composition remains CORE-70"
            )

        states = tuple(
            _ConcurrentRequestState(
                request=request,
                prefill=self.prefill_engines[
                    (self._next_prefill + index) % len(self.prefill_engines)
                ],
                decode=self.decode_engines[
                    (self._next_decode + index) % len(self.decode_engines)
                ],
            )
            for index, request in enumerate(rows)
        )
        self._next_prefill = (self._next_prefill + len(rows)) % len(
            self.prefill_engines
        )
        self._next_decode = (self._next_decode + len(rows)) % len(
            self.decode_engines
        )
        self._request_ids.update(request_ids)
        known_states = getattr(self, "_known_session_states", None)
        if known_states is not None:
            for state in states:
                known_states[state.request.request_id] = state
        return states, policy

    def start_requests(
        self,
        requests: Sequence[VllmPdRequest],
        *,
        handoff_policy: KvHandoffPolicy | PendingKvHandoffPolicy | None = None,
    ) -> VllmPdActiveRun:
        """Start an interactive independent disaggregated batch supporting timed cancellation."""
        if self.engine_runtime is None:
            raise ValueError("start_requests requires engine_timing='independent'")
        states, policy = self._prepare_session_states(
            requests, handoff_policy=handoff_policy
        )
        return VllmPdActiveRun(self, states, policy)

    def run_requests(
        self,
        requests: Sequence[VllmPdRequest],
        *,
        handoff_policy: KvHandoffPolicy | PendingKvHandoffPolicy | None = None,
    ) -> VllmPdConcurrentResult:
        """Drive several requests while the two stock schedulers own batching."""

        states, policy = self._prepare_session_states(
            requests, handoff_policy=handoff_policy
        )

        driver_order = (*self.prefill_engines, *self.decode_engines)
        driver_cursor = 0
        prefill_batches: list[tuple[str, ...]] = []
        decode_batches: list[tuple[str, ...]] = []
        if self.engine_runtime is not None:
            self._drive_independent(states, policy, prefill_batches, decode_batches)
        else:
            while any(state.decode_record_stop is None for state in states):
                for state in states:
                    if (
                        state.prefill_internal_id is None
                        and state.request.admitted_at_ps <= self.clock.now_ps
                    ):
                        self._admit_prefill(state)
                for state in states:
                    if (
                        state.handoff is not None
                        and state.decode_internal_id is None
                        and state.handoff.completed_at_ps <= self.clock.now_ps
                    ):
                        self._admit_decode(state)

                active: VllmPoolEngine | None = None
                for offset in range(len(driver_order)):
                    index = (driver_cursor + offset) % len(driver_order)
                    candidate = driver_order[index]
                    if candidate.llm.llm_engine.has_unfinished_requests():
                        active = candidate
                        driver_cursor = (index + 1) % len(driver_order)
                        break
                if active is not None:
                    batch = self._step_concurrent_engine(active, states, policy)
                    target = (
                        prefill_batches
                        if active.role is ServingPoolRole.PREFILL
                        else decode_batches
                    )
                    target.append(batch)
                    continue

                candidates = self._ready_time_candidates(states, self.clock.now_ps)
                if not candidates:
                    unfinished = [
                        state.request.request_id
                        for state in states
                        if state.decode_record_stop is None
                    ]
                    raise RuntimeError(f"concurrent session made no progress: {unfinished}")
                self.clock.advance_to(min(candidates))
        results = [self._build_completed_request_result(state) for state in states]
        return VllmPdConcurrentResult(
            requests=tuple(results),
            prefill_batches=tuple(prefill_batches),
            decode_batches=tuple(decode_batches),
        )

    def run_request(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        *,
        decode_output_tokens: int,
        admitted_at_ps: int | None = None,
        handoff_policy: KvHandoffPolicy | PendingKvHandoffPolicy | None = None,
    ) -> VllmPdRequestResult:
        """Run one request through prefill, handoff, and decode in order."""

        from vllm import SamplingParams

        if self._closed:
            raise RuntimeError("session is closed")
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a nonblank string")
        if request_id in self._request_ids:
            raise ValueError(f"duplicate session request ID {request_id!r}")
        prompt = tuple(prompt_token_ids)
        if not prompt:
            raise ValueError("prompt_token_ids must not be empty")
        if any(
            isinstance(token, bool) or type(token) is not int or token < 0
            for token in prompt
        ):
            raise ValueError("prompt_token_ids must be nonnegative integers")
        decode_output_tokens = _positive_int(
            "decode_output_tokens", decode_output_tokens
        )
        admitted = self.clock.now_ps if admitted_at_ps is None else admitted_at_ps
        if isinstance(admitted, bool) or type(admitted) is not int:
            raise TypeError("admitted_at_ps must be an integer")
        if admitted < self.clock.now_ps:
            raise ValueError("admitted_at_ps cannot precede the session clock")
        if self.engine_runtime is not None:
            return self.run_requests((VllmPdRequest(request_id, prompt, decode_output_tokens, admitted),),
                                     handoff_policy=handoff_policy).requests[0]
        policy = self.config.handoff_policy if handoff_policy is None else handoff_policy
        if isinstance(policy, PendingKvHandoffPolicy):
            raise TypeError("shared handoff requires its original independent session policy owner")
        if not isinstance(policy, KvHandoffPolicy):
            raise TypeError("handoff_policy must implement KvHandoffPolicy")
        self.clock.advance_to(admitted)
        self._request_ids.add(request_id)

        prefill = self.prefill_engines[self._next_prefill]
        self._next_prefill = (self._next_prefill + 1) % len(self.prefill_engines)
        prefill_record_start = len(prefill.executor.step_records)
        prefill_internal_id = prefill.llm.llm_engine.add_request(
            request_id,
            list(prompt),
            SamplingParams(
                temperature=0.0,
                max_tokens=1,
                min_tokens=1,
                ignore_eos=True,
                detokenize=False,
                extra_args={
                    "kv_transfer_params": {
                        "schema": PD_KV_PARAMS_SCHEMA,
                        "session_request_id": request_id,
                    }
                },
            ),
            arrival_time=admitted / PS_PER_SECOND,
        )
        if not isinstance(prefill_internal_id, str) or not prefill_internal_id:
            raise RuntimeError("prefill scheduler did not assign an internal identity")
        prefill_tokens, _, prefill_output = self._drive_request(prefill, request_id)
        prefill_records = tuple(
            prefill.executor.step_records[prefill_record_start:]
        )
        if len(prefill_tokens) != 1:
            raise RuntimeError("prefill pool did not emit one bootstrap token")
        kv_params = prefill_output.kv_transfer_params
        if not isinstance(kv_params, dict):
            raise TypeError("prefill connector did not publish KV parameters")
        if kv_params.get("schema") != PD_KV_PARAMS_SCHEMA:
            raise RuntimeError("prefill connector published the wrong KV schema")
        if kv_params.get("remote_request_id") != request_id:
            raise RuntimeError("prefill connector changed the request identity")
        if kv_params.get("session_request_id") != request_id:
            raise RuntimeError("prefill connector lost the session request identity")
        if kv_params.get("remote_num_tokens") != len(prompt):
            raise RuntimeError("prefill connector published the wrong KV coverage")
        bootstrap = int(kv_params["bootstrap_token_id"])
        if bootstrap != prefill_tokens[0]:
            raise RuntimeError("bootstrap token disagrees with connector parameters")
        prefill_eligible = self._first_release(prefill_records, prefill_internal_id)
        prefill_completed = self.clock.now_ps

        handoff = policy.apply(
            self.clock,
            request_id=request_id,
            kv_bytes=self.config.handoff_geometry.bytes_for_prompt(len(prompt)),
        )
        self.handoffs.append(handoff)
        if sum(event.request_id == request_id for event in self.handoffs) != 1:
            raise RuntimeError("request emitted other than one KV handoff")
        if handoff.authority != KV_HANDOFF_AUTHORITY:
            kv_params = dict(kv_params)
            kv_params.update(
                {
                    "timing_authority": handoff.authority,
                    "pricing_arm": handoff.pricing_arm,
                    "handoff_completed_at_ps": handoff.completed_at_ps,
                }
            )

        decode = self.decode_engines[self._next_decode]
        self._next_decode = (self._next_decode + 1) % len(self.decode_engines)
        decode_record_start = len(decode.executor.step_records)
        decode_prompt = [*prompt, bootstrap]
        decode_internal_id = decode.llm.llm_engine.add_request(
            request_id,
            decode_prompt,
            SamplingParams(
                temperature=0.0,
                max_tokens=decode_output_tokens,
                min_tokens=decode_output_tokens,
                ignore_eos=True,
                detokenize=False,
                extra_args={"kv_transfer_params": dict(kv_params)},
            ),
            arrival_time=handoff.completed_at_ps / PS_PER_SECOND,
        )
        if not isinstance(decode_internal_id, str) or not decode_internal_id:
            raise RuntimeError("decode scheduler did not assign an internal identity")
        if decode_internal_id == prefill_internal_id:
            raise RuntimeError("separate pools reused one internal request identity")
        decode_tokens, decode_token_times, _ = self._drive_request(
            decode, request_id
        )
        decode_records = tuple(decode.executor.step_records[decode_record_start:])
        if len(decode_tokens) != decode_output_tokens:
            raise RuntimeError("decode pool emitted the wrong token count")
        decode_eligible = self._first_release(decode_records, decode_internal_id)
        timeline = DisaggregatedRequestTimeline(
            request_id=request_id,
            admitted_at_ps=admitted,
            prefill_eligible_at_ps=prefill_eligible,
            prefill_completed_at_ps=prefill_completed,
            handoff=handoff,
            decode_eligible_at_ps=decode_eligible,
            decode_token_completed_at_ps=decode_token_times,
        )
        return VllmPdRequestResult(
            timeline=timeline,
            prefill_engine_id=prefill.engine_id,
            decode_engine_id=decode.engine_id,
            prefill_internal_request_id=prefill_internal_id,
            decode_internal_request_id=decode_internal_id,
            bootstrap_token_id=bootstrap,
            decode_token_ids=decode_tokens,
            kv_transfer_params=dict(kv_params),
            prefill_records=prefill_records,
            decode_records=decode_records,
            compute_pricing=self._compute_pricing(prefill, decode),
        )

    def shutdown(self) -> None:
        if self._closed:
            return
        if getattr(self, "_aborted_failure_record", None) is not None:
            failures = []
            if self._shared_handoff is not None:
                try:
                    self._shared_handoff.abort()
                except BaseException as error:  # noqa: BLE001
                    failures.append(str(error))
            if self.engine_runtime is not None:
                try:
                    self.engine_runtime.close()
                except BaseException as error:  # noqa: BLE001
                    failures.append(str(error))
            for bridge in self._completion_bridges.values():
                try:
                    bridge.close()
                except BaseException as error:  # noqa: BLE001
                    failures.append(str(error))
            self._unregister_all_producer_retentions()
            self._closed = True
            for engine in (*self.prefill_engines, *self.decode_engines):
                try:
                    engine.llm.llm_engine.engine_core.shutdown()
                except BaseException as error:  # noqa: BLE001
                    failures.append(engine.engine_id + ": " + str(error))
            reset_configuration()
            if failures:
                raise RuntimeError(
                    "aborted session cleanup failed: " + "; ".join(failures)
                )
            return
        if self._shared_handoff is not None:
            failures = []
            interrupt = None
            try:
                if self.engine_runtime is not None and self.engine_runtime.has_pending_work:
                    raise RuntimeError(
                        "cannot close a shared session with pending engine work (CORE-69)"
                    )
                if any(
                    handle.has_unreleased_blocks
                    for handle in getattr(self, "_producer_retentions", {}).values()
                ):
                    raise RuntimeError(
                        "cannot close a shared session with retained producer KV send blocks (CORE-69)"
                    )
                self._shared_handoff.close()
            except BaseException as error:  # noqa: BLE001, a failed owner still must reap its child.
                failures.append(str(error))
                if not isinstance(error, Exception):
                    interrupt = error
                if self.engine_runtime is not None:
                    self.engine_runtime.invalidate(str(error))
            if self.engine_runtime is not None:
                try:
                    self.engine_runtime.close()
                except BaseException as error:  # noqa: BLE001, release an empty poisoned clock owner independently.
                    failures.append(str(error))
                    if interrupt is None and not isinstance(error, Exception):
                        interrupt = error
                    self.engine_runtime.invalidate(str(error))
            if failures:
                try:
                    self._shared_handoff.abort()
                except BaseException as error:  # noqa: BLE001, finish the remaining terminal cleanup.
                    failures.append(str(error))
                    if interrupt is None and not isinstance(error, Exception):
                        interrupt = error
            for bridge in self._completion_bridges.values():
                try:
                    bridge.close()
                except BaseException as error:  # noqa: BLE001, finish all terminal cleanup.
                    failures.append(str(error))
                    if interrupt is None and not isinstance(error, Exception):
                        interrupt = error
            self._unregister_all_producer_retentions()
            self._closed = True
            for engine in (*self.prefill_engines, *self.decode_engines):
                try:
                    engine.llm.llm_engine.engine_core.shutdown()
                except BaseException as error:  # noqa: BLE001, finish all terminal cleanup.
                    failures.append(engine.engine_id + ": " + str(error))
                    if interrupt is None and not isinstance(error, Exception):
                        interrupt = error
            reset_configuration()
            if interrupt is not None:
                raise interrupt
            if failures:
                raise RuntimeError("shared session cleanup failed: " + "; ".join(failures))
            return
        if self.engine_runtime is not None:
            try:
                if any(
                    handle.has_unreleased_blocks
                    for handle in getattr(self, "_producer_retentions", {}).values()
                ):
                    self.engine_runtime.invalidate(
                        "retained producer KV send blocks remain active"
                    )
                    raise RuntimeError(
                        "cannot close an independent session with retained producer KV send blocks (CORE-69)"
                    )
                # Pending work rejects before any native teardown mutates state.
                self.engine_runtime.close()
            finally:
                if self.engine_runtime.failure is not None:
                    self._unregister_all_producer_retentions()
            failures = []
            for bridge in self._completion_bridges.values():
                try:
                    bridge.close()
                except Exception as error:  # noqa: BLE001, complete cleanup before reporting collected errors.
                    failures.append(str(error))
            self._unregister_all_producer_retentions()
            self._closed = True
            for engine in (*self.prefill_engines, *self.decode_engines):
                try:
                    engine.llm.llm_engine.engine_core.shutdown()
                except Exception as error:  # noqa: BLE001, complete cleanup before reporting collected errors.
                    failures.append(engine.engine_id + ": " + str(error))
            reset_configuration()
            if failures:
                raise RuntimeError("independent session cleanup failed: " + "; ".join(failures))
            return
        self._unregister_all_producer_retentions()
        self._closed = True
        for engine in (*self.prefill_engines, *self.decode_engines):
            engine.llm.llm_engine.engine_core.shutdown()
        reset_configuration()

    def __enter__(self) -> VllmDisaggregatedSession:  # noqa: PYI034 (Self needs Python 3.11)
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc is not None and self._shared_handoff is not None:
            self._shutdown_after_failure()
            return
        self.shutdown()


class VllmPdActiveRun:
    """Stepwise driver for one active independent disaggregated request batch."""

    def __init__(
        self,
        session: VllmDisaggregatedSession,
        states: tuple[_ConcurrentRequestState, ...],
        policy: Any,
    ) -> None:
        self.session = session
        self._states = states
        self._policy = policy
        self._prefill_batches: list[tuple[str, ...]] = []
        self._decode_batches: list[tuple[str, ...]] = []
        self._quiescent = False
        self._outcome: VllmPdSessionRunOutcome | None = None

    @property
    def is_finished(self) -> bool:
        return self._quiescent

    def advance_to(
        self, target_ps: int, *, retire_due_at_target: bool = True
    ) -> bool:
        if self._quiescent:
            if target_ps > self.session.clock.now_ps:
                assert self.session.engine_runtime is not None
                self.session.engine_runtime.advance_to(target_ps)
            return True
        self._quiescent = self.session._drive_independent_until(
            self._states,
            self._policy,
            self._prefill_batches,
            self._decode_batches,
            target_ps=target_ps,
            retire_due_at_target=retire_due_at_target,
        )
        return self._quiescent

    def cancel_requests(
        self, request_ids: str | Iterable[str]
    ) -> tuple[CancellationResolution | None, ...]:
        return self.session.cancel_requests(request_ids)

    def finish(self) -> VllmPdSessionRunOutcome:
        if self._outcome is not None:
            return self._outcome
        if not self._quiescent:
            self._quiescent = self.session._drive_independent_until(
                self._states,
                self._policy,
                self._prefill_batches,
                self._decode_batches,
                target_ps=None,
                retire_due_at_target=True,
            )
        completed: list[VllmPdRequestResult] = []
        cancelled: list[VllmPdCancelledRequestResult] = []
        for state in self._states:
            if state.decode_record_stop is not None:
                completed.append(
                    self.session._build_completed_request_result(state)
                )
            elif getattr(state, "cancelled_terminal", False):
                cancelled.append(
                    self.session._build_cancelled_request_result(state)
                )
            else:
                raise RuntimeError(
                    f"request {state.request.request_id!r} reached neither completion nor cancellation"
                )
        self._outcome = VllmPdSessionRunOutcome(
            completed_requests=tuple(completed),
            cancelled_requests=tuple(cancelled),
            prefill_batches=tuple(self._prefill_batches),
            decode_batches=tuple(self._decode_batches),
            completed_at_ps=self.session.clock.now_ps,
        )
        return self._outcome


__all__ = [
    "DEPLOYMENT_CURVE_POINT_SCHEMA",
    "DEPLOYMENT_CURVE_SCHEMA",
    "PD_CONNECTOR_MODULE",
    "PD_CONNECTOR_NAME",
    "PD_KV_PARAMS_SCHEMA",
    "VllmDisaggregatedSession",
    "VllmPdActiveRun",
    "VllmPdCancelledRequestResult",
    "VllmPdConcurrentResult",
    "VllmPdCurvePoint",
    "VllmPdCurveRecord",
    "VllmPdRequest",
    "VllmPdRequestResult",
    "VllmPdSessionConfig",
    "VllmPdSessionRunOutcome",
    "VllmPoolEngine",
]
