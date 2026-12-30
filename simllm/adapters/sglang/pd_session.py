"""Process-isolated SGLang prefill/decode session over simulated GPUs.

Pinned SGLang keeps model-parallel groups in process-global state. One child
process therefore retains each stock scheduler. The parent owns the session
clock, request lifecycle and CORE-51 handoff. A child receives the parent's
current timestamp, executes exactly one scheduler-selected batch and returns
immutable observations plus the finishing timestamp.

SGLang's native disaggregation pair is not reachable with the bufferless
simulated worker at the pinned commit. Prefill rejects the fake transfer
backend, while decode requires registered KV tensor metadata. This module uses
the driver-level fallback explicitly allowed by SGL-33 and never reports a
native connector success.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from simllm.compute import (
    GPU_ENVELOPES,
    ComputeProvider,
    GpuSpec,
    HostInitiationModel,
    ModelDims,
    RooflineProvider,
)
from simllm.core import (
    DisaggregatedRequestTimeline,
    KvHandoffEvent,
    KvHandoffGeometry,
    KvHandoffPolicy,
    ServingPoolRole,
    StepRecord,
    StepResult,
    VirtualClock,
)
from simllm.placement import (
    PlacementManifest,
    SglangPoolArrangement,
    sglang_disaggregated_manifests,
)

SGLANG_PD_JOIN_SCHEMA = "simllm-sglang-driver-pd-join-v1"
SGLANG_PD_JOIN_MODE = "driver-level"
SGLANG_NATIVE_SEAM_STATUS = "unreachable-bufferless-worker-bfeae4e"
SGLANG_NATIVE_PD_JOIN_MODE = "native-bufferless-fake-v1"
SGLANG_NATIVE_PD_SEAM_STATUS = "reachable-bufferless-worker-bfeae4e"
SGLANG_FAKE_BOOTSTRAP_HOST = "2.2.2.2"
SGLANG_DEFAULT_BOOTSTRAP_PORT = 8998
SGLANG_DEFAULT_DECODE_RESERVED_TOKENS = 16
SGLANG_SESSION_AUTHORITY = "simllm-parent-virtual-clock-v1"
SGLANG_VERSION = "0.5.19.dev345+gbfeae4e79"
DEPLOYMENT_CURVE_SCHEMA = "simllm-deployment-curve-v1"
DEPLOYMENT_CURVE_POINT_SCHEMA = "simllm-deployment-curve-point-v1"
PS_PER_SECOND = 1_000_000_000_000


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


@dataclass(frozen=True)
class SglangPdSessionConfig:
    """Construction, structural placement and pricing inputs for one session."""

    model_path: Path
    workdir: Path
    dims: ModelDims
    handoff_geometry: KvHandoffGeometry
    handoff_policy: KvHandoffPolicy
    prefill_arrangement: SglangPoolArrangement
    decode_arrangement: SglangPoolArrangement
    prefill_engines: int = 1
    decode_engines: int = 1
    simulated_gpus_per_engine: int = 8
    context_length: int = 64
    max_total_tokens: int = 512
    max_running_requests: int = 8
    token_id: int = 512
    random_seed: int = 0
    provider: ComputeProvider = field(
        default_factory=lambda: RooflineProvider(efficiency=0.7)
    )
    prefill_provider: ComputeProvider | None = None
    decode_provider: ComputeProvider | None = None
    gpu: GpuSpec = GPU_ENVELOPES["b100"]
    host_model: HostInitiationModel = field(default_factory=HostInitiationModel.ideal)
    framework_version: str = SGLANG_VERSION
    rpc_timeout_s: int = 300
    project_remote_kv_length: bool = False
    use_native_pd_connector: bool = False
    decode_reserved_tokens: int = SGLANG_DEFAULT_DECODE_RESERVED_TOKENS

    def __post_init__(self) -> None:
        for name in ("model_path", "workdir"):
            if not isinstance(getattr(self, name), Path):
                raise TypeError(f"{name} must be a Path")
        if not isinstance(self.dims, ModelDims):
            raise TypeError("dims must be ModelDims")
        if not isinstance(self.handoff_geometry, KvHandoffGeometry):
            raise TypeError("handoff_geometry must be KvHandoffGeometry")
        if not isinstance(self.handoff_policy, KvHandoffPolicy):
            raise TypeError("handoff_policy must implement KvHandoffPolicy")
        if not isinstance(self.prefill_arrangement, SglangPoolArrangement):
            raise TypeError("prefill_arrangement must be SglangPoolArrangement")
        if not isinstance(self.decode_arrangement, SglangPoolArrangement):
            raise TypeError("decode_arrangement must be SglangPoolArrangement")
        for name in (
            "prefill_engines",
            "decode_engines",
            "simulated_gpus_per_engine",
            "context_length",
            "max_total_tokens",
            "max_running_requests",
            "token_id",
            "rpc_timeout_s",
        ):
            _positive_int(name, getattr(self, name))
        _nonnegative_int("random_seed", self.random_seed)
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
        if not isinstance(self.framework_version, str) or not self.framework_version:
            raise ValueError("framework_version must be a nonblank string")
        if type(self.project_remote_kv_length) is not bool:
            raise TypeError("project_remote_kv_length must be a boolean")
        if type(self.use_native_pd_connector) is not bool:
            raise TypeError("use_native_pd_connector must be a boolean")
        _positive_int("decode_reserved_tokens", self.decode_reserved_tokens)
        if self.use_native_pd_connector and self.project_remote_kv_length:
            raise ValueError(
                "use_native_pd_connector cannot be combined with driver-level "
                "project_remote_kv_length; native decode prebuilt batches "
                "already carry the prompt context length"
            )
        self.host_model.validate_device(self.gpu)
        role_widths = {
            "prefill": self.prefill_engines * self.simulated_gpus_per_engine,
            "decode": self.decode_engines * self.simulated_gpus_per_engine,
        }
        for role, arrangement in (
            ("prefill", self.prefill_arrangement),
            ("decode", self.decode_arrangement),
        ):
            width = role_widths[role]
            for field_name in (
                "attention_data_parallel_size",
                "dense_data_parallel_size",
                "expert_parallel_size",
            ):
                size = getattr(arrangement, field_name)
                if width % size:
                    raise ValueError(
                        f"{role} {field_name} {size} does not divide simulated "
                        f"role width {width}"
                    )

    def provider_for_role(self, role: ServingPoolRole) -> ComputeProvider:
        """Resolve an optional pool-specific provider without changing defaults."""

        if role is ServingPoolRole.PREFILL:
            return self.prefill_provider or self.provider
        if role is ServingPoolRole.DECODE:
            return self.decode_provider or self.provider
        raise ValueError(f"unsupported serving pool role {role!r}")


@dataclass(frozen=True)
class SglangPdRequest:
    """One stable request admitted to the concurrent session."""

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
class SglangPdRequestResult:
    """Stock-scheduler output joined to one framework-neutral timeline."""

    timeline: DisaggregatedRequestTimeline
    prefill_engine_id: str
    decode_engine_id: str
    prefill_internal_request_id: str
    decode_internal_request_id: str
    bootstrap_token_id: int
    decode_token_ids: tuple[int, ...]
    join_metadata: dict[str, Any]
    prefill_records: tuple[StepRecord, ...]
    decode_records: tuple[StepRecord, ...]
    prefill_results: tuple[StepResult, ...]
    decode_results: tuple[StepResult, ...]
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
                "join_metadata": dict(self.join_metadata),
                "prefill_step_count": len(self.prefill_records),
                "decode_step_count": len(self.decode_records),
            }
        )
        if self.compute_pricing is not None:
            value["compute_pricing"] = dict(self.compute_pricing)
        return value


@dataclass(frozen=True)
class SglangPdCurvePoint:
    """One exact throughput-versus-delay point from terminal requests."""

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
        requests: Sequence[SglangPdRequestResult],
    ) -> SglangPdCurvePoint:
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
class SglangPdCurveRecord:
    """Machine-readable curve for one SGLang deployment configuration."""

    configuration_id: str
    prefill_engines: int
    decode_engines: int
    prompt_tokens: int
    points: tuple[SglangPdCurvePoint, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.configuration_id, str) or not self.configuration_id:
            raise ValueError("configuration_id must be a nonblank string")
        for name in ("prefill_engines", "decode_engines", "prompt_tokens"):
            _positive_int(name, getattr(self, name))
        points = tuple(self.points)
        if not points or any(not isinstance(row, SglangPdCurvePoint) for row in points):
            raise TypeError("points must contain SglangPdCurvePoint values")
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
class SglangPdConcurrentResult:
    """Completed requests plus batches authored by the stock schedulers."""

    requests: tuple[SglangPdRequestResult, ...]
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
            unknown = {item for batch in batches for item in batch} - set(request_ids)
            if unknown:
                raise ValueError(f"{name} contains unknown requests: {sorted(unknown)}")
            object.__setattr__(self, name, batches)
        object.__setattr__(self, "requests", requests)

    @property
    def maximum_prefill_batch_size(self) -> int:
        return max(map(len, self.prefill_batches))

    @property
    def maximum_decode_batch_size(self) -> int:
        return max(map(len, self.decode_batches))

    def curve_point(
        self, offered_load_requests_per_second: Fraction
    ) -> SglangPdCurvePoint:
        return SglangPdCurvePoint.from_requests(
            offered_load_requests_per_second,
            self.requests,
        )


@dataclass(frozen=True)
class _EngineLaunchConfig:
    role: ServingPoolRole
    ordinal: int
    engine_id: str
    model_path: Path
    engine_workdir: Path
    ranks: tuple[int, ...]
    tensor_parallel_ranks: tuple[int, ...]
    attention_data_parallel_ranks: tuple[int, ...]
    dense_data_parallel_ranks: tuple[int, ...]
    expert_parallel_ranks: tuple[int, ...]
    placement: PlacementManifest
    dims: ModelDims
    provider: ComputeProvider
    gpu: GpuSpec
    host_model: HostInitiationModel
    context_length: int
    max_total_tokens: int
    max_running_requests: int
    token_id: int
    random_seed: int
    use_native_pd_connector: bool = False
    decode_reserved_tokens: int = SGLANG_DEFAULT_DECODE_RESERVED_TOKENS


def _engine_process_main(connection: Any, config: _EngineLaunchConfig) -> None:
    """Construct and serve one SGLang scheduler in an isolated process."""

    try:
        import random

        from simllm.adapters.sglang import (
            SglangSchedulerPump,
            SimWorkerConfig,
            build_in_process_scheduler,
            configure,
            install,
            latest_worker,
            reset_configuration,
            tokenized_generate_request,
        )
        from simllm.backends import HtsimStepSink, HtsimStepSinkConfig

        install()
        reset_configuration()
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=config.tensor_parallel_ranks,
                ep_ranks=config.expert_parallel_ranks,
                dims=config.dims,
                workdir=config.engine_workdir / "steps",
                provider=config.provider,
                gpu=config.gpu,
                host_model=config.host_model,
                placement_manifest=config.placement,
            )
        )
        configure(
            step_sink=sink,
            compute_provider=config.provider,
            gpu=config.gpu,
            host_model=config.host_model,
            config=SimWorkerConfig(
                mode="virtual",
                efficiency=getattr(config.provider, "efficiency", 0.7),
                token_id=config.token_id,
                model_dims_override=config.dims,
                step_records_path=(
                    config.engine_workdir / "step-records.jsonl"
                ).as_posix(),
            ),
        )
        started = time.perf_counter()
        scheduler_kwargs: dict[str, Any] = {
            "model_path": config.model_path.as_posix(),
            "device": "cpu",
            "dtype": "float32",
            "tp_size": 1,
            "page_size": 1,
            "context_length": config.context_length,
            "max_total_tokens": config.max_total_tokens,
            "max_prefill_tokens": max(config.max_total_tokens, 16_384),
            "max_running_requests": config.max_running_requests,
            "chunked_prefill_size": -1,
            "random_seed": config.random_seed,
        }
        if config.use_native_pd_connector:
            scheduler_kwargs.update(
                {
                    "disaggregation_mode": config.role.value,
                    "disaggregation_transfer_backend": "fake",
                    "disaggregation_bootstrap_port": SGLANG_DEFAULT_BOOTSTRAP_PORT,
                    "allow_prefill_fake_transfer_backend": (
                        config.role is ServingPoolRole.PREFILL
                    ),
                }
            )
            if config.role is ServingPoolRole.DECODE:
                scheduler_kwargs["num_reserved_decode_tokens"] = min(
                    config.decode_reserved_tokens,
                    max(1, config.max_total_tokens // 2),
                )
        scheduler = build_in_process_scheduler(**scheduler_kwargs)
        construction_seconds = time.perf_counter() - started
        worker = latest_worker()
        if worker is None:
            raise RuntimeError("SGLang did not construct SimTpModelWorker")
        if worker.step_records or worker.step_results:
            raise RuntimeError("new pool worker already contains simulated steps")
        worker.clock = VirtualClock()
        pump = SglangSchedulerPump(scheduler)
        kv_cache = worker.model_runner.token_to_kv_pool
        kv_size_bytes = sum(int(part) for part in kv_cache.get_kv_size_bytes())
        raw_disagg_mode = getattr(scheduler, "disaggregation_mode", "null")
        disagg_mode_str = str(
            getattr(raw_disagg_mode, "value", raw_disagg_mode)
        ).strip().lower()
        connection.send(
            {
                "ok": True,
                "construction_seconds": construction_seconds,
                "worker_type": type(worker).__name__,
                "scheduler_type": type(scheduler).__name__,
                "disaggregation_mode": disagg_mode_str,
                "kv_buffer_bytes": kv_size_bytes,
            }
        )
        while True:
            command = connection.recv()
            operation = command.get("operation")
            if operation == "close":
                connection.send({"ok": True})
                break
            if operation == "submit":
                if "remote_prefix_tokens" in command:
                    worker.register_remote_prefix(
                        command["request_id"],
                        command["remote_prefix_tokens"],
                    )
                req_kwargs: dict[str, Any] = {
                    "request_id": command["request_id"],
                    "input_token_ids": command["input_token_ids"],
                    "max_new_tokens": command["max_new_tokens"],
                    "tokenizer": getattr(scheduler, "tokenizer", None),
                }
                if "bootstrap_room" in command:
                    req_kwargs["bootstrap_host"] = command["bootstrap_host"]
                    req_kwargs["bootstrap_port"] = command["bootstrap_port"]
                    req_kwargs["bootstrap_room"] = command["bootstrap_room"]
                    if config.role is ServingPoolRole.DECODE:
                        pump.register_disagg_handoff_metadata(
                            request_id=command["request_id"],
                            bootstrap_room=command["bootstrap_room"],
                            bootstrap_token_id=command["bootstrap_token_id"],
                            cached_tokens=command.get("prefill_cached_tokens", 0),
                        )
                request = tokenized_generate_request(**req_kwargs)
                pump.submit([request])
                connection.send({"ok": True})
                continue
            if operation == "pricing-provenance":
                connection.send(
                    {
                        "ok": True,
                        "pricing_provenance": config.provider.pricing_provenance(),
                    }
                )
                continue
            if operation == "rng-probe":
                import torch

                connection.send(
                    {
                        "ok": True,
                        "python_random": random.random(),
                        "torch_randint": int(
                            torch.randint(0, 2**31 - 1, (1,)).item()
                        ),
                    }
                )
                continue
            if operation != "step":
                raise ValueError(f"unknown engine operation {operation!r}")
            worker.clock.advance_to(command["now_ps"])
            before_records = len(worker.step_records)
            before_results = len(worker.step_results)
            outcome = pump.step()
            record = None
            result = None
            if outcome.ran_batch:
                if len(worker.step_records) != before_records + 1:
                    raise RuntimeError("one SGLang batch did not emit one StepRecord")
                if len(worker.step_results) != before_results + 1:
                    raise RuntimeError("one SGLang batch did not emit one StepResult")
                record = worker.step_records[-1]
                result = worker.step_results[-1]
                if result.step_index != record.step_index:
                    raise RuntimeError("SGLang StepRecord and StepResult disagree")
                if result.completed_at_ps != worker.clock.now_ps:
                    raise RuntimeError("SGLang StepResult disagrees with its child clock")
            elif len(worker.step_records) != before_records:
                raise RuntimeError("an idle SGLang step emitted a StepRecord")
            elif len(worker.step_results) != before_results:
                raise RuntimeError("an idle SGLang step emitted a StepResult")
            emitted_by_completion = {
                comp.request_id: pump.output_token_ids(comp.request_id)
                for comp in outcome.completions
            }
            connection.send(
                {
                    "ok": True,
                    "completed_at_ps": worker.clock.now_ps,
                    "record": record,
                    "result": result,
                    "completions": outcome.completions,
                    "emitted_tokens": emitted_by_completion,
                    "token_id": worker.token_id,
                    "record_count": len(worker.step_records),
                }
            )
    except Exception as exc:  # noqa: BLE001 - propagate child failure over RPC
        import traceback

        with contextlib.suppress(Exception):
            connection.send(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
    finally:
        with contextlib.suppress(Exception):
            from simllm.adapters.sglang import reset_configuration

            reset_configuration()
        with contextlib.suppress(Exception):
            from sglang.srt.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        connection.close()


class _ProcessPoolEngine:
    """Parent-side controller for one process-isolated stock scheduler."""

    def __init__(self, config: _EngineLaunchConfig, *, timeout_s: int) -> None:
        self.config = config
        self.role = config.role
        self.ordinal = config.ordinal
        self.engine_id = config.engine_id
        self.ranks = config.ranks
        self.tensor_parallel_ranks = config.tensor_parallel_ranks
        self.attention_data_parallel_ranks = (
            config.attention_data_parallel_ranks
        )
        self.dense_data_parallel_ranks = config.dense_data_parallel_ranks
        self.expert_parallel_ranks = config.expert_parallel_ranks
        self.records: list[StepRecord] = []
        self.results: list[StepResult] = []
        self._unfinished: set[str] = set()
        self._timeout_s = timeout_s
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        self._connection = parent
        self._process = context.Process(
            target=_engine_process_main,
            args=(child, config),
            name=config.engine_id,
        )
        self._process.start()
        child.close()
        process_id = self._process.pid
        if type(process_id) is not int or process_id < 1:
            self.close()
            raise RuntimeError(f"{self.engine_id} did not acquire a process identity")
        self.process_id = process_id
        try:
            ready = self._receive()
        except Exception:
            self.close()
            raise
        self.construction_seconds = float(ready["construction_seconds"])
        self.worker_type = str(ready["worker_type"])
        self.scheduler_type = str(ready["scheduler_type"])
        self.disaggregation_mode = str(ready.get("disaggregation_mode", "null"))
        self.kv_buffer_bytes = int(ready.get("kv_buffer_bytes", 0))

    @property
    def simulated_worker_count(self) -> int:
        return len(self.ranks)

    @property
    def has_unfinished_requests(self) -> bool:
        return bool(self._unfinished)

    def _receive(self) -> dict[str, Any]:
        if not self._connection.poll(self._timeout_s):
            raise TimeoutError(f"{self.engine_id} did not answer within the RPC timeout")
        try:
            response = self._connection.recv()
        except EOFError as exc:
            raise RuntimeError(f"{self.engine_id} exited before replying") from exc
        if response.get("ok") is not True:
            detail = response.get("traceback") or response.get("message")
            raise RuntimeError(f"{self.engine_id} failed:\n{detail}")
        return response

    def _rpc(self, command: dict[str, Any]) -> dict[str, Any]:
        if not self._process.is_alive():
            raise RuntimeError(f"{self.engine_id} process is not alive")
        self._connection.send(command)
        return self._receive()

    def submit(
        self,
        *,
        request_id: str,
        input_token_ids: Sequence[int],
        max_new_tokens: int,
        remote_prefix_tokens: int | None = None,
        bootstrap_host: str | None = None,
        bootstrap_port: int | None = None,
        bootstrap_room: int | None = None,
        bootstrap_token_id: int | None = None,
        prefill_cached_tokens: int | None = None,
    ) -> None:
        if request_id in self._unfinished:
            raise ValueError(f"request {request_id!r} is already active")
        command: dict[str, Any] = {
            "operation": "submit",
            "request_id": request_id,
            "input_token_ids": tuple(input_token_ids),
            "max_new_tokens": max_new_tokens,
        }
        if remote_prefix_tokens is not None:
            command["remote_prefix_tokens"] = _positive_int(
                "remote_prefix_tokens",
                remote_prefix_tokens,
            )
        if bootstrap_room is not None:
            if not isinstance(bootstrap_host, str) or not bootstrap_host.strip():
                raise ValueError("bootstrap_host must be a nonblank string")
            command["bootstrap_host"] = bootstrap_host
            command["bootstrap_port"] = _positive_int(
                "bootstrap_port",
                bootstrap_port,
            )
            command["bootstrap_room"] = _positive_int(
                "bootstrap_room",
                bootstrap_room,
            )
        if bootstrap_token_id is not None:
            command["bootstrap_token_id"] = _nonnegative_int(
                "bootstrap_token_id",
                bootstrap_token_id,
            )
        if prefill_cached_tokens is not None:
            command["prefill_cached_tokens"] = _nonnegative_int(
                "prefill_cached_tokens",
                prefill_cached_tokens,
            )
        self._rpc(command)
        self._unfinished.add(request_id)

    def rng_probe(self) -> dict[str, Any]:
        """Sample one Python and one torch random draw from the child process."""

        response = self._rpc({"operation": "rng-probe"})
        return {
            "python_random": float(response["python_random"]),
            "torch_randint": int(response["torch_randint"]),
        }

    def step(self, now_ps: int) -> dict[str, Any]:
        response = self._rpc({"operation": "step", "now_ps": now_ps})
        record = response["record"]
        result = response["result"]
        if record is not None:
            if result is None:
                raise RuntimeError(f"{self.engine_id} omitted its StepResult")
            self.records.append(record)
            self.results.append(result)
        elif result is not None:
            raise RuntimeError(f"{self.engine_id} returned an orphan StepResult")
        for completion in response["completions"]:
            if completion.request_id not in self._unfinished:
                raise RuntimeError(
                    f"{self.engine_id} completed unknown request "
                    f"{completion.request_id!r}"
                )
            self._unfinished.remove(completion.request_id)
        return response

    def pricing_provenance(self) -> dict[str, Any] | None:
        """Return pricing selection evidence from the child-owned provider."""

        response = self._rpc({"operation": "pricing-provenance"})
        value = response["pricing_provenance"]
        if value is not None and not isinstance(value, dict):
            raise TypeError("pricing provenance must be an object or None")
        return value

    def close(self) -> None:
        if not hasattr(self, "_process"):
            return
        try:
            if self._process.is_alive():
                self._connection.send({"operation": "close"})
                self._receive()
        except (BrokenPipeError, EOFError, RuntimeError, TimeoutError):
            pass
        finally:
            self._connection.close()
            self._process.join(timeout=10)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=10)


@dataclass
class _RequestState:
    request: SglangPdRequest
    prefill: _ProcessPoolEngine
    decode: _ProcessPoolEngine
    prefill_internal_id: str | None = None
    decode_internal_id: str | None = None
    prefill_record_start: int | None = None
    prefill_record_stop: int | None = None
    decode_record_start: int | None = None
    decode_record_stop: int | None = None
    prefill_eligible_at_ps: int | None = None
    prefill_completed_at_ps: int | None = None
    handoff: KvHandoffEvent | None = None
    bootstrap_token_id: int | None = None
    bootstrap_room: int | None = None
    prefill_cached_tokens: int = 0
    decode_token_ids: list[int] = field(default_factory=list)
    decode_token_completed_at_ps: list[int] = field(default_factory=list)
    join_metadata: dict[str, Any] | None = None


class SglangDisaggregatedSession:
    """Drive separate stock SGLang scheduler processes under one parent clock."""

    def __init__(
        self,
        config: SglangPdSessionConfig,
        *,
        clock: VirtualClock | None = None,
    ) -> None:
        if not isinstance(config, SglangPdSessionConfig):
            raise TypeError("config must be SglangPdSessionConfig")
        if clock is not None and not isinstance(clock, VirtualClock):
            raise TypeError("clock must be a VirtualClock")
        self.config = config
        self.clock = VirtualClock() if clock is None else clock
        self.manifests = sglang_disaggregated_manifests(
            prefill_nodes=config.prefill_engines,
            decode_nodes=config.decode_engines,
            gpus_per_node=config.simulated_gpus_per_engine,
            prefill_arrangement=config.prefill_arrangement,
            decode_arrangement=config.decode_arrangement,
            framework_version=config.framework_version,
        )
        self.prefill_engines: list[_ProcessPoolEngine] = []
        self.decode_engines: list[_ProcessPoolEngine] = []
        self.handoffs: list[KvHandoffEvent] = []
        self._request_ids: set[str] = set()
        self._next_prefill = 0
        self._next_decode = 0
        self._next_bootstrap_room = 1
        self._closed = False
        self._build_pools()

    def _engine_ranks(
        self, role: ServingPoolRole, ordinal: int
    ) -> tuple[int, ...]:
        node_id = f"{role.value}-node-{ordinal}"
        ranks = tuple(
            rank.global_rank
            for rank in self.manifests.placement.ranks
            if rank.hostname == node_id and rank.pool_role == role.value
        )
        if len(ranks) != self.config.simulated_gpus_per_engine:
            raise RuntimeError(f"placement did not produce {node_id}'s rank set")
        return ranks

    def _engine_group_ranks(
        self,
        role: ServingPoolRole,
        ordinal: int,
        group: str,
    ) -> tuple[int, ...]:
        engine_ranks = self._engine_ranks(role, ordinal)
        members = self.manifests.placement.group_ranks(engine_ranks[0], group)
        if not members:
            raise RuntimeError(f"placement did not produce a {group} group")
        return tuple(members)

    def _build_pools(self) -> None:
        try:
            for role, count in (
                (ServingPoolRole.PREFILL, self.config.prefill_engines),
                (ServingPoolRole.DECODE, self.config.decode_engines),
            ):
                for ordinal in range(count):
                    engine_id = f"simllm-sglang-{role.value}-{ordinal}"
                    launch = _EngineLaunchConfig(
                        role=role,
                        ordinal=ordinal,
                        engine_id=engine_id,
                        model_path=self.config.model_path,
                        engine_workdir=self.config.workdir / engine_id,
                        ranks=self._engine_ranks(role, ordinal),
                        tensor_parallel_ranks=self._engine_group_ranks(
                            role,
                            ordinal,
                            "tp",
                        ),
                        attention_data_parallel_ranks=self._engine_group_ranks(
                            role,
                            ordinal,
                            "attn_dp",
                        ),
                        dense_data_parallel_ranks=self._engine_group_ranks(
                            role,
                            ordinal,
                            "dense_dp",
                        ),
                        expert_parallel_ranks=self._engine_group_ranks(
                            role,
                            ordinal,
                            "ep",
                        ),
                        placement=self.manifests.placement,
                        dims=self.config.dims,
                        provider=self.config.provider_for_role(role),
                        gpu=self.config.gpu,
                        host_model=self.config.host_model,
                        context_length=self.config.context_length,
                        max_total_tokens=self.config.max_total_tokens,
                        max_running_requests=self.config.max_running_requests,
                        token_id=self.config.token_id,
                        random_seed=self.config.random_seed + ordinal,
                        use_native_pd_connector=(
                            self.config.use_native_pd_connector
                        ),
                        decode_reserved_tokens=(
                            self.config.decode_reserved_tokens
                        ),
                    )
                    engine = _ProcessPoolEngine(
                        launch,
                        timeout_s=self.config.rpc_timeout_s,
                    )
                    target = (
                        self.prefill_engines
                        if role is ServingPoolRole.PREFILL
                        else self.decode_engines
                    )
                    target.append(engine)
        except Exception:
            self.shutdown()
            raise

    @staticmethod
    def _first_release(records: Sequence[StepRecord], request_id: str) -> int:
        for record in records:
            if any(row.request_id == request_id for row in record.scheduled):
                return record.virtual_time_ps
        raise RuntimeError(f"scheduler never released request {request_id!r}")

    @staticmethod
    def _stable_batch(
        engine: _ProcessPoolEngine,
        states: Sequence[_RequestState],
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
        if not batch or len(batch) != len(set(batch)):
            raise RuntimeError("stock scheduler emitted an empty or duplicated batch")
        return tuple(batch)

    def _admit_prefill(self, state: _RequestState) -> None:
        request = state.request
        state.prefill_record_start = len(state.prefill.records)
        if self.config.use_native_pd_connector:
            room = self._next_bootstrap_room
            self._next_bootstrap_room += 1
            state.bootstrap_room = room
            state.prefill.submit(
                request_id=request.request_id,
                input_token_ids=request.prompt_token_ids,
                max_new_tokens=1,
                bootstrap_host=SGLANG_FAKE_BOOTSTRAP_HOST,
                bootstrap_port=SGLANG_DEFAULT_BOOTSTRAP_PORT,
                bootstrap_room=room,
            )
            state.prefill_internal_id = request.request_id
            return
        internal_id = f"{state.prefill.engine_id}:prefill:{request.request_id}"
        state.prefill.submit(
            request_id=internal_id,
            input_token_ids=request.prompt_token_ids,
            max_new_tokens=1,
        )
        state.prefill_internal_id = internal_id

    def _finish_prefill(
        self,
        state: _RequestState,
        *,
        output_token_count: int,
        token_id: int,
        cached_token_count: int = 0,
        policy: KvHandoffPolicy,
    ) -> None:
        if output_token_count != 1:
            raise RuntimeError("prefill scheduler did not emit one bootstrap token")
        request = state.request
        state.prefill_completed_at_ps = self.clock.now_ps
        state.prefill_record_stop = len(state.prefill.records)
        assert state.prefill_record_start is not None
        assert state.prefill_internal_id is not None
        state.prefill_eligible_at_ps = self._first_release(
            state.prefill.records[
                state.prefill_record_start : state.prefill_record_stop
            ],
            state.prefill_internal_id,
        )
        state.bootstrap_token_id = token_id
        state.prefill_cached_tokens = max(int(cached_token_count), 0)
        state.handoff = policy.schedule(
            submitted_at_ps=self.clock.now_ps,
            request_id=request.request_id,
            kv_bytes=self.config.handoff_geometry.bytes_for_prompt(
                len(request.prompt_token_ids)
            ),
        )
        self.handoffs.append(state.handoff)
        if sum(
            event.request_id == request.request_id for event in self.handoffs
        ) != 1:
            raise RuntimeError("request emitted other than one KV handoff")

    def _admit_decode(self, state: _RequestState) -> None:
        if state.handoff is None or state.bootstrap_token_id is None:
            raise RuntimeError("decode admission requires a completed handoff")
        request = state.request
        state.decode_record_start = len(state.decode.records)
        if self.config.use_native_pd_connector:
            if state.bootstrap_room is None:
                raise RuntimeError("native decode admission requires a bootstrap room")
            state.decode.submit(
                request_id=request.request_id,
                input_token_ids=request.prompt_token_ids,
                max_new_tokens=1 + request.decode_output_tokens,
                bootstrap_host=SGLANG_FAKE_BOOTSTRAP_HOST,
                bootstrap_port=SGLANG_DEFAULT_BOOTSTRAP_PORT,
                bootstrap_room=state.bootstrap_room,
                bootstrap_token_id=state.bootstrap_token_id,
                prefill_cached_tokens=state.prefill_cached_tokens,
            )
            state.decode_internal_id = request.request_id
            prefill_disagg_mode = getattr(
                state.prefill, "disaggregation_mode", "prefill"
            )
            decode_disagg_mode = getattr(
                state.decode, "disaggregation_mode", "decode"
            )
            state.join_metadata = {
                "schema": SGLANG_PD_JOIN_SCHEMA,
                "join_mode": SGLANG_NATIVE_PD_JOIN_MODE,
                "native_seam_status": SGLANG_NATIVE_PD_SEAM_STATUS,
                "session_request_id": request.request_id,
                "remote_num_tokens": len(request.prompt_token_ids),
                "bootstrap_token_id": state.bootstrap_token_id,
                "bootstrap_host": SGLANG_FAKE_BOOTSTRAP_HOST,
                "bootstrap_port": SGLANG_DEFAULT_BOOTSTRAP_PORT,
                "bootstrap_room": state.bootstrap_room,
                "transfer_backend": "fake",
                "prefill_disaggregation_mode": prefill_disagg_mode,
                "decode_disaggregation_mode": decode_disagg_mode,
                "worker_tensor_transfer": False,
                "timing_authority": state.handoff.authority,
                "pricing_arm": state.handoff.pricing_arm,
                "session_clock_authority": SGLANG_SESSION_AUTHORITY,
                "prefill_ranks": list(state.prefill.ranks),
                "decode_ranks": list(state.decode.ranks),
                "prefill_tensor_parallel_ranks": list(
                    state.prefill.tensor_parallel_ranks
                ),
                "decode_tensor_parallel_ranks": list(
                    state.decode.tensor_parallel_ranks
                ),
                "prefill_process_id": state.prefill.process_id,
                "decode_process_id": state.decode.process_id,
                "prefill_scheduler_type": state.prefill.scheduler_type,
                "decode_scheduler_type": state.decode.scheduler_type,
                "prefill_worker_type": state.prefill.worker_type,
                "decode_worker_type": state.decode.worker_type,
                "prefill_attention_data_parallel_ranks": list(
                    state.prefill.attention_data_parallel_ranks
                ),
                "decode_attention_data_parallel_ranks": list(
                    state.decode.attention_data_parallel_ranks
                ),
                "prefill_dense_data_parallel_ranks": list(
                    state.prefill.dense_data_parallel_ranks
                ),
                "decode_dense_data_parallel_ranks": list(
                    state.decode.dense_data_parallel_ranks
                ),
                "prefill_expert_parallel_ranks": list(
                    state.prefill.expert_parallel_ranks
                ),
                "decode_expert_parallel_ranks": list(
                    state.decode.expert_parallel_ranks
                ),
                "prefill_arrangement": self.config.prefill_arrangement.to_json(),
                "decode_arrangement": self.config.decode_arrangement.to_json(),
            }
            return
        internal_id = f"{state.decode.engine_id}:decode:{request.request_id}"
        submit_kwargs: dict[str, int] = {}
        if self.config.project_remote_kv_length:
            submit_kwargs["remote_prefix_tokens"] = len(request.prompt_token_ids)
        state.decode.submit(
            request_id=internal_id,
            input_token_ids=(state.bootstrap_token_id,),
            max_new_tokens=request.decode_output_tokens,
            **submit_kwargs,
        )
        state.decode_internal_id = internal_id
        state.join_metadata = {
            "schema": SGLANG_PD_JOIN_SCHEMA,
            "join_mode": SGLANG_PD_JOIN_MODE,
            "native_seam_status": SGLANG_NATIVE_SEAM_STATUS,
            "session_request_id": request.request_id,
            "remote_num_tokens": len(request.prompt_token_ids),
            "bootstrap_token_id": state.bootstrap_token_id,
            "worker_tensor_transfer": False,
            "timing_authority": state.handoff.authority,
            "pricing_arm": state.handoff.pricing_arm,
            "session_clock_authority": SGLANG_SESSION_AUTHORITY,
            "prefill_ranks": list(state.prefill.ranks),
            "decode_ranks": list(state.decode.ranks),
            "prefill_tensor_parallel_ranks": list(
                state.prefill.tensor_parallel_ranks
            ),
            "decode_tensor_parallel_ranks": list(
                state.decode.tensor_parallel_ranks
            ),
            "prefill_process_id": state.prefill.process_id,
            "decode_process_id": state.decode.process_id,
            "prefill_scheduler_type": state.prefill.scheduler_type,
            "decode_scheduler_type": state.decode.scheduler_type,
            "prefill_worker_type": state.prefill.worker_type,
            "decode_worker_type": state.decode.worker_type,
            "prefill_attention_data_parallel_ranks": list(
                state.prefill.attention_data_parallel_ranks
            ),
            "decode_attention_data_parallel_ranks": list(
                state.decode.attention_data_parallel_ranks
            ),
            "prefill_dense_data_parallel_ranks": list(
                state.prefill.dense_data_parallel_ranks
            ),
            "decode_dense_data_parallel_ranks": list(
                state.decode.dense_data_parallel_ranks
            ),
            "prefill_expert_parallel_ranks": list(
                state.prefill.expert_parallel_ranks
            ),
            "decode_expert_parallel_ranks": list(
                state.decode.expert_parallel_ranks
            ),
            "prefill_arrangement": self.config.prefill_arrangement.to_json(),
            "decode_arrangement": self.config.decode_arrangement.to_json(),
        }

    def _step_engine(
        self,
        engine: _ProcessPoolEngine,
        states: Sequence[_RequestState],
        policy: KvHandoffPolicy,
    ) -> tuple[str, ...] | None:
        response = engine.step(self.clock.now_ps)
        completed_at_ps = response["completed_at_ps"]
        if completed_at_ps < self.clock.now_ps:
            raise RuntimeError("child engine clock moved behind the parent authority")
        self.clock.advance_to(completed_at_ps)
        record = response["record"]
        batch = None if record is None else self._stable_batch(engine, states, record)
        state_by_internal: dict[str, _RequestState] = {}
        for state in states:
            internal = (
                state.prefill_internal_id
                if engine.role is ServingPoolRole.PREFILL
                else state.decode_internal_id
            )
            if internal is not None:
                state_by_internal[internal] = state
        if record is not None:
            if record.sampled_request_ids is None:
                raise RuntimeError("SGLang session requires sampled request identity")
            if engine.role is ServingPoolRole.DECODE:
                for internal_id in record.sampled_request_ids:
                    state = state_by_internal.get(internal_id)
                    if state is None:
                        raise RuntimeError("decode sampled an unknown request identity")
                    state.decode_token_ids.append(response["token_id"])
                    state.decode_token_completed_at_ps.append(self.clock.now_ps)
        emitted_map: dict[str, tuple[int, ...]] = response.get("emitted_tokens") or {}
        for completion in response["completions"]:
            state = state_by_internal.get(completion.request_id)
            if state is None:
                raise RuntimeError("pool completed a foreign request identity")
            if engine.role is ServingPoolRole.PREFILL:
                emitted = emitted_map.get(completion.request_id)
                bootstrap_tok = (
                    int(emitted[0])
                    if emitted
                    else int(response["token_id"])
                )
                self._finish_prefill(
                    state,
                    output_token_count=completion.output_token_count,
                    token_id=bootstrap_tok,
                    cached_token_count=int(
                        getattr(completion, "cached_token_count", 0) or 0
                    ),
                    policy=policy,
                )
            else:
                expected_decode_completions = (
                    1 + state.request.decode_output_tokens
                    if self.config.use_native_pd_connector
                    else state.request.decode_output_tokens
                )
                if completion.output_token_count != expected_decode_completions:
                    raise RuntimeError("decode scheduler emitted the wrong token count")
                if self.config.use_native_pd_connector and completion.request_id in emitted_map:
                    emitted = tuple(int(tok) for tok in emitted_map[completion.request_id])
                    expected_stream = (
                        int(state.bootstrap_token_id or 0),
                        *(int(tok) for tok in state.decode_token_ids),
                    )
                    if emitted != expected_stream:
                        raise RuntimeError(
                            "native decode streamed tokens disagree with bootstrap+decode sequence"
                        )
                state.decode_record_stop = len(engine.records)
        return batch

    @staticmethod
    def _future_ready_times(
        states: Sequence[_RequestState], now_ps: int
    ) -> tuple[int, ...]:
        values = []
        for state in states:
            if state.prefill_internal_id is None:
                values.append(state.request.admitted_at_ps)
            elif state.handoff is not None and state.decode_internal_id is None:
                values.append(state.handoff.completed_at_ps)
        return tuple(value for value in values if value > now_ps)

    def _compute_pricing(
        self,
        prefill: _ProcessPoolEngine,
        decode: _ProcessPoolEngine,
    ) -> dict[str, Any] | None:
        configured = (
            self.config.provider_for_role(ServingPoolRole.PREFILL),
            self.config.provider_for_role(ServingPoolRole.DECODE),
        )
        if all(provider.pricing_provenance() is None for provider in configured):
            return None
        return {
            "prefill": prefill.pricing_provenance(),
            "decode": decode.pricing_provenance(),
        }

    def run_requests(
        self,
        requests: Sequence[SglangPdRequest],
        *,
        handoff_policy: KvHandoffPolicy | None = None,
    ) -> SglangPdConcurrentResult:
        """Run concurrent requests while stock schedulers alone form batches."""

        if self._closed:
            raise RuntimeError("session is closed")
        rows = tuple(requests)
        if not rows:
            raise ValueError("requests must not be empty")
        if any(not isinstance(row, SglangPdRequest) for row in rows):
            raise TypeError("requests must contain SglangPdRequest values")
        request_ids = tuple(row.request_id for row in rows)
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("requests must have unique stable identities")
        duplicate = sorted(set(request_ids) & self._request_ids)
        if duplicate:
            raise ValueError(f"duplicate session request IDs: {duplicate}")
        if min(row.admitted_at_ps for row in rows) < self.clock.now_ps:
            raise ValueError("request admission cannot precede the session clock")
        policy = self.config.handoff_policy if handoff_policy is None else handoff_policy
        if not isinstance(policy, KvHandoffPolicy):
            raise TypeError("handoff_policy must implement KvHandoffPolicy")
        states = tuple(
            _RequestState(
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
        driver_order = (*self.prefill_engines, *self.decode_engines)
        driver_cursor = 0
        idle_iterations = 0
        prefill_batches: list[tuple[str, ...]] = []
        decode_batches: list[tuple[str, ...]] = []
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
            active = None
            for offset in range(len(driver_order)):
                index = (driver_cursor + offset) % len(driver_order)
                candidate = driver_order[index]
                if candidate.has_unfinished_requests:
                    active = candidate
                    driver_cursor = (index + 1) % len(driver_order)
                    break
            if active is not None:
                batch = self._step_engine(active, states, policy)
                if batch is None:
                    idle_iterations += 1
                    if idle_iterations > 1_000:
                        raise RuntimeError("SGLang session made no scheduler progress")
                else:
                    idle_iterations = 0
                    target = (
                        prefill_batches
                        if active.role is ServingPoolRole.PREFILL
                        else decode_batches
                    )
                    target.append(batch)
                continue
            candidates = self._future_ready_times(states, self.clock.now_ps)
            if not candidates:
                unfinished = [
                    state.request.request_id
                    for state in states
                    if state.decode_record_stop is None
                ]
                raise RuntimeError(f"concurrent session made no progress: {unfinished}")
            self.clock.advance_to(min(candidates))

        results = []
        for state in states:
            required = (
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
                state.join_metadata,
            )
            if any(value is None for value in required):
                raise RuntimeError("completed request is missing session state")
            if len(state.decode_token_ids) != state.request.decode_output_tokens:
                raise RuntimeError("decode token observation does not conserve")
            assert state.prefill_record_start is not None
            assert state.prefill_record_stop is not None
            assert state.decode_record_start is not None
            assert state.decode_record_stop is not None
            assert state.prefill_internal_id is not None
            assert state.decode_internal_id is not None
            assert state.prefill_eligible_at_ps is not None
            assert state.prefill_completed_at_ps is not None
            assert state.handoff is not None
            assert state.bootstrap_token_id is not None
            assert state.join_metadata is not None
            prefill_records = tuple(
                state.prefill.records[
                    state.prefill_record_start : state.prefill_record_stop
                ]
            )
            decode_records = tuple(
                state.decode.records[
                    state.decode_record_start : state.decode_record_stop
                ]
            )
            prefill_results = tuple(
                state.prefill.results[
                    state.prefill_record_start : state.prefill_record_stop
                ]
            )
            decode_results = tuple(
                state.decode.results[
                    state.decode_record_start : state.decode_record_stop
                ]
            )
            if len(prefill_results) != len(prefill_records):
                raise RuntimeError("prefill records and results do not align")
            if len(decode_results) != len(decode_records):
                raise RuntimeError("decode records and results do not align")
            decode_eligible = self._first_release(
                decode_records,
                state.decode_internal_id,
            )
            timeline = DisaggregatedRequestTimeline(
                request_id=state.request.request_id,
                admitted_at_ps=state.request.admitted_at_ps,
                prefill_eligible_at_ps=state.prefill_eligible_at_ps,
                prefill_completed_at_ps=state.prefill_completed_at_ps,
                handoff=state.handoff,
                decode_eligible_at_ps=decode_eligible,
                decode_token_completed_at_ps=tuple(
                    state.decode_token_completed_at_ps
                ),
            )
            results.append(
                SglangPdRequestResult(
                    timeline=timeline,
                    prefill_engine_id=state.prefill.engine_id,
                    decode_engine_id=state.decode.engine_id,
                    prefill_internal_request_id=state.prefill_internal_id,
                    decode_internal_request_id=state.decode_internal_id,
                    bootstrap_token_id=state.bootstrap_token_id,
                    decode_token_ids=tuple(state.decode_token_ids),
                    join_metadata=dict(state.join_metadata),
                    prefill_records=prefill_records,
                    decode_records=decode_records,
                    prefill_results=prefill_results,
                    decode_results=decode_results,
                    compute_pricing=self._compute_pricing(
                        state.prefill,
                        state.decode,
                    ),
                )
            )
        return SglangPdConcurrentResult(
            requests=tuple(results),
            prefill_batches=tuple(prefill_batches),
            decode_batches=tuple(decode_batches),
        )

    def packet_rank_sets(
        self, *, prefill_engine: int = 0, decode_engine: int = 0
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return packet endpoints from the session's placement authority."""

        return (
            self.prefill_engines[prefill_engine].ranks,
            self.decode_engines[decode_engine].ranks,
        )

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        for engine in (*self.prefill_engines, *self.decode_engines):
            engine.close()

    def __enter__(self) -> SglangDisaggregatedSession:  # noqa: PYI034 (Self needs Python 3.11)
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.shutdown()


__all__ = [
    "DEPLOYMENT_CURVE_POINT_SCHEMA",
    "DEPLOYMENT_CURVE_SCHEMA",
    "SGLANG_DEFAULT_BOOTSTRAP_PORT",
    "SGLANG_DEFAULT_DECODE_RESERVED_TOKENS",
    "SGLANG_FAKE_BOOTSTRAP_HOST",
    "SGLANG_NATIVE_PD_JOIN_MODE",
    "SGLANG_NATIVE_PD_SEAM_STATUS",
    "SGLANG_NATIVE_SEAM_STATUS",
    "SGLANG_PD_JOIN_MODE",
    "SGLANG_PD_JOIN_SCHEMA",
    "SGLANG_SESSION_AUTHORITY",
    "SglangDisaggregatedSession",
    "SglangPdConcurrentResult",
    "SglangPdCurvePoint",
    "SglangPdCurveRecord",
    "SglangPdRequest",
    "SglangPdRequestResult",
    "SglangPdSessionConfig",
]
