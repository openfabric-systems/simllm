"""vLLM adapter, pinned to vLLM **v0.27.1** (milestone M2).

vLLM's v1 engine resolves its executor class from a dotted import path, so
SimLLM plugs in without a fork::

    SIMLLM_VLLM_MODE=virtual SIMLLM_VLLM_GPU=b100 \\
    SIMLLM_VLLM_STEP_RECORDS=... \\
    vllm serve meta-llama/Llama-3.1-8B \\
        --distributed-executor-backend simllm.adapters.vllm.SimExecutor \\
        --num-gpu-blocks-override 8192

``SimExecutor`` subclasses ``vllm.v1.executor.abstract.Executor``: it serves
the init-time RPCs with model-derived values, pins the simulated KV pool via
``CacheConfig.num_gpu_blocks_override``, and fabricates a
``ModelRunnerOutput`` per step while translating that step into a
:class:`simllm.core.StepRecord`. The v1 scheduler, KV-cache manager, block
pool and prefix hashing run unmodified.

``PlacementExporter`` is the capture-side companion, used on *real* vLLM runs
to extract a placement manifest without a fork::

    vllm serve <model> -tp 8 \\
        --worker-extension-cls simllm.adapters.vllm.PlacementExporter

``SimWorker`` is the explicitly gated model-runner-boundary skeleton::

    SIMLLM_VLLM_WORKER_MODE=skeleton \\
    VLLM_USE_V2_MODEL_RUNNER=0 \\
    vllm serve <model> --no-async-scheduling \\
        --worker-cls simllm.adapters.vllm.SimWorker

It skips stock ``Worker.init_device``, creates no physical GPU state, and
uses one core virtual clock for mirrored calls and step records.

``SimGroupCoordinator`` is the shape-only communication companion for that
skeleton. It mirrors vLLM's all-reduce, all-gather, broadcast, send, receive,
and rank-membership surface without importing vLLM or requiring torch. Each
successful call emits a zero-time boundary event, lowers to ``CollectiveWork``,
and enters the COMP-15 stack skeleton for multi-rank groups. Runtime completion
projection and communication timing are intentionally not part of this slice.

``SimStatLogger`` reports the request latencies of a run in virtual time.
``SIMLLM_VLLM_VIRTUAL_STATS`` offers it to vLLM
(:mod:`simllm.adapters.vllm.stat_logger`).

``LayerKvObserver`` follows the KV cache of a ``SimWorker`` engine, so that a
step sink can serve the reads and writes of every layer.
``SIMLLM_VLLM_KV_SERVICE`` turns it on (:mod:`simllm.adapters.vllm.layer_kv`).

Environment variables read by the executor (full table in
:mod:`simllm.adapters.vllm.executor`): ``SIMLLM_VLLM_MODE``,
``SIMLLM_VLLM_KV_MEMORY_BYTES``, ``SIMLLM_VLLM_GPU``,
``SIMLLM_VLLM_PEAK_FLOPS``, ``SIMLLM_VLLM_MEM_BANDWIDTH``,
``SIMLLM_VLLM_EFFICIENCY``, ``SIMLLM_VLLM_HOST_INIT_PS``,
``SIMLLM_VLLM_TOKEN_ID``, ``SIMLLM_VLLM_STEP_RECORDS``,
``SIMLLM_VLLM_STEP_RESULTS``, ``SIMLLM_VLLM_REPLAY_RUN``,
``SIMLLM_VLLM_GPUS_PER_NODE``, ``SIMLLM_VLLM_VIRTUAL_STATS``,
``SIMLLM_VLLM_KV_SERVICE``.
The worker-only entry gate is ``SIMLLM_VLLM_WORKER_MODE=skeleton``.

Exports are resolved lazily through the module ``__getattr__``, so importing
this package pulls in neither the executor module nor vLLM until a name is
actually used. vLLM itself only ever asks for one attribute
(``resolve_obj_by_qualname`` does ``import_module`` plus ``getattr``), which
is exactly what this indirection serves.
"""

from typing import Any

from simllm.adapters.vllm._version import PINNED_VLLM_VERSION

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "COLLECTIVE_CAPTURE_ENABLE_ENV": (
        "collective_capture",
        "COLLECTIVE_CAPTURE_ENABLE_ENV",
    ),
    "COLLECTIVE_CAPTURE_PATH_ENV": (
        "collective_capture",
        "COLLECTIVE_CAPTURE_PATH_ENV",
    ),
    "COLLECTIVE_CAPTURE_SYSTEM_ENV": (
        "collective_capture",
        "COLLECTIVE_CAPTURE_SYSTEM_ENV",
    ),
    "NATIVE_STEP_CAPTURE_SCHEMA": ("capture", "NATIVE_STEP_CAPTURE_SCHEMA"),
    "NativeScheduledTokens": ("capture", "NativeScheduledTokens"),
    "VllmNativeStepCapture": ("capture", "VllmNativeStepCapture"),
    "VllmNativeStepCaptureStream": (
        "capture",
        "VllmNativeStepCaptureStream",
    ),
    "capture_vllm_native_step": ("capture", "capture_vllm_native_step"),
    "collective_capture_enabled": (
        "collective_capture",
        "collective_capture_enabled",
    ),
    "vllm_native_step_capture_to_json": (
        "capture",
        "vllm_native_step_capture_to_json",
    ),
    "FLOAT32": ("communicator", "FLOAT32"),
    "GROUP_COORDINATOR_EVENT_SCHEMA": (
        "communicator",
        "GROUP_COORDINATOR_EVENT_SCHEMA",
    ),
    "INT32": ("communicator", "INT32"),
    "ORACLE_ENABLE_ENV": ("oracle", "ORACLE_ENABLE_ENV"),
    "ORACLE_KV_DETAIL_ENV": ("oracle", "ORACLE_KV_DETAIL_ENV"),
    "ORACLE_LOG_ENV": ("oracle", "ORACLE_LOG_ENV"),
    "ORACLE_OBSERVATION_SCHEMA": ("oracle", "ORACLE_OBSERVATION_SCHEMA"),
    "ORACLE_OBSERVATION_SCHEMA_V2": ("oracle", "ORACLE_OBSERVATION_SCHEMA_V2"),
    "ORACLE_OBSERVATION_SCHEMA_V3": ("oracle", "ORACLE_OBSERVATION_SCHEMA_V3"),
    "ORACLE_SCOPE_ENV": ("oracle", "ORACLE_SCOPE_ENV"),
    "OracleRowFollower": ("oracle", "OracleRowFollower"),
    "follow_oracle_rows": ("oracle", "follow_oracle_rows"),
    "oracle_kv_detail": ("oracle", "oracle_kv_detail"),
    "GroupCoordinatorEvent": ("communicator", "GroupCoordinatorEvent"),
    "GroupCoordinatorObserver": ("communicator", "GroupCoordinatorObserver"),
    "ShapeDType": ("communicator", "ShapeDType"),
    "ShapeTensor": ("communicator", "ShapeTensor"),
    "SimGroupCoordinator": ("communicator", "SimGroupCoordinator"),
    "GPU_ENVELOPES": ("executor", "GPU_ENVELOPES"),
    "HostModelStepSink": ("executor", "HostModelStepSink"),
    "KvServiceStepSink": ("executor", "KvServiceStepSink"),
    "ModelDims": ("executor", "ModelDims"),
    "MoePrecisionStepSink": ("executor", "MoePrecisionStepSink"),
    "ObservationStepSink": ("executor", "ObservationStepSink"),
    "SimExecutor": ("executor", "SimExecutor"),
    "SimExecutorConfig": ("executor", "SimExecutorConfig"),
    "SimExecutorHooks": ("executor", "SimExecutorHooks"),
    "StepTranslator": ("executor", "StepTranslator"),
    "TranslatedStep": ("executor", "TranslatedStep"),
    "configure": ("executor", "configure"),
    "reset_configuration": ("executor", "reset_configuration"),
    "estimate_step_latency_ps": ("executor", "estimate_step_latency_ps"),
    "fabricate_sampled_tokens": ("executor", "fabricate_sampled_tokens"),
    "latest_executor": ("executor", "latest_executor"),
    "observe_scheduler_output": ("executor", "observe_scheduler_output"),
    "mark_oracle_capture_start": ("oracle", "mark_oracle_capture_start"),
    "mark_oracle_request_mapping": ("oracle", "mark_oracle_request_mapping"),
    "mark_oracle_submission_group": ("oracle", "mark_oracle_submission_group"),
    "register_collective_timing_hooks": (
        "collective_capture",
        "register_collective_timing_hooks",
    ),
    "VLLM_KV_PROJECTION_SCHEMA": (
        "kv_bridge",
        "VLLM_KV_PROJECTION_SCHEMA",
    ),
    "VLLM_KV_PROJECTION_SCHEMA_V2": (
        "kv_bridge",
        "VLLM_KV_PROJECTION_SCHEMA_V2",
    ),
    "VLLM_KV_PROJECTION_SCHEMA_V3": (
        "kv_bridge",
        "VLLM_KV_PROJECTION_SCHEMA_V3",
    ),
    "VllmKvGeometry": ("kv_bridge", "VllmKvGeometry"),
    "VllmKvProjection": ("kv_bridge", "VllmKvProjection"),
    "VllmKvReserveDecision": ("kv_bridge", "VllmKvReserveDecision"),
    "VllmKvStream": ("kv_bridge", "VllmKvStream"),
    "normalize_vllm_kv_events": ("kv_bridge", "normalize_vllm_kv_events"),
    "read_vllm_kv_sidecar": ("kv_bridge", "read_vllm_kv_sidecar"),
    "vllm_kv_projection_to_json": (
        "kv_bridge",
        "vllm_kv_projection_to_json",
    ),
    "LayerKvObserver": ("layer_kv", "LayerKvObserver"),
    "step_kernel": ("executor", "step_kernel"),
    "translate_scheduler_output": ("executor", "translate_scheduler_output"),
    "step_records_to_json": ("executor", "step_records_to_json"),
    "vllm_is_available": ("executor", "vllm_is_available"),
    "ExpertExchangeStepSink": ("executor", "ExpertExchangeStepSink"),
    "ExpertGroupStepSink": ("executor", "ExpertGroupStepSink"),
    "ExpertParallelGeometry": ("executor", "ExpertParallelGeometry"),
    "all_gather_form": ("executor", "all_gather_form"),
    "expert_group_ranks": ("executor", "expert_group_ranks"),
    "expert_parallel_geometry": ("executor", "expert_parallel_geometry"),
    "model_dims_from_vllm_config": ("executor", "model_dims_from_vllm_config"),
    "moe_activation_precision_from_vllm_config": (
        "executor",
        "moe_activation_precision_from_vllm_config",
    ),
    "write_step_records": ("executor", "write_step_records"),
    "ExecutorPlacement": ("declared_placement", "ExecutorPlacement"),
    "StepSinkFromPlacement": ("declared_placement", "StepSinkFromPlacement"),
    "declared_manifest_from_vllm_config": (
        "declared_placement",
        "declared_manifest_from_vllm_config",
    ),
    "executor_placement": ("declared_placement", "executor_placement"),
    "VIRTUAL_STATS_SCHEMA": ("stat_logger", "VIRTUAL_STATS_SCHEMA"),
    "SimStatLogger": ("stat_logger", "SimStatLogger"),
    "ExecutorStepSource": ("virtual_stats", "ExecutorStepSource"),
    "FinishedRequest": ("virtual_stats", "FinishedRequest"),
    "FirstToken": ("virtual_stats", "FirstToken"),
    "StreamStepSource": ("virtual_stats", "StreamStepSource"),
    "VirtualInterval": ("virtual_stats", "VirtualInterval"),
    "VirtualRequestStats": ("virtual_stats", "VirtualRequestStats"),
    "register_virtual_stats": ("virtual_stats", "register_virtual_stats"),
    "ReplayServingSnapshot": ("replay", "ReplayServingSnapshot"),
    "ReplayTokenSource": ("replay", "ReplayTokenSource"),
    "sample_adapter_tokens": ("replay", "sample_adapter_tokens"),
    "GRANITE_ALL2ALL_BACKEND": ("schedule", "GRANITE_ALL2ALL_BACKEND"),
    "OBSERVED_SCHEDULE_COMMUNICATOR": (
        "schedule",
        "OBSERVED_SCHEDULE_COMMUNICATOR",
    ),
    "OBSERVED_SCHEDULE_GRANITE_DBO": (
        "schedule",
        "OBSERVED_SCHEDULE_GRANITE_DBO",
    ),
    "OBSERVED_SCHEDULE_OFF": ("schedule", "OBSERVED_SCHEDULE_OFF"),
    "GraniteScheduleTiming": ("schedule", "GraniteScheduleTiming"),
    "VllmBatchSlice": ("schedule", "VllmBatchSlice"),
    "build_granite_execution_observations": (
        "schedule",
        "build_granite_execution_observations",
    ),
    "observations_from_vllm_step": ("schedule", "observations_from_vllm_step"),
    "vllm_batch_slices": ("schedule", "vllm_batch_slices"),
    "MirroredCall": ("worker", "MirroredCall"),
    "SKELETON_EMPTY_STEP_CALL_SEQUENCE": (
        "worker",
        "SKELETON_EMPTY_STEP_CALL_SEQUENCE",
    ),
    "SKELETON_INIT_CALL_SEQUENCE": ("worker", "SKELETON_INIT_CALL_SEQUENCE"),
    "SKELETON_STEP_CALL_SEQUENCE": ("worker", "SKELETON_STEP_CALL_SEQUENCE"),
    "SKELETON_WORKER_MODE": ("worker", "SKELETON_WORKER_MODE"),
    "SimModelRunner": ("worker", "SimModelRunner"),
    "SimModelRunnerOutput": ("worker", "SimModelRunnerOutput"),
    "SimWorker": ("worker", "SimWorker"),
    "WORKER_MODE_ENV": ("worker", "WORKER_MODE_ENV"),
    "latest_worker": ("worker", "latest_worker"),
    "skeleton_mode_enabled": ("worker", "skeleton_mode_enabled"),
    "PlacementExporter": ("worker_ext", "PlacementExporter"),
    "PD_CONNECTOR_MODULE": ("pd_session", "PD_CONNECTOR_MODULE"),
    "PD_CONNECTOR_NAME": ("pd_session", "PD_CONNECTOR_NAME"),
    "PD_KV_PARAMS_SCHEMA": ("pd_session", "PD_KV_PARAMS_SCHEMA"),
    "DEPLOYMENT_CURVE_POINT_SCHEMA": (
        "pd_session",
        "DEPLOYMENT_CURVE_POINT_SCHEMA",
    ),
    "DEPLOYMENT_CURVE_SCHEMA": ("pd_session", "DEPLOYMENT_CURVE_SCHEMA"),
    "VllmDisaggregatedSession": ("pd_session", "VllmDisaggregatedSession"),
    "VllmPdActiveRun": ("pd_session", "VllmPdActiveRun"),
    "VllmPdCancelledRequestResult": (
        "pd_session",
        "VllmPdCancelledRequestResult",
    ),
    "VllmPdConcurrentResult": ("pd_session", "VllmPdConcurrentResult"),
    "VllmPdCurvePoint": ("pd_session", "VllmPdCurvePoint"),
    "VllmPdCurveRecord": ("pd_session", "VllmPdCurveRecord"),
    "VllmPdRequest": ("pd_session", "VllmPdRequest"),
    "VllmPdRequestResult": ("pd_session", "VllmPdRequestResult"),
    "VllmPdSessionConfig": ("pd_session", "VllmPdSessionConfig"),
    "VllmPdSessionRunOutcome": ("pd_session", "VllmPdSessionRunOutcome"),
    "VllmPoolEngine": ("pd_session", "VllmPoolEngine"),
    "manifest_from_worker_entries": ("worker_ext", "manifest_from_worker_entries"),
    "placement_entry": ("worker_ext", "placement_entry"),
    "vllm_version": ("worker_ext", "vllm_version"),
}

__all__ = [
    "COLLECTIVE_CAPTURE_ENABLE_ENV",
    "COLLECTIVE_CAPTURE_PATH_ENV",
    "COLLECTIVE_CAPTURE_SYSTEM_ENV",
    "DEPLOYMENT_CURVE_POINT_SCHEMA",
    "DEPLOYMENT_CURVE_SCHEMA",
    "FLOAT32",
    "GPU_ENVELOPES",
    "GRANITE_ALL2ALL_BACKEND",
    "GROUP_COORDINATOR_EVENT_SCHEMA",
    "INT32",
    "NATIVE_STEP_CAPTURE_SCHEMA",
    "OBSERVED_SCHEDULE_COMMUNICATOR",
    "OBSERVED_SCHEDULE_GRANITE_DBO",
    "OBSERVED_SCHEDULE_OFF",
    "ORACLE_ENABLE_ENV",
    "ORACLE_KV_DETAIL_ENV",
    "ORACLE_LOG_ENV",
    "ORACLE_OBSERVATION_SCHEMA",
    "ORACLE_OBSERVATION_SCHEMA_V2",
    "ORACLE_OBSERVATION_SCHEMA_V3",
    "ORACLE_SCOPE_ENV",
    "PD_CONNECTOR_MODULE",
    "PD_CONNECTOR_NAME",
    "PD_KV_PARAMS_SCHEMA",
    "PINNED_VLLM_VERSION",
    "SKELETON_EMPTY_STEP_CALL_SEQUENCE",
    "SKELETON_INIT_CALL_SEQUENCE",
    "SKELETON_STEP_CALL_SEQUENCE",
    "SKELETON_WORKER_MODE",
    "VIRTUAL_STATS_SCHEMA",
    "VLLM_KV_PROJECTION_SCHEMA",
    "VLLM_KV_PROJECTION_SCHEMA_V2",
    "VLLM_KV_PROJECTION_SCHEMA_V3",
    "WORKER_MODE_ENV",
    "ExecutorPlacement",
    "ExecutorStepSource",
    "ExpertExchangeStepSink",
    "ExpertGroupStepSink",
    "ExpertParallelGeometry",
    "FinishedRequest",
    "FirstToken",
    "GraniteScheduleTiming",
    "GroupCoordinatorEvent",
    "GroupCoordinatorObserver",
    "HostModelStepSink",
    "KvServiceStepSink",
    "LayerKvObserver",
    "MirroredCall",
    "ModelDims",
    "MoePrecisionStepSink",
    "NativeScheduledTokens",
    "ObservationStepSink",
    "OracleRowFollower",
    "PlacementExporter",
    "ReplayServingSnapshot",
    "ReplayTokenSource",
    "ShapeDType",
    "ShapeTensor",
    "SimExecutor",
    "SimExecutorConfig",
    "SimExecutorHooks",
    "SimGroupCoordinator",
    "SimModelRunner",
    "SimModelRunnerOutput",
    "SimStatLogger",
    "SimWorker",
    "StepSinkFromPlacement",
    "StepTranslator",
    "StreamStepSource",
    "TranslatedStep",
    "VirtualInterval",
    "VirtualRequestStats",
    "VllmBatchSlice",
    "VllmDisaggregatedSession",
    "VllmKvGeometry",
    "VllmKvProjection",
    "VllmKvReserveDecision",
    "VllmKvStream",
    "VllmNativeStepCapture",
    "VllmNativeStepCaptureStream",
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
    "all_gather_form",
    "build_granite_execution_observations",
    "capture_vllm_native_step",
    "collective_capture_enabled",
    "configure",
    "declared_manifest_from_vllm_config",
    "estimate_step_latency_ps",
    "executor_placement",
    "expert_group_ranks",
    "expert_parallel_geometry",
    "fabricate_sampled_tokens",
    "follow_oracle_rows",
    "latest_executor",
    "latest_worker",
    "manifest_from_worker_entries",
    "mark_oracle_capture_start",
    "mark_oracle_request_mapping",
    "mark_oracle_submission_group",
    "model_dims_from_vllm_config",
    "moe_activation_precision_from_vllm_config",
    "normalize_vllm_kv_events",
    "observations_from_vllm_step",
    "observe_scheduler_output",
    "oracle_kv_detail",
    "placement_entry",
    "read_vllm_kv_sidecar",
    "register_collective_timing_hooks",
    "register_virtual_stats",
    "reset_configuration",
    "sample_adapter_tokens",
    "skeleton_mode_enabled",
    "step_kernel",
    "step_records_to_json",
    "translate_scheduler_output",
    "vllm_batch_slices",
    "vllm_is_available",
    "vllm_kv_projection_to_json",
    "vllm_native_step_capture_to_json",
    "vllm_version",
    "write_step_records",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    from importlib import import_module

    module = import_module(f"{__name__}.{module_name}")
    value = getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
