"""GPU task construction and scheduling for RNIC submission producers and CQ consumers.

The compute scheduler owns producer-task and GPU CQ-consumer/callback timing.
Native RNIC records receive only the immutable links returned here and remain
projections of their existing WQE and CQE authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import pairwise

from simllm.compute.gpu_model import (
    CtaTrace,
    GpuConcurrentEstimate,
    GpuTask,
    GpuTaskKind,
    KernelLaunch,
    MemorySpace,
    PipelineKind,
    SassInstruction,
    SassWarpTrace,
    SmSchedulerModel,
)

RNIC_PRODUCER_IMPLEMENTATION = "simllm-rnic-producer-v1"
RNIC_CQ_CONSUMER_IMPLEMENTATION = "simllm-rnic-cq-consumer-v1"


class RnicProducerShape(str, Enum):
    """Submission ownership shape shared with the native RNIC boundary."""

    HOST_CPU_DRIVER = "host_cpu_driver"
    CPU_PROXY = "cpu_proxy"
    GPU_INITIATED = "gpu_initiated"


@dataclass(frozen=True, kw_only=True)
class RnicProducerRequest:
    """One caller-timed RNIC submission awaiting optional GPU production."""

    task_id: str
    producer_shape: RnicProducerShape
    wqe_count: int
    baseline_submission_cycle: int
    submitted_cycle: int = 0
    eligible_cycle: int = 0
    wqe_bytes: int = 64
    descriptor_bytes: int = 64
    doorbell_record_bytes: int = 4

    def __post_init__(self) -> None:
        _require_text("task_id", self.task_id)
        if not isinstance(self.producer_shape, RnicProducerShape):
            raise TypeError("producer_shape must be a RnicProducerShape")
        for name in (
            "wqe_count",
            "wqe_bytes",
            "descriptor_bytes",
            "doorbell_record_bytes",
        ):
            _require_positive(name, getattr(self, name))
        for name in (
            "baseline_submission_cycle",
            "submitted_cycle",
            "eligible_cycle",
        ):
            _require_nonnegative(name, getattr(self, name))
        if self.eligible_cycle < self.submitted_cycle:
            raise ValueError("eligible_cycle must not precede submitted_cycle")


@dataclass(frozen=True, kw_only=True)
class RnicProducerTaskLink:
    """Immutable queue-visit projection returned by the compute authority."""

    task_id: str
    producer_shape: RnicProducerShape
    submitted_cycle: int
    eligible_cycle: int
    started_cycle: int
    finished_cycle: int
    completed_cycle: int

    def __post_init__(self) -> None:
        _require_text("task_id", self.task_id)
        if self.producer_shape is RnicProducerShape.HOST_CPU_DRIVER:
            raise ValueError("host CPU submission cannot carry a GPU task link")
        if not isinstance(self.producer_shape, RnicProducerShape):
            raise TypeError("producer_shape must be a RnicProducerShape")
        for name in (
            "submitted_cycle",
            "eligible_cycle",
            "started_cycle",
            "finished_cycle",
            "completed_cycle",
        ):
            _require_nonnegative(name, getattr(self, name))
        if not (
            self.submitted_cycle
            <= self.eligible_cycle
            <= self.started_cycle
            <= self.finished_cycle
            <= self.completed_cycle
        ):
            raise ValueError("producer task-link cycles must be monotonic")


@dataclass(frozen=True, kw_only=True)
class RnicSubmissionScheduleEntry:
    """One caller deadline resolved against optional producer completion."""

    task_id: str
    producer_shape: RnicProducerShape
    baseline_submission_cycle: int
    effective_submission_cycle: int
    producer_task: RnicProducerTaskLink | None


@dataclass(frozen=True, kw_only=True)
class RnicProducerSchedule:
    """Ordered submission projections and their optional concurrent replay."""

    entries: tuple[RnicSubmissionScheduleEntry, ...]
    estimate: GpuConcurrentEstimate | None


class RnicProducerCoupling:
    """Resolve RNIC submission deadlines through the concurrent GPU service.

    The disabled path and the host-CPU shape do not invoke the scheduler. A
    non-host task may finish inside caller slack, in which case its accepted
    RNIC submission timestamp remains byte-identical to the baseline.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        scheduler: SmSchedulerModel | None = None,
    ) -> None:
        if type(enabled) is not bool:
            raise TypeError("enabled must be a boolean")
        if scheduler is not None and not isinstance(scheduler, SmSchedulerModel):
            raise TypeError("scheduler must be a SmSchedulerModel or None")
        self.enabled = enabled
        self.scheduler = scheduler

    def schedule(
        self,
        requests: tuple[RnicProducerRequest, ...],
        *,
        concurrent_tasks: tuple[GpuTask, ...] = (),
    ) -> RnicProducerSchedule:
        """Return caller-visible submission times in request order."""

        requests = tuple(requests)
        concurrent_tasks = tuple(concurrent_tasks)
        if not requests:
            raise ValueError("requests must not be empty")
        if any(not isinstance(request, RnicProducerRequest) for request in requests):
            raise TypeError("requests must contain RnicProducerRequest records")
        if any(not isinstance(task, GpuTask) for task in concurrent_tasks):
            raise TypeError("concurrent_tasks must contain GpuTask records")
        task_ids = tuple(request.task_id for request in requests)
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("producer request task IDs must be unique")

        if not self.enabled:
            return RnicProducerSchedule(
                entries=tuple(_bypass_entry(request) for request in requests),
                estimate=None,
            )

        producer_tasks = tuple(
            task
            for request in requests
            if (task := rnic_submission_producer_task(request)) is not None
        )
        if not producer_tasks:
            return RnicProducerSchedule(
                entries=tuple(_bypass_entry(request) for request in requests),
                estimate=None,
            )
        if self.scheduler is None:
            raise ValueError("enabled non-host producer coupling requires a scheduler")

        estimate = self.scheduler.estimate_concurrent(
            (*concurrent_tasks, *producer_tasks)
        )
        estimates_by_id = {task.task_id: task for task in estimate.tasks}
        entries: list[RnicSubmissionScheduleEntry] = []
        for request in requests:
            if request.producer_shape is RnicProducerShape.HOST_CPU_DRIVER:
                entries.append(_bypass_entry(request))
                continue
            task = estimates_by_id[request.task_id]
            link = RnicProducerTaskLink(
                task_id=request.task_id,
                producer_shape=request.producer_shape,
                submitted_cycle=task.submitted_cycle,
                eligible_cycle=task.eligible_cycle,
                started_cycle=task.admitted_cycle,
                finished_cycle=task.completion_cycle,
                completed_cycle=task.completion_cycle,
            )
            entries.append(
                RnicSubmissionScheduleEntry(
                    task_id=request.task_id,
                    producer_shape=request.producer_shape,
                    baseline_submission_cycle=request.baseline_submission_cycle,
                    effective_submission_cycle=max(
                        request.baseline_submission_cycle,
                        link.completed_cycle,
                    ),
                    producer_task=link,
                )
            )
        return RnicProducerSchedule(entries=tuple(entries), estimate=estimate)


def rnic_submission_producer_task(
    request: RnicProducerRequest,
) -> GpuTask | None:
    """Build the GPU-side descriptor or WQE publication task.

    The trace is a normalized GPU instruction-demand shape. Host-visible
    memory and UAR service remain under the native RNIC and PCIe authorities;
    this task accounts only for the producing GPU thread block.
    """

    if not isinstance(request, RnicProducerRequest):
        raise TypeError("request must be a RnicProducerRequest")
    if request.producer_shape is RnicProducerShape.HOST_CPU_DRIVER:
        return None

    if request.producer_shape is RnicProducerShape.CPU_PROXY:
        stores = tuple(
            _ordered_hbm_store(request.descriptor_bytes)
            for _ in range(request.wqe_count)
        )
    else:
        stores = (
            *(
                _ordered_hbm_store(request.wqe_bytes)
                for _ in range(request.wqe_count)
            ),
            _ordered_hbm_store(request.doorbell_record_bytes),
        )
    instructions = (
        *stores,
        SassInstruction(
            opcode="CONTROL",
            pipeline=PipelineKind.CONTROL,
            dependent=True,
        ),
    )
    name = (
        f"{RNIC_PRODUCER_IMPLEMENTATION}-{request.producer_shape.value}-"
        f"wqes{request.wqe_count}"
    )
    launch = KernelLaunch(
        implementation_id=name,
        trace_id=f"{name}-trace",
        grid_blocks=1,
        threads_per_block=32,
        registers_per_thread=8,
        static_shared_memory_bytes=1,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id=f"{name}-producer-cta",
                block_ids=(0,),
                warp_traces=(
                    SassWarpTrace(warp_id=0, instructions=instructions),
                ),
            ),
        ),
    )
    return GpuTask(
        task_id=request.task_id,
        kind=GpuTaskKind.NETWORK,
        launch=launch,
        submitted_cycle=request.submitted_cycle,
        eligible_cycle=request.eligible_cycle,
    )


def _ordered_hbm_load(byte_count: int) -> SassInstruction:
    return SassInstruction(
        opcode="LDG",
        pipeline=PipelineKind.LOAD_STORE,
        dependent=True,
        memory_space=MemorySpace.HBM,
        requested_bytes=byte_count,
        transacted_bytes=byte_count,
    )


def _ordered_hbm_store(byte_count: int) -> SassInstruction:
    return SassInstruction(
        opcode="STG",
        pipeline=PipelineKind.LOAD_STORE,
        dependent=True,
        memory_space=MemorySpace.HBM,
        requested_bytes=byte_count,
        transacted_bytes=byte_count,
    )


@dataclass(frozen=True, kw_only=True)
class RnicCqConsumerRequest:
    """One caller-timed RNIC CQ poll awaiting optional GPU CQ + callback execution."""

    task_id: str
    producer_shape: RnicProducerShape
    baseline_consumption_cycle: int
    cqe_count: int | None = None
    cqe_sequences: tuple[int, ...] = ()
    wqe_ids: tuple[int, ...] = ()
    cqe_visible_cycle: int = 0
    submitted_cycle: int = 0
    eligible_cycle: int = 0
    callback_alu_instructions: int = 2
    cqe_bytes: int = 64
    callback_flag_bytes: int = 4

    def __post_init__(self) -> None:
        _require_text("task_id", self.task_id)
        if not isinstance(self.producer_shape, RnicProducerShape):
            raise TypeError("producer_shape must be a RnicProducerShape")
        sequences = tuple(self.cqe_sequences)
        wqes = tuple(self.wqe_ids)
        if not sequences:
            if self.cqe_count is None:
                raise ValueError("cqe_count or cqe_sequences must be provided")
            _require_positive("cqe_count", self.cqe_count)
            resolved_count = self.cqe_count
            sequences = tuple(range(1, resolved_count + 1))
        else:
            for item in sequences:
                _require_positive("cqe_sequences", item)
            if any(lhs >= rhs for lhs, rhs in pairwise(sequences)):
                raise ValueError("cqe_sequences must be strictly increasing")
            resolved_count = len(sequences)
            if self.cqe_count is not None:
                _require_positive("cqe_count", self.cqe_count)
                if self.cqe_count != resolved_count:
                    raise ValueError("cqe_count disagrees with cqe_sequences length")
        if not wqes:
            wqes = sequences
        else:
            for item in wqes:
                _require_positive("wqe_ids", item)
            if len(wqes) != resolved_count:
                raise ValueError("wqe_ids length disagrees with cqe_sequences length")
            if len(set(wqes)) != len(wqes):
                raise ValueError("wqe_ids must be unique within a poll batch")
        object.__setattr__(self, "cqe_count", resolved_count)
        object.__setattr__(self, "cqe_sequences", sequences)
        object.__setattr__(self, "wqe_ids", wqes)

        for name in (
            "callback_alu_instructions",
            "cqe_bytes",
            "callback_flag_bytes",
        ):
            _require_positive(name, getattr(self, name))
        for name in (
            "cqe_visible_cycle",
            "baseline_consumption_cycle",
            "submitted_cycle",
            "eligible_cycle",
        ):
            _require_nonnegative(name, getattr(self, name))
        if self.submitted_cycle < self.cqe_visible_cycle:
            raise ValueError("submitted_cycle must not precede cqe_visible_cycle")
        if self.eligible_cycle < self.submitted_cycle:
            raise ValueError("eligible_cycle must not precede submitted_cycle")
        if self.baseline_consumption_cycle < self.cqe_visible_cycle:
            raise ValueError(
                "baseline_consumption_cycle must not precede cqe_visible_cycle"
            )


@dataclass(frozen=True, kw_only=True)
class RnicCqConsumerTaskLink:
    """Immutable GPU CQ-consumer + runner-callback projection."""

    task_id: str
    cqe_sequence: int
    wqe_id: int
    producer_shape: RnicProducerShape
    callback_alu_instructions: int
    submitted_cycle: int
    eligible_cycle: int
    started_cycle: int
    finished_cycle: int
    callback_completed_cycle: int
    completed_cycle: int

    def __post_init__(self) -> None:
        _require_text("task_id", self.task_id)
        if not isinstance(self.producer_shape, RnicProducerShape):
            raise TypeError("producer_shape must be a RnicProducerShape")
        if self.producer_shape is not RnicProducerShape.GPU_INITIATED:
            raise ValueError(
                "only GPU-initiated submission owns a GPU CQ consumer task link"
            )
        for name in ("cqe_sequence", "wqe_id", "callback_alu_instructions"):
            _require_positive(name, getattr(self, name))
        for name in (
            "submitted_cycle",
            "eligible_cycle",
            "started_cycle",
            "finished_cycle",
            "callback_completed_cycle",
            "completed_cycle",
        ):
            _require_nonnegative(name, getattr(self, name))
        if not (
            self.submitted_cycle
            <= self.eligible_cycle
            <= self.started_cycle
            <= self.finished_cycle
            <= self.callback_completed_cycle
            <= self.completed_cycle
        ):
            raise ValueError("CQ consumer task-link cycles must be monotonic")


@dataclass(frozen=True, kw_only=True)
class RnicCqConsumptionScheduleEntry:
    """One caller CQ-poll deadline resolved against optional GPU CQ consumption."""

    task_id: str
    producer_shape: RnicProducerShape
    cqe_count: int
    cqe_visible_cycle: int
    baseline_consumption_cycle: int
    effective_consumption_cycle: int
    consumer_tasks: tuple[RnicCqConsumerTaskLink, ...]


@dataclass(frozen=True, kw_only=True)
class RnicCqConsumerSchedule:
    """Ordered CQ-consumption projections and optional concurrent GPU replay."""

    entries: tuple[RnicCqConsumptionScheduleEntry, ...]
    estimate: GpuConcurrentEstimate | None


class RnicCqConsumerCoupling:
    """Resolve RNIC CQ consumption deadlines through the concurrent GPU service.

    Only ``RnicProducerShape.GPU_INITIATED`` owns a GPU CQ consumer. The
    disabled path, ``HOST_CPU_DRIVER``, and ``CPU_PROXY`` do not invoke the
    scheduler and preserve caller deadlines byte for byte.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        scheduler: SmSchedulerModel | None = None,
    ) -> None:
        if type(enabled) is not bool:
            raise TypeError("enabled must be a boolean")
        if scheduler is not None and not isinstance(scheduler, SmSchedulerModel):
            raise TypeError("scheduler must be a SmSchedulerModel or None")
        self.enabled = enabled
        self.scheduler = scheduler

    def schedule(
        self,
        requests: tuple[RnicCqConsumerRequest, ...],
        *,
        concurrent_tasks: tuple[GpuTask, ...] = (),
    ) -> RnicCqConsumerSchedule:
        """Return caller-visible CQ consumption times in request order."""

        requests = tuple(requests)
        concurrent_tasks = tuple(concurrent_tasks)
        if not requests:
            raise ValueError("requests must not be empty")
        if any(not isinstance(req, RnicCqConsumerRequest) for req in requests):
            raise TypeError("requests must contain RnicCqConsumerRequest records")
        if any(not isinstance(task, GpuTask) for task in concurrent_tasks):
            raise TypeError("concurrent_tasks must contain GpuTask records")
        task_ids = tuple(req.task_id for req in requests)
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("CQ consumer request task IDs must be unique")

        if not self.enabled:
            return RnicCqConsumerSchedule(
                entries=tuple(_bypass_cq_entry(req) for req in requests),
                estimate=None,
            )

        consumer_tasks = tuple(
            task
            for req in requests
            if (task := rnic_cq_consumer_task(req)) is not None
        )
        if not consumer_tasks:
            return RnicCqConsumerSchedule(
                entries=tuple(_bypass_cq_entry(req) for req in requests),
                estimate=None,
            )
        if self.scheduler is None:
            raise ValueError(
                "enabled GPU CQ consumer coupling requires a scheduler"
            )

        estimate = self.scheduler.estimate_concurrent(
            (*concurrent_tasks, *consumer_tasks)
        )
        estimates_by_id = {task.task_id: task for task in estimate.tasks}
        entries: list[RnicCqConsumptionScheduleEntry] = []
        for req in requests:
            if req.producer_shape is not RnicProducerShape.GPU_INITIATED:
                entries.append(_bypass_cq_entry(req))
                continue
            assert req.cqe_count is not None
            task = estimates_by_id[req.task_id]
            links = tuple(
                RnicCqConsumerTaskLink(
                    task_id=req.task_id,
                    cqe_sequence=cqe_seq,
                    wqe_id=wqe_id,
                    producer_shape=req.producer_shape,
                    callback_alu_instructions=req.callback_alu_instructions,
                    submitted_cycle=task.submitted_cycle,
                    eligible_cycle=task.eligible_cycle,
                    started_cycle=task.admitted_cycle,
                    finished_cycle=task.completion_cycle,
                    callback_completed_cycle=task.completion_cycle,
                    completed_cycle=task.completion_cycle,
                )
                for cqe_seq, wqe_id in zip(req.cqe_sequences, req.wqe_ids)
            )
            entries.append(
                RnicCqConsumptionScheduleEntry(
                    task_id=req.task_id,
                    producer_shape=req.producer_shape,
                    cqe_count=req.cqe_count,
                    cqe_visible_cycle=req.cqe_visible_cycle,
                    baseline_consumption_cycle=req.baseline_consumption_cycle,
                    effective_consumption_cycle=max(
                        req.baseline_consumption_cycle,
                        task.completion_cycle,
                    ),
                    consumer_tasks=links,
                )
            )
        return RnicCqConsumerSchedule(entries=tuple(entries), estimate=estimate)


def rnic_cq_consumer_task(
    request: RnicCqConsumerRequest,
) -> GpuTask | None:
    """Build the GPU-owned CQ poll and model-runner callback task.

    Only ``GPU_INITIATED`` owns a GPU CQ consumer; ``HOST_CPU_DRIVER`` and
    ``CPU_PROXY`` consume CQEs on host pinned memory and emit no GPU task.
    """

    if not isinstance(request, RnicCqConsumerRequest):
        raise TypeError("request must be a RnicCqConsumerRequest")
    if request.producer_shape is not RnicProducerShape.GPU_INITIATED:
        return None
    assert request.cqe_count is not None

    cqe_loads = tuple(
        _ordered_hbm_load(request.cqe_bytes)
        for _ in range(request.cqe_count)
    )
    callback_alus = tuple(
        SassInstruction(
            opcode="ALU",
            pipeline=PipelineKind.ALU,
            dependent=True,
        )
        for _ in range(request.callback_alu_instructions)
    )
    instructions = (
        *cqe_loads,
        *callback_alus,
        _ordered_hbm_store(request.callback_flag_bytes),
        SassInstruction(
            opcode="CONTROL",
            pipeline=PipelineKind.CONTROL,
            dependent=True,
        ),
    )
    name = (
        f"{RNIC_CQ_CONSUMER_IMPLEMENTATION}-{request.producer_shape.value}-"
        f"cqes{request.cqe_count}-cb{request.callback_alu_instructions}"
    )
    launch = KernelLaunch(
        implementation_id=name,
        trace_id=f"{name}-trace",
        grid_blocks=1,
        threads_per_block=32,
        registers_per_thread=8,
        static_shared_memory_bytes=1,
        dynamic_shared_memory_bytes=0,
        cta_traces=(
            CtaTrace(
                trace_class_id=f"{name}-cq-consumer-cta",
                block_ids=(0,),
                warp_traces=(
                    SassWarpTrace(warp_id=0, instructions=instructions),
                ),
            ),
        ),
    )
    return GpuTask(
        task_id=request.task_id,
        kind=GpuTaskKind.NETWORK,
        launch=launch,
        submitted_cycle=request.submitted_cycle,
        eligible_cycle=request.eligible_cycle,
    )


def _bypass_cq_entry(
    request: RnicCqConsumerRequest,
) -> RnicCqConsumptionScheduleEntry:
    assert request.cqe_count is not None
    return RnicCqConsumptionScheduleEntry(
        task_id=request.task_id,
        producer_shape=request.producer_shape,
        cqe_count=request.cqe_count,
        cqe_visible_cycle=request.cqe_visible_cycle,
        baseline_consumption_cycle=request.baseline_consumption_cycle,
        effective_consumption_cycle=request.baseline_consumption_cycle,
        consumer_tasks=(),
    )


def _bypass_entry(request: RnicProducerRequest) -> RnicSubmissionScheduleEntry:
    return RnicSubmissionScheduleEntry(
        task_id=request.task_id,
        producer_shape=request.producer_shape,
        baseline_submission_cycle=request.baseline_submission_cycle,
        effective_submission_cycle=request.baseline_submission_cycle,
        producer_task=None,
    )


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _require_positive(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_nonnegative(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


__all__ = [
    "RNIC_CQ_CONSUMER_IMPLEMENTATION",
    "RNIC_PRODUCER_IMPLEMENTATION",
    "RnicCqConsumerCoupling",
    "RnicCqConsumerRequest",
    "RnicCqConsumerSchedule",
    "RnicCqConsumerTaskLink",
    "RnicCqConsumptionScheduleEntry",
    "RnicProducerCoupling",
    "RnicProducerRequest",
    "RnicProducerSchedule",
    "RnicProducerShape",
    "RnicProducerTaskLink",
    "RnicSubmissionScheduleEntry",
    "rnic_cq_consumer_task",
    "rnic_submission_producer_task",
]
