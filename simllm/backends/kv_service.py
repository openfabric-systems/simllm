"""Serve the KV reads and writes of every layer as operations of their own.

A serial step has one computation for each layer. Its time contains the reads of the KV
cache, because the step's kernel counts their bytes, and nothing contains the writes. With
``SerialStepLowererConfig.kv_service_rate_bps`` an adapter reports both, and this module
puts them into the step:

    what the scheduler did to its block pool,
    writes, reads and computation of layer 0,
    writes, reads and computation of layer 1, ...

Each operation waits for the one before it.

A read is not new work. The computation of a layer gets shorter by what the layer's reads
take at the memory rate, so both together take what the computation took before. A write is
new: an engine copies the keys and values to its cache before the attention reads them.

The operations of the block pool move no bytes and take no time. The KV ledger of the
runtime needs them, because it accepts an access only to blocks that the pool gave away.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from simllm.compute import ModelDims, step_kernel
from simllm.core.execution import (
    ComputeWork,
    ExecutionGraph,
    ExecutionObservations,
    ExecutionOperation,
    KvCacheAction,
    KvCacheWork,
)
from simllm.core.execution_io import validate_execution_graph
from simllm.core.kv import KvPoolSpec
from simllm.core.runtime import CoarseDeviceRuntime, serialization_ps
from simllm.core.step import StepRecord

if TYPE_CHECKING:
    from simllm.backends.step_lowerer import SerialStepLowererConfig


def layer_token_kv_bytes(dims: ModelDims) -> int:
    """Return what the KV cache of one layer keeps for one token."""

    size = 2 * dims.num_kv_heads * dims.head_size * dims.kv_element_bytes
    if size != int(size):
        raise ValueError(
            f"one token has {size} KV bytes in a layer; a KV service needs a whole number"
        )
    return int(size)


def require_layer_kv_runtime(
    config: SerialStepLowererConfig, runtime: CoarseDeviceRuntime
) -> KvPoolSpec:
    """Return the pool that a runtime accounts for, if it can serve the layers' KV.

    The time that a read takes away from a computation is worked out while the step is
    lowered. The runtime has to charge the same time for it and nothing else.
    """

    profile = runtime.profile
    if profile.hbm_rate_bps != config.kv_service_rate_bps:
        raise ValueError(
            f"kv_service_rate_bps is {config.kv_service_rate_bps}, but the runtime serves "
            f"KV bytes at hbm_rate_bps={profile.hbm_rate_bps}"
        )
    if profile.launch_service_ps or profile.completion_delivery_ps:
        raise ValueError(
            "a KV service by layers needs a runtime without launch_service_ps and "
            "completion_delivery_ps, since each of its many operations would pay them"
        )
    if (
        runtime.kernel_services
        or runtime.batch_kernel_services
        or runtime.incremental_device_services
        or runtime.kernel_launches
    ):
        raise ValueError(
            "a KV service by layers takes the reads out of the provider's time for a layer, "
            "but this runtime prices its kernels with device services or launches"
        )
    ledger = runtime.kv_ledger
    pools = () if ledger is None else tuple(map(ledger.spec, ledger.pool_ids))
    if len(pools) != 1:
        raise ValueError(
            f"a KV service by layers needs a runtime with exactly one KV pool, not {len(pools)}"
        )
    pool = pools[0]
    token_bytes = layer_token_kv_bytes(config.dims)
    if pool.num_layers != config.dims.num_layers:
        raise ValueError(
            f"KV pool {pool.pool_id!r} must declare num_layers={config.dims.num_layers}, "
            f"not {pool.num_layers}"
        )
    if pool.bytes_per_token_and_layer != token_bytes:
        raise ValueError(
            f"KV pool {pool.pool_id!r} has {pool.bytes_per_token_and_layer} bytes per token "
            f"and layer, but the model has {token_bytes}"
        )
    return pool


def serve_layer_kv(
    serial: ExecutionGraph,
    record: StepRecord,
    config: SerialStepLowererConfig,
    observations: ExecutionObservations,
) -> ExecutionGraph:
    """Put the observed KV operations of a step in front of the layers that they belong to.

    ``serial`` is the step without them: one computation for each layer, or nothing if the
    step computes no token. The observations name what happened in the order in which it
    happened, and leave the edges to this function.
    """

    rate_bps = config.kv_service_rate_bps
    assert rate_bps is not None
    lifecycle, layers = _by_layer(observations, config)
    computations = serial.operations
    if not computations:
        if any(writes or reads for writes, reads in layers):
            raise ValueError("a step without new tokens cannot have KV accesses of layers")
        layers = []
    elif len(computations) != len(layers) or not all(
        isinstance(operation.work, ComputeWork) for operation in computations
    ):
        raise ValueError(
            "a KV service by layers needs a step with one computation for each layer and "
            "nothing else"
        )
    else:
        _require_whole_step(record, config, layers)

    operations: list[ExecutionOperation] = []
    tail: tuple[str, ...] = ()

    def append(operation: ExecutionOperation, **changes: object) -> None:
        nonlocal tail
        operations.append(replace(operation, participant_local_depends_on=tail, **changes))
        tail = (operation.operation_id,)

    for operation in lifecycle:
        append(operation)
    for layer, ((writes, reads), computation) in enumerate(zip(layers, computations, strict=True)):
        for operation in (*writes, *reads):
            append(operation)
        work = computation.work
        read_ps = sum(serialization_ps(item.work.byte_count, rate_bps) for item in reads)
        if read_ps > work.nominal_duration_ps:
            raise ValueError(
                f"the KV reads of layer {layer} take {read_ps} ps at {rate_bps} bit/s, longer "
                f"than the {work.nominal_duration_ps} ps of the computation that contains them"
            )
        append(
            computation,
            work=replace(
                work,
                hbm_bytes=work.hbm_bytes - sum(item.work.byte_count for item in reads),
                nominal_duration_ps=work.nominal_duration_ps - read_ps,
            ),
        )
    graph = replace(
        serial, operations=tuple(operations), completion_operation_ids=tail
    )
    validate_execution_graph(graph)
    return graph


_Accesses = tuple[list[ExecutionOperation], list[ExecutionOperation]]


def _by_layer(
    observations: ExecutionObservations, config: SerialStepLowererConfig
) -> tuple[list[ExecutionOperation], list[_Accesses]]:
    """Split the observations into the block pool's part and the accesses of each layer."""

    if observations.completion_operation_ids:
        raise ValueError(
            "a step with a KV service ends with its last layer; its observations cannot name "
            "other completion operations"
        )
    rank = config.tp_ranks[0]
    lifecycle: list[ExecutionOperation] = []
    layers: list[_Accesses] = [([], []) for _ in range(config.dims.num_layers)]
    last = (-1, False)
    for operation in observations.operations:
        name = operation.operation_id
        work = operation.work
        if not isinstance(work, KvCacheWork):
            raise TypeError(
                f"{name!r} is no KV operation; a step with a KV service is observed by its KV "
                "operations alone"
            )
        if operation.rank != rank:
            raise ValueError(f"{name!r} belongs to rank {operation.rank}, not to {rank}")
        if operation.depends_on or operation.participant_local_depends_on:
            raise ValueError(f"{name!r} already has dependencies; the lowerer sets them")
        reads = work.action is KvCacheAction.READ
        if work.layer is None:
            here = (-1, False)
            lifecycle.append(operation)
        else:
            if not 0 <= work.layer < len(layers):
                raise ValueError(
                    f"{name!r} names layer {work.layer} of a model with {len(layers)} layers"
                )
            if not reads and work.action is not KvCacheAction.WRITE:
                raise ValueError(
                    f"{name!r} is a {work.action.value} of one layer; a layer only reads and "
                    "writes"
                )
            here = (work.layer, reads)
            layers[work.layer][reads].append(operation)
        if here < last:
            raise ValueError(
                f"{name!r} comes too late; the order is the block pool, then for each layer "
                "its writes and its reads"
            )
        last = here
    return lifecycle, layers


def _require_whole_step(
    record: StepRecord, config: SerialStepLowererConfig, layers: Sequence[_Accesses]
) -> None:
    """Check that every layer writes the new tokens and reads the whole context.

    Only then are the reads the bytes that the step's kernel counts.
    """

    token_bytes = layer_token_kv_bytes(config.dims)
    new_tokens = {item.request_id: item.num_new_tokens for item in record.scheduled}
    context = {item.request_id: item.context_length for item in record.scheduled}
    for layer, accesses in enumerate(layers):
        for action, operations, expected in zip(
            ("writes", "reads"), accesses, (new_tokens, context), strict=True
        ):
            tokens: Counter[str | None] = Counter()
            for operation in operations:
                work = operation.work
                if work.token_start is None or work.token_end is None:
                    raise ValueError(f"{operation.operation_id!r} has no token interval")
                count = work.token_end - work.token_start
                if work.byte_count != count * token_bytes:
                    raise ValueError(
                        f"{operation.operation_id!r} moves {work.byte_count} bytes for {count} "
                        f"tokens of {token_bytes} bytes each"
                    )
                tokens[work.request_id] += count
            if tokens != Counter(expected):
                raise ValueError(
                    f"layer {layer} {action} {dict(tokens)} tokens, but the step has {expected}"
                )
    kernel = step_kernel(config.dims, record, num_sampled=0)
    (family,) = (item for item in kernel.family_kernels if item.name == "kv_read")
    observed = sum(item.work.byte_count for _, reads in layers for item in reads)
    if observed != family.bytes_moved:
        raise ValueError(
            f"the layers read {observed} bytes, but the step's kernel counts "
            f"{family.bytes_moved:.0f}"
        )


__all__ = ["layer_token_kv_bytes", "require_layer_kv_runtime", "serve_layer_kv"]
