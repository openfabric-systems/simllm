"""The KV reads and writes of single layers: the ledger, the lowered step and its time."""

from __future__ import annotations

from dataclasses import replace

import pytest

from simllm.backends import (
    DeviceRuntimeStepSink,
    ObservedStepLowerer,
    SerialStepLowerer,
    SerialStepLowererConfig,
)
from simllm.compute import GPU_ENVELOPES, GpuSpec, ModelDims, RooflineProvider
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    ComputeWork,
    ExecutionObservations,
    ExecutionOperation,
    KvCacheAction,
    KvCacheWork,
    KvLifecycleLedger,
    KvPoolSpec,
    KvStatistics,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
)
from simllm.core.runtime import serialization_ps

DIMS = ModelDims(
    num_layers=3,
    hidden_size=64,
    intermediate_size=128,
    num_heads=4,
    num_kv_heads=2,
    head_size=16,
    vocab_size=256,
    dtype_bytes=2,
)
BLOCK_TOKENS = 4
#: 2 for keys and values, 2 heads of 16 elements of 2 bytes
TOKEN_BYTES = 128
#: a memory slow enough that no computation is shorter than its reads
GPU = GpuSpec(name="slow", peak_flops=1e12, mem_bandwidth=1e11)
RATE_BPS = 560_000_000_000


def pool_spec(**changes) -> KvPoolSpec:
    fields = {
        "pool_id": "pool",
        "block_bytes": BLOCK_TOKENS * TOKEN_BYTES * DIMS.num_layers,
        "block_tokens": BLOCK_TOKENS,
        "capacity_blocks": 16,
        "num_layers": DIMS.num_layers,
    }
    return KvPoolSpec(**(fields | changes))


def config(**changes) -> SerialStepLowererConfig:
    fields = {
        "dims": DIMS,
        "tp_ranks": (0,),
        "provider": RooflineProvider(efficiency=0.7),
        "gpu": GPU,
        "kv_service_rate_bps": RATE_BPS,
    }
    return SerialStepLowererConfig(**(fields | changes))


def runtime(*, profile=None, **changes) -> CoarseDeviceRuntime:
    fields = {"kv_pools": (pool_spec(),)}
    return CoarseDeviceRuntime(
        CoarseDeviceProfile(**({"hbm_rate_bps": RATE_BPS} | (profile or {}))),
        **(fields | changes),
    )


class Engine:
    """Blocks of a few requests, and the operations of the steps that schedule them."""

    def __init__(self) -> None:
        self.blocks: dict[str, tuple[str, ...]] = {}
        self.computed: dict[str, int] = {}
        self.next_block = 0
        self.steps = 0

    def step(self, *scheduled, shared=None, released=(), at_ps=0):
        """Schedule ``(request, new tokens)`` pairs; ``shared`` names a request's prefix."""

        index = self.steps
        self.steps += 1
        pool = []
        for name in released:
            pool.append(("release", KvCacheAction.RELEASE, name, self.blocks.pop(name), None))
        rows = []
        for name, new in scheduled:
            if name not in self.blocks:
                prefix = self.blocks[shared[name]][:2] if shared and name in shared else ()
                self.blocks[name] = prefix
                self.computed[name] = len(prefix) * BLOCK_TOKENS
                if prefix:
                    pool.append(("retain", KvCacheAction.RETAIN, name, prefix, None))
            start = self.computed[name]
            end = start + new
            wanted = -(-end // BLOCK_TOKENS) - len(self.blocks[name])
            fresh = tuple(str(self.next_block + i) for i in range(wanted))
            self.next_block += wanted
            if fresh:
                pool.append(("allocate", KvCacheAction.ALLOCATE, name, fresh, None))
            self.blocks[name] += fresh
            pool.append(("commit", KvCacheAction.WRITE, name, self.blocks[name], (start, end)))
            self.computed[name] = end
            rows.append((name, start, end))
        operations = [
            ExecutionOperation(
                operation_id=f"pool-{index}-{number}-{suffix}",
                rank=0,
                logical_queue="cuda:0:kv",
                work=KvCacheWork(
                    action=action,
                    pool_id="pool",
                    request_id=name,
                    block_ids=blocks,
                    token_start=None if span is None else span[0],
                    token_end=None if span is None else span[1],
                ),
            )
            for number, (suffix, action, name, blocks, span) in enumerate(pool)
        ]
        for layer in range(DIMS.num_layers):
            for action in (KvCacheAction.WRITE, KvCacheAction.READ):
                for name, computed, end in rows:
                    start = computed if action is KvCacheAction.WRITE else 0
                    operations.append(
                        ExecutionOperation(
                            operation_id=f"step-{index}:layer-{layer}:{action.value}:{name}",
                            rank=0,
                            logical_queue="cuda:0:kv",
                            work=KvCacheWork(
                                action=action,
                                pool_id="pool",
                                request_id=name,
                                block_ids=self.blocks[name][
                                    start // BLOCK_TOKENS : -(-end // BLOCK_TOKENS)
                                ],
                                token_start=start,
                                token_end=end,
                                layer=layer,
                                byte_count=(end - start) * TOKEN_BYTES,
                            ),
                        )
                    )
        record = StepRecord(
            index,
            at_ps,
            [
                ScheduledRequest(
                    name,
                    RequestPhase.DECODE if start and end - start == 1 else RequestPhase.PREFILL,
                    end - start,
                    context_length=end,
                )
                for name, start, end in rows
            ],
        )
        return record, ExecutionObservations(operations=tuple(operations))


def works(observations) -> list[tuple[str, KvCacheWork]]:
    return [(item.operation_id, item.work) for item in observations.operations]


def two_requests():
    """One step that shares two blocks between requests while they are written."""

    return Engine().step(("first", 10), ("second", 3), shared={"second": "first"})


# The ledger


def test_every_layer_moves_its_own_bytes_and_the_sum_is_the_pool():
    ledger = KvLifecycleLedger((pool_spec(),))
    _, observations = two_requests()
    demands = ledger.consume(works(observations))
    pool = ledger.report(demands).pool("pool")
    assert pool.write_bytes == 13 * TOKEN_BYTES * DIMS.num_layers
    assert pool.read_bytes == (10 + 11) * TOKEN_BYTES * DIMS.num_layers
    assert (pool.live_blocks, pool.reclaimable_blocks) == (4, 0)
    for layer in range(DIMS.num_layers):
        moved = [
            work.byte_count
            for _, work in works(observations)
            if work.layer == layer and work.action is KvCacheAction.READ
        ]
        assert sum(moved) * DIMS.num_layers == pool.read_bytes


class Step:
    """The operations of a lowered step, which a test changes in one place."""

    def __init__(self, graph) -> None:
        self.graph = graph
        self.operations = list(graph.operations)

    def index(self, action, layer, request) -> int:
        (index,) = (
            i
            for i, item in enumerate(self.operations)
            if isinstance(item.work, KvCacheWork)
            and (item.work.action, item.work.layer, item.work.request_id)
            == (action, layer, request)
        )
        return index

    def change(self, action, layer, request, /, **changes) -> None:
        index = self.index(action, layer, request)
        item = self.operations[index]
        self.operations[index] = replace(item, work=replace(item.work, **changes))

    def drop(self, action, layer, request) -> None:
        self.operations.pop(self.index(action, layer, request))

    def repeat(self, action, layer, request) -> None:
        index = self.index(action, layer, request)
        item = self.operations[index]
        self.operations.insert(index + 1, replace(item, operation_id="again"))

    def move(self, action, layer, request, *, before) -> None:
        item = self.operations.pop(self.index(action, layer, request))
        self.operations.insert(self.index(*before), item)

    def result(self):
        """Return the changed graph; the queues alone keep its order."""

        return replace(
            self.graph,
            operations=tuple(
                replace(item, participant_local_depends_on=()) for item in self.operations
            ),
            completion_operation_ids=(),
        )


READ, WRITE = KvCacheAction.READ, KvCacheAction.WRITE

#: Blocks 0 and 1 belong to request "zero", 2 to 4 to "first", and 2, 3 and 5 to "second".
MUTATIONS = {
    "a read names a block of another request": (
        lambda step: step.change(READ, 1, "second", block_ids=("2", "3", "4")),
        "names other blocks",
    ),
    "a read names two blocks in the wrong order": (
        lambda step: step.change(READ, 1, "first", block_ids=("3", "2", "4")),
        "names other blocks",
    ),
    "a layer does not write": (
        lambda step: step.drop(WRITE, 2, "second"),
        "has not written yet",
    ),
    "a layer writes twice": (
        lambda step: step.repeat(WRITE, 0, "first"),
        "from token 0, but its next one is 10",
    ),
    "a write starts one token late": (
        lambda step: step.change(
            WRITE, 0, "first", token_start=1, byte_count=9 * TOKEN_BYTES
        ),
        "from token 1, but its next one is 0",
    ),
    "a layer reads before it writes": (
        lambda step: step.move(READ, 1, "second", before=(WRITE, 1, "first")),
        "has not written yet",
    ),
    "a read ends one token early": (
        lambda step: step.change(READ, 0, "first", token_end=9),
        "read of 9 tokens must move",
    ),
    "a read has one byte more": (
        lambda step: step.change(READ, 0, "first", byte_count=10 * TOKEN_BYTES + 1),
        "read of 10 tokens must move",
    ),
    "a layer that does not exist": (
        lambda step: step.change(READ, 2, "first", layer=3),
        "the pool has 3 layers",
    ),
    "a read goes past the last written token": (
        lambda step: step.change(
            READ, 0, "first", token_end=11, byte_count=11 * TOKEN_BYTES
        ),
        "but the request has only 10",
    ),
    "an allocation is missing": (
        lambda step: step.drop(KvCacheAction.ALLOCATE, None, "second"),
        "names block '5', which request 'second' does not hold",
    ),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_a_changed_step_is_refused_and_the_ledger_stays(name):
    change, message = MUTATIONS[name]
    engine, lowerer = Engine(), ObservedStepLowerer(config())
    device = runtime()
    device.execute(lowerer.lower(*engine.step(("zero", 5))))
    before = device.kv_ledger.report()
    whole = lowerer.lower(
        *engine.step(("first", 10), ("second", 3), shared={"second": "first"})
    )
    step = Step(whole)
    change(step)
    with pytest.raises(ValueError, match=message):
        device.execute(step.result())
    assert device.kv_ledger.report() == before
    # the ledger still takes the step as it was
    device.execute(whole)
    assert device.kv_ledger.report().pool("pool").live_blocks == 6


def test_new_tokens_stay_closed_until_every_layer_wrote_them():
    ledger = KvLifecycleLedger((pool_spec(),))
    # leave out the last write and the two reads after it
    rows = works(two_requests()[1])[:-3]
    with pytest.raises(ValueError, match="not every layer wrote"):
        ledger.clone().consume(rows)
    copy = ledger.clone()
    for name, work in rows:
        copy.observe(work, operation_id=name)
    with pytest.raises(ValueError, match="releases blocks while its layers still write"):
        copy.observe(
            KvCacheWork(
                action=KvCacheAction.RELEASE,
                pool_id="pool",
                request_id="second",
                block_ids=("0", "1", "3"),
            ),
            operation_id="release",
        )


def test_a_copy_of_the_ledger_has_its_own_layers():
    ledger = KvLifecycleLedger((pool_spec(),))
    rows = works(two_requests()[1])
    split = len(rows) - 6
    assert (rows[split][1].layer, rows[split][1].action) == (1, READ)
    for name, work in rows[:split]:
        ledger.observe(work, operation_id=name)
    copy = ledger.clone()
    for name, work in rows[split:]:
        copy.observe(work, operation_id=name)
    with pytest.raises(ValueError, match="has not written"):
        ledger.observe(rows[-1][1], operation_id="too early")
    for name, work in rows[split:]:
        ledger.observe(work, operation_id=name)
    assert ledger.report() == copy.report()


def test_a_pool_with_layers_takes_bytes_only_from_layers():
    ledger = KvLifecycleLedger((pool_spec(),))
    allocate = KvCacheWork(
        action=KvCacheAction.ALLOCATE, pool_id="pool", request_id="a", block_ids=("0", "1")
    )
    ledger.observe(allocate, operation_id="allocate")
    whole = KvCacheWork(
        action=WRITE,
        pool_id="pool",
        request_id="a",
        block_ids=("0", "1"),
        token_start=0,
        token_end=5,
    )
    for work, message in (
        (replace(whole, byte_count=5 * TOKEN_BYTES * DIMS.num_layers), "names no layer"),
        (replace(whole, action=READ), "names no layer"),
        (replace(whole, token_start=None, token_end=None), "needs their token interval"),
        (replace(whole, token_start=1), "its blocks hold 0 tokens"),
        (replace(whole, token_end=4), "holds 2 blocks for 4 tokens"),
        (replace(whole, layer=0), "needs its token interval and its bytes"),
        (replace(whole, layer=0, byte_count=5 * TOKEN_BYTES), "no new tokens left"),
    ):
        with pytest.raises(ValueError, match=message):
            ledger.clone().observe(work, operation_id="wrong")


def test_the_geometry_of_layers_must_divide_a_token():
    assert pool_spec().bytes_per_token_and_layer == TOKEN_BYTES
    with pytest.raises(ValueError, match="divide evenly into num_layers"):
        pool_spec(num_layers=5)
    with pytest.raises(ValueError, match="does not declare its layers"):
        _ = pool_spec(num_layers=None).bytes_per_token_and_layer


def test_without_declared_layers_a_layer_is_only_a_label():
    rows = [
        (name, replace(work, byte_count=work.byte_count * DIMS.num_layers, layer=work.layer))
        for name, work in works(Engine().step(("a", 8))[1])
        if work.layer in (None, 0) and not (work.layer is None and work.action is WRITE)
    ]
    ledger = KvLifecycleLedger((pool_spec(num_layers=None),))
    ledger.consume(rows)
    pool = ledger.report().pool("pool")
    assert pool.write_bytes == pool.read_bytes == 8 * TOKEN_BYTES * DIMS.num_layers


# The lowered step


def layers_of(graph):
    """Group a graph by layer: pool operations under None, and (writes, reads, computation)."""

    groups = {}
    for item in graph.operations:
        if isinstance(item.work, ComputeWork):
            groups[item.correlation.layer][2].append(item)
        elif item.work.layer is None:
            groups.setdefault(None, []).append(item)
        else:
            group = groups.setdefault(item.work.layer, ([], [], []))
            group[item.work.action is READ].append(item)
    return groups


@pytest.mark.parametrize("gpu", ["slow", "a100"])
@pytest.mark.parametrize("scheduled", [(("a", 9),), (("a", 40), ("b", 7), ("c", 1))])
def test_reads_leave_the_kernels_and_the_time_stays(gpu, scheduled):
    gpu = GPU if gpu == "slow" else GPU_ENVELOPES[gpu]
    rate_bps = round(0.7 * gpu.mem_bandwidth * 8)
    settings = config(gpu=gpu, kv_service_rate_bps=rate_bps)
    record, observations = Engine().step(*scheduled)
    today = SerialStepLowerer(replace(settings, kv_service_rate_bps=None)).lower(record)
    graph = ObservedStepLowerer(settings).lower(record, observations)
    groups = layers_of(graph)
    assert len(groups) == DIMS.num_layers + 1
    for before, layer in zip(today.operations, range(DIMS.num_layers), strict=True):
        writes, reads, (after,) = groups[layer]
        assert [item.work.request_id for item in writes] == [name for name, _ in scheduled]
        assert [item.work.request_id for item in reads] == [name for name, _ in scheduled]
        read_ps = sum(serialization_ps(item.work.byte_count, rate_bps) for item in reads)
        read_bytes = sum(item.work.byte_count for item in reads)
        assert after.work.nominal_duration_ps + read_ps == before.work.nominal_duration_ps
        assert after.work.hbm_bytes + read_bytes == before.work.hbm_bytes
        assert after.operation_id == before.operation_id
        assert (after.work.flops, after.work.config) == (before.work.flops, before.work.config)
    # each operation waits for the one before it, and the last layer ends the step
    names = [item.operation_id for item in graph.operations]
    assert [item.participant_local_depends_on for item in graph.operations] == [
        (),
        *((name,) for name in names[:-1]),
    ]
    assert graph.completion_operation_ids == today.completion_operation_ids == (names[-1],)


def test_a_step_without_tokens_has_only_the_block_pool():
    engine = Engine()
    engine.step(("a", 3))
    record, observations = engine.step(released=("a",))
    graph = ObservedStepLowerer(config()).lower(record, observations)
    assert [item.operation_id for item in graph.operations] == ["pool-1-0-release"]
    empty = ObservedStepLowerer(config()).lower(record, ExecutionObservations())
    assert empty.operations == () and empty.completion_operation_ids == ()
    with pytest.raises(ValueError, match="without new tokens"):
        ObservedStepLowerer(config()).lower(record, Engine().step(("a", 3))[1])


def _observed(change):
    def build():
        record, observations = two_requests()
        operations = list(observations.operations)
        change(operations)
        return record, replace(observations, operations=tuple(operations))

    return build


def _edit(index, **changes):
    def change(operations):
        work = {k: v for k, v in changes.items() if hasattr(operations[index].work, k)}
        outer = {k: v for k, v in changes.items() if k not in work}
        item = operations[index]
        operations[index] = replace(item, work=replace(item.work, **work), **outer)

    return change


#: index of the first access of layer 0 in ``two_requests``
FIRST = 5


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [
        (lambda: (two_requests()[0], None), ValueError, "every step needs its observed KV"),
        (
            _observed(
                lambda ops: ops.append(replace(ops[0], operation_id="x", work=ComputeWork("k")))
            ),
            TypeError,
            "is no KV operation",
        ),
        (_observed(_edit(0, rank=1)), ValueError, "belongs to rank 1"),
        (
            _observed(_edit(1, depends_on=("pool-0-0-allocate",))),
            ValueError,
            "already has dependencies",
        ),
        (_observed(_edit(-1, layer=3)), ValueError, "names layer 3"),
        (
            _observed(_edit(-1, action=KvCacheAction.TRANSFER)),
            ValueError,
            "a layer only reads and writes",
        ),
        (
            _observed(lambda ops: ops.insert(0, ops.pop(FIRST))),
            ValueError,
            "comes too late",
        ),
        (_observed(lambda ops: ops.pop(FIRST)), ValueError, "layer 0 writes"),
        (_observed(lambda ops: ops.pop()), ValueError, "layer 2 reads"),
        (_observed(_edit(-1, token_start=None)), ValueError, "no token interval"),
        (_observed(_edit(-1, byte_count=1)), ValueError, "moves 1 bytes for 11 tokens"),
        (
            lambda: (
                two_requests()[0],
                replace(two_requests()[1], completion_operation_ids=("pool-0-0-allocate",)),
            ),
            ValueError,
            "ends with its last layer",
        ),
    ],
)
def test_the_lowerer_refuses_what_it_cannot_place(build, error, message):
    record, observations = build()
    with pytest.raises(error, match=message):
        ObservedStepLowerer(config()).lower(record, observations)


def test_a_lowerer_without_the_rate_refuses_observed_kv():
    settings = config(kv_service_rate_bps=None)
    with pytest.raises(ValueError, match="need kv_service_rate_bps"):
        ObservedStepLowerer(settings).lower(*two_requests())


def test_reads_longer_than_their_computation_are_refused():
    settings = config(kv_service_rate_bps=RATE_BPS // 1000)
    with pytest.raises(ValueError, match="the KV reads of layer 0 take"):
        ObservedStepLowerer(settings).lower(*two_requests())


def test_the_rate_needs_one_rank_and_one_computation_a_layer():
    for changes, message in (
        ({"kv_service_rate_bps": 0}, "positive integer"),
        ({"kv_service_rate_bps": 1.5}, "positive integer"),
        ({"tp_ranks": (0, 1)}, "one rank"),
        ({"ep_ranks": (0,)}, "one rank"),
        ({"moe_layer_split": lambda record, timing: None}, "have several"),
    ):
        with pytest.raises(ValueError, match=message):
            config(**changes)
    with pytest.raises(ValueError, match="no timing of its own"):
        SerialStepLowerer(config()).lower_with_timing(two_requests()[0])


# The step sink


def test_a_step_gets_longer_by_its_writes_alone():
    plain = DeviceRuntimeStepSink(config(kv_service_rate_bps=None), emit_bottleneck_report=True)
    served = DeviceRuntimeStepSink(config(), runtime=runtime(), emit_bottleneck_report=True)
    clocks = [VirtualClock(), VirtualClock()]
    plain.bind_clock(clocks[0])
    served.bind_clock(clocks[1])
    assert plain.kv_pool is None and served.kv_pool == pool_spec()
    with pytest.raises(RuntimeError, match="serves no KV pool"):
        plain.kv_blocks()
    engine = Engine()
    blocks = []
    for scheduled, options in (
        ((("a", 12), ("b", 3)), {"shared": {"b": "a"}}),
        ((("a", 1), ("b", 1)), {}),
        ((("b", 1),), {"released": ("a",)}),
    ):
        record, observations = engine.step(*scheduled, at_ps=clocks[1].now_ps, **options)
        result = served(record, observations)
        without = plain(replace(record, virtual_time_ps=clocks[0].now_ps), None)
        new = [tokens for _, tokens in scheduled]
        write_ps = DIMS.num_layers * sum(
            serialization_ps(tokens * TOKEN_BYTES, RATE_BPS) for tokens in new
        )
        assert result.step_latency_ps == without.step_latency_ps + write_ps
        read_ps = DIMS.num_layers * sum(
            serialization_ps(item.context_length * TOKEN_BYTES, RATE_BPS)
            for item in record.scheduled
        )
        for ours, theirs in zip(result.request_metrics, without.request_metrics, strict=True):
            assert ours.attribution.kv_ps == read_ps + write_ps
            assert ours.attribution.kernel_ps == theirs.attribution.kernel_ps - read_ps
            assert replace(ours.attribution, kv_ps=0, kernel_ps=0) == replace(
                theirs.attribution, kv_ps=0, kernel_ps=0
            )
        blocks.append(served.kv_blocks())
    # "a" leaves two blocks to "b", one full block to the cache and drops its last one
    assert blocks == [(4, 0), (5, 0), (4, 1)]
    record, observations = engine.step(released=("b",), at_ps=clocks[1].now_ps)
    assert served(record, observations).step_latency_ps == 0
    assert served.kv_blocks() == (0, 4)
    first = served.bottleneck_reports[0].step
    shares = {item.class_name: item.span_ps for item in first.classes}
    assert shares.pop("kv") > 0 and sum(shares.values()) > 0


def test_statistics_follow_the_pool_of_the_sink_and_change_nothing():
    statistics = KvStatistics(pool_spec())
    plain = DeviceRuntimeStepSink(config(), runtime=runtime())
    watched = DeviceRuntimeStepSink(config(), runtime=runtime(), kv_statistics=statistics)
    assert plain.kv_statistics is None and watched.kv_statistics is statistics
    clocks = [VirtualClock(), VirtualClock()]
    for sink, clock in zip((plain, watched), clocks, strict=True):
        sink.bind_clock(clock)
    engine = Engine()
    metrics, live_block_ps, live_token_ps = {}, 0, 0
    for scheduled, options in (
        ((("a", 12), ("b", 3)), {"shared": {"b": "a"}}),
        ((("a", 1), ("b", 1)), {}),
        ((("b", 1),), {"released": ("a",)}),
    ):
        record, observations = engine.step(*scheduled, at_ps=clocks[0].now_ps, **options)
        result = watched(record, observations)
        assert result == plain(record, observations)
        metrics |= {(item.request_id, item.token_index): item for item in result.request_metrics}
        pool = watched.runtime.last_kv_report.pool("pool")
        live_block_ps += pool.live_blocks * result.step_latency_ps
        live_token_ps += pool.live_tokens * result.step_latency_ps
    assert repr(watched.runtime.last_report) == repr(plain.runtime.last_report)
    assert watched.runtime.last_kv_report == plain.runtime.last_kv_report
    told = statistics.report()
    assert (told.started_at_ps, told.ended_at_ps) == (0, clocks[1].now_ps)
    assert (told.live_block_ps, told.live_token_ps) == (live_block_ps, live_token_ps)
    assert (told.peak_live_blocks, told.written_tokens, told.found_tokens) == (5, 18, 0)
    assert {row.request_id: row.ttft_ps for row in told.requests} == {
        name: metrics[name, 1].ttft_ps for name in ("a", "b")
    }
    assert {row.request_id: row.tpot_ps for row in told.requests} == {
        "a": metrics["a", 2].tpot_ps, "b": metrics["b", 3].tpot_ps
    }
    assert told.inter_token_ps.count == 3


def test_a_preempted_request_that_its_client_cancels_no_longer_waits():
    statistics = KvStatistics(pool_spec())
    sink = DeviceRuntimeStepSink(config(), runtime=runtime(), kv_statistics=statistics)
    clock = VirtualClock()
    sink.bind_clock(clock)
    engine = Engine()
    sink(*engine.step(("a", 12), ("b", 3)))
    record, observations = engine.step(("b", 1), released=("a",), at_ps=clock.now_ps)
    release, *others = observations.operations
    lost = replace(
        release,
        operation_id="lost",
        work=KvCacheWork(
            KvCacheAction.RECOMPUTE, "pool", request_id="a", token_start=0, token_end=12
        ),
    )
    waited_ps = sink(record, ExecutionObservations((release, lost, *others))).step_latency_ps
    clock.advance_to(clock.now_ps + 10**6)
    record, observations = engine.step(("b", 1), at_ps=clock.now_ps)
    sink(replace(record, finished_request_ids=["a"]), observations)
    (row,) = (row for row in statistics.report().requests if row.request_id == "a")
    assert (row.preemptions, row.lost_tokens) == (1, 12)
    assert row.preempted_wait_ps == waited_ps > 0


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"config": {"kv_service_rate_bps": None}}, ValueError, "only a sink with kv_service_rate"),
        ({"spec": {"capacity_blocks": 15}}, ValueError, "capacity_blocks=15"),
        ({"spec": {"pool_id": "other"}}, ValueError, "pool_id='other'"),
        ({"statistics": "all"}, TypeError, "must be a KvStatistics or None"),
    ],
)
def test_statistics_belong_to_the_pool_of_the_sink(changes, error, message):
    statistics = changes.get("statistics", KvStatistics(pool_spec(**changes.get("spec", {}))))
    with pytest.raises(error, match=message):
        DeviceRuntimeStepSink(
            config(**changes.get("config", {})), runtime=runtime(), kv_statistics=statistics
        )


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: runtime(profile={"hbm_rate_bps": RATE_BPS + 1}), "serves KV bytes at"),
        (lambda: runtime(profile={"launch_service_ps": 1}), "launch_service_ps"),
        (lambda: runtime(profile={"completion_delivery_ps": 1}), "completion_delivery_ps"),
        (lambda: runtime(kv_pools=None), "exactly one KV pool, not 0"),
        (
            lambda: runtime(kv_pools=(pool_spec(), pool_spec(pool_id="other"))),
            "exactly one KV pool, not 2",
        ),
        (lambda: runtime(kv_pools=(pool_spec(num_layers=None),)), "must declare num_layers=3"),
        (
            lambda: runtime(kv_pools=(pool_spec(num_layers=2, block_bytes=3072),)),
            "must declare num_layers=3",
        ),
        (
            lambda: runtime(kv_pools=(pool_spec(block_bytes=3072),)),
            "256 bytes per token and layer",
        ),
    ],
)
def test_the_sink_needs_a_runtime_that_charges_what_was_taken_out(build, message):
    with pytest.raises(ValueError, match=message):
        DeviceRuntimeStepSink(config(), runtime=build())


def test_the_sink_refuses_device_models_of_whole_kernels():
    with pytest.raises(ValueError, match="describe whole kernels"):
        DeviceRuntimeStepSink(config(), runtime=runtime(), provenance_binder=lambda graph: None)
    device = runtime()
    device.kernel_services[0] = object()
    with pytest.raises(ValueError, match="device services or launches"):
        DeviceRuntimeStepSink(config(), runtime=device)
