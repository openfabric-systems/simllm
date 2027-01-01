"""The KV reads and writes of every vLLM layer, from the engine to the runtime.

``tests/fixtures/vllm/layer_kv_small_pool.json`` is a run of the real engine in a pool of
eight blocks. Three requests share a prefix in one step, are cut into chunks, preempt each
other and evict a cached block. The tests play it again without vLLM.
"""

from __future__ import annotations

import hashlib
import json
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from simllm.adapters.layer_kv import KvRow, observe_layers
from simllm.adapters.vllm import (
    SimExecutor,
    SimExecutorConfig,
    SimWorker,
    configure,
    oracle,
    reset_configuration,
)
from simllm.adapters.vllm import executor as executor_module
from simllm.adapters.vllm.kv_bridge import (
    VllmKvGeometry,
    VllmKvStream,
    normalize_vllm_kv_events,
)
from simllm.adapters.vllm.layer_kv import LayerKvObserver, require_observable_engine
from simllm.adapters.vllm.oracle import follow_oracle_rows
from simllm.backends import DeviceRuntimeStepSink, SerialStepLowererConfig
from simllm.compute import GPU_ENVELOPES, ModelDims
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    KvCacheWork,
    KvPoolSpec,
    KvStatistics,
    KvTail,
)

RECORDING = json.loads(
    (Path(__file__).parent / "fixtures/vllm/layer_kv_small_pool.json").read_text(encoding="utf-8")
)
ROWS = RECORDING["rows"]
CELL, PREDICTED = RECORDING["cell"], RECORDING["predicted"]
BLOCK_TOKENS, NUM_BLOCKS = CELL["engine"]["block_tokens"], CELL["engine"]["num_blocks"]
LAYERS, KV_HEADS, HEAD_SIZE = (CELL["shape"][name] for name in ("layers", "kv_heads", "head_size"))
TOKEN_BYTES = 2 * KV_HEADS * HEAD_SIZE * 2
RATE_BPS = CELL["rate_bps"]
GEOMETRY = VllmKvGeometry(
    pool_id="pool",
    block_tokens=BLOCK_TOKENS,
    capacity_blocks=NUM_BLOCKS,
    num_layers=LAYERS,
    num_kv_heads=KV_HEADS,
    head_size=HEAD_SIZE,
    dtype="bfloat16",
    dtype_bytes=2,
)
DIMS = ModelDims(
    num_layers=LAYERS,
    hidden_size=256,
    intermediate_size=1024,
    num_heads=2,
    num_kv_heads=KV_HEADS,
    head_size=HEAD_SIZE,
    vocab_size=8192,
)


def digest(rows) -> str:
    lines = (json.dumps(list(row), separators=(",", ":")) + "\n" for row in rows)
    return hashlib.sha256("".join(lines).encode()).hexdigest()


# The engine's side: a configuration, a cache, and scheduler outputs with vLLM's names


def vllm_config(**parallel):
    model = SimpleNamespace(
        runner_type="generate",
        dtype=SimpleNamespace(itemsize=2),
        hf_text_config=SimpleNamespace(intermediate_size=DIMS.intermediate_size),
        max_model_len=CELL["engine"]["max_model_len"],
        get_hidden_size=lambda: DIMS.hidden_size,
        get_num_layers=lambda parallel_config: LAYERS,
        get_num_attention_heads=lambda parallel_config: DIMS.num_heads,
        get_num_kv_heads=lambda parallel_config: KV_HEADS,
        get_head_size=lambda: HEAD_SIZE,
        get_vocab_size=lambda: DIMS.vocab_size,
        get_total_num_hidden_layers=lambda: LAYERS,
    )
    return SimpleNamespace(
        model_config=model,
        cache_config=SimpleNamespace(
            block_size=BLOCK_TOKENS, cache_dtype="auto", num_gpu_blocks=None
        ),
        parallel_config=SimpleNamespace(
            **{
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "world_size": 1,
                "rank": 0,
                "enable_fault_tolerance": False,
            }
            | parallel
        ),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        device_config=SimpleNamespace(device="cuda"),
        kv_transfer_config=None,
        speculative_config=None,
        lora_config=None,
        load_config=None,
        observability_config=None,
        compilation_config=SimpleNamespace(ir_enable_torch_wrap=True),
        kernel_config=SimpleNamespace(ir_op_priority=SimpleNamespace(set_default=lambda: None)),
        profiler_config=SimpleNamespace(profiler=None),
        quant_config=None,
        use_v2_model_runner=False,
    )


def cache_config(*, groups=1, layers=LAYERS, block_tokens=BLOCK_TOKENS, token_bytes=TOKEN_BYTES):
    spec = SimpleNamespace(
        block_size=block_tokens,
        num_kv_heads=KV_HEADS,
        head_size=HEAD_SIZE,
        dtype="torch.bfloat16",
        page_size_bytes=block_tokens * token_bytes,
    )
    names = [f"model.layers.{index}.self_attn.attn" for index in range(layers)]
    return SimpleNamespace(
        num_blocks=NUM_BLOCKS,
        kv_cache_groups=[SimpleNamespace(layer_names=names, kv_cache_spec=spec)] * groups,
    )


def scheduler_output(recorded):
    """Return a recorded output with the types that vLLM's scheduler gives it."""

    cached = recorded["scheduled_cached_reqs"]
    return SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(**item) for item in recorded["scheduled_new_reqs"]],
        scheduled_cached_reqs=SimpleNamespace(
            **cached | {"resumed_req_ids": set(cached["resumed_req_ids"])}
        ),
        num_scheduled_tokens=recorded["num_scheduled_tokens"],
        finished_req_ids=set(recorded["finished_req_ids"]),
        preempted_req_ids=set(recorded["preempted_req_ids"]),
        scheduled_spec_decode_tokens={},
        kv_cache_block_copies=None,
        new_block_ids_to_zero=None,
    )


# The simulator's side: an active observer and a step sink with a pool


@pytest.fixture
def observer(monkeypatch, tmp_path):
    """An observer at level v3 whose hooks count as installed; its file is returned."""

    log = tmp_path / "oracle.jsonl"
    for name, value in {
        oracle.ORACLE_ENABLE_ENV: "1",
        oracle.ORACLE_KV_DETAIL_ENV: "v3",
        oracle.ORACLE_LOG_ENV: str(log),
        oracle.ORACLE_SCOPE_ENV: "kv",
        "SIMLLM_VLLM_WORKER_MODE": "skeleton",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(oracle, "_hooks_registered", True)
    monkeypatch.setattr(oracle, "_registered_kv_detail", "v3")
    monkeypatch.setattr(oracle, "_rows_written", 0)  # operations are named after their row
    reset_configuration()
    yield log
    reset_configuration()


def emit(row) -> None:
    oracle._emit(row["kind"], **{k: v for k, v in row.items() if k not in ("kind", "schema")})


def step_sink(*, statistics=False, **pool):
    spec = KvPoolSpec(
        **{
            "pool_id": "pool",
            "block_bytes": BLOCK_TOKENS * TOKEN_BYTES * LAYERS,
            "block_tokens": BLOCK_TOKENS,
            "capacity_blocks": NUM_BLOCKS - 1,
            "num_layers": LAYERS,
        }
        | pool
    )
    return DeviceRuntimeStepSink(
        SerialStepLowererConfig(
            dims=DIMS, gpu=GPU_ENVELOPES[CELL["gpu"]], tp_ranks=(0,), kv_service_rate_bps=RATE_BPS
        ),
        runtime=CoarseDeviceRuntime(
            CoarseDeviceProfile(hbm_rate_bps=RATE_BPS), kv_pools=(spec,)
        ),
        kv_statistics=KvStatistics(spec) if statistics else None,
    )


def worker_for(sink, kv_service, config=None):
    reset_configuration()
    configure(step_sink=sink)
    worker = SimWorker(
        vllm_config() if config is None else config,
        local_rank=0,
        rank=0,
        distributed_init_method="tcp://127.0.0.1:1",
        is_driver_worker=True,
        _simllm_config=SimExecutorConfig(
            gpu=CELL["gpu"], token_id=7, emit_sampled_request_ids=True, kv_service=kv_service
        ),
    )
    worker.init_device()
    worker.initialize_from_config(cache_config())
    return worker


def play(worker, *, rows=ROWS, outputs=RECORDING["scheduler_outputs"]):
    """Let a worker run the recorded steps while the observer writes the recorded rows."""

    outputs = iter(outputs)
    for row in rows:
        emit(row)
        if row["kind"] == "pool-step-snapshot":
            output = scheduler_output(next(outputs))
            if worker.execute_model(output) is None:
                worker.sample_tokens()


# The whole path


def test_a_recorded_engine_run_reads_and_writes_every_layer(observer):
    sink = step_sink()
    graphs = []
    execute = sink.runtime.execute
    sink.runtime.execute = lambda graph: graphs.append(graph) or execute(graph)
    worker = worker_for(sink, "per-layer")
    play(worker)

    kv = [
        (graph.step_index, item)
        for graph in graphs
        for item in graph.operations
        if isinstance(item.work, KvCacheWork)
    ]
    accesses = [
        (step, work.layer, work.action.value, work.request_id, work.token_start, work.token_end)
        + ([int(block) for block in work.block_ids],)
        for step, work in ((step, item.work) for step, item in kv)
        if work.layer is not None
    ]
    assert len(accesses) == PREDICTED["accesses"]
    assert digest(accesses) == PREDICTED["access_sha256"]
    for _, item in kv:
        if item.work.layer is not None:
            assert item.work.dtype == "bfloat16"
            assert item.correlation.layer == item.work.layer
            assert item.correlation.request_ids == (item.work.request_id,)

    # the live operations of the block pool are those of the file that is left behind
    assert [json.loads(line) for line in observer.read_text().splitlines()] == ROWS
    projected = normalize_vllm_kv_events(ROWS, GEOMETRY).operations
    assert [(item.operation_id, item.work) for _, item in kv if item.work.layer is None] == list(
        projected
    )

    pool = sink.runtime.kv_ledger.report().pool("pool")
    assert pool.write_bytes == sum(PREDICTED["write_bytes"])
    assert pool.read_bytes == sum(PREDICTED["read_bytes"])
    assert sink.kv_blocks() == (0, PREDICTED["reclaimable_blocks_at_end"])

    plain = DeviceRuntimeStepSink(replace(sink.lowerer.config, kv_service_rate_bps=None))
    today = worker_for(plain, "in-kernel")
    play(today)
    assert [
        ours.step_latency_ps - theirs.step_latency_ps
        for ours, theirs in zip(worker.step_results, today.step_results, strict=True)
    ] == [*PREDICTED["write_ps"], 0]
    after, before = (
        {row.request_id: row for result in each.step_results for row in result.request_metrics}
        for each in (worker, today)
    )
    assert {
        name: after[name].ttft_ps - before[name].ttft_ps for name in after
    } == PREDICTED["ttft_added_ps"]
    assert {
        name: str(after[name].tpot_ps - before[name].tpot_ps) for name in after
    } == PREDICTED["tpot_added_ps"]
    assert today.model_runner.layer_kv is None
    assert today.model_runner.latest_observations is None


def test_the_statistics_of_a_recorded_engine_run(observer):
    """Request "c" is preempted in the third step and finds its tokens in the cache."""

    plain, sink = step_sink(), step_sink(statistics=True)
    without = worker_for(plain, "per-layer")
    play(without)
    observer.unlink()
    worker = worker_for(sink, "per-layer")
    play(worker)
    assert worker.step_results == without.step_results
    assert sink.runtime.kv_ledger.report() == plain.runtime.kv_ledger.report()
    told = sink.kv_statistics.report()
    steps = [result.step_latency_ps for result in worker.step_results[:4]]
    live, cached = zip(*PREDICTED["pool_after_schedule"], strict=True)
    assert told.live_block_ps == sum(map(int.__mul__, live, steps))
    assert told.cached_block_ps == sum(map(int.__mul__, cached, steps))
    assert told.ended_at_ps - told.started_at_ps == sum(steps)
    assert told.written_tokens == sum(PREDICTED["new_tokens"])
    assert told.found_tokens == PREDICTED["hit_tokens"]
    assert (told.preemptions, told.lost_tokens) == (PREDICTED["preemptions"], 4)
    assert (told.rewritten_tokens, told.refound_tokens, told.missing_tokens) == (0, 4, 0)
    assert told.refusals == 0
    # "b" ends with the third step, and the fourth one evicts a block that it had allocated
    # in the second one
    assert told.evicted_blocks == PREDICTED["evicted_blocks"] == 1
    assert told.eviction_age_ps == KvTail(1, 0, 0, 0, 0)
    assert told.eviction_lifetime_ps.max == steps[1] + steps[2]
    waits = {row.request_id: (row.preempted_wait_ps, row.recompute_ps) for row in told.requests}
    assert waits == {"a": (0, 0), "b": (0, 0), "c": (steps[2], 0)}
    assert told.blocked_ps == steps[2]


def test_the_observer_tells_the_statistics_who_found_no_blocks(observer):
    """Add a request to the last pass that needs three blocks, when only two are left."""

    last = max(index for index, row in enumerate(ROWS) if row["kind"] == "reserve-outcome")
    attempt = next(row for row in ROWS if row.get("outcome") == "refused")
    asked = next(row for row in ROWS if row.get("attempt_id") == attempt["attempt_id"])
    changes = {
        "request_id": "d",
        "request_status": "WAITING",
        "allocation_epoch": ROWS[last]["allocation_epoch"],
        "attempt_id": ROWS[last]["attempt_id"] + 1,
        "correlation_id": "of-d",
    }
    counts = {"new_blocks_needed": 3, "required_blocks": 3, "num_new_tokens": 9}
    free = {"available_blocks": 2, "free_blocks_before": 2}
    snapshot = {"free_blocks_after": 2, "pool_snapshot": ROWS[last]["pool_snapshot"]}
    refused = [asked | changes | counts | free, attempt | changes | snapshot]
    assert [row["kind"] for row in refused] == ["reserve-attempt", "reserve-outcome"]
    sink = step_sink(statistics=True)
    worker = worker_for(sink, "per-layer")
    play(worker, rows=[*ROWS[: last + 1], *refused, *ROWS[last + 1 :]])
    told = sink.kv_statistics.report()
    assert told.refusals == 1
    (row,) = (row for row in told.requests if row.request_id == "d")
    assert row.refused_wait_ps == worker.step_results[3].step_latency_ps > 0
    assert row.ttft_ps is None and row.preempted_wait_ps == 0


def test_a_pass_without_a_step_leaves_its_rows_to_the_next_step(observer):
    """The scheduler may find nothing to run. There is no step record and no KV report then."""

    plain = worker_for(step_sink(), "per-layer")
    play(plain)
    first = cuts()[0]
    nothing = {name: type(value)() for name, value in RECORDING["scheduler_outputs"][0].items()}
    nothing["scheduled_cached_reqs"] = RECORDING["scheduler_outputs"][-1]["scheduled_cached_reqs"]
    later = [dict(row) for row in ROWS[first + 1 :]]
    for row in later:
        if "allocation_epoch" in row:
            row["allocation_epoch"] += 1
    observer.unlink()
    worker = worker_for(step_sink(), "per-layer")
    play(
        worker,
        rows=[*ROWS[: first + 1], ROWS[first - 1] | {"allocation_epoch": 2}, *later],
        outputs=[
            RECORDING["scheduler_outputs"][0],
            nothing,
            *RECORDING["scheduler_outputs"][1:],
        ],
    )
    assert worker.step_records == plain.step_records
    assert worker.step_results == plain.step_results


def test_a_layer_reads_no_block_without_tokens():
    """An engine may give a request its blocks for the next tokens ahead of time."""

    pool = KvPoolSpec("pool", block_bytes=64, block_tokens=4, capacity_blocks=8, num_layers=2)
    row = KvRow("a", token_start=6, token_end=8, block_ids=("3", "5", "7"))
    told = observe_layers((), 0, [row], pool, num_layers=1, dtype="bfloat16")
    assert [(item.work.action.value, item.work.block_ids) for item in told.operations] == [
        ("write", ("5",)),
        ("read", ("3", "5")),
    ]


# The projection of a file that still grows


def cuts():
    """Return the positions after each scheduler pass."""

    return [i + 1 for i, row in enumerate(ROWS) if row["kind"] == "pool-step-snapshot"]


@pytest.mark.parametrize("passes", [1, 2, 3])
def test_the_projection_in_parts_is_the_projection_of_the_file(passes):
    whole = normalize_vllm_kv_events(ROWS, GEOMETRY)
    ends = [*cuts()[passes - 1 :: passes], len(ROWS)]
    stream = VllmKvStream(GEOMETRY)
    parts = [
        stream.feed(ROWS[start:end]) for start, end in zip([0, *ends[:-1]], ends, strict=True)
    ]
    for name in ("operations", "reserve_decisions", "pool_snapshots", "runner_kv_steps"):
        assert [item for part in parts for item in getattr(part, name)] == list(
            getattr(whole, name)
        )
    assert sum(part.source_event_count for part in parts) == whole.source_event_count
    assert all(part.usable_pool_spec == whole.usable_pool_spec for part in parts)


def test_operations_are_numbered_by_their_rows():
    stream = VllmKvStream(GEOMETRY, first_row=100)
    end = cuts()[0]
    names = [name for name, _ in stream.feed(ROWS[:end]).operations]
    whole = [name for name, _ in normalize_vllm_kv_events(ROWS, GEOMETRY).operations]
    shifted = [f"{name[:8]}{int(name[8:14]) - 100:06d}{name[14:]}" for name in names]
    assert shifted == whole[: len(names)]


FIRST_PASS, SECOND_PASS, THIRD_PASS = (
    ROWS[start:end] for start, end in zip([0, *cuts()], cuts()[:3], strict=False)
)
OLD_NAMES = {
    "schema": ROWS[0]["schema"],
    "kind": "request-mapping",
    "mappings": [{"internal_request_id": "a", "request_id": "x"}],
}


@pytest.mark.parametrize(
    ("fed", "refused", "message"),
    [
        pytest.param([], FIRST_PASS[2:], "exactly one KV manager", id="no manager"),
        pytest.param([FIRST_PASS], FIRST_PASS, "KV manager", id="a second engine"),
        pytest.param([FIRST_PASS], FIRST_PASS[2:], "attempt_id", id="the same pass twice"),
        pytest.param([], FIRST_PASS[:7], "attempt", id="an attempt without its outcome"),
        pytest.param(
            [],
            [
                row
                for row in FIRST_PASS + SECOND_PASS + THIRD_PASS
                if row["kind"] != "runner-kv-step"
            ],
            "runner-kv-step",
            id="passes that no runner took over",
        ),
        pytest.param([FIRST_PASS], [OLD_NAMES], "running engine", id="names that come later"),
    ],
)
def test_the_stream_refuses_rows_out_of_place(fed, refused, message):
    stream = VllmKvStream(GEOMETRY)
    names = [name for rows in fed for name, _ in stream.feed(rows).operations]
    with pytest.raises(ValueError, match=message):
        stream.feed(refused)
    # the refused rows leave no trace
    following = SECOND_PASS if fed else FIRST_PASS
    names += [name for name, _ in stream.feed(following).operations]
    whole = [name for name, _ in normalize_vllm_kv_events(ROWS, GEOMETRY).operations]
    assert names == whole[: len(names)]


def test_the_stream_needs_a_geometry():
    with pytest.raises(TypeError, match="VllmKvGeometry"):
        VllmKvStream("pool")
    with pytest.raises(ValueError, match="first_row"):
        VllmKvStream(GEOMETRY, first_row=-1)


# The rows of the observer in the same process


def test_a_follower_gets_each_row_once_as_the_file_has_it(observer):
    oracle._emit("capture-start", request_ids=("before",))
    first = follow_oracle_rows()
    oracle._emit("capture-start", request_ids=("a", "b"))
    second = follow_oracle_rows()
    oracle._emit("capture-start", request_ids=("c",))
    rows = [json.loads(line) for line in observer.read_text().splitlines()]
    assert first.take() == tuple(rows[1:])
    assert first.take() == ()
    assert second.take() == (rows[2],)
    assert second.first_row == first.first_row + 1
    gone = weakref.ref(first)
    del first
    assert gone() is None


def test_only_an_active_v3_observer_can_be_followed(observer, monkeypatch):
    monkeypatch.setattr(oracle, "_registered_kv_detail", "v2")
    with pytest.raises(RuntimeError, match="records level v2"):
        follow_oracle_rows()
    monkeypatch.setattr(oracle, "_registered_kv_detail", "v3")
    monkeypatch.setenv(oracle.ORACLE_KV_DETAIL_ENV, "v1")
    with pytest.raises(RuntimeError, match="records level v1"):
        follow_oracle_rows()
    monkeypatch.setattr(oracle, "_hooks_registered", False)
    with pytest.raises(RuntimeError, match="no KV observer is active"):
        follow_oracle_rows()
    monkeypatch.setattr(oracle, "_hooks_registered", True)
    monkeypatch.delenv(oracle.ORACLE_ENABLE_ENV)
    with pytest.raises(RuntimeError, match="no KV observer is active"):
        worker_for(step_sink(), "per-layer")


# The setting


def test_the_setting_and_its_refusals(monkeypatch):
    assert SimExecutorConfig().kv_service == "in-kernel"
    assert SimExecutorConfig.from_env({}).kv_service == "in-kernel"
    assert SimExecutorConfig.from_env({"SIMLLM_VLLM_KV_SERVICE": "Per-Layer"}).kv_service == (
        "per-layer"
    )
    with pytest.raises(ValueError, match="SIMLLM_VLLM_KV_SERVICE must be in-kernel or per-layer"):
        SimExecutorConfig(kv_service="layers")
    with pytest.raises(ValueError, match="observed_schedule='communicator' observes another"):
        SimExecutorConfig(kv_service="per-layer", observed_schedule="communicator")
    monkeypatch.setattr(executor_module, "_VLLM_IMPORT_ERROR", None)
    with pytest.raises(ValueError, match="requires SimWorker"):
        SimExecutor(vllm_config(), config=SimExecutorConfig(kv_service="per-layer"))


def test_the_worker_needs_a_sink_with_a_pool(observer):
    plain = DeviceRuntimeStepSink(replace(step_sink().lowerer.config, kv_service_rate_bps=None))
    for sink in (None, plain, lambda record: None):
        with pytest.raises(TypeError, match="requires a KvServiceStepSink"):
            worker_for(sink, "per-layer")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda config: setattr(config.parallel_config, "world_size", 2), "world_size=2"),
        (
            lambda config: setattr(config.parallel_config, "data_parallel_size", 2),
            "data_parallel_size=2",
        ),
        (
            lambda config: setattr(config.scheduler_config, "async_scheduling", True),
            "no-async-scheduling",
        ),
        (lambda config: setattr(config, "kv_transfer_config", object()), "kv-transfer-config"),
    ],
)
def test_an_engine_with_more_than_one_view_of_its_cache_is_refused(
    observer, monkeypatch, change, message
):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    config = vllm_config()
    require_observable_engine(config)
    change(config)
    with pytest.raises(ValueError, match=message):
        worker_for(step_sink(), "per-layer", config)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"groups": 2}, "in one group"),
        ({"groups": 0}, "in one group"),
        ({"layers": LAYERS - 1}, "in one group"),
        ({"block_tokens": 8}, "keeps 8 tokens in a block"),
        ({"token_bytes": TOKEN_BYTES // 2}, f"and {TOKEN_BYTES // 2} bytes per token"),
        ({"token_bytes": TOKEN_BYTES + 1}, "whole elements"),
    ],
)
def test_a_cache_of_another_form_is_refused(observer, changes, message):
    follower = LayerKvObserver(LAYERS, step_sink())
    with pytest.raises(ValueError, match=message):
        follower.set_cache(cache_config(**changes))


def test_a_sink_without_a_pool_is_refused(observer):
    plain = DeviceRuntimeStepSink(replace(step_sink().lowerer.config, kv_service_rate_bps=None))
    with pytest.raises(ValueError, match="serves no KV pool"):
        LayerKvObserver(LAYERS, plain)
    follower = LayerKvObserver(LAYERS, step_sink())
    with pytest.raises(RuntimeError, match="not configured a KV cache"):
        follower.observe(None)


def test_a_pool_of_another_size_is_refused(observer):
    worker = worker_for(step_sink(capacity_blocks=NUM_BLOCKS), "per-layer")
    with pytest.raises(ValueError, match=f"has {NUM_BLOCKS - 1} usable blocks"):
        play(worker)


@pytest.mark.parametrize(
    "name", ["scheduled_spec_decode_tokens", "kv_cache_block_copies", "new_block_ids_to_zero"]
)
def test_what_is_not_modeled_is_refused(observer, name):
    follower = LayerKvObserver(LAYERS, step_sink())
    output = scheduler_output(RECORDING["scheduler_outputs"][0])
    setattr(output, name, [1])
    with pytest.raises(ValueError, match=name):
        follower.update(output)


def test_other_tokens_than_the_block_pool_was_asked_for_are_refused(observer):
    outputs = json.loads(json.dumps(RECORDING["scheduler_outputs"]))
    outputs[1]["num_scheduled_tokens"]["b"] -= 1
    with pytest.raises(ValueError, match=r"step 1 computes .* but the block pool was asked for"):
        play(worker_for(step_sink(), "per-layer"), outputs=outputs)


def test_another_block_than_the_pool_gave_is_refused(observer):
    outputs = json.loads(json.dumps(RECORDING["scheduler_outputs"]))
    assert outputs[1]["scheduled_cached_reqs"]["new_block_ids"][1] == [[6, 7]]
    outputs[1]["scheduled_cached_reqs"]["new_block_ids"][1] = [[7, 6]]
    with pytest.raises(ValueError, match="names other blocks"):
        play(worker_for(step_sink(), "per-layer"), outputs=outputs)


def test_a_change_of_the_pool_that_nobody_reported_is_refused(observer):
    rows = json.loads(json.dumps(ROWS))
    snapshot = rows[cuts()[2] - 1]["pool_snapshot"]
    snapshot["reclaimable_cached_blocks"] -= 1
    snapshot["free_unhashed_blocks"] += 1
    with pytest.raises(RuntimeError, match="does not record"):
        play(worker_for(step_sink(), "per-layer"), rows=rows)
