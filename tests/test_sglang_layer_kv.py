"""The KV operations of a SGLang scheduler, from its own calls to the runtime.

``tests/fixtures/sglang/kv_calls_*.json`` are live runs in pools of 16 to 96 tokens, in which
requests compute the same text at once, lose their slots, wait for some and give up. The
tests play them again without SGLang. What has to come out is what the small model of the
study ``examples/sglang_kv_lifecycle_cases_v1`` says, which never saw the recordings.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
from sglang_kv_recording import MODEL, PASS, RUNS, Playback, constants, load, study_program

from simllm.adapters.sglang import plugin
from simllm.adapters.sglang import worker as worker_module
from simllm.adapters.sglang.layer_kv import LayerKvObserver, require_observable_engine
from simllm.adapters.sglang.worker import (
    SimTpModelWorker,
    SimWorkerConfig,
    configure,
    reset_configuration,
)
from simllm.backends import DeviceRuntimeStepSink, SerialStepLowererConfig
from simllm.compute import GPU_ENVELOPES, ModelDims
from simllm.core import (
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    KvCacheWork,
    KvPoolSpec,
    KvStatistics,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    VirtualClock,
    kv_statistics_to_json,
)

LAYERS = MODEL["num_hidden_layers"]
HEAD_SIZE = MODEL["hidden_size"] // MODEL["num_attention_heads"]
DIMS = ModelDims(
    num_layers=LAYERS,
    hidden_size=MODEL["hidden_size"],
    intermediate_size=MODEL["intermediate_size"],
    num_heads=MODEL["num_attention_heads"],
    num_kv_heads=MODEL["num_key_value_heads"],
    head_size=HEAD_SIZE,
    vocab_size=MODEL["vocab_size"],
)
TOKEN_BYTES = 2 * MODEL["num_key_value_heads"] * HEAD_SIZE * 2
#: the runs that the model of the study can play too; it knows no client that gives up
MODELLED = [name for name, run in RUNS.items() if "aborts" not in run]


def step_sink(run, *, statistics=True, **pool):
    """Return a sink whose pool has a block for each page of a run."""

    size, rate = run["engine"]["page_tokens"], constants()["gpus"][run["gpu"]]["kv_rate_bps"]
    spec = KvPoolSpec(
        **{
            "pool_id": "pool",
            "block_bytes": size * TOKEN_BYTES * LAYERS,
            "block_tokens": size,
            "capacity_blocks": run["engine"]["pool_tokens"] // size,
            "num_layers": LAYERS,
        }
        | pool
    )
    return DeviceRuntimeStepSink(
        SerialStepLowererConfig(
            dims=DIMS, gpu=GPU_ENVELOPES[run["gpu"]], tp_ranks=(0,), kv_service_rate_bps=rate
        ),
        runtime=CoarseDeviceRuntime(CoarseDeviceProfile(hbm_rate_bps=rate), kv_pools=(spec,)),
        kv_statistics=KvStatistics(spec) if statistics else None,
    )


def worker_of(sink):
    """Return a simulated worker with what its KV service needs, and nothing of SGLang."""

    worker = object.__new__(SimTpModelWorker)
    worker.step_sink, worker.clock, worker.step_index = sink, VirtualClock(), 0
    sink.bind_clock(worker.clock)
    worker._layer_kv = LayerKvObserver(LAYERS, sink, worker.clock)
    return worker


class Played:
    """A recording that went through the observer, a step sink and its runtime."""

    def __init__(self, recording, *, sink=None, change=lambda scheduler: None):
        self.run = recording["run"]
        self.sink = sink or step_sink(self.run)
        self.worker = worker_of(self.sink)
        self.items = []
        self.times, self.pools = [], []
        execute = self.sink.runtime.execute
        self.sink.runtime.execute = lambda graph: self.see(graph) or execute(graph)
        arriving = study_program("predict").expand(self.run["workload"], [])
        self.arriving = [(item["at_ps"], item["name"]) for item in arriving]
        playback = Playback(recording)
        change(playback.scheduler)
        self.worker.follow(playback.scheduler)
        playback.run(self.before_a_pass, self.step)
        self.drained_from = len(self.items)
        self.worker.drain()

    def before_a_pass(self, at_ps):
        self.worker.clock.advance_to(at_ps)
        while self.arriving and self.arriving[0][0] <= at_ps:
            at, name = self.arriving.pop(0)
            if self.sink.kv_statistics is not None:
                self.sink.kv_statistics.arrive(name, at)

    def step(self, told):
        at_ps, rows, names = told
        scheduled = [
            ScheduledRequest(name, RequestPhase(phase), new, 0, context)
            for name, phase, new, context in rows
        ]
        record = StepRecord(
            step_index=self.worker.step_index,
            virtual_time_ps=at_ps,
            scheduled=scheduled,
            num_sampled=len(names),
            sampled_request_ids=names,
        )
        self.worker.step_index += 1
        result = self.worker._observe_kv(record)
        self.worker.clock.advance_to(result.completed_at_ps)
        self.times.append((at_ps, result.completed_at_ps))
        self.pools.append(self.sink.kv_blocks())

    def see(self, graph):
        self.items += [
            (graph.step_index, item)
            for item in graph.operations
            if isinstance(item.work, KvCacheWork)
        ]

    def operations(self):
        """Return what happened to the pool, in the rows of the study's model."""

        return [
            (
                work.placement_epoch,
                work.action.value,
                work.request_id,
                tuple(map(int, work.block_ids)),
                work.token_start,
                work.token_end,
                work.reference_count,
                work.cause,
            )
            for work in (item.work for _, item in self.items)
            if work.layer is None
        ]

    def accesses(self, layer):
        return [
            (
                step,
                item.work.action.value,
                item.work.request_id,
                tuple(map(int, item.work.block_ids)),
                item.work.token_start,
                item.work.token_end,
                item.work.byte_count,
            )
            for step, item in self.items
            if item.work.layer == layer
        ]


@pytest.fixture(scope="module", params=MODELLED)
def pair(request):
    """A recording that was played, and the model of the study after the same run."""

    recording = load(request.param)
    return Played(recording), study_program("predict").play(recording["run"], constants())


def plain(value):
    return json.loads(json.dumps(value))


# The whole path


def test_the_recordings_are_the_runs_of_today():
    for name, run in RUNS.items():
        recording = load(name)
        assert recording["run"] == {"model": "tiny", "gpu": "h100", **run}, name
        assert recording["cache"] == ("ChunkCache" if name == "no-tree" else "UnifiedRadixCache")


def test_the_operations_are_those_of_the_model(pair):
    played, model = pair
    assert played.operations() == model.operations


def test_every_layer_writes_the_new_tokens_and_reads_the_context(pair):
    played, model = pair
    for layer in range(LAYERS):
        assert played.accesses(layer) == [*study_program("predict").accesses(model)]


def test_the_steps_take_the_time_of_the_model(pair):
    played, model = pair
    assert played.times == model.steps
    assert played.pools == model.occupancies
    # all slots are back at the end, and nobody uses what the tree keeps
    assert played.sink.kv_blocks()[0] == 0


def test_the_statistics_are_those_of_the_model(pair):
    played, model = pair
    told = kv_statistics_to_json(played.sink.kv_statistics.report())
    wanted = study_program("predict").vllm.statistics(model)
    requests = {row.pop("request_id"): row for row in told.pop("requests")}
    assert requests == plain(wanted.pop("requests"))
    del told["schema"], told["pool_id"]
    assert told == plain(wanted)


def test_every_operation_says_where_it_belongs(pair):
    played, _ = pair
    names = set()
    for step, item in played.items:
        work, told = item.work, item.correlation
        assert (work.pool_id, work.dtype, item.rank) == ("pool", "bfloat16", 0)
        assert told.request_ids == (() if work.request_id is None else (work.request_id,))
        assert (work.request_id is None) == (work.action.value == "evict")
        # when a request ends, the step is over, and the next one tells the sink
        belongs = step if work.layer is not None else work.placement_epoch - 1
        assert (told.batch_id, told.layer) == (f"step-{belongs}", work.layer)
        names.add(item.operation_id)
    assert len(names) == len(played.items)


def test_the_runs_cover_what_a_scheduler_does():
    """A recording in which less happens would prove less."""

    counts = {name: study_program("predict").counted(play(name)) for name in MODELLED}
    everything = {
        "allocate",
        "bind-prefix",
        "reserve",
        "retain",
        "touch",
        "evict prefix-cache-capacity",
        "free duplicate-discard",
        "free partial-page-discard",
        "free preemption-discard",
        "recompute scheduler-recompute",
        "release duplicate-release",
        "release preemption-release",
        "release request-release",
        "write scheduled-slot-write",
    }
    assert set(counts["pieces"]) == everything
    assert set(counts["slots"]) == everything - {"free partial-page-discard"}
    assert counts["longest-prefix"] == counts["slots"]
    assert set(counts["no-tree"]) == {
        "allocate",
        "reserve",
        "free uncached-discard",
        "recompute scheduler-recompute",
        "release preemption-release",
        "release request-release",
        "write scheduled-slot-write",
    }
    # the second of two equal requests gives its copies back twice: after its prompt, and at
    # its end, when the tree has the answer of the first one
    twins = study_program("predict").play(load("twins")["run"], constants())
    assert [
        (step, pages)
        for step, action, name, pages, *_, cause in twins.operations
        if (action, name, cause) == ("free", "w01", "duplicate-discard")
    ] == [(1, (5, 6, 7)), (7, (8, 6))]
    for name in ("slots", "pieces", "no-tree", "longest-prefix"):
        recording = load(name)
        pieces = [
            call[1]["req"]
            for call in every_call(recording, "tree.cache_unfinished_req")
            if call[1].get("chunked")
        ]
        assert bool(pieces) == bool(RUNS[name]["engine"]["chunk_tokens"])
        # a request waits because there is no room for it
        assert any(call[3] for call in every_call(recording, "scheduler.get_new_batch_prefill"))
        # only one policy looks up all that wait before the scheduler tries the first ones
        looks = [len(call[2]) for call in every_call(recording, "policy.calc_priority")]
        assert max(looks) == (4 if name == "longest-prefix" else 0)


def play(name):
    return study_program("predict").play(load(name)["run"], constants())


# Requests that do not end as the model knows it


def test_clients_that_give_up():
    """``w00`` gives up between two pieces of its prompt, and ``w02`` in its answer.

    ``w03`` gives up while it waits for slots. These are pages of four tokens, and the first
    eight tokens of all prompts are the same.
    """

    played = Played(load("aborts"))

    def write(epoch, name, pages, start, end, users):
        return epoch, "write", name, pages, start, end, users, "scheduled-slot-write"

    def new(epoch, name, pages, start):
        span = start, start + 4 * len(pages)
        return (
            (epoch, "reserve", name, (), *span, None, None),
            (epoch, "allocate", name, pages, *span, 1, None),
        )

    def back(epoch, action, name, pages, users, cause):
        return epoch, action, name, pages, 0, 4 * len(pages), users, cause

    w01, w02 = (1, 2, 5, 6, 7), (1, 2, 8, 9, 10)
    assert played.operations() == [
        *new(1, "w00", (1, 2, 3, 4), 0),
        write(1, "w00", (1, 2, 3, 4), 0, 16, 1),
        *new(2, "w00", (5, 6, 7, 8), 16),
        write(2, "w00", (1, 2, 3, 4, 5, 6, 7, 8), 16, 32, 1),
        # the tree keeps the first piece
        back(3, "release", "w00", (8, 7, 6, 5, 4, 3, 2, 1), 0, "request-release"),
        back(3, "free", "w00", (5, 6, 7, 8), 0, "uncached-discard"),
        back(3, "bind-prefix", "w01", (1, 2), 0, None),
        back(3, "touch", "w01", (1, 2), 1, None),
        back(3, "bind-prefix", "w02", (1, 2), 1, None),
        back(3, "retain", "w02", (1, 2), 2, None),
        *new(3, "w01", (5, 6, 7), 8),
        write(3, "w01", w01, 8, 17, None),
        *new(3, "w02", (8,), 8),
        write(3, "w02", (1, 2, 8), 8, 12, None),
        *new(4, "w02", (9, 10), 12),
        write(4, "w02", w02, 12, 17, None),
        *(
            write(5 + token, name, pages, 17 + token, 18 + token, None)
            for token in range(3)
            for name, pages in (("w01", w01), ("w02", w02))
        ),
        back(7, "release", "w02", (10, 9, 8), 0, "request-release"),
        back(7, "release", "w02", (2, 1), 1, "request-release"),
        *new(8, "w01", (11,), 20),
        write(8, "w01", (*w01, 11), 20, 21, 1),
        write(9, "w01", (*w01, 11), 21, 22, 1),
        back(9, "release", "w01", (11, 7, 6, 5, 2, 1), 0, "request-release"),
        back(9, "free", "w01", (11,), 0, "partial-page-discard"),
        (9, "evict", None, tuple(range(1, 11)), 0, 40, 0, "prefix-cache-flush"),
    ]
    assert played.sink.kv_blocks() == (0, 0)
    told = played.sink.kv_statistics.report()
    assert (told.preemptions, told.refusals) == (0, 1)
    # nothing says that ``w03`` has gone, so it counts as waiting until the run is over
    assert told.capacity_wait_ps.count == 1
    assert told.capacity_wait_ps.max == played.times[-1][1] - played.times[3][0]


def made(*inside, status=None, finished=False, **engine):
    """Return a recording of one request with 14 tokens that gives everything back.

    It loses its slots in the second pass, after ``status`` and ``finished`` were set.
    """

    run = {"model": "tiny", "gpu": "h100", "engine": dict(RUNS["pieces"]["engine"])}
    run["engine"] |= {"pool_tokens": 16} | engine
    run["workload"] = RUNS["pieces"]["workload"] | {"waves": 1, "private_tokens": [14]}
    run["workload"] |= {"shared_tokens": 0}
    free = run["engine"]["pool_tokens"]
    start = {"row": None, "slots": "", "found": "", "committed": 0}
    start |= {"finished": False, "status": None}
    return {
        "run": run,
        "cache": "UnifiedRadixCache",
        "steps": [[0, [["w00", "prefill", 14, 14]], ["w00"]]],
        "calls": [
            {"w00": start, "pool": {"free": free, "kept": 0}},
            [
                PASS,
                None,
                [
                    ["table.alloc", ["w00"], [{"w00": {"row": 1}}], [1]],
                    ["allocator.alloc_extend", None, [{"pool": {"free": free - 16}}], "4-17"],
                    {"w00": {"slots": "4-17", "committed": 14}},
                ],
                ["w00"],
            ],
            [
                PASS,
                None,
                [
                    {"w00": {"status": status, "finished": finished}},
                    [
                        "tree.cache_finished_req",
                        {"req": "w00", "args": [], "is_insert": False, "kv_len_to_handle": 14},
                        list(inside)
                        or [["allocator.free_segment", "4-17", [{"pool": {"free": free}}], None]],
                        None,
                    ],
                    {"w00": {"row": None, "slots": ""}},
                ],
                None,
            ],
        ],
    }


@pytest.mark.parametrize(
    ("marks", "ended"),
    [
        ({}, False),
        ({"finished": True}, True),
        # SGLang gives up the last request, for which there is no room even without the others
        ({"status": 500}, True),
        # a server that is too slow says so too, and the request may still start again
        ({"status": 503}, False),
    ],
)
def test_a_request_that_gives_its_slots_back_has_ended_or_starts_again(marks, ended):
    operations = Played(made(**marks)).operations()[3:]
    release, free = (
        ("request-release", "uncached-discard")
        if ended
        else ("preemption-release", "preemption-discard")
    )
    again = [(2, "recompute", "w00", (), 0, 14, None, "scheduler-recompute")]
    assert operations == [
        (2, "release", "w00", (4, 3, 2, 1), 0, 16, 0, release),
        (2, "free", "w00", (1, 2, 3, 4), 0, 16, 0, free),
        *([] if ended else again),
    ]


@pytest.mark.parametrize(
    ("cache", "slots"), [("UnifiedRadixCache", ""), ("ChunkCache", None)]
)
def test_what_changes_no_slot_is_no_operation(cache, slots):
    """SGLang finds no slots and then raises its own error.

    Somebody looks a text up without a request, and a cache without a text is emptied.
    """

    recording = made(radix_cache=cache == "UnifiedRadixCache")
    inside = [
        ["policy.calc_priority", None, [["tree.match_prefix", None, [], None]], None],
        ["tree.match_prefix", None, [], None],
        ["allocator.alloc_extend", None, [], None],
    ]
    recording["cache"], recording["steps"] = cache, []
    recording["calls"][1:] = [
        [PASS, None, [["scheduler.get_new_batch_prefill", None, inside, True]], None],
        ["tree.reset", slots, [], None],
    ]
    assert Played(recording).operations() == []


# What must not pass in silence


def changed(name, change):
    recording = copy.deepcopy(load(name))
    change(recording)
    return recording


def every_call(recording, title):
    """Return the calls of one method, wherever they are in a recording."""

    found, later = [], list(recording["calls"])
    while later:
        entry = later.pop(0)
        if isinstance(entry, list):
            later = [*entry[2], *later]
            if entry[0] == title:
                found.append(entry)
    return found


def first_duplicate(recording):
    return next(
        call
        for call in every_call(recording, "tree.cache_unfinished_req")
        for inside in call[2]
        if isinstance(inside, list) and inside[0] == "allocator.free_segment"
    )


def test_slots_that_nobody_gets():
    def one_slot_more(recording):
        every_call(recording, "allocator.alloc")[0][3] = "1-36"

    with pytest.raises(RuntimeError, match=r"no request has the pages \[36\]"):
        Played(changed("slots", one_slot_more))


def test_other_slots_than_the_allocator_gave():
    def another_slot(recording):
        every_call(recording, "allocator.alloc")[0][3] = "1-34 90"

    with pytest.raises(RuntimeError, match="'w01' has the new pages .* but the allocator gave"):
        Played(changed("slots", another_slot))


def test_a_copy_that_comes_back_in_parts():
    def one_slot_less(recording):
        for inside in first_duplicate(recording)[2]:
            if isinstance(inside, list) and inside[0] == "allocator.free_segment":
                inside[1] = "15-21"
                inside[2][0][1] = "15-21"

    with pytest.raises(RuntimeError, match="'w01' gave back .* in place of"):
        Played(changed("slots", one_slot_less))


def test_slots_of_somebody_else_that_come_back():
    other = ["allocator.free_segment", "4-20", [], None]
    with pytest.raises(RuntimeError, match="'w00' gives back pages that it did not have"):
        Played(made(other, pool_tokens=20))


def test_a_step_that_computes_other_tokens():
    def one_token_less(recording):
        recording["steps"][3][1][2][2:] = [1, 14]

    with pytest.raises(ValueError, match=r"step 3 computes .* but the scheduler has placed"):
        Played(changed("slots", one_token_less))


def test_a_pool_that_somebody_else_changes():
    def one_slot_leaves(recording):
        passes = every_call(recording, PASS)
        passes[1][2].append({"pool": {"free": 33}})

    with pytest.raises(RuntimeError, match="that its KV observer does not record"):
        Played(changed("slots", one_slot_leaves))


# Engines that the observer does not follow


def another_cache(name):
    def change(scheduler):
        scheduler.tree_cache = type(name, (), {})()

    return change


def another(path, value):
    """Return a change of one attribute of a scheduler, such as ``tree_cache.supports_swa``."""

    *owners, name = path.split(".")

    def change(scheduler):
        owner = scheduler
        for step in owners:
            owner = getattr(owner, step)
        setattr(owner, name, value)

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (another_cache("LMCRadixCache"), "another cache, LMCRadixCache"),
        (another("tree_cache.supports_swa", lambda: True), "another cache, UnifiedRadixCache"),
        (another("tree_cache.supports_mamba", lambda: True), "another cache, UnifiedRadixCache"),
        (another("model_config.attention_arch.name", "MLA"), "keeps them compressed"),
        (another("model_config.num_hidden_layers", 3), "has 3 layers, but the step sink has 2"),
        (another("model_config.head_dim", 16), "1 tokens in a page and 128 bytes per token"),
        (another("model_config.get_num_kv_heads", lambda ranks: 4), "and 512 bytes per token"),
        (another("token_to_kv_pool_allocator.page_size", 2), "keeps 2 tokens in a page"),
        (another("token_to_kv_pool_allocator.size", 48), "the engine's pool has 48 pages"),
        (another("token_to_kv_pool_allocator.available_size", lambda: 95), "has used its KV pool"),
    ],
)
def test_a_kv_cache_that_the_observer_does_not_follow(change, message):
    with pytest.raises(ValueError, match=message):
        Played(load("slots"), change=change)


def a_server(**settings):
    return SimpleNamespace(
        **{"tp_size": 1, "disable_overlap_schedule": True, "disaggregation_mode": "null"}
        | settings
    )


def test_a_server_that_the_observer_follows():
    require_observable_engine(a_server())
    # nobody makes room for a more important request
    require_observable_engine(
        a_server(enable_priority_scheduling=True, disable_priority_preemption=True)
    )


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"tp_size": 2}, "tp_size=2"),
        ({"pp_size": 2}, "pp_size=2"),
        ({"dp_size": 2}, "dp_size=2"),
        ({"attn_cp_size": 2}, "attn_cp_size=2"),
        ({"disable_overlap_schedule": False}, "needs --disable-overlap-schedule"),
        ({"disaggregation_mode": "prefill"}, "--disaggregation-mode prefill"),
        ({"disaggregation_mode": "decode"}, "--disaggregation-mode decode"),
        ({"enable_priority_scheduling": True}, "needs --disable-priority-preemption"),
        ({"enable_hierarchical_cache": True}, "remove --enable-hierarchical-cache"),
        ({"enable_lmcache": True}, "remove --enable-lmcache"),
        ({"enable_flexkv": True}, "remove --enable-flexkv"),
        ({"enable_hisparse": True}, "remove --enable-hisparse"),
        ({"enable_unified_memory": True}, "remove --enable-unified-memory"),
        ({"enable_streaming_session": True}, "remove --enable-streaming-session"),
        ({"enable_session_radix_cache": True}, "remove --enable-session-radix-cache"),
        ({"strip_thinking_cache": True}, "remove --strip-thinking-cache"),
        ({"speculative_algorithm": "NGRAM"}, "remove --speculative-algorithm"),
        ({"dllm_algorithm": "LowConfidence"}, "remove --dllm-algorithm"),
    ],
)
def test_a_server_that_the_observer_does_not_follow(settings, message):
    with pytest.raises(ValueError, match=message) as refusal:
        require_observable_engine(a_server(**settings))
    assert str(refusal.value).endswith("(SGL-39)")


def test_an_observer_needs_a_pool_and_one_scheduler():
    sink = step_sink(load("slots")["run"])
    without = SimpleNamespace(kv_pool=None)
    with pytest.raises(ValueError, match="the step sink serves no KV pool"):
        LayerKvObserver(LAYERS, without, VirtualClock())
    observer = LayerKvObserver(LAYERS, sink, VirtualClock())
    with pytest.raises(RuntimeError, match="no scheduler has made a pass"):
        observer.observe(StepRecord(step_index=0, virtual_time_ps=0))
    assert not observer.pending
    observer.check_pool()
    observer.follow(Playback(load("slots")).scheduler)
    with pytest.raises(RuntimeError, match="already follows a scheduler"):
        observer.follow(Playback(load("slots")).scheduler)


# The worker that has the observer


@pytest.fixture
def hooks():
    yield
    reset_configuration()


def test_the_setting_of_the_worker():
    name = "SIMLLM_SGLANG_KV_SERVICE"
    assert SimWorkerConfig().kv_service == SimWorkerConfig.from_env({}).kv_service == "in-kernel"
    assert SimWorkerConfig.from_env({name: ""}).kv_service == "in-kernel"
    assert SimWorkerConfig.from_env({name: "Per-Layer"}).kv_service == "per-layer"
    with pytest.raises(ValueError, match="SIMLLM_SGLANG_KV_SERVICE must be in-kernel or per-layer"):
        SimWorkerConfig.from_env({name: "per-page"})
    with pytest.raises(ValueError, match="project_communicator=True observes another step"):
        SimWorkerConfig(kv_service="per-layer", project_communicator=True, communicator_tp_size=2)


@pytest.mark.parametrize(
    ("sink", "server", "error", "message"),
    [
        (None, {}, TypeError, "requires a KvServiceStepSink with a pool"),
        (lambda record: None, {}, TypeError, "requires a KvServiceStepSink with a pool"),
        ("without a pool", {}, TypeError, "requires a KvServiceStepSink with a pool"),
        ("with a pool", {"tp_size": 4}, ValueError, "this server has tp_size=4"),
    ],
)
def test_a_worker_that_cannot_serve_the_cache(hooks, monkeypatch, sink, server, error, message):
    if sink == "with a pool":
        sink = step_sink(load("slots")["run"])
    elif sink == "without a pool":
        sink = DeviceRuntimeStepSink(
            SerialStepLowererConfig(dims=DIMS, gpu=GPU_ENVELOPES["h100"], tp_ranks=(0,))
        )
        assert sink.kv_pool is None
    # the worker looks at its settings before it needs anything of SGLang
    monkeypatch.setattr(worker_module, "_SGLANG_IMPORT_ERROR", None)
    configure(step_sink=sink, config=SimWorkerConfig(kv_service="per-layer"))
    with pytest.raises(error, match=message):
        SimTpModelWorker(server_args=a_server(**server), gpu_id=0, ps=None, nccl_port=0)


def test_the_worker_of_a_scheduler_follows_it(monkeypatch):
    followed = []

    class Worker:
        def __init__(self, **named):
            assert sorted(named) == ["gpu_id", "nccl_port", "ps", "server_args"]

        def follow(self, scheduler):
            assert scheduler.tp_worker is self
            followed.append(scheduler)

    monkeypatch.setattr(worker_module, "SimTpModelWorker", Worker)
    scheduler = SimpleNamespace(server_args=None, ps=SimpleNamespace(gpu_id=0), nccl_port=0)
    plugin._init_sim_tp_model_worker(scheduler)
    assert followed == [scheduler]


def test_a_worker_without_the_service_leaves_the_scheduler_alone():
    """The methods stay SGLang's own, and the sink gets the record and nothing else."""

    worker = object.__new__(SimTpModelWorker)
    worker._layer_kv = None
    scheduler = Playback(load("slots")).scheduler
    parts = scheduler, scheduler.policy, scheduler.tree_cache, scheduler.req_to_token_pool
    parts += (scheduler.token_to_kv_pool_allocator,)
    before = [dict(vars(part)) for part in parts]
    worker.follow(scheduler)
    assert [dict(vars(part)) for part in parts] == before
    worker.drain()  # would need a sink and a clock


def test_the_end_of_a_run_computes_nothing():
    """The last requests give their slots back when no step follows any more."""

    played = Played(load("slots"))
    last = {item.work.action.value for _, item in played.items[played.drained_from :]}
    assert last == {"release"}
    assert played.worker.step_index == len(played.times) + 1
    assert played.worker.clock.now_ps == played.times[-1][1]
    report = played.sink.kv_statistics.report()
    assert report.ended_at_ps == played.times[-1][1]
    # nothing has happened since, so there is nothing to tell
    records = len(played.items)
    played.worker.drain()
    assert (played.worker.step_index, len(played.items)) == (len(played.times) + 1, records)


def test_a_sink_without_statistics():
    """A request that waits for slots is only of interest to statistics."""

    recording = load("slots")
    told, silent = Played(recording), Played(
        recording, sink=step_sink(recording["run"], statistics=False)
    )
    assert silent.operations() == told.operations()
    assert silent.times == told.times
    assert silent.sink.runtime.kv_ledger.report() == told.sink.runtime.kv_ledger.report()
