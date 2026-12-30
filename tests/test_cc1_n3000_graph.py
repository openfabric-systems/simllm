"""Replay connected CC1 calibration, including the producer's source-page copy."""

from collections import Counter
from dataclasses import replace
from statistics import median

import pytest

from examples.v100_cc1_n3000_v1 import graph, live, retime

TRAINING = tuple(f"run{i}" for i in range(47, 56))
FAMILIES = {
    "ffn_pair": graph.EXPERT,
    "gdn_project": graph.RECURRENT,
    "sparse_project": graph.SPARSE,
}
MIXER = graph.COLLECT | graph.UP | graph.DOWN


@pytest.fixture(scope="module")
def data():
    return retime.campaigns(graph.DATA)


@pytest.fixture(scope="module")
def training(data):
    return {name: data[name] for name in TRAINING}


@pytest.fixture(scope="module")
def choices(training):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    return {
        name: graph.search(
            training,
            guard_ns=guard,
            startup_ns=18000,
            read="compact",
            posted="posted",
            allow_push=push,
        )
        for name, guard, push in (("run58", 1500, True), ("run59", 1600, False))
    }


def expected_mask(w):
    mask = w.kernel_mask if w.site_mask is None else w.site_mask
    shared = MIXER if w.packed & 3 else 0
    specific = (FAMILIES[w.key] | graph.PUSH) if w.key in FAMILIES else 0
    return 164287 | (mask & (shared | specific))


def test_training_and_serial_floor(training):
    rows = [row for trials in training.values() for row in trials]
    assert len(rows) == 20
    assert all({row[0].tied for row in trials} == {0, 1} for trials in training.values())
    assert len({graph.shape(row) for row in rows}) == 1
    for row in rows:
        assert all(graph.site(w) == expected_mask(w) for w in row)
        assert len(row) == 91 and sum(bool(w.groups) for w in row) == 89
        assert live.summarize(row)["payload_bytes"] == 31813888
    gpu = sum(min(max(w.ranks_ns) for w in site) for site in zip(*rows, strict=True))
    slots = sum(w.groups * 8 * 17 * 6 for w in rows[0])
    assert (gpu, slots) == (3564116, 400656)
    assert graph.floor(training) == {"gpu_ns": gpu, "slots_ns": slots, "total_ns": gpu + slots}


def test_producer_source_is_local_to_each_site(data):
    row = data["run58"][0]
    assert all(w.kernel_mask == 9339327 for w in row)
    assert Counter(graph.site(w) for w in row) == {9339327: 67, 950719: 11, 164287: 10, 8552895: 3}
    read = next(w for w in row if w.key in FAMILIES and not graph.site(w) & graph.PUSH)
    posted = next(w for w in row if w.key in FAMILIES and graph.site(w) & graph.PUSH)
    assert graph.site(replace(posted, site_mask=None)) == graph.site(posted)
    with pytest.raises(ValueError, match="wire timing"):
        graph.site(replace(read, site_mask=None))
    with pytest.raises(ValueError, match="wire timing"):
        graph.site(replace(posted, site_mask=posted.site_mask & ~graph.PUSH))
    for invalid in (read.site_mask | graph.DOWN, 0):
        with pytest.raises(ValueError, match="invalid site"):
            graph.site(replace(read, site_mask=invalid))
    changed = list(row)
    changed[read.group] = replace(read, site_mask=read.site_mask | graph.PUSH)
    with pytest.raises(ValueError, match="different graph"):
        live.price([row, changed])


def test_egglog_contracts():
    pytest.importorskip("egglog")
    common = graph.BASE | graph.COLLECT | graph.UP
    masks = {
        graph.BASE,
        common,
        common | graph.PUSH,
        common | graph.EXPERT,
        common | graph.SPARSE,
        common | graph.RECURRENT,
        common | graph.DOWN | graph.PUSH,
    }
    assert graph.allowed(masks) == masks
    for kw, bit in (
        ("allow_push", graph.PUSH),
        ("scaled_experts", graph.EXPERT),
        ("scaled_sparse", graph.SPARSE),
    ):
        assert graph.allowed(masks, **{kw: False}) == {m for m in masks if not m & bit}
    with pytest.raises(ValueError, match="base layout"):
        graph.allowed([31])


def test_price_each_source_with_its_measured_producer(training):
    pytest.importorskip("egglog")
    expected = [{} for _ in range(91)]
    for name, rows in training.items():
        for row in rows:
            for w in row:
                costs = expected[w.group]
                key = expected_mask(w)
                costs[key] = max(costs.get(key, (0, "")), (max(w.ranks_ns), name))
    assert graph.price(training) == expected
    assert graph.price(training, allow_push=False) == [
        {k: v for k, v in costs.items() if not k & graph.PUSH} for costs in expected
    ]


@pytest.mark.parametrize(
    "holdout,period,implementation,posted,wire,tag,gpu,slack,mae,overrun",
    [
        ("run58", 4910208, 9339327, 70, 891000, 4908287.5, 3833676, 332, 433, 1168),
        ("run59", 4966524, 950719, 0, 1159536, 4964314, 3609317.5, 765, 393, 835),
    ],
)
def test_independent_hardware_campaigns(
    data, choices, holdout, period, implementation, posted, wire, tag, gpu, slack, mae, overrun
):
    choice = choices[holdout]
    assert choice["training"] == list(TRAINING)
    assert choice["period_ns"] == period
    assert choice["masks"] == [expected_mask(w) for w in data[holdout][0]]
    assert graph.validate(data, choice, holdout) == {
        "steps": 4,
        "implementation": (1380, implementation, 0),
        "median_tag_ns": tag,
        "median_gpu_ns": gpu,
        "min_slack_ns": slack,
        "push_count": posted,
        "reservation_ns": wire,
        "median_absolute_error_ns": mae,
        "largest_overrun_ns": overrun,
    }

    plan = graph.calendar(data[TRAINING[0]][0], choice)
    assert plan[0] == (0, 18000, 18000, 5040, 4464, 384)
    errors = []
    for row in data[holdout]:
        stats = live.summarize(row)
        assert stats["scheduled_ns"] == period and stats["reserved_ns"] == wire
        assert stats["missed"] == 0
        for w, entry, price, source in zip(
            row, plan, choice["prices"], choice["sources"], strict=True
        ):
            assert entry == (
                w.release_ns,
                w.release_ns + w.budget_ns,
                w.arm_ns,
                6 * w.lead_cycles,
                6 * w.drain_cycles,
                6 * w.join_cycles,
            )
            assert source in TRAINING
            observed = [trial[w.group] for trial in data[source]]
            assert all(expected_mask(v) == expected_mask(w) for v in observed)
            assert price == max(max(v.ranks_ns) for v in observed)
            errors.append(max(w.ranks_ns) - price)
            if not w.groups or not w.group:
                continue
            large = w.payload_bytes > 4096
            expected = (
                (140 if large else 112, 632, 24)
                if expected_mask(w) & graph.PUSH
                else (760 if large else 640, 688, 36)
            )
            assert (w.lead_cycles, w.drain_cycles, w.join_cycles) == expected
    assert (median(map(abs, errors)), max(errors)) == (mae, overrun)


@pytest.mark.parametrize(
    "fields",
    [
        {"tied": 1},
        {"kernel_mask": 31},
        {"ranks_ns": (200000,) * 8},
        {"dispatch_ns": -1},
        {"packed": 1},
        {"frame_bytes": 512},
    ],
)
def test_invalid_calibration_row(training, fields):
    row = list(training["run49"][0])
    row[0] = replace(row[0], **fields)
    with pytest.raises(ValueError):
        graph.shape(row)


def test_incompatible_calibration(training):
    sample = training["run49"]
    with pytest.raises(ValueError, match="empty"):
        graph.price({})
    with pytest.raises(ValueError, match="dense and tied"):
        graph.price({"dense": sample[:1]})
    with pytest.raises(ValueError, match="incompatible"):
        graph.floor({})
    for fields in ({"sm_mhz": 1005}, {"snapshots": 1}):
        other = [[replace(w, **fields) for w in row] for row in sample]
        with pytest.raises(ValueError, match="different clock"):
            graph.price({"original": sample, "different": other})


def test_reject_ineligible_or_invalid_search(data):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    only_posted = {"run54": data["run54"]}
    args = {"guard_ns": 1500, "startup_ns": 18000}
    with pytest.raises(ValueError, match="no eligible"):
        graph.search(only_posted, **args, allow_push=False)
    for overrides in (
        {"read": "posted"},
        {"posted": "compact"},
        {"guard_ns": -1},
        {"startup_ns": 1.5},
        {"sparse_guard_ns": -1},
    ):
        with pytest.raises(ValueError):
            graph.search(only_posted, **(args | overrides))


def test_reject_leaked_or_changed_holdout(data, choices):
    choice = choices["run58"]
    with pytest.raises(ValueError, match="training"):
        graph.validate(data, choice, "run47")
    with pytest.raises(ValueError, match="incomplete holdout"):
        graph.validate({**data, "run58": data["run58"][:1]}, choice, "run58")
    with pytest.raises(ValueError, match="different graph"):
        graph.validate(data, choice, "run59")
    with pytest.raises(ValueError, match="calendar drift"):
        graph.validate(data, {**choice, "period_ns": choice["period_ns"] + 6}, "run58")
    # Shift just one fitted GPU deadline, preserving its 6 ns arm.
    altered = [*data["run58"][0]]
    i = next(w.group for w in altered if w.arm_ns > w.release_ns + w.budget_ns)
    altered[i] = replace(altered[i], budget_ns=altered[i].budget_ns + 1)
    with pytest.raises(ValueError, match="different timetable"):
        graph.validate({**data, "run58": [altered, *data["run58"][1:]]}, choice, "run58")


def test_firmware_screen(training):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    for options, ns in [({}, 3964772), ({"fold": True}, 3834212), ({"pipelined": True}, 3859029)]:
        result = graph.firmware(training, **options)
        assert result["period_ns"] == ns
        assert not result["below_target"]
        assert result["mixer_bytes"] == 4227072 > result["available_bytes"] == 3274240
        assert not result["resident"] and not result["streamed_ffn"]
        assert result["stream_ns"] == 69120


def test_graph_specific_wire_profiles(data):
    with pytest.raises(ValueError, match="site-specific"):
        retime.schedule(data["run58"], wire="compact", guard_ns=1420)
    assert retime.geometry("buffer", False, 4096) == (96, 632, 24)
    assert retime.geometry("buffer", False, 8192) == (112, 632, 24)
    assert retime.geometry("slim", False, 8192) == (736, 632, 24)


def test_vertical_timetable(data, tmp_path):
    from examples.v100_cc1_n3000_v1 import timeline

    path = tmp_path / "test.html"
    timeline.render(path, {"run58": data["run58"]}, "run58")
    html = path.read_text(encoding="utf-8")
    assert "/*CAPTURES*/null" not in html
    assert '"pick":"run58"' in html
    assert html.count('"post":true') == 280
    assert "<script src=" not in html
    with pytest.raises(ValueError, match="missing default"):
        timeline.render(path, {}, "missing")


def test_pipeline_sensitivity(training):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    args = {"pipelined": True, "tail_senders": 1}
    assert graph.firmware(training, **args)["period_ns"] == 3795483
    assert graph.firmware(training, **args, flight_ns=1030)["period_ns"] == 3887153
    staged = graph.firmware(training, staged_5bit=True)
    assert staged["mixer_bytes"] == 2641920 > staged["available_bytes"] == 1722880
    assert not staged["resident"]
    with pytest.raises(ValueError, match="invalid pipeline tail"):
        graph.firmware(training, pipelined=True, tail_senders=0)


def test_replay_62_and_invert(data):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    choice, observed = graph.replay(data, "run62")
    assert choice["period_ns"] == 4892358
    assert (observed["steps"], observed["median_tag_ns"], observed["min_slack_ns"]) == (
        5,
        4890385,
        305,
    )
    assert observed["reservation_ns"] == 918864
    assert observed["median_absolute_error_ns"] == 369
    assert observed["largest_overrun_ns"] == 1565
    example = data["run62"][0]
    assert sum(w.payload_bytes for w in example if graph.site(w) & graph.PUSH) == 331776
    assert observed["push_count"] == 57
    assert graph.target(data, choice, ["sparse_project"]) is None
    design = graph.target(data, choice)
    assert design["basis_points"] == 6979
    assert design["period_ns"] == 3799764
    assert len(graph.calendar(example, choice | design)) == 91
    assert graph.target(data, choice, deadline_ns=4892359)["prices"] == choice["prices"]


def test_full_recording_against_reduced(data):
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    choice, observed = graph.replay(data, "run63")
    assert choice["training"] == ["run61"]
    assert choice["period_ns"] == 5008536
    assert observed["median_tag_ns"] == 5006724
    assert observed["min_slack_ns"] == 812
    assert observed["push_count"] == 57
    assert observed["median_absolute_error_ns"] == 289
    reduced = retime.report(data["run64"])
    assert reduced["median_tag_ns"] == 5006690
    assert observed["median_gpu_ns"] - reduced["median_gpu_ns"] == 81792
    for a, b in zip(data["run63"], data["run64"], strict=True):
        for w, v in zip(a, b, strict=True):
            assert (w.snapshots, v.snapshots) == (1, 0)
            assert replace(w, snapshots=0, dispatch_ns=v.dispatch_ns, ranks_ns=v.ranks_ns) == v
    with pytest.raises(ValueError, match="different graph"):
        graph.validate(data, choice, "run64")
