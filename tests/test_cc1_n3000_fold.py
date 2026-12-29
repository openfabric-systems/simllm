"""Cost and legality of the proposed paired return and receive sum."""

from dataclasses import replace

import pytest

from examples.v100_cc1_n3000_v1 import fold, live, pipeline


@pytest.fixture(scope="module")
def baseline():
    pytest.importorskip("egglog")
    pytest.importorskip("ortools.sat.python.cp_model")
    data = pipeline.campaigns()
    choice, _ = pipeline.replay(data, "run112")
    return data, choice


def test_receive_sum_screen(baseline):
    data, choice = baseline
    row = data["run112"][0]
    assert choice["training"] == ["run107"]
    assert live.summarize(row)["scheduled_ns"] == choice["period_ns"] == 3_871_848
    result = fold.screen(row, choice, credit_ns=1500)
    assert result["status"] == "MODEL, not built"
    assert result["image"]
    assert row[11].fusion == "split" and row[89].key == "vocab_pick"
    assert result["sites"] == list(range(11, 89))
    assert result["appended_bytes_per_rank"] == 78 * 4096
    assert result["extra_cycles"] == 123
    # 39 four-frame and 39 eight-frame returns. The paired schedule
    # recovers 62 or 94 ticks respectively before the appended writes.
    assert result["wire_change_ns"] == 39 * ((123 - 62) + (123 - 94)) * 6
    assert result["gpu_saved_ns"] == 78 * 1500
    assert result["saved_ns"] == 95_940
    assert result["period_ns"] == 3_775_908
    assert result["raw_ns"] == choice["period_ns"] == 3_871_848
    # A holdout supplies geometry only. Training alone must suffice.
    training = {"run107": data["run107"]}
    assert result == fold.screen(training["run107"][0], choice, credit_ns=1500, data=training)


@pytest.mark.parametrize(
    "options",
    [
        {"credit_ns": 0},
        {"credit_ns": 174},  # The best saving exactly cancels the extra drain.
        {"credit_ns": 1500, "added_alms": 86_343},
        {"credit_ns": 1500, "added_ram": 601},
    ],
)
def test_retain_raw_if_no_gain_or_no_room(baseline, options):
    data, choice = baseline
    result = fold.screen(data["run112"][0], choice, data=data, **options)
    assert not result["image"] and result["sites"] == []
    assert result["period_ns"] == choice["period_ns"]
    assert result["saved_ns"] == result["appended_bytes_per_rank"] == 0


def test_boundary_savings_round_down_to_ticks(baseline):
    data, choice = baseline
    row = data["run112"][0]
    result = fold.screen(row, choice, data=data, credit_ns=185)
    assert result["credit_ns"] == 180
    assert result["sites"] == [i for i in range(11, 89) if row[i].payload_bytes == 8192]
    assert result["saved_ns"] == 39 * 6


def test_no_receive_sum_for_read_sources(baseline):
    data, _ = baseline
    training = {"run66": data["run66"]}
    choice = pipeline.search(training, guard_ns=1800, startup_ns=24000, allow_push=False)
    result = fold.screen(training["run66"][0], choice, data=training, credit_ns=1500)
    assert not result["image"] and not result["sites"]
    assert result["period_ns"] == choice["period_ns"]


def test_recording_requires_the_original_consumer(baseline):
    data, choice = baseline
    # A synthetic recording mode retains the same prices but requires
    # the intermediate rank-pair results that the extension omits.
    recording = {"run107": [[replace(w, snapshots=1) for w in row] for row in data["run107"]]}
    result = fold.screen(recording["run107"][0], choice, data=recording, credit_ns=1500)
    assert result["sites"] == []


def test_short_consumer_must_leave_stamp_guard(baseline):
    data, _ = baseline
    # Synthetic short consumer. Its ordinary arm is 1338 ns after
    # retirement, too early to take the credit and retain 64 ticks.
    training = {
        "run107": [
            [replace(w, ranks_ns=(5000,) * 8) if w.group == 12 else w for w in row]
            for row in data["run107"]
        ]
    }
    choice = pipeline.retime_pages(
        training, guard_ns=0, sparse_guard_ns=0, advance_cycles=478, page_cycles=635
    )
    result = fold.screen(training["run107"][0], choice, data=training, credit_ns=1500)
    assert result["sites"] == list(range(12, 89))


@pytest.mark.parametrize(
    "options",
    [
        {"credit_ns": -1},
        {"credit_ns": 1.5},
        {"credit_ns": True},
        {"credit_ns": 100_000},
        {"extra_cycles": 63},
        {"extra_cycles": 1 << 24},
        {"added_alms": -1},
        {"added_ram": -1},
    ],
)
def test_invalid_costs(baseline, options):
    data, choice = baseline
    with pytest.raises(ValueError):
        fold.screen(data["run112"][0], choice, data=data, **{"credit_ns": 1500, **options})


def test_require_measured_site_and_preserve_calendar(baseline):
    data, choice = baseline
    row = data["run112"][0]
    for field, value, error in (
        ("masks", choice["masks"][13], "unmeasured"),
        ("sources", "run112", "unmeasured"),
        ("prices", choice["prices"][15] - 1, "unmeasured"),
        ("guards", -1, "allowance"),
        ("prearm_cycles", 1, "ordinary arming"),
        ("advance_cycles", -1, "invalid advance"),
    ):
        changed = choice[field].copy()
        changed[15] = value
        with pytest.raises(ValueError, match=error):
            fold.screen(row, {**choice, field: changed}, data=data, credit_ns=1500)
    with pytest.raises(ValueError, match="calendar drift"):
        fold.screen(
            row, {**choice, "period_ns": choice["period_ns"] + 6}, data=data, credit_ns=1500
        )
    with pytest.raises(ValueError, match="profile"):
        fold.screen(
            [replace(w, front_end=w.front_end + 1) for w in row], choice, data=data, credit_ns=1500
        )
    with pytest.raises(ValueError, match="packing"):
        fold.screen(
            [replace(w, packed=4) if w.group == 12 else w for w in row],
            choice,
            data=data,
            credit_ns=1500,
        )
