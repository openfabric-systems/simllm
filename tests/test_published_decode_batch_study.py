"""The rule for the two published decode runs, its second calculation and its reader.

They are tested on made-up rows. The last part holds the scored run as it ended: both anchors
missed, and that may not turn into a pass. It also works out again what the page says.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import random
import sys
from functools import cache
from pathlib import Path
from statistics import fmean
from types import ModuleType

import pytest

STUDY = Path(__file__).parents[1] / "examples" / "published_decode_batch_v1"
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
ROWS = EXPECTED["rows"]


@cache
def study(name: str) -> ModuleType:
    """Import a program of the study. It knows the frozen rule by its short name."""

    spec = importlib.util.spec_from_file_location(f"{STUDY.name}_{name}", STUDY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # a dataclass looks for its module by name
    sys.modules[spec.name] = module
    with pytest.MonkeyPatch.context() as patch:
        if name != "rule":
            patch.setitem(sys.modules, "rule", study("rule"))
        spec.loader.exec_module(module)
    return module


def made_up(seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    return {key: round(rng.uniform(3, 900), 4) for key in ROWS}


def by_hand(key: str) -> float:
    """Rows with which one layer has the times of DeepSeek's trace, see `rule.checks`."""

    part, *rest = key.split("/")
    if part == "attention":
        return 115.0 if rest[-1] == "1 context" else 357.0
    if part == "matrix":
        return {"2048": 32.0, "16384": 16.0, "7168": 8.0, "65536": 512.0}[rest[2].split()[0]]
    return {"dispatch": 192.0, "combine": 369.0, "experts": 128.0, "shared experts": 36.0}[part]


def test_the_frozen_files_are_the_registered_ones():
    frozen = study("run_study").FREEZE_LF_SHA256
    found = {
        name: hashlib.sha256((STUDY / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in frozen
    }
    assert found == frozen
    registered = EXPECTED["frozen_files_lf_sha256"]
    assert registered == {name: digest for name, digest in frozen.items() if name in registered}
    assert set(frozen) - set(registered) == {"expectations.json", "expectations.md"}


def test_the_rule_has_the_registered_constants():
    rule, constants = study("rule"), EXPECTED["constants"]
    for name in ("DISPATCH_KERNELS", "COMBINE_KERNELS", "ROUTER", "NORM", "REST"):
        assert getattr(rule, name) == constants[name]["us"], name
    assert constants["CORE_LIKE_DEEPSEEK"]["us"] == {
        str(tokens): us for tokens, us in rule.CORE_LIKE_DEEPSEEK.items()
    }
    before, leaving = (constants[name]["ratio"] for name in ("BEFORE_THE_KERNEL", "LEAVING"))
    assert before[0] / before[1] == rule.BEFORE_THE_KERNEL
    assert leaving[0] / leaving[1] == rule.PREDICTION.leaving
    loads = EXPECTED["loads"]
    for tokens in (16, 32, 64, 128, 256):
        runs = loads["runs"][str(tokens)]
        assert rule.BUSIEST[tokens] == runs["busiest_over_mean"]
        assert rule.BLOCKS[tokens] == runs["blocks_of_the_busiest"]
        assert rule.BUSIEST_IN_TEST[tokens] == loads["exchange_test"][str(tokens)]
    uneven = loads["uneven_rows"]["power_law_0.6"]
    assert rule.EXPERT_POINTS[-1][0] == uneven["blocks_of_the_busiest"]


def test_the_rule_asks_for_the_registered_rows():
    assert study("rule").rows_needed() == ROWS
    assert len(ROWS) == len(set(ROWS)) == 92


def test_the_answers_from_before_the_run_are_still_the_same():
    run_study = study("run_study")
    checks = run_study.output_of("rule.py", "--checks")
    assert run_study.rounded(checks, 2) == EXPECTED["checks_us"]
    assert run_study.public_numbers_again()


def test_a_pass_adds_up():
    rule = study("rule")
    # one layer of one batch: dispatch 192, experts 128, rest 5, and 390 in place of a combine
    # of 369, because 39 + 327 + 24 of the kernels below it take longer
    both = 58 * 2 * (192 + 128 + 390 + 5)
    first_attention, no_core_below_the_last_combine = 68 + 327 + 24, 390 - 369
    dense, vocabulary = 3 * (68 + 327 + 5 + 16 * 2.25 + 8 * 1.125), 512 * 129280 / 65536
    two = both + first_attention - no_core_below_the_last_combine + dense + vocabulary
    assert rule.decode_pass(by_hand, 256, True) == pytest.approx(two)
    one = 58 * (68 + 327 + 24 + 192 + 36 + 128 + 369 + 5) + dense + vocabulary
    assert rule.decode_pass(by_hand, 256, False) == pytest.approx(one)
    found = rule.predictions(by_hand)["anchors"]
    assert found["standard, two batches"]["tokens_per_second_and_node"] == pytest.approx(
        8 * 256 / two * 1e6
    )
    # the attention of the dense layers is slow as well: 583 for 256 tokens in place of 327
    slow = two + 3 * (583 - 327)
    assert found["simulated MTP, two batches"]["tokens_per_second_and_node"] == pytest.approx(
        8 * 128 * 1.7 / slow * 1e6
    )


def test_the_exchange_goes_on_to_nine_nodes_along_the_share_that_leaves_a_node():
    rule = study("rule")

    def rows(key: str) -> float:
        tokens = float(key.split("/")[3].split()[0])
        return tokens * (1.0 if "/4 nodes/" in key else 1.2)

    for tokens in (20.0, 128.0, 256.0, 300.0):
        found = rule.exchange(rows, "dispatch", tokens, rule.PREDICTION)
        assert found == pytest.approx(tokens * (1.2 + 0.2 * 8 / 9))
        inside = rule.OTHERS["NVLink inside the node, as DeepEP has it since 2025-05-23"]
        found = rule.exchange(rows, "dispatch", tokens, inside)
        assert found == pytest.approx(tokens * (1.2 + 0.2 * 1 / 9))


def test_the_experts_are_lines_between_three_rows():
    rule = study("rule")
    rows = {
        "experts/0.5.6.post2/uniform/4096 tokens": 100.0,
        "experts/0.5.6.post2/uniform/8192 tokens": 180.0,
        "experts/0.5.6.post2/power_law_0.6/8192 tokens": 180.0 + 12.23 * 30,
    }.__getitem__
    for blocks, us in ((3.0, 100), (4.0, 100), (6.0, 140), (8.0, 180), (10.0, 240), (21.0, 570)):
        assert rule.experts(rows, blocks, rule.PREDICTION) == pytest.approx(us)


@pytest.mark.parametrize("seed", range(6))
def test_both_calculations_agree(seed):
    run_study, rows = study("run_study"), made_up(seed)
    found = study("rule").predictions(rows.__getitem__)
    del found["parts_us"]
    second = run_study.second_predictions(rows)
    assert run_study.largest_difference(found, second) < 1e-11
    other = run_study.second_predictions({**rows, "shared experts/128 tokens": 1000.0})
    assert run_study.largest_difference(found, other) > 1e-4


# The reader


def made_up_tables() -> dict[str, dict[str, list]]:
    """One row for each key of the rule in every file, and its time is the place in the list."""

    tables: dict[str, dict[str, list]] = {}
    for place, key in enumerate(ROWS, start=1):
        file, where, column, unit = study("read_tables").wanted(key)
        row = {**where, "another column": "x"}
        table = tables.setdefault(file, {name: [] for name in row})
        for name, value in row.items():
            table[name].append(value)
        time = place / (1000 if unit == "ms" else 1)
        for name in ("dispatch_avg_t_us", "combine_avg_t_us") if "avg_t" in column else (column,):
            table.setdefault(name, []).append(time if name == column else -1.0)
    return tables


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Files with the registered paths, and with the hashes of what stands in them."""

    registered = copy.deepcopy(EXPECTED["tables"])
    for name, file in registered["files"].items():
        path = tmp_path / file["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
        file["sha256"] = hashlib.sha256(name.encode()).hexdigest()
    monkeypatch.setattr(study("read_tables"), "TABLES", registered)
    return tmp_path


def one_exchange_row_for_both(tables: dict[str, dict[str, list]]) -> dict[str, dict[str, list]]:
    """In the real file a dispatch and its combine stand in the same row."""

    exchange = tables["exchange"]
    names = ["node_num", "num_experts", "num_token"]
    merged: dict[tuple, dict] = {}
    for index in range(len(exchange["node_num"])):
        row = {name: values[index] for name, values in exchange.items()}
        kept = merged.setdefault(tuple(row[name] for name in names), dict(row))
        for column in ("dispatch_avg_t_us", "combine_avg_t_us"):
            kept[column] = max(kept[column], row[column])
    tables["exchange"] = {name: [row[name] for row in merged.values()] for name in exchange}
    return tables


def test_the_reader_finds_every_row_and_its_unit(folder):
    reader, tables, asked = study("read_tables"), one_exchange_row_for_both(made_up_tables()), {}

    def load(path: Path, names: list[str]) -> dict[str, list]:
        name = path.read_text(encoding="utf-8")
        asked[name] = names
        return {column: tables[name][column] for column in names}

    found = reader.read(folder, load)
    assert found["rows_us"] == {key: float(place) for place, key in enumerate(ROWS, start=1)}
    assert set(asked) == set(EXPECTED["tables"]["files"])
    assert not any("another column" in names for names in asked.values())
    assert found["licence"] == "Apache-2.0" and "NVIDIA" in found["copyright"]


@pytest.mark.parametrize("change", ["missing", "double"])
def test_the_reader_refuses_a_row_that_is_not_there_once(folder, change):
    reader, tables = study("read_tables"), one_exchange_row_for_both(made_up_tables())
    for values in tables["matrix"].values():
        if change == "missing":
            values.pop()
        else:
            values.append(values[-1])
    with pytest.raises(ValueError, match="0 rows have" if change == "missing" else "2 rows have"):
        reader.read(folder, lambda path, names: tables[path.read_text(encoding="utf-8")])


def test_the_reader_refuses_another_file(folder):
    (folder / EXPECTED["tables"]["files"]["matrix"]["path"]).write_text("other", encoding="utf-8")
    with pytest.raises(ValueError, match="not the registered file"):
        study("read_tables").read(folder, lambda path, names: {})


# The scores


def passing() -> dict:
    """Predictions that hit every published number."""

    return {
        "anchors": {
            "standard, two batches": {"tokens_per_second_and_node": 22282.0},
            "simulated MTP, two batches": {"tokens_per_second_and_node": 17373.0},
        },
        "gain_percent": {
            "32 tokens": -27.0, "64 tokens": 2.0, "128 tokens": 20.0, "256 tokens": 25.5,
            "simulated MTP": 35.76,
        },
        "other_readings": {
            "256 requests on a node": {"two batches": 5000.0, "one batch": 7000.0},
            "one token for a request with MTP": 10000.0,
        },
    }


def missed(predictions: dict) -> set[str]:
    groups = study("run_study").scores(predictions)
    return {name for group in groups.values() for name, one in group.items() if not one["passed"]}


STANDARD, MTP = (
    ("anchors", f"{name}, two batches", "tokens_per_second_and_node")
    for name in ("standard", "simulated MTP")
)


@pytest.mark.parametrize(
    ("path", "inside", "outside", "name"),
    [
        (STANDARD, 24510, 24511, "P1"),
        (STANDARD, 20054, 20053, "P1"),
        (MTP, 19110, 19111, "P2"),
        (("gain_percent", "256 tokens"), 35.4, 35.6, "S1"),
        (("gain_percent", "simulated MTP"), 45.7, 45.8, "S2"),
        (("gain_percent", "simulated MTP"), 25.8, 25.5, "S3"),
        (("gain_percent", "32 tokens"), -17.1, -16.9, "S4"),
        (("gain_percent", "64 tokens"), 5.0, 5.1, "S5"),
        (("gain_percent", "128 tokens"), 0.1, 0.0, "S5"),
        (("other_readings", "256 requests on a node", "one batch"), 15597, 15598, "N1"),
        (("other_readings", "one token for a request with MTP"), 12161, 12162, "N2"),
    ],
)
def test_a_score_turns_at_its_registered_limit(path, inside, outside, name):
    assert missed(passing()) == set()
    for value, holds in ((inside, True), (outside, False)):
        predictions = passing()
        place = predictions
        for step in path[:-1]:
            place = place[step]
        place[path[-1]] = value
        assert (name not in missed(predictions)) is holds


# The scored run and its page

RESULTS = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
TABLE = json.loads((STUDY / "rows.json").read_text(encoding="utf-8"))
LINES = (STUDY / "RESULTS.md").read_text(encoding="utf-8").splitlines()
PAGE = " ".join(" ".join(LINES).split())


def test_the_tracked_rows_give_the_tracked_answers():
    run_study, rows = study("run_study"), TABLE["rows_us"]
    assert sorted(rows) == ROWS
    assert TABLE["files_sha256"] == {
        name: file["sha256"] for name, file in EXPECTED["tables"]["files"].items()
    }
    found = study("rule").predictions(rows.__getitem__)
    assert json.loads(json.dumps(run_study.rounded(found, 3))) == RESULTS["predictions"]
    for group, scores in run_study.scores(found).items():
        assert json.loads(json.dumps(scores)) == RESULTS[group]
    del found["parts_us"]
    assert run_study.largest_difference(found, run_study.second_predictions(rows)) < 1e-9


def test_the_scored_run_stays_as_it_ended():
    groups = ("fatal_guards", "anchors", "overlap", "controls")
    assert {
        name for group in groups for name, one in RESULTS[group].items() if not one["passed"]
    } == {"P1", "P2"}
    assert RESULTS["status"] == "FAIL" and RESULTS["both_anchors_hold"] is False
    assert RESULTS["summary"] == {
        "fatal_guards": "4/4", "anchors": "0/2", "overlap": "5/5", "controls": "2/2"
    }
    for share in RESULTS["summary"].values():
        assert f"`{share}`" in PAGE
    assert set(RESULTS["fatal_guards"]["G4"]["checks"]) == {
        "checks of the rule", "the answer with public numbers", "loads"
    }


def test_the_page_names_the_files_and_commits_of_the_scored_run():
    frozen = study("run_study").FREEZE_LF_SHA256
    for name in ("rule.py", "expectations.json", "expectations.md"):
        assert frozen[name] in PAGE
    tracked = (STUDY / "results.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(tracked).hexdigest() in PAGE
    assert RESULTS["fatal_guards"]["G1"]["freeze_commit"] in PAGE
    assert RESULTS["provenance"]["commit"] in PAGE


def test_the_page_shows_the_scores():
    for name in ("P1", "P2"):
        one = RESULTS["anchors"][name]
        (line,) = (line for line in LINES if line.startswith(f"| `{name}`"))
        assert f"| {one['found']:,.0f} | {one['published']:,} |" in line
        assert f"| {one['error_percent']:+.1f} % |" in line
        assert line.endswith("| failed |")
    for name in ("S1", "S2", "S4"):
        one = RESULTS["overlap"][name]
        (line,) = (line for line in LINES if line.startswith(f"| `{name}`"))
        assert f"| {one['found']:+.1f} % |" in line
        assert f"| {one['error_points']:+.1f} points |" in line and line.endswith("| passed |")
    made = {"the rule": RESULTS["predictions"]["anchors"]}
    made |= RESULTS["predictions"]["other_assumptions"]
    for name, anchors in made.items():
        found = (
            f"{speed:,.0f} | {100 * (speed / published - 1):+.1f} %"
            for speed, published in (
                (anchors[f"{run}, two batches"]["tokens_per_second_and_node"], published)
                for run, published in (("standard", 22282), ("simulated MTP", 17373))
            )
        )
        assert f"| {name.split(', as')[0]} | {' | '.join(found)} |" in LINES


def test_the_page_shows_what_was_found_after_the_run():
    after = study("after_the_run")
    times = [after.where_the_time_is()[run] for run in ("standard", "simulated MTP")]
    for label, key, sign in (
        ("the rule", "rule", ""),
        ("the load of the busiest GPU", "load of the busiest GPU", "+"),
        ("the rest of the 58 layers", "rest of the 58 layers", "+"),
        ("outside of them", "outside them", "+"),
        ("published", "run", ""),
    ):
        assert f"| {label} | " + " | ".join(f"{t[key]:{sign}.1f}" for t in times) + " |" in LINES
    shown = [balancedness for _, balancedness, _ in after.STEPS]
    order = ("dispatch", "combine", "experts", "everything else", "layer")
    frozen, loaded = after.layers(), after.layers(fmean(shown))
    for name in frozen:
        for start, one in (
            (f"| {name} | run |", frozen[name]["run"]),
            ("| | rule |", frozen[name]["rule"]),
            ("| | rule, load of the run |", loaded[name]["rule"]),
        ):
            assert f"{start} " + " | ".join(f"{one[part]:.3f}" for part in order) + " |" in LINES
    for tokens, one in after.batches().items():
        cells = [str(tokens)]
        for form, error in one["error_percent"].items():
            cells += [f"{one['run'][form]:,}", f"{one['rule'][form]:,.0f}", f"{error:+.1f} %"]
        cells += [f"{one['gain_percent'][which]:+.1f} %" for which in ("run", "rule")]
        assert f"| {' | '.join(cells)} |" in LINES
    gains = after.batches()[64]["gain_percent"]
    assert f"the rule is {gains['run'] - gains['rule']:.1f} points too low." in PAGE


def test_the_sentences_about_the_load_and_the_flagship():
    after = study("after_the_run")
    shown = [balancedness for _, balancedness, _ in after.STEPS]
    fast = [100 * (one["rule"] / one["run"] - 1) for one in after.steps()]
    own = [100 * (256e3 / after.decode_pass() / speed - 1) for _, _, speed in after.STEPS]
    assert (
        f"between {min(shown):.2f} and {max(shown):.2f}. Its mean is {fmean(shown):.3f}." in PAGE
    )
    assert (
        f"between {min(fast):.1f} and {max(fast):.1f} percent too fast in each of the {len(fast)} "
        f"steps that can be read, and {fmean(fast):.1f} percent in the mean. With its own load it "
        f"is between {min(own):.1f} and {max(own):.1f} percent too fast."
    ) in PAGE
    mean = 8 * fmean(speed for _, _, speed in after.STEPS)
    assert f"{mean:,.0f} tokens per second and node in the mean of its steps." in PAGE
    both, _ = after.busiest(fmean(shown))
    chance = study("rule").BUSIEST[256]
    assert f"In the run it had {100 * (both - 1):.0f} percent more to do than the mean." in PAGE
    assert f"statistics and chance explain only {100 * (chance - 1):.0f}." in PAGE
    # the picture's number for the frozen load: three of the 61 layers have no experts
    assert f"The rule has {(58 / chance + 3) / 61:.2f} for the same number" in PAGE
    flagship = after.flagship()
    assert (
        f"it shows {flagship['run']:,} tokens per second and node. The flagship has "
        f"{flagship['flagship']:,.0f}, which is {flagship['error_percent']:.0f} percent too much."
    ) in PAGE
    assert (
        f"it would have {flagship['flagship with the exchange of the tables']:,.0f}, which is "
        f"{-flagship['error_percent_with_it']:.1f} percent too little."
    ) in PAGE
    core64 = STUDY.parent / "deployment_curve_v1" / "core64_shape_result.json"
    record = json.loads(core64.read_text(encoding="utf-8"))["calibration_only"]
    assert float(record["final_prediction_tokens_per_second_per_node"]) == after.FLAGSHIP


def test_the_pictures_agree_with_the_numbers_in_the_text():
    after = study("after_the_run")
    two, one = (after.SPEED[form] for form in ("two batches", "one batch"))
    assert two["256"] == pytest.approx(22310, abs=20)
    assert 100 * (two["256"] / one["256"] - 1) == pytest.approx(25.5, abs=0.2)
    assert 100 * (two["32"] / one["32"] - 1) == pytest.approx(-27, abs=0.5)
    # the case study is the published run: its steps have the same throughput in the mean
    assert 8 * fmean(speed for _, _, speed in after.STEPS) == pytest.approx(22282, rel=0.001)
    for picture in (after.PROFILE, after.ABLATION):
        for shown in picture.values():
            parts = sum(shown.values()) - shown["layer"]
            assert 0.98 * shown["layer"] < parts < shown["layer"]
    # DeepSeek's layer is the one of its trace, with both batches
    assert after.PROFILE["DeepSeek's trace"]["layer"] == pytest.approx(2 * 0.711, abs=0.002)
