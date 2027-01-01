"""The study of the decode with its exchange: frozen files, rows, reader, scored run and page.

The scored run is held as it ended. Most groups of blind rows missed, and that may not turn
into a pass. What the page says is worked out again from the records.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from simllm.calibration.external_db import EXPECTED_APACHE_LICENSE_HASH
from simllm.calibration.external_decode_rows import default_h100_decode_rows_dir

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "examples" / "decode_exchange_overlap_v1"
CORE72 = ROOT / "examples" / "published_decode_batch_v1"
ROWS = default_h100_decode_rows_dir()
GROUPS = (
    "fatal_guards", "blind_rows", "blind_passes", "directions", "library", "published_run",
    "controls",
)


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


EXPECTED, RESULTS, BARS = (
    _json(STUDY / name) for name in ("expectations.json", "results.json", "bars.json")
)


@cache
def study(name: str) -> ModuleType:
    """Import a program of the study, and leave neither its folders nor its helpers behind."""

    spec = importlib.util.spec_from_file_location(f"{STUDY.name}_{name}", STUDY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    helpers = ("decode_rule", "rule", "read_tables")
    folders, before = list(sys.path), {one: sys.modules.pop(one, None) for one in helpers}
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = folders
        for one, other in before.items():
            sys.modules.pop(one, None)
            if other is not None:
                sys.modules[one] = other
    return module


@cache
def page() -> str:
    return " ".join((STUDY / "RESULTS.md").read_text(encoding="utf-8").split())


@cache
def findings() -> dict[str, Any]:
    return study("after_the_run").findings()


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# What was frozen, and the rows


def test_the_frozen_files_are_the_registered_ones() -> None:
    frozen = study("run_study").FREEZE_LF_SHA256
    assert sorted(frozen) == ["decode_rule.py", "expectations.json", "expectations.md"]
    assert frozen == {name: lf_sha256(STUDY / name) for name in frozen}


def test_the_rows_have_the_licence_and_the_notices_of_their_source() -> None:
    stored = _json(ROWS / "rows.json")
    assert hashlib.sha256((ROWS / "rows.json").read_bytes()).hexdigest() == ROWS.name
    assert hashlib.sha256((ROWS / "LICENSE").read_bytes()).hexdigest() == (
        EXPECTED_APACHE_LICENSE_HASH
    )
    notice = (ROWS / "THIRD_PARTY_NOTICE").read_text(encoding="utf-8")
    assert f"SPDX-FileCopyrightText: {stored['copyright']}\n" in notice
    assert "SPDX-License-Identifier: Apache-2.0\n" in notice and stored["commit"] in notice
    hashes = (ROWS / "source-files.sha256").read_text(encoding="utf-8").splitlines()
    assert dict(reversed(line.split("  ")) for line in hashes) == stored["files_sha256"]
    for name in ("LICENSE", "MODIFIED", "THIRD_PARTY_NOTICE", "rows.json", "source-files.sha256"):
        assert f"- {name}: " in (ROWS / "MODIFIED").read_text(encoding="utf-8")
    assert len(list(ROWS.iterdir())) == 5
    assert ROWS.name[:12] in (ROOT / "NOTICE").read_text(encoding="utf-8")


def made_up_tables(reader: ModuleType) -> tuple[dict[str, dict[str, list]], dict[str, float]]:
    """A table for every file with a row for every key, and the times that should come out."""

    rows: dict[str, dict[tuple, dict]] = {name: {} for name in reader.FILES}
    times = {}
    keys = [key for part in reader.decode_rule.keys().values() for key in part]
    for place, key in enumerate(keys, start=1):
        file, where, column, unit = reader.wanted(key)
        # the dispatch and the combine of an exchange are two columns of one row
        rows[file].setdefault(tuple(where.items()), dict(where))[column] = place
        times[key] = float(place * reader.published.TO_US[unit])
    tables = {}
    for name, found in rows.items():
        lines = list(found.values())
        columns = {column for line in lines for column in line}
        tables[name] = {column: [line.get(column) for line in lines] for column in columns}
    return tables, times


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    reader = study("read_rows")
    files = {}
    for name, file in reader.FILES.items():
        path = tmp_path / file["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        files[name] = {**file, "sha256": hashlib.sha256(name.encode()).hexdigest()}
    monkeypatch.setattr(reader, "FILES", files)
    tables, times = made_up_tables(reader)

    def load(path: Path, names: list[str]) -> dict[str, list]:
        return {column: tables[path.read_bytes().decode()][column] for column in names}

    return reader, tmp_path, load, tables, times


def test_the_reader_finds_every_row_and_its_unit(made_up) -> None:
    reader, folder, load, _, times = made_up
    found = reader.read(folder, load)
    assert found["rows_us"] == times and len(times) == 277
    tracked = _json(ROWS / "rows.json")
    assert list(found["rows_us"]) == list(tracked["rows_us"])
    for name in set(tracked) - {"rows_us", "files_sha256"}:
        assert found[name] == tracked[name], name
    assert list(found["files_sha256"]) == list(tracked["files_sha256"])


def test_the_reader_takes_the_experts_of_the_right_group() -> None:
    reader = study("read_rows")
    for key, gpus in (
        ("experts/16 GPUs/uniform/2048 tokens", 16),
        ("experts/128 GPUs/power_law_0.6/16384 tokens", 128),
    ):
        file, where, *_ = reader.wanted(key)
        assert file == "experts/0.5.6.post2" and where["moe_ep_size"] == gpus


def test_the_reader_refuses_a_double_row_and_another_file(made_up) -> None:
    reader, folder, load, tables, _ = made_up
    for values in tables["attention/0.5.9"].values():
        values.append(values[0])
    with pytest.raises(ValueError, match="2 rows have"):
        reader.read(folder, load)
    (folder / reader.FILES["exchange"]["path"]).write_bytes(b"other")
    with pytest.raises(ValueError, match="not the registered file"):
        reader.read(folder, load)


# The scored run


def test_the_scored_run_comes_out_again(monkeypatch) -> None:
    run = study("run_study")
    # Its history and the other study are left to run_study.py --check.
    monkeypatch.setattr(run, "frozen", dict)
    found = json.loads(json.dumps(run.evaluate(ROWS, BARS)))
    tracked = {name: copy.deepcopy(RESULTS[name]) for name in found}
    assert set(tracked["library"]) - set(found["library"]) == {"L4"}
    del tracked["library"]["L4"], tracked["fatal_guards"]["G1"], found["fatal_guards"]["G1"]
    for name, one in found.items():
        assert one == tracked[name], name


def test_the_scored_run_stays_as_it_ended() -> None:
    run = study("run_study")
    assert RESULTS["status"] == "FAIL" and RESULTS["calibration_claim"] is False
    assert RESULTS["the_planner_has_its_exchange"] is True
    assert RESULTS["provenance"]["commit"].startswith("6cfb3bef")
    assert RESULTS["fatal_guards"]["G1"]["freeze_commit"] == run.FREEZE_COMMIT
    missed = {line.split(".")[1] for line in run.failures(RESULTS)}
    assert missed == {"P3", "B1", "B2", "B3", "B5", "B6"}
    assert RESULTS["summary"] == {
        "fatal_guards": "5/5", "blind_rows": "1/6", "blind_passes": "2/3", "directions": "7/7",
        "library": "4/4", "published_run": "2/2", "controls": "3/3",
    }


@pytest.mark.parametrize(
    ("group", "name", "status", "done"),
    [
        (None, None, "PASS", True),
        ("blind_rows", "B2", "FAIL", True),
        ("directions", "D3", "FAIL", True),
        ("published_run", "K2", "FAIL", True),
        ("published_run", "K1", "FAIL", False),
        ("library", "L4", "FAIL", False),
        ("fatal_guards", "G4", "VOID", False),
    ],
)
def test_what_a_miss_means_was_fixed_before_the_run(
    monkeypatch, group, name, status, done
) -> None:
    run = study("run_study")
    monkeypatch.setattr(run, "git_text", lambda *_: "a commit")
    groups = {one: copy.deepcopy(RESULTS[one]) for one in GROUPS}
    for one in groups.values():
        for entry in one.values():
            entry["passed"] = True
    if group:
        groups[group][name]["passed"] = False
    found = run.judged(groups)
    assert (found["status"], found["the_planner_has_its_exchange"]) == (status, done)


def test_a_group_of_blind_rows_may_miss_one_in_twenty() -> None:
    run = study("run_study")
    before = run.decode_rule.filled(run.decode_rule.known())
    attention = [key for key in before if run.group_of(key) == "B5"]
    assert len(attention) == 56
    for misses, passed in ((2, True), (3, False)):
        rows = dict(before)
        for key in attention[:misses]:
            rows[key] /= 1.16
        found = run.blind_rows(rows, before)
        assert found["B5"]["passed"] is passed and len(found["B5"]["missed"]) == misses
        assert all(one["passed"] for name, one in found.items() if name != "B5")


def test_the_small_bars_are_read_in_the_scale_of_the_others() -> None:
    picture = _json(CORE72 / "pictures.json")["tbo-overall.png"]
    assert BARS["sha256"] == picture["sha256"]
    for speeds in (BARS["tokens_per_second_and_node"], BARS["without_an_answer"]):
        for form, one in speeds.items():
            for requests, speed in one.items():
                read = 19.42 * (1745.1 - BARS["top_row"][form][requests])
                assert abs(read - speed) < 6, (form, requests)


# The page


def test_the_page_names_the_commits_and_the_files_of_the_scored_run() -> None:
    run = study("run_study")
    for name in (
        RESULTS["provenance"]["commit"],
        run.FREEZE_COMMIT,
        *run.FREEZE_LF_SHA256.values(),
        lf_sha256(STUDY / "results.json"),
    ):
        assert f"`{name}`" in page()


def test_the_page_shows_every_score() -> None:
    held = {
        name: (sum(one["checks"].values()), len(one["checks"]))
        for group in GROUPS for name, one in RESULTS[group].items()
    }
    passes = {
        name: [abs(one) <= 10 for one in RESULTS["blind_passes"][name]["error_percent"].values()]
        for name in ("P1", "P2", "P3")
    }
    rows = RESULTS["blind_rows"].values()
    within = sum(one["within"] for one in rows)
    for text in (
        "| fatal guards | 5 of 5 | passed |",
        "nothing else changes | 4 of 4 | passed |",
        "within 15 percent | {} of {} | passed |".format(*held["K1"]),
        "within 25 percent | {} of {} | passed |".format(*held["K2"]),
        "what width, NVLink and context do | 7 of 7 | passed |",
        "| wrong readings that have to miss | 3 of 3 | passed |",
        f"| {sum(passes['P1'] + passes['P2'])} of {len(passes['P1'] + passes['P2'])} | passed |",
        f"| {sum(passes['P3'])} of {len(passes['P3'])} | failed |",
        f"| {within} of {sum(one['rows'] for one in rows)} | 1 of 6 groups passed |",
    ):
        assert text in page(), text
    assert [name for name, one in RESULTS["blind_rows"].items() if one["passed"]] == ["B4"]
    for name, one in RESULTS["blind_rows"].items():
        error = one["error_percent"]
        text = f"| {one['within']} of {one['rows']} | {error['least']:+} to {error['most']:+} |"
        (line,) = (
            line for line in (STUDY / "RESULTS.md").read_text(encoding="utf-8").splitlines()
            if line.startswith(f"| `{name}` |")
        )
        assert text in line


def test_the_page_shows_the_answers() -> None:
    answers = RESULTS["answers"]
    for requests in ("16", "32", "64", "128", "256"):
        cells = [
            f"{answers['pass_ms'][f'{gpus} GPUs'][form][requests]:.1f}"
            for gpus in (16, 32, 64, 72) for form in ("one batch", "two batches")
        ]
        assert f"| {requests} | {' | '.join(cells)} |" in page()
    for gpus in (16, 32, 64, 72):
        fast, slow = (answers["best"][f"{gpus} GPUs"][f"{limit} ms"] for limit in (50, 100))
        first = f"{fast['tokens_per_second_and_gpu']:,} with {fast['requests']} requests in one"
        last = f"{slow['tokens_per_second_and_gpu']:,} with {slow['requests']} requests in two"
        assert fast["form"] == "one batch"
        assert f"| {gpus} | {first} batch | {'the same' if slow == fast else last} |" in page()
    gain = answers["gain_percent"]
    large = [gain[f"{gpus} GPUs"]["256"] for gpus in (32, 64, 72)]
    assert f"they give {min(large):.0f} to {max(large):.0f} percent more tokens" in page()
    assert round(gain["16 GPUs"]["256"]) == 0
    assert (
        f"{gain['64 GPUs']['128']:.0f} percent more on 64, and "
        f"{-gain['32 GPUs']['128']} percent less on 32."
    ) in page()
    assert all(one[requests] < 0 for one in gain.values() for requests in ("16", "32", "64"))
    room = answers["most_requests"]
    assert f"16 GPUs have room for {room['16 GPUs']} requests beside the weights" in page()
    assert f"and 32 for {room['32 GPUs']}." in page()


def test_the_page_shows_the_published_run() -> None:
    bars = copy.deepcopy(_json(CORE72 / "pictures.json")["tbo-overall.png"])
    seen = bars["tokens_per_second_and_node"]
    for form, one in BARS["tokens_per_second_and_node"].items():
        seen[form] |= one
    rule = RESULTS["answers"]["published_run_tokens_per_second_and_node"]
    errors = {
        name: error for group in RESULTS["published_run"].values()
        for name, error in group["error_percent"].items()
    }
    assert len(errors) == 11
    for requests in ("2", "8", "32", "64", "128", "256"):
        cells = [
            f"{seen[form][requests]:,} | {rule[form][requests]:,} "
            f"| {errors[f'{requests} requests, {form}']:+.1f} %"
            if requests in seen[form] else
            f"{BARS['without_an_answer'][form][requests]} | no answer |"
            for form in ("one batch", "two batches")
        ]
        assert f"| {requests} | {cells[0]} | {cells[1]}" in page()
    assert (
        f"between {-min(errors.values()):.0f} percent below and {max(errors.values()):.0f} "
        "percent above,** over its eleven batches"
    ) in page()
    took = RESULTS["answers"]["pass_ms_without_nvlink"]["72 GPUs"]["two batches"]["256"]
    ran = 8 * 256 / seen["two batches"]["256"] * 1e3
    assert abs(took - 87.05) < 0.01
    assert f"the rule has 87.0 ms between two tokens, and the run {ran:.1f}." in page()
    flagship = _json(ROOT / "examples/deployment_curve_v1/core64_shape_result.json")
    flagship = float(
        flagship["calibration_only"]["final_prediction_tokens_per_second_per_node"]
    )
    run = seen["one batch"]["32"]
    assert (
        f"It gives {flagship:,.0f} for 32 requests, {100 * (flagship / run - 1):.0f} percent more "
        f"than the run. This one gives {errors['32 requests, one batch']:.0f} percent more."
    ) in page()


def test_the_page_shows_what_was_found_after_the_run() -> None:
    found = findings()
    experts, attention = found["experts"], found["attention"]
    us, sums = experts["us"], experts["they add up"]
    longer = experts["the longer of both misses at least by"]
    nodes, context = found["beyond_the_rows_percent"].values()
    passes = [
        -one for name in ("P1", "P2")
        for one in RESULTS["blind_passes"][name]["error_percent"].values()
    ]
    step = attention["us_more_at_256_than_at_128"]
    dispatch = found["start_of_an_exchange_us"]["dispatch"]
    for text in (
        f"{us['fixed']:.1f} us, {us['each expert']:.1f} us for each expert",
        f"{us['each block']:.1f} us for each block meet all {experts['rows']} rows",
        f"between {sums['least']:.1f} and {sums['most']:+.1f} percent.",
        f"The longer of both misses at least one row by {int(longer)} percent or more",
        f"which came out {min(passes):.1f} to {max(passes):.1f} percent too short.",
        f"each request needs {attention['ns_for_a_token_of_context']} ns for a token.",
        f"at {attention['share_of_the_memory_percent']:.0f} percent of the memory's speed.",
        f"there is a step of {step['least']:.0f} to {step['most']:.0f} us",
        f"The dispatch takes {dispatch['2 nodes']:.0f} us before its first token counts",
        f"and {dispatch['4 nodes']:.0f} to {dispatch['8 nodes']:.0f} on four and eight nodes.",
        f"between {nodes['least']:.1f} and {nodes['most']:+.1f} percent",
        f"{nodes['root_mean_square']:.1f} in the root mean square.",
        f"between {context['least']:.1f} and {context['most']:+.1f} percent.",
    ):
        assert text in page(), text
    assert 45 < max(found["products_percent"].values()) < 55
    rows = _json(ROWS / "rows.json")["rows_us"]
    for widths in ("2048 from 7168", "16384 from 7168", "7168 from 16384"):
        at = [rows[f"matrix/fp8_block/{tokens} tokens/{widths}"] for tokens in (160, 256)]
        assert at[0] > at[1], widths
    # nearly the whole error of a pass is the one of the experts or of the attention
    for name, one in found["error_of_a_pass_percent"].items():
        cause = "attention" if "8192 context" in name else "experts"
        assert abs(one["all"] - one[cause]) < 1.5, name
    worst = max(RESULTS["blind_passes"]["P3"]["error_percent"].values())
    assert f"with 8,192 tokens two batches came out {worst:.1f} percent too long." in page()


def test_the_page_compares_with_the_comments_as_they_are_written_down() -> None:
    found = findings()["comments"]
    gain, nine, token, wider = found.values()
    engine = [-one for one in gain["H20, engine"]]
    run = _json(STUDY / "comments.json")["nine_nodes"]
    for text in (
        f"two batches gave {min(engine):.0f} and {max(engine):.0f} percent fewer tokens than one.",
        f"the rule has {-gain['H100, rule']:.0f} percent fewer.",
        f"and {nine['requests']} requests for each GPU.",
        f"request it took {nine['DGX, benchmark']:.0f} ms for each token that was left.",
        f"The rule has {nine['H100, rule, one batch']:.0f} ms in one batch",
        f"and {nine['H100, rule, two batches']:.0f} in two.",
        f"The first took {run['seconds']:,.0f} s for prompts that took",
        f"took {run['seconds_with_5_tokens_out']:.0f} s with 5 tokens each in the place of 256",
        f"log a token every {token['H800, log']:.0f} ms with about {token['requests']} requests.",
        f"The rule has {token['H100, rule, one batch']:.0f} ms in one batch",
        f"and {token['H100, rule, two batches']:.0f} in two.",
        f"256 requests in one batch lose {-wider:.0f} percent from four to eight nodes.",
    ):
        assert text in page(), text


def test_the_note_on_the_batch_unit_has_the_same_numbers() -> None:
    note = (ROOT / "docs/papers/deepseek-decode-batch-unit.md").read_text(encoding="utf-8")
    note = " ".join(note.split())
    rule = RESULTS["answers"]["published_run_tokens_per_second_and_node"]
    errors = RESULTS["published_run"]["K1"]["error_percent"]
    assert (
        f"For 32 requests in one batch it gives {rule['one batch']['32']:,} tokens per second and "
        f"node, {errors['32 requests, one batch']:.0f} percent more than the blog."
    ) in note
    assert (
        f"For 256 in two batches it gives {rule['two batches']['256']:,}, and that is "
        f"{errors['256 requests, two batches']:.0f} percent more."
    ) in note


def test_the_module_page_names_the_best_group() -> None:
    text = " ".join((ROOT / "docs/modules/deploy.md").read_text(encoding="utf-8").split())
    best = RESULTS["answers"]["best"]
    slow, fast = (
        {gpus: one[limit]["tokens_per_second_and_gpu"] for gpus, one in best.items()}
        for limit in ("100 ms", "50 ms")
    )
    assert max(slow, key=slow.get) == "64 GPUs" and max(fast, key=fast.get) == "32 GPUs"
    assert best["64 GPUs"]["100 ms"]["form"] == "two batches"
    assert best["64 GPUs"]["100 ms"]["requests"] == 256
    assert all(one["50 ms"]["form"] == "one batch" for one in best.values())
    assert (
        f"64 GPUs are the best group with {slow['64 GPUs']:,} tokens per second and GPU, in two "
        "batches of 128."
    ) in text
    assert f"32 GPUs are ahead with {fast['32 GPUs']:,}." in text
