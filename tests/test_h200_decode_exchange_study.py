"""The study of the decode on H200: frozen files, rule, reader, scorer, scored run and page.

The scorer is tried with the predictions in the place of the measured rows, where everything that
was registered has to hold, and with rows that are wrong in one way. The scored run is held as it
ended, and what the page says is worked out again from the records.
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
from simllm.calibration.external_decode_rows import default_h200_decode_rows_dir

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "examples" / "h200_decode_exchange_v1"
ROWS = default_h200_decode_rows_dir()
GROUPS = (
    "fatal_guards", "mechanism", "blind_rows", "blind_passes", "directions", "library", "controls",
)


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


EXPECTED, TABLES, RESULTS, ONE_NODE = (
    _json(STUDY / f"{name}.json") for name in ("expectations", "tables", "results", "one_node")
)


@cache
def study(name: str) -> ModuleType:
    """Import a program of the study, and leave neither its folders nor its helpers behind."""

    spec = importlib.util.spec_from_file_location(f"{STUDY.name}_{name}", STUDY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    helpers = ("decode_rule", "h200_rule", "rule", "read_tables")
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


@cache
def both() -> tuple[dict[str, float], dict[str, float]]:
    """The rows of H100 in the same releases, and what the rule makes of them on H200."""

    rule = study("run_study").h200_rule
    h100 = rule.on_h100()
    return h100, rule.on_h200(h100)


# What was frozen


def test_the_frozen_files_are_the_registered_ones() -> None:
    frozen = study("run_study").FREEZE_LF_SHA256
    assert sorted(frozen) == [
        "expectations.json", "expectations.md", "h100_rows.json", "h200_rule.py",
        "other_engines.py", "read_gpu_rows.py", "tables.json",
    ]
    assert frozen == {name: lf_sha256(STUDY / name) for name in frozen}


def test_the_rule_is_the_one_of_h100_where_that_has_an_answer() -> None:
    rule, rows = study("run_study").h200_rule, both()[1]
    for gpus in rule.decode.GPUS:
        for requests in (4, 64, 200, 256):
            for two in (False, True):
                at = gpus, requests, two
                assert rule.decode_us(rows, *at) == rule.decode.decode_us(rows, *at)
        assert rule.most_requests(gpus, capacity=80 * 2**30) == rule.decode.most_requests(gpus)


def test_only_weights_arrive_sooner() -> None:
    rule, (h100, h200) = study("run_study").h200_rule, both()
    saved = rule.byte_us(h100) * (1 - 3.35 / 4.8)
    for part, names in rule.keys().items():
        for key in names:
            less = h100[key] - h200[key]
            if part == "exchange":
                assert less == 0
            elif part == "matrix":
                assert 0 <= less <= saved * rule.weights_of(key) * (1 + 1e-9), key
            else:
                assert less == pytest.approx(saved * rule.weights_of(key)), key
    # with 512 tokens a product computes all the time
    for product in rule.PRODUCTS:
        key = rule.decode.product_key(product, 512)
        assert h200[key] == h100[key]


# The reader


def made_up_tables(reader: ModuleType, gpu: str) -> tuple[dict, dict[str, float]]:
    """A table for every file with a row for every key, and the times that should come out."""

    rows: dict[str, dict[tuple, dict]] = {name: {} for name in TABLES[gpu]["files"]}
    times = {}
    keys = [key for part in reader.KEYS[gpu]().values() for key in part]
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


@pytest.mark.parametrize(("gpu", "rows"), [("h100", 152), ("h200", 281)])
def test_the_reader_finds_every_row_once_in_the_registered_files(
    tmp_path, monkeypatch, gpu, rows
) -> None:
    reader = study("read_gpu_rows")
    tables, times = made_up_tables(reader, gpu)
    listed = copy.deepcopy(reader.TABLES)
    for name, file in listed[gpu]["files"].items():
        path = tmp_path / file["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        file["sha256"] = hashlib.sha256(name.encode()).hexdigest()
    monkeypatch.setattr(reader, "TABLES", listed)

    def load(path: Path, names: list[str]) -> dict[str, list]:
        return {column: tables[path.read_bytes().decode()][column] for column in names}

    found = reader.read(gpu, tmp_path, load)
    assert found["rows_us"] == times and len(times) == rows
    assert found["schema"] == f"simllm-{gpu}-decode-rows-v1" and gpu in found["source"]
    for values in tables["attention"].values():
        values.append(values[0])
    with pytest.raises(ValueError, match="2 rows have"):
        reader.read(gpu, tmp_path, load)
    (tmp_path / listed[gpu]["files"]["matrix"]["path"]).write_bytes(b"other")
    with pytest.raises(ValueError, match="not the registered file"):
        reader.read(gpu, tmp_path, load)


def test_the_rows_of_h100_come_from_the_registered_tables() -> None:
    stored = _json(STUDY / "h100_rows.json")
    files = TABLES["h100"]["files"].values()
    assert stored["files_sha256"] == {one["path"]: one["sha256"] for one in files}
    assert stored["commit"] == TABLES["commit"] and stored["licence"] == "Apache-2.0"
    wanted = study("read_gpu_rows").KEYS["h100"]()
    assert list(stored["rows_us"]) == [key for part in wanted.values() for key in part]
    assert "h100_rows.json" in (ROOT / "NOTICE").read_text(encoding="utf-8")


def test_the_rows_of_h200_have_the_licence_and_the_notices_of_their_source() -> None:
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
    repository = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert ROWS.name[:12] in repository and "one_node.json" in repository


# The scorer, with the predictions in the place of the measured rows


@pytest.fixture(scope="module")
def tried(tmp_path_factory) -> dict[str, Any]:
    run = study("run_study")
    stored = {
        "schema": "simllm-h200-decode-rows-v1",
        "source": "the predictions",
        "commit": TABLES["commit"],
        "files_sha256": {
            one["path"]: one["sha256"] for one in TABLES["h200"]["files"].values()
        },
        "rows_us": both()[1],
    }
    raw = json.dumps(stored).encode()
    folder = tmp_path_factory.mktemp("rows") / hashlib.sha256(raw).hexdigest()
    folder.mkdir()
    (folder / "rows.json").write_bytes(raw)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run, "frozen", dict)  # its history is left to the scored run
        return run.evaluate(folder)


def test_the_predictions_hold_for_themselves(tried) -> None:
    run = study("run_study")
    assert run.failures(tried) == []
    assert {name: len(tried[name]) for name in GROUPS} == {
        "fatal_guards": 5, "mechanism": 5, "blind_rows": 4, "blind_passes": 3, "directions": 7,
        "library": 3, "controls": 2,
    }
    for name, one in tried["mechanism"].items():
        predicted = EXPECTED["scored"]["mechanism"][name]["predicted"]
        assert one["found"] == pytest.approx(predicted, abs=0.06), name
    assert [one["rows"] for one in tried["blind_rows"].values()] == [78, 19, 115, 69]
    assert [one["passes"] for one in tried["blind_passes"].values()] == [40, 32, 8]
    assert tried["answers"] == {
        name: EXPECTED["predictions"][name] for name in tried["answers"]
    }


def test_the_second_control_divides_the_whole_pass(tried) -> None:
    control = tried["controls"]["N2"]
    assert control["percent"]["least"] == 15.3
    assert control["percent_with_the_rows_only"]["least"] == 8.8
    for number in ("15.3", "8.8"):
        assert number in control["not_as_registered"]


def test_rows_that_do_not_know_the_memory_fail_the_mechanism() -> None:
    run, (h100, h200) = study("run_study"), both()
    as_before = run.mechanism(h100, h100)
    assert [name for name, one in as_before.items() if not one["passed"]] == ["M1", "M2", "M3"]
    by_the_memory = run.mechanism({key: us * 3.35 / 4.8 for key, us in h100.items()}, h100)
    assert not any(by_the_memory[name]["passed"] for name in ("M1", "M4", "M5"))
    assert not run.controls(h100, h100)["N1"]["passed"]
    assert all(one["passed"] for one in run.mechanism(h200, h100).values())


@pytest.mark.parametrize(
    ("group", "part", "within", "allowed"),
    [("R1", "exchange", 15, 3), ("R2", "experts", 10, 0), ("R3", "attention", 10, 5),
     ("R4", "matrix", 15, 6)],
)
def test_a_group_of_blind_rows_may_miss_its_share(group, part, within, allowed) -> None:
    run, (_, before) = study("run_study"), both()
    for misses in (allowed, allowed + 1):
        rows = dict(before)
        for key in run.h200_rule.keys()[part][:misses]:
            rows[key] /= 1 + (within + 1) / 100
        found = run.blind_rows(rows, before)
        assert found[group]["passed"] is (misses == allowed)
        assert len(found[group]["missed"]) == misses
        assert all(one["passed"] for name, one in found.items() if name != group)


@pytest.mark.parametrize(
    ("group", "name", "status", "done"),
    [
        (None, None, "PASS", True),
        ("mechanism", "M5", "FAIL", True),
        ("blind_rows", "R2", "FAIL", True),
        ("directions", "D5", "FAIL", True),
        ("controls", "N1", "FAIL", True),
        ("library", "L3", "FAIL", False),
        ("fatal_guards", "G4", "VOID", False),
    ],
)
def test_what_a_miss_means_was_fixed_before_the_run(
    monkeypatch, tried, group, name, status, done
) -> None:
    run = study("run_study")
    monkeypatch.setattr(run, "git_text", lambda *_: "a commit")
    groups = {one: copy.deepcopy(tried[one]) for one in GROUPS}
    if group:
        groups[group][name]["passed"] = False
    found = run.judged(groups)
    assert (found["status"], found["the_planner_has_its_decode_on_h200"]) == (status, done)


# The scored run


def test_the_scored_run_comes_out_again(monkeypatch) -> None:
    run = study("run_study")
    # Its history and the study on H100 are left to run_study.py --check.
    monkeypatch.setattr(run, "frozen", dict)
    found = json.loads(json.dumps(run.evaluate(ROWS)))
    tracked = {name: copy.deepcopy(RESULTS[name]) for name in found}
    assert set(tracked["library"]) - set(found["library"]) == {"L4"}
    del tracked["library"]["L4"], tracked["fatal_guards"]["G1"], found["fatal_guards"]["G1"]
    for name, one in found.items():
        assert one == tracked[name], name


def test_the_scored_run_stays_as_it_ended() -> None:
    run = study("run_study")
    assert RESULTS["status"] == "FAIL" and RESULTS["calibration_claim"] is False
    assert RESULTS["the_planner_has_its_decode_on_h200"] is True
    assert RESULTS["provenance"]["commit"].startswith("5ef3369f")
    assert RESULTS["fatal_guards"]["G1"]["freeze_commit"] == run.FREEZE_COMMIT
    assert {line.split(".")[1] for line in run.failures(RESULTS)} == {"M1", "R3", "R4"}
    assert RESULTS["summary"] == {
        "fatal_guards": "5/5", "mechanism": "4/5", "blind_rows": "2/4", "blind_passes": "3/3",
        "directions": "7/7", "library": "4/4", "controls": "2/2",
    }


def test_the_exchange_is_one_measurement_under_two_names() -> None:
    h100 = both()[0]
    rows = _json(ROWS / "rows.json")["rows_us"]
    exchange = study("run_study").h200_rule.keys()["exchange"]
    assert all(rows[key] == h100[key] for key in exchange)
    assert sum(us == h100[key] for key, us in rows.items()) == len(exchange)
    assert ONE_NODE["exchange_of_the_study"]["equal_but_for_the_name_of_the_gpu"] is True
    files = ONE_NODE["files_sha256"]
    for gpu in ("h100", "h200"):
        listed = TABLES["h200"]["files"]["exchange"]
        name = f"{gpu}_sxm/{listed['path']}"
        assert (files[name] == listed["sha256"]) is (gpu == "h200")


# The page


def test_the_page_names_the_commits_and_the_files_of_the_scored_run() -> None:
    run = study("run_study")
    for name in (
        RESULTS["provenance"]["commit"],
        run.FREEZE_COMMIT,
        *(run.FREEZE_LF_SHA256[one] for one in (
            "h200_rule.py", "expectations.json", "expectations.md"
        )),
        lf_sha256(STUDY / "results.json"),
    ):
        assert f"`{name}`" in page()


def test_the_page_shows_every_score() -> None:
    passes = [
        one for group in RESULTS["blind_passes"].values()
        for one in group["error_percent"].values()
    ]
    rows = RESULTS["blind_rows"]
    within, count = (sum(one[name] for one in rows.values()) for name in ("within", "rows"))
    for text in (
        "| fatal guards | 5 of 5 | passed |",
        "nothing else changes | 4 of 4 | passed |",
        f"| {sum(abs(one) <= 5 for one in passes)} of {len(passes)} | passed |",
        "which group is best | 7 of 7 | passed |",
        "| wrong readings that have to miss | 2 of 2 | passed |",
        "| what single operations save | 4 of 5 | failed |",
        f"| {within} of {count} | 2 of 4 groups passed |",
        "| passed | {within} of {rows} |".format(**rows["R2"]),
        "| failed | {within} of {rows} |".format(**rows["R3"]),
        "| failed | {within} of {rows}, and 63 were needed |".format(**rows["R4"]),
        "| no test | {within} of {rows} |".format(**rows["R1"]),
    ):
        assert text in page(), text
    assert max(map(abs, passes)) < 2.4 and "were predicted within 2.4 percent" in page()
    assert 62 < 0.9 * 69 < 63
    mechanism = RESULTS["mechanism"]
    for name, text in (
        ("M1", "| failed | {:.1f} |"), ("M2", "| passed | {:.1f} |"), ("M3", "| passed | {:.1f} |"),
        ("M5", "| passed | {:.3f} of it, and 0.85 was the limit |"),
    ):
        assert text.format(mechanism[name]["found"]) in page(), name
    assert mechanism["M4"]["of_the_rows"] == {"least": 1, "median": 1, "most": 1}


def test_the_page_shows_the_answers() -> None:
    answers, widths = RESULTS["answers"], (16, 32, 64, 72)
    for requests in ("16", "32", "64", "128", "256"):
        cells = [
            f"{answers['pass_ms'][f'{gpus} GPUs'][form][requests]:.1f}"
            for gpus in widths for form in ("one batch", "two batches")
        ]
        assert f"| {requests} | {' | '.join(cells)} |" in page()
    beyond = answers["pass_ms_of_two_batches_beyond_256"]
    for requests in ("384", "512"):
        cells = [f"| {beyond[f'{gpus} GPUs'][requests]:.1f}" for gpus in widths]
        assert f"| {requests} | {' | '.join(cells)} |" in page()
    on_h100 = _json(ROOT / "examples/decode_exchange_overlap_v1/results.json")["answers"]["best"]
    best, former = {}, {}
    for gpus in widths:
        fast, slow = (answers["best"][f"{gpus} GPUs"][f"{limit} ms"] for limit in (50, 100))
        best[gpus] = slow["tokens_per_second_and_gpu"]
        former[gpus] = on_h100[f"{gpus} GPUs"]["100 ms"]["tokens_per_second_and_gpu"]
        cells = [
            f"{one['tokens_per_second_and_gpu']:,} with {one['requests']} requests in "
            f"{'two' if one['form'] == 'two batches' else 'one batch'}"
            for one in (fast, slow)
        ]
        room = answers["most_requests"][f"{gpus} GPUs"]
        assert f"| {gpus} | {room} | {' | '.join(cells)} | {former[gpus]:,} |" in page()
    assert list(best.values()) == sorted(best.values(), reverse=True)
    assert f"16 H200 give {best[16] / former[16]:.1f} times the tokens of 16 H100" in page()
    more = 100 * (best[16] / max(former.values()) - 1)
    assert f"The best group of H200 gives {more:.0f} percent more for each GPU" in page()
    saved = RESULTS["directions"]["D1"]["saved_percent"]
    assert f"The H200 saves {saved['least']} to {saved['most']} percent of the time" in page()
    few = answers["saved_percent"]["64 GPUs"]
    fewest = sorted(round(few[form]["256"]) for form in ("one batch", "two batches"))
    assert "the messages decide, and it saves {} to {} percent.".format(*fewest) in page()
    longer = RESULTS["directions"]["D7"]["longer_percent"].values()
    shorter = [100 - 1e4 / (100 + one) for one in (min(longer), max(longer))]
    assert "its passes are {:.0f} to {:.0f} percent shorter than these".format(*shorter) in page()


def test_the_page_shows_what_was_found_after_the_run() -> None:
    found = findings()
    attention, shared = found["attention"], found["shared_exchange"]
    few = [
        attention["us_saved_up_to_128_tokens_of_context"][f"{n} requests"]["median"]
        for n in (1, 2, 4, 8)
    ]
    rows = attention["rows_with_16_requests_or_more"]
    token = {gpu: one["ns"] for gpu, one in attention["a_token_of_context"].items()}
    missed = RESULTS["blind_rows"]["R3"]["missed"]
    one_node, saved = shared["h200_over_h100_on_one_node"], found["saved_by_a_pass"]
    worst = saved["least"]
    control = RESULTS["controls"]["N2"]
    odd = [round(one) for one in attention["odd_row"].values()]
    for text in (
        f"it saves {attention['us_saved_with_16_requests_or_more']:.1f} us in the median of {rows}",
        f"saves only {min(few):.0f} to {max(few):.0f}, and {92 - rows} of the 92 rows have so few",
        f"All {len(missed)} misses of `R3` are rows with 1, 2 or 4 requests.",
        f"It takes {token['h100']} ns on H100 and {token['h200']} on H200.",
        f"the memory alone would give {token['h100'] * 3.35 / 4.8:.3f}.",
        f"takes {one_node['least']:.2f} to {one_node['most']:.2f} of the time on H100",
        f"and {one_node['median']:.2f} in the median of {one_node['cases']} cases.",
        f"up to {shared['a_pass_is_shorter_by_percent']['most']:.1f} percent shorter.",
        f"{saved['predicted over measured']['median']:.2f} times the measured saving in the median",
        f"of the {saved['passes']} passes, and {saved['within 10 percent']} are within 10 percent.",
        "The worst has {:.1f} ms in the place of {:.1f},".format(*worst["ms"]),
        f"takes {odd[1]} us, and {odd[0]} with 1 or with 8 tokens.",
        f"The measured rows give {control['percent']['least']} percent that way,",
        f"and {control['percent_with_the_rows_only']['least']} with the rows alone.",
    ):
        assert text in page(), text
    assert odd[0] == odd[2] and worst["pass"] == "72 GPUs, 256 requests, one batch"
    assert {key.split("/")[1] for key in missed} == {"1 requests", "2 requests", "4 requests"}
    assert "matrix/bfloat16/8 tokens/65536 from 7168" in RESULTS["blind_rows"]["R4"]["missed"]
    faster = list(shared["tokens_per_second_and_gpu_within_100_ms"]["faster"].values())
    assert faster == sorted(faster, reverse=True)
    # the largest error of P1 comes from the attention
    errors = RESULTS["blind_passes"]["P1"]["error_percent"]
    largest = max(errors, key=lambda name: abs(errors[name]))
    assert largest == "16 GPUs, 256 requests, 2048 context, two batches"
    assert f"{errors[largest]:.1f} percent too long in two batches" in page()
    assert found["error_of_a_pass_percent"]["attention"]["most"] > errors[largest]


def test_the_numbers_of_the_other_engines_are_on_the_frozen_page() -> None:
    frozen = " ".join((STUDY / "expectations.md").read_text(encoding="utf-8").split())
    other = EXPECTED["other_engines"]
    attention = other["attention"].values()
    assert sum(one["rows"] for one in attention) == 848
    met = sum(one["within_10_percent"] for one in attention)
    assert f"{met} of its 848 rows are met within 10 percent" in frozen
    (experts,) = other["experts"].values()
    assert experts["within_5_percent"] == experts["rows"] == 12
    for engine, within in (("TensorRT-LLM", 57), ("vLLM", 48)):
        found = [one for name, one in other["products"].items() if name.startswith(engine)]
        assert sum(one["within_15_percent"] for one in found) == within
        assert sum(one["rows"] for one in found) == 60
