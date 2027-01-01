"""The study of the decode on H200: frozen files, rule, reader and scorer.

The scorer is tried with the predictions in the place of the measured rows, where everything that
was registered has to hold, and with rows that are wrong in one way.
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

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "examples" / "h200_decode_exchange_v1"
GROUPS = (
    "fatal_guards", "mechanism", "blind_rows", "blind_passes", "directions", "library", "controls",
)


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


EXPECTED, TABLES = (_json(STUDY / name) for name in ("expectations.json", "tables.json"))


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
