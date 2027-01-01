"""Score the decode with its exchange on H200 (DEPLOY-30).

    python run_study.py --output-root DIR [--check] [--rows FOLDER]

The rows are those of this repository, or FOLDER is what read_gpu_rows.py wrote for the H200. A
run takes about a minute and a half, and it needs this repository with its history and a clean
tree. Most of that time is the study of the decode on H100, which has to repeat (`L4`).

``--check`` runs everything again and compares with the tracked `results.json`, except for
``provenance``.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from dataclasses import replace
from itertools import pairwise, product
from pathlib import Path
from statistics import median
from typing import Any

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
ON_H100 = STUDY.parent / "decode_exchange_overlap_v1"
for place in (str(ON_H100), str(STUDY), str(REPOSITORY)):
    if place not in sys.path:
        sys.path.insert(0, place)

import decode_rule
import h200_rule

from examples.decode_exchange_overlap_v1.run_study import (
    INPUTS,
    MODEL,
    candidate,
    percent,
    rounded,
)
from examples.kv_movement_v1.run_study import is_ancestor
from examples.vllm_adapter_completeness_v1.run_study import (
    failures,
    git,
    git_text,
    lf_sha256,
    verdict,
)
from simllm.calibration.external_db import ExternalOperationDatabase, default_artifact_dir
from simllm.calibration.external_decode_rows import (
    DecodeRows,
    default_h200_decode_rows_dir,
    load_h100_decode_rows,
    load_h200_decode_rows,
)
from simllm.deploy import (
    DecodeWithExchange,
    EnvelopeSpec,
    ScanInputs,
    ServiceNotCovered,
    estimate_covered_decode_step,
    scan_covered,
)
from simllm.deploy.estimator import EvidenceClass
from simllm.deploy.service_coverage import deepseek_v3_h200_coverage

SCHEMA = "simllm-h200-decode-exchange-results-v1"
FREEZE_COMMIT = "4dbc962fd1aad0d4e4a3112a99cf055b7d67afae"
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
FREEZE_LF_SHA256 = {
    "expectations.json": "d4fd768fd065b1df44953fe5ad42eddd1355d18de0cfe2c8eff0fa8a53a6c40a",
    "expectations.md": "32fe4c20dad80ebad1e295b39d8f2365443bed427eef04117caa1396f952f248",
    **EXPECTED["frozen_files_lf_sha256"],
}
TABLES = json.loads((STUDY / "tables.json").read_text(encoding="utf-8"))
SCORED = EXPECTED["scored"]
GPUS, FORMS = decode_rule.GPUS, decode_rule.FORMS
BATCHES, BEYOND = h200_rule.BATCHES, h200_rule.BEYOND
PASSES = tuple(product(GPUS, BATCHES, (False, True)))
Rows = dict[str, float]


def ms(rows: Rows, gpus: int, requests: int, two: bool, **how: Any) -> float:
    return h200_rule.decode_us(rows, gpus, requests, two, **how) / 1e3


def name_of(gpus: int, requests: int, two: bool, context: int = 2048) -> str:
    form = "two batches" if two else "one batch"
    return f"{gpus} GPUs, {requests} requests, {context} context, {form}"


def spread(values: list[float], digits: int = 1) -> dict[str, float]:
    found = {"least": min(values), "median": median(values), "most": max(values)}
    return rounded(found, digits)


# Guards


def frozen() -> dict[str, bool]:
    folder = STUDY.relative_to(REPOSITORY).as_posix()
    touched = git_text(
        "diff-tree", "--no-commit-id", "--name-only", "-r", FREEZE_COMMIT
    ).splitlines()
    rule = EXPECTED["rule_of_a_pass"]
    return {
        "freeze is an ancestor": is_ancestor(FREEZE_COMMIT, "HEAD")
        and git_text("rev-parse", "HEAD") != FREEZE_COMMIT,
        "freeze has the frozen files and the notice only": sorted(touched)
        == sorted(["NOTICE", *(f"{folder}/{name}" for name in FREEZE_LF_SHA256)]),
        "frozen files are unchanged": all(
            digest
            == lf_sha256((STUDY / name).read_bytes())
            == lf_sha256(git("show", f"{FREEZE_COMMIT}:{folder}/{name}"))
            for name, digest in FREEZE_LF_SHA256.items()
        ),
        "the rule of a pass is unchanged": lf_sha256((REPOSITORY / rule["file"]).read_bytes())
        == rule["lf_sha256"],
        "the tree is clean": not git_text("status", "--porcelain"),
    }


def registered_tables(stored: dict[str, Any]) -> dict[str, bool]:
    files = TABLES["h200"]["files"].values()
    return {
        "the tables are the registered ones": stored["files_sha256"]
        == {one["path"]: one["sha256"] for one in files}
        and stored["commit"] == TABLES["commit"],
    }


def not_too_fast(rows: Rows) -> dict[str, float]:
    """The time of a row over what the hardware needs for it, the least of each part."""

    rule, memory = decode_rule, h200_rule.H200_MEMORY
    found: dict[str, list[float]] = {}
    for key, us in rows.items():
        part, *rest = key.split("/")
        if part in rule.MESSAGE_BYTES:
            nodes, tokens = (int(one.split()[0]) for one in rest)
            needs = rule.sent(part, tokens, 1 - 1 / nodes) / rule.NETWORK_BYTES_PER_US
            found.setdefault("exchange over its bytes", []).append(us / needs)
            continue
        if part == "experts" and rest[1] != "uniform":
            continue
        weights = h200_rule.weights_of(key)
        found.setdefault(f"{part} over its weights", []).append(us / (weights / memory))
        # two operations for each weight that a token meets, 1,979 TFLOP/s with FP8
        if part == "experts":
            met = int(rest[2].split()[0]) * rule.TOP_K / int(rest[0].split()[0])
            needs = met * 2 * rule.EXPERT_BYTES / 1979e6
        elif part == "matrix":
            n, k = map(int, rest[2].split(" from "))
            speed = 989e6 if rest[0] == "bfloat16" else 1979e6
            needs = int(rest[1].split()[0]) * 2 * n * k / speed
        else:
            continue
        found.setdefault(f"{part} over its arithmetic", []).append(us / needs)
    return {name: min(ratios) for name, ratios in found.items()}


def between_floor_and_ceiling(rows: Rows) -> tuple[float, float]:
    """The least pass over its floor, and the largest over two of half its size."""

    least, most = [], []
    for gpus, requests, two, nvlink in product(GPUS, BATCHES[1:], (False, True), (False, True)):
        took = ms(rows, gpus, requests, two, nvlink=nvlink)
        least.append(took / (h200_rule.floor_us(gpus, requests, two, nvlink=nvlink) / 1e3))
        most.append(took / (2 * ms(rows, gpus, requests // 2, False, nvlink=nvlink)))
    return min(least), max(most)


def guards(stored: dict[str, Any], rows: Rows) -> dict[str, Any]:
    names = [key for part in h200_rule.keys().values() for key in part]
    command = [sys.executable, str(STUDY / "h200_rule.py")]
    printed = subprocess.run(command, check=True, capture_output=True).stdout
    floors = not_too_fast(rows)
    least, most = between_floor_and_ceiling(rows)
    return {
        "G1": verdict({**frozen(), **registered_tables(stored)}, freeze_commit=FREEZE_COMMIT),
        "G2": verdict(
            {
                "the rows are those of the rule": sorted(rows) == sorted(names),
                "every time is positive": all(0 < us < float("inf") for us in rows.values()),
            },
            rows=len(rows),
        ),
        "G3": verdict(
            {"the registered predictions": json.loads(printed) == EXPECTED["predictions"]}
        ),
        "G4": verdict(
            {name: ratio >= 1 for name, ratio in floors.items()}, least=rounded(floors, 2)
        ),
        "G5": verdict(
            {"above the floor": least >= 1, "below the ceiling": most <= 1},
            least_over_floor=round(least, 2),
            most_over_ceiling=round(most, 2),
        ),
    }


# What the faster memory changes in a single operation


def mechanism(rows: Rows, h100: Rows) -> dict[str, Any]:
    keys = h200_rule.keys()
    same = json.loads((STUDY / "h100_rows.json").read_text(encoding="utf-8"))["rows_us"]
    attention = [key for key in keys["attention"] if key in same]
    vocabulary = [
        decode_rule.product_key(decode_rule.VOCABULARY, t)
        for t in decode_rule.PRODUCT_TOKENS if t <= 128
    ]
    longer = {"h200": [], "h100": []}
    for requests in (1, 2, 4, 8, 16, 32, 64):
        longest = max(
            n for n in decode_rule.contexts(requests)
            if decode_rule.attention_key(requests, n) in same
        )
        for gpu, one in (("h200", rows), ("h100", h100)):
            at = [one[decode_rule.attention_key(requests, n)] for n in (256, longest)]
            longer[gpu].append(at[1] - at[0])
    found = {
        "M1": [h100[key] - rows[key] for key in attention],
        "M2": [
            (h100[key] - rows[key]) * int(key.split("/")[1].split()[0]) / decode_rule.EXPERTS
            for key in keys["experts"]
        ],
        "M3": [h100[key] - rows[key] for key in vocabulary],
        "M4": [rows[key] / h100[key] for key in keys["exchange"]],
        "M5": [sum(longer["h200"]) / sum(longer["h100"])],
    }
    out = {}
    for name, values in found.items():
        limit, middle = SCORED["mechanism"][name], median(values)
        out[name] = verdict(
            {limit["text"]: limit["from"] <= middle <= limit["to"]},
            rows=len(values),
            predicted=limit["predicted"],
            found=round(middle, 3),
            of_the_rows=spread(values, 2),
        )
    out["M5"] |= {
        "rows": 2 * len(longer["h200"]),
        "of_the_rows": spread([a / b for a, b in zip(*longer.values(), strict=True)], 2),
    }
    return out


# What the rule said before


def blind_rows(rows: Rows, before: Rows) -> dict[str, Any]:
    keys = h200_rule.keys()
    groups = {
        "R1": keys["exchange"],
        "R2": keys["experts"],
        "R3": keys["attention"],
        "R4": keys["shared experts"] + keys["matrix"],
    }
    out = {}
    for name, names in groups.items():
        limit = SCORED["blind_rows"][name]
        errors = {key: percent(before[key], rows[key]) for key in names}
        met = [abs(one) <= limit["within_percent"] for one in errors.values()]
        out[name] = verdict(
            {limit["text"]: 100 * sum(met) >= limit["share_percent"] * len(met)},
            rows=len(met),
            within=sum(met),
            error_percent=spread([*errors.values()]),
            missed={
                key: round(one, 1)
                for key, one in errors.items() if abs(one) > limit["within_percent"]
            },
        )
    return out


def blind_passes(rows: Rows, before: Rows) -> dict[str, Any]:
    limit = SCORED["blind_passes"]
    here = {
        "P1": [(*at, 2048) for at in PASSES],
        "P2": [
            (gpus, 64, two, context)
            for gpus, context, two in product(GPUS, (512, 1024, 4096, 8192), (False, True))
        ],
        "P3": [(gpus, requests, True, 2048) for gpus, requests in product(GPUS, BEYOND)],
    }
    out = {}
    for name, passes in here.items():
        errors = {
            name_of(*at, context): percent(
                ms(before, *at, context=context), ms(rows, *at, context=context)
            )
            for *at, context in passes
        }
        out[name] = verdict(
            {limit[name]: all(abs(one) <= limit["within_percent"] for one in errors.values())},
            passes=len(errors),
            within=sum(abs(one) <= limit["within_percent"] for one in errors.values()),
            error_percent=rounded(errors, 2),
        )
    return out


# What the H200 is good for


def older_coverage() -> Any:
    """The decode that the planner had on H200 before, from another engine without a message."""

    database = ExternalOperationDatabase.load(default_artifact_dir())
    return deepseek_v3_h200_coverage(database, "decode", inventory_sha256=MODEL)


def directions(rows: Rows, h100: Rows) -> dict[str, Any]:
    limit = SCORED["directions"]
    saved = {at: -percent(ms(rows, *at), ms(h100, *at)) for at in PASSES}
    gain = {
        name: {gpus: percent(ms(one, gpus, 128, False), ms(one, gpus, 128, True)) for gpus in GPUS}
        for name, one in (("h200", rows), ("h100", h100))
    }
    best = {gpus: h200_rule.best(rows, gpus, 100) for gpus in GPUS}
    context, older = limit["D7"]["context"], older_coverage()
    longer = {
        name_of(gpus, requests, False, context): percent(
            ms(rows, gpus, requests, False, context=context),
            older.term(gpus, requests, context).duration_ps / 1e9,
        )
        for gpus, requests in product((16, 32, 64), BATCHES)
    }
    times = best[16][0] / limit["D6"]["tokens_per_second_and_h100"]
    return {
        "D1": verdict(
            {
                "every pass is shorter": min(saved.values()) > 0,
                "none saves more": max(saved.values()) <= limit["D1"]["percent"],
            },
            saved_percent=spread([*saved.values()]),
        ),
        "D2": verdict(
            {
                f"{requests} requests, {form}": saved[16, requests, two] > saved[64, requests, two]
                for requests, (form, two) in product(BATCHES, FORMS.items())
            }
        ),
        "D3": verdict(
            {
                f"{gpus} GPUs, {form}": saved[gpus, 256, two] < saved[gpus, 16, two]
                for gpus, (form, two) in product(GPUS, FORMS.items())
            }
        ),
        "D4": verdict(
            {
                **{f"{gpus} GPUs": gain["h200"][gpus] > gain["h100"][gpus] for gpus in GPUS},
                "a gain in the place of a loss on 32": gain["h200"][32] > 0 > gain["h100"][32],
            },
            gain_percent={
                name: {f"{gpus} GPUs": round(one, 1) for gpus, one in by_gpus.items()}
                for name, by_gpus in gain.items()
            },
        ),
        "D5": verdict(
            {
                f"{few} before {many} GPUs": best[few][0] > best[many][0]
                for few, many in pairwise(GPUS)
            },
            tokens_per_second_and_gpu={f"{gpus} GPUs": round(best[gpus][0]) for gpus in GPUS},
        ),
        "D6": verdict({"so many times": times >= limit["D6"]["times"]}, times=round(times, 2)),
        "D7": verdict(
            {name: one > 0 for name, one in longer.items()}, longer_percent=rounded(longer, 1)
        ),
    }


# The library


def decode(table: DecodeRows, two: bool, **more: Any) -> DecodeWithExchange:
    return DecodeWithExchange(table, MODEL, two, **more)


def same_as_the_rule(table: DecodeRows, rows: Rows) -> dict[str, Any]:
    limit = SCORED["library"]["L1"]
    largest, passes = 0.0, 0
    for two, nvlink, uneven in product((False, True), (False, True), (0.0, 0.031, 0.119, 0.3)):
        one = decode(table, two, nvlink=nvlink, spread=uneven)
        batches = (4, 6, 16, 50, 64, 128, 200, 256, *((258, 300, 384, 450, 512) if two else (2, 3)))
        for gpus, batch, context in product(GPUS, batches, (1, 300, 2000, 2048)):
            frozen_us = h200_rule.decode_us(
                rows, gpus, batch, two, context=context, spread=uneven, nvlink=nvlink
            )
            largest = max(largest, abs(one.pass_us(gpus, batch, context) / frozen_us - 1))
            passes += 1
    return verdict({limit["text"]: largest <= limit["relative_difference"]}, passes=passes)


ENVELOPE = EnvelopeSpec("h200", 1_979_000_000_000_000, 4_800_000_000_000, 1.0, "FP8, data sheet")
PLANNER_INPUTS = replace(INPUTS, envelopes={**INPUTS.envelopes, "h200": ENVELOPE})


def planner(table: DecodeRows, rows: Rows) -> dict[str, Any]:
    """The planner's time between two tokens, and its best point of each width."""

    scan = ScanInputs(
        estimator_inputs=PLANNER_INPUTS,
        static_rank_bytes_per_pool={"decode": 1},
        device_hbm_capacity_bytes={"h200": h200_rule.H200_CAPACITY},
    )
    steps, floors, points = [], [], {gpus: [] for gpus in GPUS}
    for (form, two), gpus in product(FORMS.items(), GPUS):
        one, pool = decode(table, two), candidate(gpus, device="h200")
        batches = [
            b for b in range(16, 513 if two else 257, 16) if b <= h200_rule.most_requests(gpus)
        ]
        for batch in batches:
            found = estimate_covered_decode_step(pool, batch, PLANNER_INPUTS, one)
            steps.append(
                found.step_ps == round(1e6 * one.pass_us(gpus, batch, 2048))
                and found.kernel_floor.evidence is EvidenceClass.MEASURED_EXTERNAL
            )
            floors.append(found.fabric_floor.duration_ps < found.step_ps)
        points[gpus] += [
            (float(p.y_tokens_per_second_per_gpu), p.batch_per_gpu, form, p.step_ps)
            for p in scan_covered([pool], batches, scan, one).record.candidates[0].points
        ]
    best, same = {}, []
    for gpus, limit in product(GPUS, (50, 100)):
        speed, batch, form, step = max(p for p in points[gpus] if p[3] <= limit * 10**9)
        wanted = h200_rule.best(rows, gpus, limit)
        same.append((batch, form) == wanted[1:] and abs(speed / wanted[0] - 1) < 1e-9)
        best[f"{gpus} GPUs, {limit} ms"] = {
            "tokens_per_second_and_gpu": round(speed),
            "requests": batch,
            "form": form,
            "ms": round(step / 1e9, 1),
        }
    return verdict(
        {
            "the pass is the time between two tokens": all(steps),
            "it is longer than the largest flow": all(floors),
            "the best points are those of the rule": all(same),
        },
        points=len(steps),
        best=best,
    )


def refusals(table: DecodeRows, rows: Rows) -> dict[str, Any]:
    checks, reasons = {}, {}

    def refused(name: str, kind: type[Exception], what: Any) -> None:
        try:
            reasons[name], checks[name] = repr(what()), False
        except (TypeError, ValueError) as refusal:
            reasons[name], checks[name] = str(refusal), type(refusal) is kind

    for name, two, where in (
        ("one node", False, (8, 64, 2048)),
        ("five nodes", False, (40, 64, 2048)),
        ("sixteen nodes", False, (128, 64, 2048)),
        ("one token", False, (64, 1, 2048)),
        ("one token in each of two batches", True, (64, 2, 2048)),
        ("an odd number in two batches", True, (64, 301, 2048)),
        ("more than 256 requests in one batch", False, (64, 257, 1024)),
        ("more than 512 requests in two", True, (64, 514, 1024)),
        ("more than twice the longest context", False, (64, 256, 2049)),
        ("and with 512 requests", True, (64, 512, 2049)),
    ):
        one = decode(table, two)
        refused(name, ServiceNotCovered, lambda one=one, where=where: one.term(*where))
    on_h100 = decode(load_h100_decode_rows(), True)
    for name, pool, one in (
        ("a pool of H100", candidate(64), decode(table, True)),
        ("rows of H100 for a pool of H200", candidate(64, device="h200"), on_h100),
        ("another model", candidate(64, device="h200", model="e" * 64), decode(table, True)),
        ("a shared batch", candidate(64, device="h200", expert=False), decode(table, True)),
    ):
        refused(
            name,
            ValueError,
            lambda pool=pool, one=one: estimate_covered_decode_step(pool, 64, PLANNER_INPUTS, one),
        )
    nobody = DecodeRows.from_rows(rows, source="a GPU without a name", sha256="0" * 64)
    refused("rows of no GPU", TypeError, lambda: decode(nobody, True))
    return verdict(checks, reasons=reasons)


# What has to miss


#: Found with the predictions in the place of the measured rows, before any of those was read
N2_IS_NOT_AS_REGISTERED = (
    "expectations.json divides every row of H100 by the ratio of the memories. Its bar was worked "
    "out with the whole pass divided by it, which is what expectations.md says with 'everything'. "
    "The choice of the experts and a few other times are no rows, because they come from "
    "DeepSeek's trace. With the rows alone the least of the 40 predicted passes is 8.8 percent "
    "too short, and with the whole pass 15.3. So the whole pass is scored here."
)


def controls(rows: Rows, h100: Rows) -> dict[str, Any]:
    limits = EXPECTED["controls_that_have_to_miss"]
    ratio = h200_rule.H100_MEMORY / h200_rule.H200_MEMORY
    memory_only = {key: us * ratio for key, us in h100.items()}
    as_before = [percent(ms(h100, *at), ms(rows, *at)) for at in PASSES]
    too_short = [-percent(ratio * ms(h100, *at), ms(rows, *at)) for at in PASSES]
    rows_only = [-percent(ms(memory_only, *at), ms(rows, *at)) for at in PASSES]
    too_long = sum(one > limits["N1"]["percent"] for one in as_before)
    return {
        "N1": verdict(
            {limits["N1"]["text"]: 100 * too_long > limits["N1"]["share_percent"] * len(PASSES)},
            passes=too_long,
            percent=spread(as_before),
        ),
        "N2": verdict(
            {"every pass is more than this too short": min(too_short) > limits["N2"]["percent"]},
            percent=spread(too_short),
            percent_with_the_rows_only=spread(rows_only),
            not_as_registered=N2_IS_NOT_AS_REGISTERED,
        ),
    }


# The whole study


def decode_on_h100(output: Path) -> subprocess.Popen:
    """Start the study of the decode on H100. It repeats itself if nothing has changed."""

    command = [sys.executable, str(ON_H100 / "run_study.py"), "--output-root", str(output)]
    return subprocess.Popen([*command, "--check"], stdout=subprocess.PIPE, text=True)


def repeated(study: subprocess.Popen) -> dict[str, Any]:
    printed, _ = study.communicate()
    return verdict({"it repeats": study.returncode == 0 and "CHECK_OK" in printed.splitlines()})


def evaluate(folder: Path) -> dict[str, Any]:
    """Everything that this study computes itself, so everything but `L4`."""

    stored = json.loads((folder / "rows.json").read_text(encoding="utf-8"))
    rows, table = stored["rows_us"], load_h200_decode_rows(folder)
    h100 = h200_rule.on_h100()
    before = h200_rule.on_h200(h100)
    return {
        "fatal_guards": guards(stored, rows),
        "mechanism": mechanism(rows, h100),
        "blind_rows": blind_rows(rows, before),
        "blind_passes": blind_passes(rows, before),
        "directions": directions(rows, h100),
        "library": {
            "L1": same_as_the_rule(table, rows),
            "L2": planner(table, rows),
            "L3": refusals(table, rows),
        },
        "controls": controls(rows, h100),
        "answers": h200_rule.answers(rows, h100),
    }


def judged(groups: dict[str, Any]) -> dict[str, Any]:
    held = {
        name: [one["passed"] for one in group.values()]
        for name, group in groups.items() if name != "answers"
    }
    if not all(held["fatal_guards"]):
        status = "VOID"
    else:
        status = "PASS" if all(map(all, held.values())) else "FAIL"
    return {
        "schema": SCHEMA,
        "study_id": EXPECTED["study_id"],
        "tasks": EXPECTED["tasks"],
        "calibration_claim": False,
        "status": status,
        "summary": {name: f"{sum(one)}/{len(one)}" for name, one in held.items()},
        # expectations.md: with these the task is done
        "the_planner_has_its_decode_on_h200": all(held["fatal_guards"]) and all(held["library"]),
        **groups,
        "provenance": {
            "commit": git_text("rev-parse", "HEAD"),
            "python": platform.python_version(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, default=default_h200_decode_rows_dir())
    parser.add_argument("--output-root", type=Path, required=True, help="a new folder outside")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    arguments.output_root.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as folder:
        other = decode_on_h100(Path(folder) / "h100")
        groups = evaluate(arguments.rows)
        groups["library"]["L4"] = repeated(other)
    result = json.loads(json.dumps(judged(groups), sort_keys=True))
    (arguments.output_root / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"status": result["status"], **result["summary"]}, indent=2))
    for line in failures(result):
        print("failed:", line)
    if arguments.check:
        tracked = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
        for one in (result, tracked):
            one.pop("provenance")
        if result != tracked:
            raise SystemExit("this run differs from the tracked results.json")
        print("CHECK_OK")
    elif result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
