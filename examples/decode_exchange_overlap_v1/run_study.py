"""Score the decode with its exchange (CORE-65).

    python run_study.py --output-root DIR [--check] [--rows FOLDER]

The rows are those of this repository, or FOLDER is what read_rows.py wrote. `bars.json` beside
this file has the throughputs of the article's picture that the study of CORE-72 did not write
down. A run takes about a minute, and it needs this repository with its history and a clean
tree. Most of that minute is the study of the planner's coverages, which has to repeat (`L4`).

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
from collections.abc import Iterable
from itertools import pairwise, product
from pathlib import Path
from statistics import fmean, median
from typing import Any

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
CORE72 = STUDY.parent / "published_decode_batch_v1"
COVERAGES = STUDY.parent / "deploy_service_coverage_v1" / "run_study.py"
for place in (str(CORE72), str(STUDY), str(REPOSITORY)):
    if place not in sys.path:
        sys.path.insert(0, place)

import decode_rule
import rule as core72

from examples.kv_movement_v1.run_study import is_ancestor
from examples.vllm_adapter_completeness_v1.run_study import (
    failures,
    git,
    git_text,
    lf_sha256,
    verdict,
)
from simllm.calibration.external_decode_rows import (
    H100DecodeRows,
    default_h100_decode_rows_dir,
    load_h100_decode_rows,
)
from simllm.deploy import (
    BudgetSpec,
    DecodeWithExchange,
    DeploymentCandidate,
    EnvelopeSpec,
    EstimatorInputs,
    FabricSpec,
    ModelRef,
    ModelWork,
    PoolSpec,
    ScanInputs,
    ServiceNotCovered,
    SlaSpec,
    WorkloadPoint,
    estimate_covered_decode_step,
    scan_covered,
)
from simllm.deploy.estimator import EvidenceClass

SCHEMA = "simllm-decode-exchange-overlap-results-v1"
FREEZE_COMMIT = "7fc2363adcafd07051ad40b4dbe496b73735057e"
FREEZE_LF_SHA256 = {
    "decode_rule.py": "ec38b45b4b0de823a0e13ec9ba1668976a1a29ae256a2dab42adb4dad1a26f8e",
    "expectations.json": "84bf5f0f3ceae893a55c10e4ecc9c5bd2833c8c843e9c8a2fb84d7439868b26f",
    "expectations.md": "c5923834fe0b5f8542f10ff83494f657252856a03d480f8e3f5790baae04cb93",
}
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
SCORED = EXPECTED["scored"]
GPUS, FORMS = decode_rule.GPUS, decode_rule.FORMS
BATCHES = (16, 32, 64, 128, 256)
MODEL = "d" * 64  # the planner only compares it
Rows = dict[str, float]


def ms(rows: Rows, gpus: int, requests: int, two: bool, **how: Any) -> float:
    return decode_rule.decode_us(rows, gpus, requests, two, **how) / 1e3


def percent(new: float, old: float) -> float:
    return 100 * (new / old - 1)


def rounded(value: Any, digits: int) -> Any:
    if isinstance(value, dict):
        return {name: rounded(entry, digits) for name, entry in value.items()}
    return round(value, digits)


# Guards


def frozen() -> dict[str, bool]:
    folder = STUDY.relative_to(REPOSITORY).as_posix()
    touched = git_text(
        "diff-tree", "--no-commit-id", "--name-only", "-r", FREEZE_COMMIT
    ).splitlines()
    return {
        "freeze is an ancestor": is_ancestor(FREEZE_COMMIT, "HEAD")
        and git_text("rev-parse", "HEAD") != FREEZE_COMMIT,
        "freeze has the expectations and the rule only": sorted(touched)
        == [f"{folder}/{name}" for name in sorted(FREEZE_LF_SHA256)],
        "frozen files are unchanged": all(
            digest
            == lf_sha256((STUDY / name).read_bytes())
            == lf_sha256(git("show", f"{FREEZE_COMMIT}:{folder}/{name}"))
            for name, digest in FREEZE_LF_SHA256.items()
        ),
        "the tree is clean": not git_text("status", "--porcelain"),
    }


def registered_tables(stored: dict[str, Any]) -> dict[str, bool]:
    tables = EXPECTED["tables"]
    raw = (REPOSITORY / tables["registered_in"]).read_bytes()
    files = json.loads(raw)["tables"]["files"]
    return {
        "the list of tables is unchanged": lf_sha256(raw) == tables["registered_in_lf_sha256"],
        "the tables are the registered ones": stored["files_sha256"]
        == {files[name]["path"]: files[name]["sha256"] for name in tables["files"]},
    }


def not_too_fast(rows: Rows) -> dict[str, float]:
    """The time of a row over what the hardware needs for it, the least of each part."""

    rule = decode_rule
    exchange = [
        rows[rule.exchange_key(what, nodes, t)]
        / (rule.sent(what, t, 1 - 1 / nodes) / rule.NETWORK_BYTES_PER_US)
        for what, nodes, t in product(rule.MESSAGE_BYTES, rule.NODES, rule.EXCHANGE_TOKENS)
    ]
    weights, products = [], []
    for gpus, load, tokens in (
        (gpus, load, tokens)
        for table in (rule.EXPERT_ROWS, rule.OTHER_EXPERT_ROWS)
        for gpus, entries in table.items()
        for _, load, tokens in entries
        if load == "uniform"
    ):
        us = rows[rule.expert_key(gpus, load, tokens)]
        weights.append(us / (rule.EXPERTS / gpus * rule.EXPERT_BYTES / rule.MEMORY_BYTES_PER_US))
        # two operations for each weight, 1,979 TFLOP/s with FP8
        products.append(us / (tokens * rule.TOP_K / gpus * 2 * rule.EXPERT_BYTES / 1979e6))
    return {
        "exchange over its bytes": min(exchange),
        "experts over their weights": min(weights),
        "experts over their products": min(products),
    }


def between_floor_and_ceiling(rows: Rows) -> tuple[float, float]:
    """The least pass over its floor, and the largest over two of half its size."""

    least, most = [], []
    for gpus, requests, two, nvlink in product(GPUS, BATCHES[1:], (False, True), (False, True)):
        took = ms(rows, gpus, requests, two, nvlink=nvlink)
        floor = decode_rule.floor_us(gpus, requests, two, nvlink=nvlink) / 1e3
        least.append(took / floor)
        most.append(took / (2 * ms(rows, gpus, requests // 2, False, nvlink=nvlink)))
    return min(least), max(most)


def guards(stored: dict[str, Any], rows: Rows) -> dict[str, Any]:
    names = [key for part in decode_rule.keys().values() for key in part]
    public = decode_rule.known()
    command = [sys.executable, str(STUDY / "decode_rule.py")]
    printed = subprocess.run(command, check=True, capture_output=True).stdout
    floors = not_too_fast(rows)
    least, most = between_floor_and_ceiling(rows)
    return {
        "G1": verdict({**frozen(), **registered_tables(stored)}, freeze_commit=FREEZE_COMMIT),
        "G2": verdict(
            {
                "the rows are those of the rule": sorted(rows) == sorted(names),
                "every time is positive": all(0 < us < float("inf") for us in rows.values()),
                "the public rows are the same": all(rows[key] == public[key] for key in public),
            },
            rows=len(rows),
            public=len(public),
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


# What the stand-ins said before


def group_of(key: str) -> str:
    part, *rest = key.split("/")
    if part in decode_rule.MESSAGE_BYTES:
        return "B1" if int(rest[1].split()[0]) >= 16 else "B2"
    if part == "attention":
        return "B4" if int(rest[0].split()[0]) >= 16 else "B5"
    return "B3" if part == "experts" else "B6"


def blind_rows(rows: Rows, before: Rows) -> dict[str, Any]:
    limit = SCORED["blind_rows"]
    public = decode_rule.known()
    errors: dict[str, dict[str, float]] = {name: {} for name in limit["groups"]}
    for key, us in rows.items():
        if key not in public:
            errors[group_of(key)][key] = percent(before[key], us)
    out = {}
    for name, found in errors.items():
        met = [abs(one) <= limit["within_percent"] for one in found.values()]
        out[name] = verdict(
            {limit["groups"][name]: 100 * sum(met) >= limit["share_percent"] * len(met)},
            rows=len(met),
            within=sum(met),
            error_percent={
                "least": round(min(found.values()), 1),
                "median": round(median(found.values()), 1),
                "most": round(max(found.values()), 1),
            },
            missed={
                key: round(one, 1)
                for key, one in found.items() if abs(one) > limit["within_percent"]
            },
        )
    return out


def blind_passes(rows: Rows, before: Rows) -> dict[str, Any]:
    limit = SCORED["blind_passes"]
    here = {
        "P1": [(16, b, two, 2048) for b in BATCHES for two in (False, True)],
        "P2": [(32, b, two, 2048) for b in BATCHES for two in (False, True)],
        "P3": [
            (gpus, 64, two, context)
            for gpus in (64, 72) for context in (512, 1024, 4096, 8192) for two in (False, True)
        ],
    }
    out = {}
    for name, passes in here.items():
        errors = {}
        for gpus, requests, two, context in passes:
            form = "two batches" if two else "one batch"
            errors[f"{gpus} GPUs, {requests} requests, {context} context, {form}"] = percent(
                ms(before, gpus, requests, two, context=context),
                ms(rows, gpus, requests, two, context=context),
            )
        out[name] = verdict(
            {limit[name]: all(abs(one) <= limit["within_percent"] for one in errors.values())},
            error_percent=rounded(errors, 2),
        )
    return out


# Where the overlap pays, and what the width, NVLink and the context do


def rises(values: Iterable[float]) -> bool:
    return all(low < high for low, high in pairwise(values))


def directions(rows: Rows) -> dict[str, Any]:
    gain = {
        gpus: {
            b: percent(ms(rows, gpus, b, False), ms(rows, gpus, b, True)) for b in BATCHES[1:]
        }
        for gpus in GPUS
    }
    limit = SCORED["directions"]["D4"]
    one_batch = {b: [ms(rows, gpus, b, False) for gpus in (16, 32, 64)] for b in (32, 256)}
    with_it, without = (
        {
            where: ms(rows, *where, nvlink=nvlink)
            for where in product(GPUS, BATCHES, (False, True))
        }
        for nvlink in (True, False)
    )
    contexts = (512, 1024, 2048, 4096, 8192)
    return {
        "D1": verdict({f"{gpus} GPUs": rises(one.values()) for gpus, one in gain.items()}),
        "D2": verdict(
            {f"{gpus} GPUs, {b} requests": gain[gpus][b] < 0 for gpus in GPUS for b in (32, 64)}
        ),
        "D3": verdict(
            {
                "gains on 64 GPUs": gain[64][128] > 0,
                "gains on 72 GPUs": gain[72][128] > 0,
                "loses on 16 GPUs": gain[16][128] < 0,
            }
        ),
        "D4": verdict(
            {
                **{
                    f"{gpus} GPUs": gain[gpus][256] >= limit["at_least_percent_on_32_64_72_gpus"]
                    for gpus in (32, 64, 72)
                },
                "16 GPUs": gain[16][256] <= limit["at_most_percent_on_16_gpus"],
            }
        ),
        "D5": verdict(
            {
                "32 requests get faster": rises(reversed(one_batch[32])),
                "256 requests get slower": rises(one_batch[256]),
            }
        ),
        "D6": verdict(
            {
                "no pass is longer": all(with_it[at] <= without[at] for at in with_it),
                "256 requests are shorter": all(
                    with_it[at] < without[at] for at in with_it if at[1] == 256
                ),
            }
        ),
        "D7": verdict(
            {
                f"{gpus} GPUs, {form}": rises(
                    ms(rows, gpus, 64, two, context=context) for context in contexts
                )
                for gpus, (form, two) in product(GPUS, FORMS.items())
            }
        ),
    }


# The library


def decode(table: H100DecodeRows, two: bool, **more: Any) -> DecodeWithExchange:
    return DecodeWithExchange(table, MODEL, two, **more)


def same_as_the_rule(table: H100DecodeRows, rows: Rows) -> dict[str, Any]:
    limit = SCORED["library"]["L1"]
    largest, passes = 0.0, 0
    for two, nvlink, spread in product((False, True), (False, True), (0.0, 0.031, 0.119, 0.3)):
        one = decode(table, two, nvlink=nvlink, spread=spread)
        for gpus, batch, context in product(
            GPUS, (2, 4, 6, 16, 32, 50, 64, 96, 128, 200, 256), (1, 300, 2000, 2048)
        ):
            if batch >= 4 or not two:
                frozen_us = decode_rule.decode_us(
                    rows, gpus, batch, two, context=context, spread=spread, nvlink=nvlink
                )
                largest = max(largest, abs(one.pass_us(gpus, batch, context) / frozen_us - 1))
                passes += 1
    published = json.loads((CORE72 / "rows.json").read_text(encoding="utf-8"))["rows_us"]
    from_core72 = {
        f"{batch} requests, {form}": percent(
            decode(table, two, nvlink=False, spread=0.031).pass_us(72, batch, 2048),
            core72.decode_pass(published.__getitem__, batch, two),
        )
        for batch in BATCHES[1:] for form, two in FORMS.items()
    }
    return verdict(
        {
            "the frozen rule": largest <= limit["relative_difference"],
            "the rule of CORE-72": all(
                abs(one) <= limit["percent_from_core72"] for one in from_core72.values()
            ),
        },
        passes=passes,
        percent_from_core72=rounded(from_core72, 3),
    )


def candidate(
    gpus: int, *, device: str = "h100", expert: bool = True, model: str = MODEL
) -> DeploymentCandidate:
    return DeploymentCandidate(
        candidate_id=f"decode-{gpus}",
        model=ModelRef("sglang", "deepseek-ai/DeepSeek-V3", model),
        pools=(
            PoolSpec(
                role="decode",
                engines=1,
                gpus_per_engine=gpus,
                tensor_parallel=1 if expert else gpus,
                pipeline_parallel=1,
                expert_parallel=gpus if expert else 1,
                data_parallel=gpus if expert else 1,
                device=device,
            ),
        ),
        fabric=FabricSpec(400_000_000_000, 450_000_000_000),
        workload=WorkloadPoint(None, 2048, 100, 2048),
        sla=SlaSpec(None, None),
        budget=BudgetSpec(None, None),
    )


#: The network floor of the planner: the bytes of 58 layers for one request. The kernel work is
#: not used, because the pass takes its place.
INPUTS = EstimatorInputs(
    model_work=ModelWork(
        kernel_name="decode_step",
        flops_per_batch_item=1,
        static_logical_hbm_bytes=1,
        dynamic_hbm_bytes_per_batch_item=1,
        logical_collective_bytes_per_gpu_per_batch_item=58 * 8 * 3 * 7168,
        inventory_sha256=MODEL,
        source="examples/decode_exchange_overlap_v1",
    ),
    envelopes={
        name: EnvelopeSpec(name, 1_979_000_000_000_000, 3_350_000_000_000, 1.0, "FP8, data sheet")
        for name in ("h100", "h200")
    },
)


def planner(table: H100DecodeRows, rows: Rows) -> dict[str, Any]:
    """The planner's time between two tokens, and its best point of each width."""

    scan = ScanInputs(
        estimator_inputs=INPUTS,
        static_rank_bytes_per_pool={"decode": 1},
        device_hbm_capacity_bytes={"h100": 80 * 2**30},
    )
    steps, floors, points = [], [], {gpus: [] for gpus in GPUS}
    for form, two in FORMS.items():
        one = decode(table, two)
        for gpus in GPUS:
            batches = [b for b in range(16, 257, 16) if b <= decode_rule.most_requests(gpus)]
            for batch in batches:
                found = estimate_covered_decode_step(candidate(gpus), batch, INPUTS, one)
                steps.append(
                    found.step_ps == round(1e6 * one.pass_us(gpus, batch, 2048))
                    and found.kernel_floor.evidence is EvidenceClass.MEASURED_EXTERNAL
                )
                floors.append(found.fabric_floor.duration_ps < found.step_ps)
            record = scan_covered([candidate(gpus)], batches, scan, one).record
            points[gpus] += [
                (float(p.y_tokens_per_second_per_gpu), p.batch_per_gpu, form, p.step_ps)
                for p in record.candidates[0].points
            ]
    best, same = {}, []
    for gpus, limit in product(GPUS, (50, 100)):
        speed, batch, form, step = max(p for p in points[gpus] if p[3] <= limit * 10**9)
        wanted = decode_rule.best(rows, gpus, limit)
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


def refusals(table: H100DecodeRows) -> dict[str, Any]:
    checks, reasons = {}, {}
    for name, two, where in (
        ("one node", False, (8, 64, 2048)),
        ("five nodes", False, (40, 64, 2048)),
        ("sixteen nodes", False, (128, 64, 2048)),
        ("one token", False, (64, 1, 2048)),
        ("one token in each of two batches", True, (64, 2, 2048)),
        ("an odd number in two batches", True, (64, 33, 2048)),
        ("more than 256 requests", False, (64, 288, 1024)),
        ("more than twice the longest context", False, (64, 256, 2049)),
    ):
        try:
            reasons[name] = str(decode(table, two).term(*where))
            checks[name] = False
        except ServiceNotCovered as refusal:
            reasons[name], checks[name] = str(refusal), True
    for name, other in (
        ("another GPU", candidate(64, device="h200")),
        ("another model", candidate(64, model="e" * 64)),
        ("a group that shares its requests", candidate(64, expert=False)),
    ):
        try:
            found = estimate_covered_decode_step(other, 64, INPUTS, decode(table, True))
            reasons[name], checks[name] = f"{found.step_ps} ps", False
        except ServiceNotCovered as refusal:
            reasons[name], checks[name] = str(refusal), False
        except ValueError as refusal:
            reasons[name], checks[name] = str(refusal), True
    return verdict(checks, reasons=reasons)


# The published run, and what has to miss it


def published_run(rows: Rows, bars: dict[str, Any]) -> dict[str, Any]:
    known = EXPECTED["published_run"]["tokens_per_second_and_node"]
    out = {}
    for name, seen in (("K1", known), ("K2", bars["tokens_per_second_and_node"])):
        limit = SCORED["published_run"][name]["within_percent"]
        errors = {
            f"{batch} requests, {form}": percent(
                8 * int(batch) / ms(rows, 72, int(batch), FORMS[form], nvlink=False) * 1e3, speed
            )
            for form, one in seen.items() for batch, speed in one.items()
        }
        out[name] = verdict(
            {name: abs(one) <= limit for name, one in errors.items()},
            mean_error_percent=round(fmean(map(abs, errors.values())), 1),
            error_percent=rounded(errors, 1),
        )
    out["K2"]["not_as_registered"] = bars["not_as_registered"]
    return out


def controls(rows: Rows) -> dict[str, Any]:
    limits = EXPECTED["controls_that_have_to_miss"]
    run = EXPECTED["published_run"]["tokens_per_second_and_node"]["one batch"]
    silent = {
        key: 0.0 if key.split("/")[0] in decode_rule.MESSAGE_BYTES else us
        for key, us in rows.items()
    }
    alone = ms(silent, 72, 256, False, nvlink=False)
    four = decode_rule.experts(rows, 64, decode_rule.blocks_of(64, 16, decode_rule.RUN))
    like_64 = {
        **rows,
        **{decode_rule.expert_key(16, *row[1:]): four for row in decode_rule.EXPERT_ROWS[16]},
    }
    whole, computing = (ms(one, 72, 32, False, nvlink=False) for one in (rows, silent))
    found = {
        "N1": percent(8 * 256 / alone * 1e3, run["256"]),
        "N2": -percent(ms(like_64, 16, 32, True), ms(rows, 16, 32, True)),
        "N3": percent(whole, max(computing, whole - computing)),
    }
    return {
        name: verdict({limits[name]["text"]: one > limits[name]["percent"]}, percent=round(one, 1))
        for name, one in found.items()
    }


# The whole study


def coverages(output: Path) -> subprocess.Popen:
    """Start the study of the planner's coverages. It repeats itself if nothing has changed."""

    command = [sys.executable, str(COVERAGES), "--output-root", str(output), "--check"]
    return subprocess.Popen(command, stdout=subprocess.PIPE, text=True)


def repeated(study: subprocess.Popen) -> dict[str, Any]:
    printed, _ = study.communicate()
    return verdict({"it repeats": study.returncode == 0 and "CHECK_OK" in printed.splitlines()})


def evaluate(folder: Path, bars: dict[str, Any]) -> dict[str, Any]:
    """Everything that this study computes itself, so everything but `L4`."""

    stored = json.loads((folder / "rows.json").read_text(encoding="utf-8"))
    rows, table = stored["rows_us"], load_h100_decode_rows(folder)
    before = decode_rule.filled(decode_rule.known())
    return {
        "fatal_guards": guards(stored, rows),
        "blind_rows": blind_rows(rows, before),
        "blind_passes": blind_passes(rows, before),
        "directions": directions(rows),
        "library": {
            "L1": same_as_the_rule(table, rows),
            "L2": planner(table, rows),
            "L3": refusals(table),
        },
        "published_run": published_run(rows, bars),
        "controls": controls(rows),
        "answers": decode_rule.predictions(rows),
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
        "the_planner_has_its_exchange": all(held["fatal_guards"])
        and all(held["library"])
        and groups["published_run"]["K1"]["passed"],
        **groups,
        "provenance": {
            "commit": git_text("rev-parse", "HEAD"),
            "python": platform.python_version(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, default=default_h100_decode_rows_dir())
    parser.add_argument("--output-root", type=Path, required=True, help="a new folder outside")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    arguments.output_root.mkdir(parents=True)
    bars = json.loads((STUDY / "bars.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        other = coverages(Path(folder) / "coverages")
        groups = evaluate(arguments.rows, bars)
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
