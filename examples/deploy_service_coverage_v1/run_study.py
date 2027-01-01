"""Score where the planner may interpolate measured service (DEPLOY-4, DEPLOY-5).

    python run_study.py --output-root DIR [--check]

It needs this repository with its history and nothing else. A run takes about a minute.

``--check`` runs everything again and compares with the tracked ``results.json``, except for
``provenance``, which has what belongs to the machine.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import statistics
import sys
from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import cache
from itertools import pairwise, product
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
for place in (str(STUDY), str(REPOSITORY)):
    if place not in sys.path:
        sys.path.insert(0, place)

import predict

from examples.kv_movement_v1.run_study import is_ancestor
from examples.vllm_adapter_completeness_v1.run_study import (
    failures,
    git,
    git_text,
    lf_sha256,
    verdict,
)
from simllm.calibration.batch_service_surface import BatchServicePoint
from simllm.calibration.canonical import canonical_sha256
from simllm.calibration.external_db import ExternalQwen32BPassModel
from simllm.deploy import (
    BudgetSpec,
    DeploymentCandidate,
    EnvelopeSpec,
    EstimatorInputs,
    FabricSpec,
    ModelRef,
    ModelWork,
    PoolSpec,
    ScanInputs,
    SlaSpec,
    WorkloadPoint,
    estimate_prefill_request,
)
from simllm.deploy.estimator import EvidenceClass, TermEstimate
from simllm.deploy.planning_extensions import (
    DeclaredBytePartition,
    estimate_decode_step_with_collective_profile,
    scan_with_collective_profile,
)
from simllm.deploy.service_coverage import (
    ServiceCoverage,
    ServiceNotCovered,
    deepseek_v3_h200_coverage,
    estimate_covered_decode_step,
    estimate_covered_prefill_request,
    qwen3_32b_h200_prefill_coverage,
    scan_covered,
)

SCHEMA = "simllm-deploy-service-coverage-results-v1"
FREEZE_COMMIT = "7b8d33de5641e7a7b95d9c08b62c065115df76cd"
FREEZE_LF_SHA256 = {
    "expectations.json": "e3e7cfd7f3c88ca2f09288af1cfa6e79e56d8a9e0830adf6bef6ac8199e1d656",
    "expectations.md": "94165dd1b0d8f37ef9b5f54ca749330b74afd2ce520890f520e86f064bddbe17",
    "predict.py": "6cb275efa883137f43baea11d41850440a5353e2aebccc3f15429125affa332e",
}
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
PREDICTIONS = EXPECTED["predictions"]
NAMES = tuple(PREDICTIONS)
DECODE = ("deepseek-decode", "deepseek-decode-skewed")
LIMIT_PS = 50 * predict.PS_PER_MS
CONTEXT = 4097
Cell = tuple[int, int, int]

# The model of the landed frontier study, and the file with the numbers of Qwen3-32B-FP8.
LANDED = json.loads(
    (REPOSITORY / "examples/deployment_frontier_v1/expectations.json").read_text("utf-8")
)["model_inventory"]
MODELS = {
    "deepseek": ModelRef("sglang", "deepseek-ai/DeepSeek-V3", LANDED["sha256"]),
    "qwen": ModelRef(
        "vllm",
        "Qwen/Qwen3-32B-FP8",
        "51740b52625002a964e75fddb679e9f8394a08a7d7c62556d2535c3bc60515e3",
    ),
}


# What the study compares: the new code, and the same rows without it


def coverages() -> dict[str, ServiceCoverage]:
    """The coverages that the code under test makes of the tables, with the frozen rule.

    The freeze lets the corners of a box decide. After the first scored run the coverages
    got a second condition, which is switched off here.
    """

    database = predict.database()
    deepseek, qwen = (MODELS[name].inventory_sha256 for name in ("deepseek", "qwen"))
    made = {
        "deepseek-decode": deepseek_v3_h200_coverage(
            database, "decode", inventory_sha256=deepseek
        ),
        "deepseek-decode-skewed": deepseek_v3_h200_coverage(
            database, "decode", inventory_sha256=deepseek, expert_load="power_law_1.2"
        ),
        "deepseek-prefill": deepseek_v3_h200_coverage(
            database, "prefill", inventory_sha256=deepseek
        ),
        "qwen-prefill": qwen3_32b_h200_prefill_coverage(database, inventory_sha256=qwen),
    }
    return {name: replace(coverage, least_share_percent=0) for name, coverage in made.items()}


def landed_qwen_ps(cell: Cell) -> float:
    """A prefill pass of the landed pass model."""

    width, batch, length = cell
    model = ExternalQwen32BPassModel(
        predict.database(),
        tensor_parallel=width,
        kv_cache_quant_mode="fp8",
        fmha_quant_mode="fp8",
    )
    return model.run_context(batch_size=batch, isl=length).total.latency_ms * predict.PS_PER_MS


@cache
def truth(name: str, cell: Cell) -> int | None:
    """A pass as the sum of its rows, composed by the frozen program."""

    rows = [
        predict.measured(name, part, predict.place(name, part, cell))
        for part in predict.COVERAGES[name]["parts"]
    ]
    return None if None in rows else sum(rows)


def error(predicted_ps: int, name: str, cell: Cell) -> float:
    found = truth(name, cell)
    if found is None:
        raise LookupError(f"{name} {cell}: a row is missing")
    return predicted_ps / found - 1


def within(predicted_ps: int, found_ps: int, percent: int = 15) -> bool:
    return abs(predicted_ps - found_ps) * 100 <= percent * found_ps


def percent(part: int, whole: int) -> float:
    return round(100 * part / whole, 2)


def blind(name: str) -> list[tuple[Cell, float, float]]:
    """Every blind pass with its error and the one that was expected."""

    return [
        (tuple(row[:3]), error(row[3], name, tuple(row[:3])), row[4])
        for row in PREDICTIONS[name]["blind"]
    ]


# Guards


def freeze_guard(database_sha256: str) -> dict[str, Any]:
    folder = STUDY.relative_to(REPOSITORY).as_posix()
    touched = git_text(
        "diff-tree", "--no-commit-id", "--name-only", "-r", FREEZE_COMMIT
    ).splitlines()
    locked = EXPECTED["locked_files_lf_sha256"]
    return verdict(
        {
            "freeze is an ancestor": is_ancestor(FREEZE_COMMIT, "HEAD")
            and git_text("rev-parse", "HEAD") != FREEZE_COMMIT,
            "freeze has expectations only": sorted(touched)
            == [f"{folder}/{name}" for name in sorted(FREEZE_LF_SHA256)],
            "expectations are unchanged": all(
                digest
                == lf_sha256((STUDY / name).read_bytes())
                == lf_sha256(git("show", f"{FREEZE_COMMIT}:{folder}/{name}"))
                for name, digest in FREEZE_LF_SHA256.items()
            ),
            "locked files are unchanged": all(
                lf_sha256((REPOSITORY / name).read_bytes()) == digest
                for name, digest in locked.items()
            ),
            "the tree is clean": not git_text("status", "--porcelain"),
            "the database is the registered one": database_sha256
            == EXPECTED["database_payload_sha256"],
        },
        freeze_commit=FREEZE_COMMIT,
        locked_files=len(locked),
    )


def guards(made: dict[str, ServiceCoverage]) -> dict[str, dict[str, Any]]:
    known = [
        (made[name].measured_ps(*row[:3]) or 0) - row[3]
        for name in NAMES
        for row in PREDICTIONS[name]["known"]
    ]
    floors = {
        name: min(
            found / predict.floor_ps(name, cell)
            for cell in passes(made[name])
            if (found := truth(name, cell)) is not None
        )
        for name in NAMES
    }
    return {
        "G1": freeze_guard(predict.database().payload_sha256),
        "G2": verdict({name: predict.predictions(name) == PREDICTIONS[name] for name in NAMES}),
        "G3": verdict(
            {"known passes": max(map(abs, known)) <= 2},
            passes=len(known),
            largest_difference_ps=max(map(abs, known)),
        ),
        "G4": verdict(
            {name: ratio >= 1 for name, ratio in floors.items()},
            smallest_ratio={name: round(ratio, 3) for name, ratio in floors.items()},
        ),
    }


# Identities


def passes(coverage: ServiceCoverage) -> Iterable[Cell]:
    return product(*(coverage.steps(axis) for axis in ("width", "batch", "length")))


def answer(coverage: ServiceCoverage, cell: Cell) -> int | None:
    """What the coverage serves, or None if it refuses."""

    try:
        return coverage.service(*cell).duration_ps
    except ServiceNotCovered:
        return None


def predicted_as_frozen(made: dict[str, ServiceCoverage]) -> dict[str, Any]:
    differences, extra = {}, {}
    for name in NAMES:
        rows = [
            row for kind, rows in PREDICTIONS[name].items() if kind != "not predicted"
            for row in rows
        ]
        found = [made[name].interpolated_ps(*row[:3], known_only=True) for row in rows]
        differences[name] = [
            math.inf if ps is None else abs(ps - row[3])
            for ps, row in zip(found, rows, strict=True)
        ]
        extra[name] = sum(
            made[name].interpolated_ps(*cell, known_only=True) is not None
            for cell in PREDICTIONS[name]["not predicted"]
        )
    limit = EXPECTED["families"]["I1"]["within_ps"]
    return verdict(
        {
            "every prediction": all(max(rows) <= limit for rows in differences.values()),
            "nothing for the others": not any(extra.values()),
        },
        predictions=sum(map(len, differences.values())),
        largest_difference_ps=max(map(max, differences.values())),
    )


def served_as_measured(made: dict[str, ServiceCoverage]) -> dict[str, Any]:
    checks, count, largest = {}, {}, 0
    for name, coverage in made.items():
        rows = [(cell, truth(name, cell)) for cell in passes(coverage)]
        measured = [(cell, ps) for cell, ps in rows if ps is not None]
        served = [coverage.service(*cell) for cell, _ in measured]
        largest = max(
            [largest]
            + [
                abs(one.duration_ps - ps)
                for one, (_, ps) in zip(served, measured, strict=True)
            ]
        )
        checks[f"{name}: every measured pass is served as measured"] = all(
            one.measured for one in served
        )
        checks[f"{name}: no other pass is called measured"] = all(
            coverage.measured_ps(*cell) is None for cell, ps in rows if ps is None
        )
        count[name] = len(measured)
    checks["as the sum of its rows"] = largest <= EXPECTED["families"]["I2"]["within_ps"]
    return verdict(checks, passes=count, largest_difference_ps=largest)


def qwen_as_landed(made: dict[str, ServiceCoverage]) -> dict[str, Any]:
    coverage = made["qwen-prefill"]
    differences = [
        abs(ps - landed_qwen_ps(cell))
        for cell in passes(coverage)
        if (ps := coverage.measured_ps(*cell)) is not None
    ]
    return verdict(
        {"every pass": max(differences) <= EXPECTED["families"]["I3"]["within_ps"]},
        passes=len(differences),
        largest_difference_ps=round(max(differences), 2),
    )


def full_boxes(name: str) -> list[tuple[tuple[int, int], ...]]:
    """The boxes of neighbouring steps whose eight passes were all predicted."""

    steps = [predict.COVERAGES[name][axis] for axis in ("widths", "batches", "lengths")]
    rows = PREDICTIONS[name]
    possible = {
        tuple(row[:3]) for kind, kept in rows.items() if kind != "not predicted" for row in kept
    }
    return [
        box
        for box in product(*(tuple(pairwise(axis)) for axis in steps))
        if possible.issuperset(product(*box))
    ]


def middles(box: tuple[tuple[int, int], ...]) -> list[Cell]:
    """The middle of a box. Nothing lies between 1 and 2 requests, so then it is two faces."""

    inside = []
    for low, high in box:
        middle = round(math.sqrt(low * high))
        inside.append((middle,) if low < middle < high else (low, high))
    return list(product(*inside))


def frozen_ps(name: str) -> dict[Cell, int]:
    return {
        tuple(row[:3]): row[3]
        for kind, rows in PREDICTIONS[name].items()
        if kind != "not predicted"
        for row in rows
    }


def boxes(
    name: str, coverage: ServiceCoverage, found: Callable[[Cell], int | None]
) -> tuple[list[bool], list[bool]]:
    """Box by box whether the coverage answers, and whether every corner was met."""

    frozen = frozen_ps(name)
    corners = {cell: within(ps, found(cell)) for cell, ps in frozen.items()}
    whole = full_boxes(name)
    return (
        [all(answer(coverage, cell) is not None for cell in middles(box)) for box in whole],
        [all(corners[cell] for cell in product(*box)) for box in whole],
    )


def answers_in_boxes(
    made: dict[str, ServiceCoverage], served: dict[str, tuple[list[bool], list[bool]]]
) -> dict[str, Any]:
    checks = {name: answers == met for name, (answers, met) in served.items()}
    for name in NAMES:
        counted = predict.boxes(
            name,
            lambda cell, name=name: within(predict.predicted(name, cell)[0], truth(name, cell)),
        )
        checks[f"{name}: the frozen program counts the same"] = counted == (
            len(served[name][1]),
            sum(served[name][1]),
        )
    return verdict(checks, boxes={name: len(answers) for name, (answers, _) in served.items()})


def leaves(value: Any, path: tuple = ()) -> Iterable[tuple]:
    if isinstance(value, dict):
        for name, inner in value.items():
            yield from leaves(inner, (*path, name))
    elif isinstance(value, list):
        for index, inner in enumerate(value):
            yield from leaves(inner, (*path, index))
    else:
        yield path


def changed(value: Any) -> Any:
    if isinstance(value, int):
        return value + 1
    return ("0" if value[0] != "0" else "1") + value[1:]


def refuses(form: dict[str, Any]) -> bool:
    try:
        ServiceCoverage.from_json(form)
    except (TypeError, ValueError):
        return True
    return False


def signed_again(form: dict[str, Any]) -> dict[str, Any]:
    content = {name: value for name, value in form.items() if name != "coverage_sha256"}
    return {**content, "coverage_sha256": canonical_sha256(content)}


#: a held-out row of every kind, by coverage, part and place
WRONG_ROWS = (
    ("deepseek-decode", "attention", (256, 32769)),
    ("deepseek-decode", "experts", (16, 1024)),
    ("deepseek-decode-skewed", "experts", (64, 2048)),
    ("deepseek-prefill", "attention", (2, 1024)),
    ("qwen-prefill", "tokens", (4, 4096)),
)


def json_forms(
    made: dict[str, ServiceCoverage], served: dict[str, tuple[list[bool], list[bool]]]
) -> dict[str, Any]:
    checks, tried, lost = {}, 0, {}
    for name, coverage in made.items():
        form = json.loads(json.dumps(coverage.to_json()))
        again = ServiceCoverage.from_json(form)
        checks[f"{name}: comes back"] = again == coverage and again.sha256 == coverage.sha256
        accepted = []
        for path in leaves(form):
            other = copy.copy(form)
            at = other
            for step in path[:-1]:
                at[step] = copy.copy(at[step])
                at = at[step]
            at[path[-1]] = changed(at[path[-1]])
            tried += 1
            if not refuses(other):
                accepted.append(path)
        checks[f"{name}: refuses every changed value"] = not accepted
    for name, part, place in WRONG_ROWS:
        form = json.loads(json.dumps(made[name].to_json()))
        rows = next(entry for entry in form["parts"] if entry["name"] == part)["rows"]
        row = next(row for row in rows if tuple(row[0]) == place)
        row[1] *= 10
        wrong = ServiceCoverage.from_json(signed_again(form))
        answers, met = boxes(name, wrong, lambda cell, wrong=wrong: wrong.measured_ps(*cell))
        at_row = [
            any(wrong.places(*cell)[part] == place for cell in product(*box))
            for box in full_boxes(name)
        ]
        before = served[name][0]
        label = f"{name}, {part} {list(place)}"
        checks[f"{label}: the boxes at the row are lost"] = not any(
            now for now, here in zip(answers, at_row, strict=True) if here
        )
        checks[f"{label}: all others stay"] = all(
            now == then
            for now, then, here in zip(answers, before, at_row, strict=True)
            if not here
        )
        checks[f"{label}: as an independent count says"] = answers == met
        lost[label] = sum(before) - sum(answers)
    return verdict(checks, changed_values=tried, boxes_lost=lost)


# The planner


def candidate(name: str, width: int, *, context: int = CONTEXT, prompt: int = 1024):
    decode = name in DECODE
    shared = name == "qwen-prefill"
    return DeploymentCandidate(
        candidate_id=f"{name}-{width}",
        model=MODELS["qwen" if shared else "deepseek"],
        pools=(
            PoolSpec(
                role="decode" if decode else "prefill",
                engines=1,
                gpus_per_engine=width,
                tensor_parallel=width if shared else 1,
                pipeline_parallel=1,
                expert_parallel=1 if shared else width,
                data_parallel=1 if shared else width,
                device="h200",
            ),
            *(
                ()
                if decode
                else (
                    PoolSpec(
                        role="decode",
                        engines=1,
                        gpus_per_engine=8,
                        tensor_parallel=8,
                        pipeline_parallel=1,
                        expert_parallel=1,
                        data_parallel=1,
                        device="h200",
                    ),
                )
            ),
        ),
        fabric=FabricSpec(
            inter_node_bits_per_second=predict.PORT_BITS,
            intra_node_bytes_per_second=predict.NODE_BYTES,
        ),
        workload=WorkloadPoint(
            arrival_rate_rps=None,
            prompt_tokens=prompt,
            output_tokens=256,
            kv_context_tokens=context,
        ),
        sla=SlaSpec(tpot_target_ps=LIMIT_PS, ttft_target_ps=None),
        budget=BudgetSpec(max_gpus=None, max_nodes=None),
    )


def estimator_inputs(name: str, **more: Any) -> EstimatorInputs:
    return EstimatorInputs(
        model_work=ModelWork(
            kernel_name="decode_step",
            flops_per_batch_item=LANDED["flops_per_batch_item"],
            static_logical_hbm_bytes=LANDED["static_logical_hbm_bytes"],
            dynamic_hbm_bytes_per_batch_item=LANDED["dynamic_hbm_bytes_per_batch_item"],
            logical_collective_bytes_per_gpu_per_batch_item=LANDED["network_geometry"][
                "logical_collective_bytes_per_gpu_per_batch_item"
            ],
            inventory_sha256=MODELS[
                "qwen" if name == "qwen-prefill" else "deepseek"
            ].inventory_sha256,
            source="examples/deployment_frontier_v1/expectations.json",
        ),
        envelopes={
            "h200": EnvelopeSpec(
                device="h200",
                peak_flops_per_second=1_979_000_000_000_000,
                hbm_bytes_per_second=4_800_000_000_000,
                efficiency=1.0,
                source="H200 data sheet, FP8",
            )
        },
        **more,
    )


def outcome(function: Callable, *arguments: Any, **more: Any) -> str:
    """What a call gives, or how it refuses, as text."""

    try:
        return repr(function(*arguments, **more))
    except (TypeError, ValueError) as refusal:
        return f"{type(refusal).__name__}: {refusal}"


def landed_outside(made: dict[str, ServiceCoverage]) -> dict[str, Any]:
    """Pairs of calls that have to give the same, character by character."""

    same: dict[str, list[bool]] = {}

    def compare(group: str, new: str, landed: str) -> None:
        same.setdefault(group, []).append(new == landed)

    handoff = {"handoff_ps": 1_000_000, "handoff_source": "declared for this study"}
    declared = {
        32: DeclaredBytePartition(4, 3, "declared for this study"),
        128: DeclaredBytePartition(16, 15, "declared for this study"),
    }
    for name in DECODE:
        for width, batch in product((2, 8, 12, 16, 32, 64, 72, 128, 144), (1, 20, 32, 600)):
            chosen, inputs = candidate(name, width), estimator_inputs(name)
            for partitions in (None, declared):
                landed = outcome(
                    estimate_decode_step_with_collective_profile,
                    chosen, batch, inputs, declared_byte_partitions=partitions,
                )
                compare(
                    "decode without a coverage",
                    outcome(
                        estimate_covered_decode_step,
                        chosen, batch, inputs, declared_byte_partitions=partitions,
                    ),
                    landed,
                )
                if answer(made[name], (width, batch, CONTEXT)) is None:
                    compare(
                        "decode outside the coverage",
                        outcome(
                            estimate_covered_decode_step,
                            chosen, batch, inputs, made[name],
                            declared_byte_partitions=partitions,
                        ),
                        landed,
                    )
        for batch, evidence in product(
            (1, 12, 32, 600), (EvidenceClass.DECLARED, EvidenceClass.MEASURED_EXTERNAL)
        ):
            chosen = candidate(name, 8)
            inputs = estimator_inputs(name, **surfaces_of_eight(made[name], evidence))
            compare(
                "decode with a declared surface",
                outcome(estimate_covered_decode_step, chosen, batch, inputs, made[name]),
                outcome(estimate_decode_step_with_collective_profile, chosen, batch, inputs),
            )
        scan = ScanInputs(
            estimator_inputs=estimator_inputs(name),
            static_rank_bytes_per_pool=lambda one: {
                pool.role: predict.weights(pool.gpus_per_engine) for pool in one.pools
            },
            device_hbm_capacity_bytes={"h200": predict.GPU_BYTES},
        )
        chosen = [candidate(name, width) for width in (8, 16, 72)]
        compare(
            "a scan without a coverage",
            repr(scan_covered(chosen, (1, 8, 32), scan).record),
            repr(scan_with_collective_profile(chosen, (1, 8, 32), scan)),
        )
    for name, width, prompt in (
        ("deepseek-prefill", 8, 1024), ("deepseek-prefill", 8, 100), ("deepseek-prefill", 1, 1024),
        ("qwen-prefill", 4, 3000), ("qwen-prefill", 4, 9000), ("qwen-prefill", 16, 1024),
    ):
        chosen = candidate(name, width, prompt=prompt)
        service = TermEstimate(7_000_000_000, EvidenceClass.DECLARED, "declared for this study")
        bare = estimator_inputs(name, **handoff)
        with_service = estimator_inputs(name, prefill_service=service, **handoff)
        for inputs in (bare, with_service):
            compare(
                "prefill without a coverage",
                outcome(estimate_covered_prefill_request, chosen, inputs),
                outcome(estimate_prefill_request, chosen, inputs),
            )
        compare(
            "prefill with a declared service",
            outcome(estimate_covered_prefill_request, chosen, with_service, made[name]),
            outcome(estimate_prefill_request, chosen, with_service),
        )
        if answer(made[name], (width, 1, prompt)) is None:
            compare(
                "prefill outside the coverage",
                outcome(estimate_covered_prefill_request, chosen, bare, made[name]),
                outcome(estimate_prefill_request, chosen, bare),
            )
    return verdict(
        {group: all(pairs) for group, pairs in same.items()},
        calls={group: len(pairs) for group, pairs in same.items()},
    )


def surfaces_of_eight(
    coverage: ServiceCoverage, evidence: EvidenceClass
) -> dict[str, Any]:
    """A batch surface as a caller gives it today, for groups of 8 GPUs."""

    return {
        "surfaces": tuple(
            BatchServicePoint(
                batch_size=batch,
                duration_ps=coverage.service(8, batch, CONTEXT).duration_ps,
                uncertainty_fraction=0.0,
                entry_key_sha256=canonical_sha256(["a row of the caller", batch]),
                evidence_class="MEASURED-EXTERNAL",
            )
            for batch in (1, 8, 32)
        ),
        "surface_evidence": evidence,
        "surface_source": "declared for this study",
    }


def refusals(made: dict[str, ServiceCoverage]) -> dict[str, Any]:
    """The planner refuses the listed requests, and who has the reason."""

    checks, reasons = {}, {}
    for name, width, batch, length, why in EXPECTED["refusals"]:
        if name in DECODE:
            planned = outcome(
                estimate_covered_decode_step,
                candidate(name, width, context=length), batch, estimator_inputs(name), made[name],
            )
        else:
            planned = outcome(
                estimate_covered_prefill_request,
                candidate(name, width, prompt=length), estimator_inputs(name), made[name],
                prompts_per_pass=batch,
            )
        label = f"{name}: {why}"
        checks[label] = planned.startswith("ValueError: ")
        reasons[label] = f"planner: {planned.removeprefix('ValueError: ')}"
        try:
            made[name].service(width, batch, length)
        except ServiceNotCovered as refusal:
            reasons[label] = f"coverage: {refusal}"
    return verdict(checks, reasons=reasons)


# How well the known rows predict the blind ones


def blind_passes() -> dict[str, dict[str, Any]]:
    families = EXPECTED["families"]
    rows = {name: blind(name) for name in NAMES}
    found = {}
    for family, name in zip(("H1", "H2", "H3", "H4"), NAMES, strict=True):
        errors = [one for _, one, _ in rows[name]]
        met = sum(
            within(row[3], truth(name, tuple(row[:3]))) for row in PREDICTIONS[name]["blind"]
        )
        found[family] = verdict(
            {
                "enough passes": percent(met, len(errors))
                >= families[family]["at_least_percent"]
            },
            passes=len(errors),
            within_15_percent=met,
            share_percent=percent(met, len(errors)),
            median_error_percent=round(100 * statistics.median(map(abs, errors)), 2),
            largest_error_percent=round(100 * max(map(abs, errors)), 2),
        )
    every = [(name, *row) for name in NAMES for row in rows[name]]
    bent = [(one, due) for _, _, one, due in every if due >= 0.02]
    found["H5"] = verdict(
        {
            "enough passes": percent(sum(one > 0 for one, _ in bent), len(bent))
            >= families["H5"]["at_least_percent"]
        },
        passes=len(bent),
        too_long=sum(one > 0 for one, _ in bent),
    )
    near = sum(abs(one - due) <= 0.05 for _, _, one, due in every)
    found["H6"] = verdict(
        {"enough passes": percent(near, len(every)) >= families["H6"]["at_least_percent"]},
        passes=len(every),
        within_5_points=near,
        share_percent=percent(near, len(every)),
    )
    missed = {
        name: [[*cell, round(100 * one, 2)] for cell, one, _ in rows[name] if abs(one) > 0.15]
        for name in NAMES
    }
    found["H7"] = verdict(
        {
            "16 or 64 GPUs and 64 or more requests": all(
                width in (16, 64) and batch >= 64
                for width, batch, _, _ in missed["deepseek-decode"]
            )
        },
        beyond_15_percent=missed,
    )
    return found


def served_boxes(served: dict[str, tuple[list[bool], list[bool]]]) -> dict[str, Any]:
    limits = EXPECTED["families"]["H8"]["between"]
    counts = {name: [sum(answers), len(answers)] for name, (answers, _) in served.items()}
    return verdict(
        {
            name: limits[name][0] <= count <= limits[name][1] and whole == limits[name][2]
            for name, (count, whole) in counts.items()
        },
        answered_of=counts,
    )


STEPS_BETWEEN = (48, 80, 96, 160, 192, 320, 384, 768, 1536, 3072, 6144, 12288)
PROMPTS_BETWEEN = (1536, 3072, 6144)


def between_the_steps(made: dict[str, ServiceCoverage]) -> dict[str, dict[str, Any]]:
    """Rows that are in neither half, from the finished tables."""

    families = EXPECTED["families"]
    experts = []
    for name in DECODE:
        for width, tokens in product(predict.DEEPSEEK_WIDTHS, STEPS_BETWEEN):
            found = predict.measured(name, "experts", (width, tokens))
            if found is not None:
                said = made[name].part_ps("experts", (width, tokens))
                experts.append((said, found))
    near, met = (sum(within(*pair, limit) for pair in experts) for limit in (5, 15))
    prompts = []
    for name in ("deepseek-prefill", "qwen-prefill"):
        plan = predict.COVERAGES[name]
        for width, batch, length in product(plan["widths"], plan["batches"], PROMPTS_BETWEEN):
            tokens = batch * length
            fits = tokens <= 32768 if name == "qwen-prefill" else tokens * width <= 16384
            found = truth(name, (width, batch, length)) if fits else None
            if found is not None:
                said = made[name].interpolated_ps(width, batch, length)
                prompts.append((said, found))
    off = sorted(abs(said / found - 1) for said, found in prompts)
    return {
        "F1": verdict(
            {
                "rows": len(experts) == families["F1"]["rows"],
                "within 5 percent": percent(near, len(experts))
                >= families["F1"]["at_least_percent"],
                "within 15 percent": percent(met, len(experts))
                >= families["F1"]["within_15_at_least_percent"],
            },
            rows=len(experts),
            within_5_percent=near,
            within_15_percent=met,
            largest_error_percent=round(
                100 * max(abs(said / found - 1) for said, found in experts), 2
            ),
        ),
        "F2": verdict(
            {
                "passes": len(prompts) == families["F2"]["passes"],
                "within 10 percent": off[-1] * 100 <= families["F2"]["within_percent"],
                "half of them within 3": 100 * statistics.median(off)
                < families["F2"]["median_below_percent"],
            },
            passes=len(prompts),
            median_error_percent=round(100 * statistics.median(off), 2),
            largest_error_percent=round(100 * off[-1], 2),
        ),
    }


# What the planner answers


def best_widths(made: dict[str, ServiceCoverage]) -> dict[str, dict[str, dict[str, Any]]]:
    """The most requests on a GPU with a token every 50 ms, for every width."""

    found: dict[str, dict[str, dict[str, Any]]] = {}
    for name in DECODE:
        found[name] = {}
        for width in map(int, EXPECTED["planner"][name]):
            room = (predict.GPU_BYTES - predict.weights(width)) // (CONTEXT * predict.CACHED)
            scan = scan_covered(
                [candidate(name, width)],
                range(1, min(512, room) + 1),
                ScanInputs(
                    estimator_inputs=estimator_inputs(name),
                    static_rank_bytes_per_pool={"decode": predict.weights(width)},
                    device_hbm_capacity_bytes={"h200": predict.GPU_BYTES},
                ),
                made[name],
            )
            points = scan.record.candidates[0].points
            best = max(
                (point for point in points if point.step_ps <= LIMIT_PS),
                key=lambda point: point.batch_per_gpu,
            )
            found[name][str(width)] = {
                "requests": best.batch_per_gpu,
                "tokens_per_second_per_gpu": round(float(best.y_tokens_per_second_per_gpu)),
                "room_for_requests": room,
                "covered_batches": len(points),
                "refused_batches": len(scan.refused),
            }
    return found


def planner(made: dict[str, ServiceCoverage]) -> dict[str, dict[str, Any]]:
    families, plan = EXPECTED["families"], best_widths(made)
    rate = {
        name: {width: one["tokens_per_second_per_gpu"] for width, one in rows.items()}
        for name, rows in plan.items()
    }
    best = {name: max(rows, key=rows.get) for name, rows in rate.items()}
    ratio = round(rate[DECODE[1]][best[DECODE[1]]] / rate[DECODE[0]][best[DECODE[0]]], 3)
    wide = candidate("deepseek-decode", 72, context=2000)
    step = estimate_covered_decode_step(
        wide, 32, estimator_inputs("deepseek-decode"), made["deepseek-decode"]
    ).step_ps
    landed = estimate_decode_step_with_collective_profile(
        wide, 32, estimator_inputs("deepseek-decode")
    ).step_ps
    prompts = {
        width: estimate_covered_prefill_request(
            candidate("qwen-prefill", int(width), prompt=3000),
            estimator_inputs("qwen-prefill", handoff_ps=0, handoff_source="none"),
            made["qwen-prefill"],
        ).step_ps
        for width in families["N4"]["expected_ps"]
    }
    return {
        "N1": verdict(
            {
                f"{name}, {width} GPUs": within(
                    found,
                    EXPECTED["planner"][name][width]["tokens_per_second_per_gpu"],
                    families["N1"]["within_percent"],
                )
                for name, rows in rate.items()
                for width, found in rows.items()
            }
            | {
                f"{name}, best width": int(best[name]) in families["N1"]["best_width"][name]
                for name in DECODE
            },
            planner=plan,
            best_width=best,
        ),
        "N2": verdict(
            {"between": families["N2"]["between"][0] <= ratio <= families["N2"]["between"][1]},
            ratio=ratio,
        ),
        "N3": verdict(
            {
                "the step": within(
                    step, families["N3"]["expected_ps"], families["N3"]["within_percent"]
                ),
                "times the landed estimate": families["N3"]["times_between"][0]
                <= step / landed
                <= families["N3"]["times_between"][1],
            },
            step_ps=step,
            landed_step_ps=landed,
            times_the_landed_estimate=round(step / landed, 3),
        ),
        "N4": verdict(
            {
                f"{width} GPUs": within(
                    found,
                    families["N4"]["expected_ps"][width],
                    families["N4"]["within_percent"],
                )
                for width, found in prompts.items()
            },
            prefill_ps=prompts,
        ),
    }


# Controls


def controls() -> dict[str, dict[str, Any]]:
    """Two ways to do without the widths, which the 15 percent have to refuse."""

    name = "deepseek-decode"
    eight, two_widths = [], []
    for width, batch, length in predict.cells(name):
        found = truth(name, (width, batch, length))
        if width != 8 and (one_surface := truth(name, (8, batch, length))) is not None:
            eight.append(within(one_surface, found))
        ends = [truth(name, (end, batch, length)) for end in (2, 128)]
        if width not in (2, 128) and None not in ends:
            said = 0
            for part, (_, grid) in predict.COVERAGES[name]["parts"].items():
                at = predict.place(name, part, (width, batch, length))
                sides = [
                    (2, 128) if axis == "width" else (step,)
                    for axis, step in zip(grid, at, strict=True)
                ]
                said += predict.power_law(
                    at, sides, lambda corner, part=part: predict.measured(name, part, corner)
                )
            two_widths.append(within(said, found))
    limits = EXPECTED["controls"]
    return {
        key: verdict(
            {"the limit refuses it": percent(sum(met), len(met)) < limits[key]["below_percent"]},
            passes=len(met),
            within_15_percent=sum(met),
            share_percent=percent(sum(met), len(met)),
        )
        for key, met in (("C1", eight), ("C2", two_widths))
    }


# The whole study


def by_width(name: str) -> dict[str, dict[str, Any]]:
    """The errors of the blind passes of each width."""

    found: dict[int, list[float]] = {}
    for (width, _, _), one, _ in blind(name):
        found.setdefault(width, []).append(one)
    return {
        str(width): {
            "passes": len(errors),
            "within_15_percent": sum(abs(one) <= 0.15 for one in errors),
            "median_error_percent": round(100 * statistics.median(map(abs, errors)), 2),
            "lowest_percent": round(100 * min(errors), 2),
            "highest_percent": round(100 * max(errors), 2),
        }
        for width, errors in sorted(found.items())
    }


def evaluate() -> dict[str, Any]:
    made = coverages()
    served = {
        name: boxes(name, made[name], lambda cell, name=name: truth(name, cell))
        for name in NAMES
    }
    groups = {
        "fatal_guards": guards(made),
        "families": {
            "I1": predicted_as_frozen(made),
            "I2": served_as_measured(made),
            "I3": qwen_as_landed(made),
            "I4": answers_in_boxes(made, served),
            "I5": json_forms(made, served),
            "I6": landed_outside(made),
            "I7": refusals(made),
            **blind_passes(),
            "H8": served_boxes(served),
            **between_the_steps(made),
            **planner(made),
        },
        "controls": controls(),
    }
    summary = {
        name: f"{sum(one['passed'] for one in group.values())}/{len(group)}"
        for name, group in groups.items()
    }
    passed = {name: all(one["passed"] for one in group.values()) for name, group in groups.items()}
    if not passed["fatal_guards"]:
        status = "VOID"
    else:
        status = "PASS" if all(passed.values()) else "FAIL"
    return {
        "schema": SCHEMA,
        "study_id": EXPECTED["study_id"],
        "tasks": EXPECTED["tasks"],
        "calibration_claim": False,
        "status": status,
        "summary": summary,
        **groups,
        "observed": {
            "coverage_sha256": {name: coverage.sha256 for name, coverage in made.items()},
            "rows": {
                name: {part.name: len(part.rows) for part in coverage.parts}
                for name, coverage in made.items()
            },
            "blind_passes_by_width": {name: by_width(name) for name in NAMES},
        },
        "provenance": {"python": platform.python_version()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, required=True, help="a new folder outside")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    arguments.output_root.mkdir(parents=True)
    # the same types that a file gives back
    result = json.loads(json.dumps(evaluate(), sort_keys=True))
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
