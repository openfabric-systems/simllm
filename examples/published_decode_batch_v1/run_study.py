"""Score the rule against the two published decode runs (CORE-72).

    python run_study.py --statistics attachment_ep_statistics.zip --output-root DIR [--check]

`rows.json` beside this file has the rows that read_tables.py took out of the public tables.
The archive with the expert statistics is the one of `other_sources` in expectations.json. A
run takes seconds, and it needs this repository with its history.

``--check`` runs everything again and compares with the tracked `results.json`, except for
``provenance``. It works without the archive too. Then it cannot repeat loads.py, and
``provenance`` says so.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parent
REPOSITORY = STUDY.parents[1]
for place in (str(STUDY), str(REPOSITORY)):
    if place not in sys.path:
        sys.path.insert(0, place)

import rule

from examples.kv_movement_v1.run_study import is_ancestor
from examples.vllm_adapter_completeness_v1.run_study import (
    failures,
    git,
    git_text,
    lf_sha256,
    verdict,
)

SCHEMA = "simllm-published-decode-batch-results-v1"
FREEZE_COMMIT = "6dc40f0175c8add128b4083c5596b4e5e5e53078"
FREEZE_LF_SHA256 = {
    "before_the_run.py": "df5f77971995fd86603163008a239a67a2e3096dbfe38babd1d9704158e6e48c",
    "expectations.json": "387ddc328cd49b6e0049c2a24fd979ea1039ee99270cb621574382f5084e4823",
    "expectations.md": "6679eab998357e943e326c171e3a8c300175743e9d75e70cd8ebd7c196aa94b5",
    "loads.py": "eed8bd3182ddac17b347d4448d3eda46954c1d9c14e37a1796b39f3aed8b9151",
    "rule.py": "dc1112ad8a58cc8f49323624750f30285c38b3adab5cf59f33e3601fd63f4edc",
}
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
SCORED = EXPECTED["scored"]
STANDARD, MTP = "standard", "simulated MTP"


# The second calculation. It takes its constants from expectations.json, counts in fractions
# and runs the published order of the stages one after the other.


def exact(number: float) -> Fraction:
    return Fraction(repr(number))


class SecondCalculation:
    def __init__(self, rows: dict[str, float], assumption: str = "") -> None:
        self.rows = {key: exact(value) for key, value in rows.items()}
        self.constants = {name: entry.get("us") for name, entry in EXPECTED["constants"].items()}
        self.assumption = assumption
        self.later = assumption == "attention and experts of SGLang 0.5.10"
        self.even = assumption == "every GPU equally busy"

    def constant(self, name: str) -> Fraction:
        return exact(self.constants[name])

    def busiest(self, tokens: int) -> dict[str, Fraction]:
        runs = EXPECTED["loads"]["runs"][str(tokens)]
        test = exact(EXPECTED["loads"]["exchange_test"][str(tokens)])
        load = Fraction(1) if self.even else exact(runs["busiest_over_mean"])
        blocks = Fraction(tokens * 2, 128) if self.even else exact(runs["blocks_of_the_busiest"])
        if self.even:
            blocks = 4 * Fraction(-(-blocks.numerator // blocks.denominator))
        return {"dispatch": tokens * load, "combine": tokens * load / test, "blocks": blocks}

    def exchange(self, what: str, tokens: Fraction) -> Fraction:
        if self.assumption == "exchange from DeepEP's README":
            with_64, with_128 = {"dispatch": (186, 192), "combine": (353, 369)}[what]
            # the share of messages to other GPUs: 63/64, 127/128, and 71/72 here
            way = (Fraction(71, 72) - Fraction(63, 64)) / (Fraction(127, 128) - Fraction(63, 64))
            return (with_64 + (with_128 - with_64) * way) * tokens / 128
        experts = 288 if "288" in self.assumption else 256
        steps = sorted(
            int(key.split("/")[3].split()[0])
            for key in self.rows
            if key.startswith(f"{what}/8 nodes/{experts} experts/")
        )
        above = next((n for n, step in enumerate(steps) if step > tokens), len(steps) - 1)
        low, high = steps[above - 1], steps[above]
        part = (tokens - low) / (high - low)
        four, eight = (
            (1 - part) * self.rows[f"{what}/{nodes} nodes/{experts} experts/{low} tokens"]
            + part * self.rows[f"{what}/{nodes} nodes/{experts} experts/{high} tokens"]
            for nodes in (4, 8)
        )
        inside = Fraction(8, 72) if "NVLink" in self.assumption else Fraction(1, 72)
        # Of the messages 1/4 stay in one of four nodes and 1/8 in one of eight.
        return eight + (eight - four) * (Fraction(1, 8) - inside) / Fraction(1, 8)

    def experts(self, blocks: Fraction) -> Fraction:
        release = "0.5.10" if self.later else "0.5.6.post2"
        four, eight, more = (
            self.rows[f"experts/{release}/{row}"]
            for row in ("uniform/4096 tokens", "uniform/8192 tokens", "power_law_0.6/8192 tokens")
        )
        if blocks <= 4:
            return four
        if blocks < 8:
            return four + (eight - four) * (blocks - 4) / 4
        at = exact(EXPECTED["loads"]["uneven_rows"]["power_law_0.6"]["blocks_of_the_busiest"])
        return eight + (more - eight) * (blocks - 8) / (at - 8)

    def attention(self, tokens: int, slow: bool) -> tuple[Fraction, Fraction]:
        row = f"attention/{'0.5.10' if self.later else '0.5.9'}/{tokens} requests"
        product = self.rows[f"matrix/fp8_block/{tokens} tokens/2048 from 7168"] * Fraction(33, 32)
        before = Fraction(*EXPECTED["constants"]["BEFORE_THE_KERNEL"]["ratio"]) * (
            product + self.rows[f"{row}/1 context"]
        )
        if slow:
            after = exact(self.constants["CORE_LIKE_DEEPSEEK"][str(tokens)])
        else:
            if tokens == 256:
                half, full = (self.rows[f"{row}/{length} context"] for length in (512, 1024))
                module = 3 * full - 2 * half
            else:
                module = self.rows[f"{row}/2048 context"]
            after = product + module - before
        return before + self.constant("NORM"), after

    def decode_pass(
        self, tokens: int, overlap: bool, slow: bool = False, silent: bool = False
    ) -> Fraction:
        together = tokens // 2 if overlap else tokens
        busiest = self.busiest(together)
        before, after = self.attention(together, slow)
        flight = {
            what: Fraction(0) if silent else self.exchange(what, busiest[what])
            for what in ("dispatch", "combine")
        }
        shared = self.rows[f"shared experts/{together} tokens"]
        routed = self.experts(busiest["blocks"])
        # the two kernels of an exchange: how they share its time does not matter
        send = {"dispatch": Fraction(18), "combine": Fraction(21)}
        both = {
            "dispatch": self.constant("DISPATCH_KERNELS"),
            "combine": self.constant("COMBINE_KERNELS"),
        }
        now, sent = Fraction(0), {}

        def stage(batch: int, number: int) -> None:
            nonlocal now
            if number == 0:
                now += before
            elif number == 1:
                now += after + self.constant("ROUTER")
            elif number == 2:
                sent[batch] = now
                now += send["dispatch"] + shared
            elif number == 3:
                arrived = sent[batch] + flight["dispatch"]
                now = max(now + both["dispatch"] - send["dispatch"], arrived) + routed
                sent[batch] = now
                now += send["combine"]
            else:
                arrived = sent[batch] + flight["combine"]
                now = max(now + both["combine"] - send["combine"], arrived) + self.constant("REST")

        numbers = [number for _ in range(58) for number in range(5)]
        if overlap:
            for index in range(len(numbers) + 2):
                if index < len(numbers):
                    stage(0, numbers[index])
                if index >= 2:
                    stage(1, numbers[index - 2])
        else:
            layer = before + after + sum(flight.values()) + shared + routed
            now = 58 * (layer + self.constant("ROUTER") + self.constant("REST"))
        before, after = self.attention(tokens, slow)
        dense = before + after + self.constant("NORM")
        dense += self.rows[f"matrix/fp8_block/{tokens} tokens/16384 from 7168"] * Fraction(9, 4)
        dense += self.rows[f"matrix/fp8_block/{tokens} tokens/7168 from 16384"] * Fraction(9, 8)
        vocabulary = self.rows[f"matrix/bfloat16/{tokens} tokens/65536 from 7168"]
        return now + 3 * dense + vocabulary * Fraction(129280, 65536)

    def anchors(self) -> dict[str, dict[str, Fraction]]:
        out = {}
        runs = ((STANDARD, Fraction(256), False), (MTP, 128 * Fraction(17, 10), True))
        for name, made, slow in runs:
            for form, overlap in (("two batches", True), ("one batch", False)):
                took = self.decode_pass(256, overlap, slow)
                out[f"{name}, {form}"] = {
                    "pass_ms": took / 1000,
                    "tokens_per_second_and_node": 8 * made * 1_000_000 / took,
                }
        return out

    def gain(self, tokens: int, slow: bool = False) -> Fraction:
        one, two = (self.decode_pass(tokens, overlap, slow) for overlap in (False, True))
        return 100 * (one / two - 1)


def second_predictions(rows: dict[str, float]) -> dict[str, Any]:
    again = SecondCalculation(rows)
    million = 8 * 1_000_000
    silent = again.decode_pass(32, False, silent=True)
    return {
        "anchors": again.anchors(),
        "gain_percent": {
            **{f"{tokens} tokens": again.gain(tokens) for tokens in (32, 64, 128, 256)},
            MTP: again.gain(256, slow=True),
        },
        "other_readings": {
            "256 requests on a node": {
                "two batches": million * 32 / again.decode_pass(32, True),
                "one batch": million * 32 / again.decode_pass(32, False),
                "one batch without any exchange": million * 32 / silent,
            },
            "one token for a request with MTP": million * 128 / again.decode_pass(256, True, True),
        },
        "other_assumptions": {
            name: SecondCalculation(rows, name).anchors() for name in rule.OTHERS
        },
    }


def largest_difference(one: Any, other: Any) -> float:
    """The largest relative difference between two trees of numbers with the same keys."""

    if isinstance(one, dict):
        if set(one) != set(other):
            raise ValueError("the calculations have other entries")
        return max(largest_difference(one[name], other[name]) for name in one)
    return float(abs(exact(one) - other) / abs(other))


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


def output_of(*arguments: str) -> Any:
    """What a frozen program prints."""

    command = [sys.executable, *arguments]
    return json.loads(subprocess.run(command, check=True, capture_output=True, cwd=STUDY).stdout)


def rounded(value: Any, digits: int) -> Any:
    if isinstance(value, dict):
        return {name: rounded(entry, digits) for name, entry in value.items()}
    return round(value, digits)


def public_numbers_again() -> bool:
    """before_the_run.py, in the digits of the freeze."""

    found, registered = output_of("before_the_run.py"), EXPECTED["expected_with_public_numbers"]
    anchors = {
        name: {
            "pass_ms": round(one["pass_ms"], 2),
            "tokens_per_second_and_node": round(one["tokens_per_second_and_node"]),
        }
        for name, one in found["anchors"].items()
    }
    return registered == {"anchors": anchors, "gain_percent": rounded(found["gain_percent"], 1)}


def guards(
    table: dict[str, Any], predictions: dict[str, Any], statistics: Path | None
) -> dict[str, Any]:
    rows = table["rows_us"]
    compared = {name: value for name, value in predictions.items() if name != "parts_us"}
    difference = largest_difference(compared, second_predictions(rows))
    repeated = {
        "checks of the rule": rounded(output_of("rule.py", "--checks"), 2) == EXPECTED["checks_us"],
        "the answer with public numbers": public_numbers_again(),
    }
    if statistics is not None:
        # -I, because the archive is somebody else's
        found = output_of("-I", "loads.py", str(statistics.resolve()))
        repeated["loads"] = found == EXPECTED["loads"]
    return {
        "G1": verdict(
            {
                **frozen(),
                "tables are the registered ones": table["files_sha256"]
                == {name: file["sha256"] for name, file in EXPECTED["tables"]["files"].items()}
                and table["source"]["commit"] == EXPECTED["tables"]["commit"],
            },
            freeze_commit=FREEZE_COMMIT,
        ),
        "G2": verdict(
            {
                "the rows are the registered ones": sorted(rows) == EXPECTED["rows"],
                "every time is positive": all(0 < value < float("inf") for value in rows.values()),
            },
            rows=len(rows),
        ),
        "G3": verdict({"both calculations agree": difference < 1e-9}),
        "G4": verdict(repeated),
    }


# Scores


def near(found: float, name: str) -> dict[str, Any]:
    """A throughput against a published one."""

    published, limit = SCORED[name]["published"], SCORED[name]["within_percent"]
    error = 100 * (found / published - 1)
    return verdict(
        {SCORED[name]["text"]: abs(error) <= limit},
        found=round(found, 1), published=published, error_percent=round(error, 2),
    )


def points(found: float, name: str, **checks: bool) -> dict[str, Any]:
    """A gain in percent against a published one."""

    published, limit = SCORED[name]["published"], SCORED[name]["within_points"]
    return verdict(
        {SCORED[name]["text"]: abs(found - published) <= limit, **checks},
        found=round(found, 2), published=published, error_points=round(found - published, 2),
    )


def scores(predictions: dict[str, Any]) -> dict[str, dict[str, Any]]:
    anchors, gain = predictions["anchors"], predictions["gain_percent"]
    speed = {name: one["tokens_per_second_and_node"] for name, one in anchors.items()}
    wrong = predictions["other_readings"]
    controls = EXPECTED["controls_that_have_to_miss"]
    on_a_node = wrong["256 requests on a node"]
    missed = {
        "N1": max(on_a_node["two batches"], on_a_node["one batch"]) / SCORED["P1"]["published"] - 1,
        "N2": wrong["one token for a request with MTP"] / SCORED["P2"]["published"] - 1,
    }

    def misses(name: str, error: float) -> dict[str, Any]:
        text, percent = controls[name]["text"], controls[name]["percent"]
        return verdict(
            {f"{text} {percent} percent": 100 * abs(error) > percent},
            error_percent=round(100 * error, 2),
        )

    return {
        "anchors": {
            "P1": near(speed[f"{STANDARD}, two batches"], "P1"),
            "P2": near(speed[f"{MTP}, two batches"], "P2"),
        },
        "overlap": {
            "S1": points(gain["256 tokens"], "S1"),
            "S2": points(gain[MTP], "S2"),
            "S3": verdict({SCORED["S3"]["text"]: gain[MTP] > gain["256 tokens"]}),
            "S4": points(gain["32 tokens"], "S4", negative=gain["32 tokens"] < 0),
            "S5": verdict(
                {
                    "64 tokens": gain["64 tokens"] <= SCORED["S5"]["at_most_with_64"],
                    "128 tokens": gain["128 tokens"] > SCORED["S5"]["above_with_128"],
                },
                found={name: round(gain[name], 2) for name in ("64 tokens", "128 tokens")},
            ),
        },
        "controls": {name: misses(name, error) for name, error in missed.items()},
    }


def evaluate(table: dict[str, Any], statistics: Path | None) -> dict[str, Any]:
    predictions = rule.predictions(table["rows_us"].__getitem__)
    groups = {"fatal_guards": guards(table, predictions, statistics), **scores(predictions)}
    held = {name: [one["passed"] for one in group.values()] for name, group in groups.items()}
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
        # expectations.md: these two decide, the others say whether it is for the right reason
        "both_anchors_hold": all(held["anchors"]),
        **groups,
        "predictions": rounded(predictions, 3),
        "provenance": {
            "commit": git_text("rev-parse", "HEAD"),
            "loads_repeated": statistics is not None,
            "python": platform.python_version(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, default=STUDY / "rows.json")
    parser.add_argument("--statistics", type=Path, help="the archive with the expert statistics")
    parser.add_argument("--output-root", type=Path, required=True, help="a new folder outside")
    parser.add_argument("--check", action="store_true", help="compare with results.json")
    arguments = parser.parse_args()
    if arguments.statistics is None and not arguments.check:
        parser.error("a scored run needs --statistics")
    arguments.output_root.mkdir(parents=True)
    table = json.loads(arguments.rows.read_text(encoding="utf-8"))
    result = json.loads(json.dumps(evaluate(table, arguments.statistics), sort_keys=True))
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
            one["fatal_guards"]["G4"]["checks"].pop("loads", None)
        if result != tracked:
            raise SystemExit("this run differs from the tracked results.json")
        print("CHECK_OK")
    elif result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
