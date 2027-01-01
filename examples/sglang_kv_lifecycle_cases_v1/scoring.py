"""Hold what the engines did against what the study expects.

Every function takes the answers of the programs in this folder and returns verdicts. The
letters of the families and controls are those of ``expectations.md``.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

import predict

from examples.vllm_adapter_completeness_v1.run_study import verdict

STUDY = Path(__file__).resolve().parent
EXPECTED = json.loads((STUDY / "expectations.json").read_text(encoding="utf-8"))
LANDED = predict.landed()
CELLS = EXPECTED["cells"]
#: the three runs of a cell that show what does not change
OFF_PATH_ARMS = ("before", "without", "with")
#: what the frozen digests of single requests have, after the name
OF_A_REQUEST = (
    "ttft_ps",
    "tpot_ps",
    "longest_gap_ps",
    "preemptions",
    "lost_tokens",
    "refused_wait_ps",
    "preempted_wait_ps",
    "recompute_ps",
)
#: what vLLM measures too
OF_VLLM = {
    "eviction_lifetime_ps",
    "eviction_idle_ps",
    "ttft_ps",
    "tpot_ps",
    "inter_token_ps",
    "evicted_blocks",
    "preemptions",
}
#: the request at whose retraction the ledger of the baseline has to stop
RETRACTED = "w07"
#: words that the message of each refusal has to contain, in the cell of the mutations
REFUSAL_WORDS = {
    "a step sink without a KV pool": "requires a KvServiceStepSink with a pool",
    "a projected communicator beside the KV service": "project_communicator=True observes",
    "a pool whose pages have another size": "the engine keeps 64 tokens in a page",
    "a pool with another number of pages": "the engine's pool has 12 pages",
    "a pool with other bytes for a token": "bytes per token and layer; pool",
    "steps that overlap": "needs --disable-overlap-schedule",
    "more than one rank": "observes the KV cache of one worker",
    "an engine that only computes prompts or only decodes": "--disaggregation-mode",
    "a cache behind the GPU": "does not see",
    "speculative decoding": "tokens that a draft only proposes",
    "priorities that preempt": "needs --disable-priority-preemption",
    "sessions that stay open": "a session that stays open",
    "a scheduler that has used its pool already": "has used its KV pool already",
    "a change of the pool behind the observer": "that its KV observer does not record",
}

Answers = dict[str, dict[str, Any]]


def per_cell(
    now: Answers, holds: Callable[[dict[str, Any], dict[str, Any]], bool], **observed: Any
) -> dict[str, Any]:
    """Return a verdict with one check for every cell: ``holds(answer, predicted)``."""

    return verdict(
        {name: bool(holds(now[name], cell["predicted"])) for name, cell in CELLS.items()},
        **observed,
    )


def equal(*names: str, within: str | None = None) -> Callable[..., bool]:
    """Compare some fields of an answer with the predicted ones."""

    def holds(answer: dict[str, Any], predicted: dict[str, Any]) -> bool:
        if within is not None:
            answer, predicted = answer[within], predicted[within]
        return all(answer[name] == predicted[name] for name in names)

    return holds


def total(answers: Answers, *path: str) -> int:
    """Add up one number of all answers."""

    found = 0
    for answer in answers.values():
        for name in path:
            answer = answer[name]
        found += answer
    return found


def summary_of(statistics: dict[str, Any]) -> dict[str, Any]:
    """Return the statistics of a pool without the rows of single requests."""

    return {
        name: value
        for name, value in statistics.items()
        if name not in ("schema", "pool_id", "requests")
    }


def requests_digest(requests: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    """Hash the rows of single requests in the order of the workload."""

    by_name, names = {row["request_id"]: row for row in rows}, [item["name"] for item in requests]
    if len(rows) != len(by_name) or by_name.keys() != set(names):
        return "rows of other requests"
    return predict.digest(
        (name, *(by_name[name][column] for column in OF_A_REQUEST)) for name in names
    )


def requests_of(name: str) -> list[dict[str, Any]]:
    return predict.expand(predict.for_sglang(EXPECTED, name)["workload"], LANDED["gaps"])


# The families


def what_the_engine_does(now: Answers) -> dict[str, dict[str, Any]]:
    """The family E."""

    def adds_up(answer: dict[str, Any], predicted: dict[str, Any]) -> bool:
        told = answer["statistics"]
        tokens = told["written_tokens"] + told["found_tokens"] - told["lost_tokens"]
        return tokens == predicted["tokens_at_the_end"]

    other_values = {}
    for name, cell in CELLS.items():
        told, wanted = summary_of(now[name]["statistics"]), cell["predicted"]["statistics"]
        if told != wanted:
            other_values[name] = sorted(
                key for key in told.keys() | wanted.keys() if told.get(key) != wanted.get(key)
            )
    kinds = Counter()
    for answer in now.values():
        kinds.update(answer["operations"])
    return {
        "E1": per_cell(now, equal("steps", "schedule_sha256"), steps=total(now, "steps")),
        "E2": per_cell(now, equal("times_sha256")),
        "E3": per_cell(now, equal("pool_sha256")),
        "E4": per_cell(
            now,
            equal("operations", "operations_sha256", "computed_twice"),
            operations=dict(sorted(kinds.items())),
            tokens_computed_twice=total(now, "computed_twice"),
        ),
        "E5": per_cell(
            now,
            lambda answer, predicted: summary_of(answer["statistics"]) == predicted["statistics"],
            other_values=other_values,
        ),
        "E6": verdict(
            {
                name: requests_digest(requests_of(name), now[name]["statistics"]["requests"])
                == cell["predicted"]["requests_sha256"]
                for name, cell in CELLS.items()
            },
            requests=sum(len(answer["statistics"]["requests"]) for answer in now.values()),
        ),
        "E7": per_cell(now, adds_up),
    }


def what_the_layers_do(now: Answers) -> dict[str, dict[str, Any]]:
    """The family L."""

    return {
        "L1": per_cell(
            now,
            lambda answer, predicted: answer["accesses_sha256"] == predicted["accesses_sha256"]
            and not answer["steps_whose_layers_differ"],
        ),
        "L2": per_cell(now, lambda answer, _: not answer["misnamed_operations"]),
    }


def what_sglang_counts(now: Answers) -> dict[str, dict[str, Any]]:
    """The family V."""

    return {
        "V1": per_cell(now, equal("hit_tokens", "prefill_tokens", within="engine")),
        "V2": per_cell(
            now,
            equal("evicted_nodes", "evicted_tokens", within="engine"),
            evicted_nodes=total(now, "engine", "evicted_nodes"),
            evicted_tokens=total(now, "engine", "evicted_tokens"),
        ),
        "V3": per_cell(now, equal("requests_sha256", within="engine")),
    }


def what_the_witness_saw(now: Answers) -> dict[str, dict[str, Any]]:
    """The family I."""

    def same_objects(answer: dict[str, Any], _: dict[str, Any]) -> bool:
        seen, steps = answer["witness"], answer["steps"]
        # the pool also has to be untouched before the first step
        wanted = {"passes": steps, "steps": steps + 1}
        compared = {name: seen["compared"][name] for name in wanted}
        return not seen["differences"] and compared == wanted

    def same_calls(answer: dict[str, Any], _: dict[str, Any]) -> bool:
        seen = answer["witness"]
        return (
            seen["pages_given"] > 0
            and seen["pages_given_are_those_allocated"]
            and seen["each_of_them_is_one_operation"]
        )

    return {
        "I1": per_cell(
            now,
            same_objects,
            differences={
                name: answer["witness"]["differences"]
                for name, answer in now.items()
                if answer["witness"]["differences"]
            },
            passes=total(now, "witness", "compared", "passes"),
            steps=total(now, "witness", "compared", "steps"),
        ),
        "I2": per_cell(
            now,
            same_calls,
            pages_given=total(now, "witness", "pages_given"),
            calls_that_give_pages_back=total(now, "witness", "calls_that_give_pages_back"),
        ),
        "I3": per_cell(
            now,
            lambda answer, predicted: answer["witness"]["each_of_them_is_one_recompute"]
            and answer["witness"]["retractions"] == predicted["statistics"]["preemptions"],
            retractions=total(now, "witness", "retractions"),
        ),
    }


def beside_vllm(now: Answers, vllm: Answers) -> dict[str, dict[str, Any]]:
    """The family D."""

    def same(kind: str, name: str) -> bool:
        ours, theirs = now[name], vllm[name]
        streams = {answer["side_by_side"][kind] for answer in (ours, theirs)}
        if theirs["steps_whose_layers_differ"] or streams != {EXPECTED[kind][name]}:
            return False
        return kind == "same_requests" or all(
            ours[key] == theirs[key] for key in ("accesses_sha256", "times_sha256")
        )

    return {
        family: verdict({name: same(kind, name) for name in EXPECTED[kind]})
        for family, kind in (("D1", "same_stream"), ("D2", "same_requests"))
    }


def what_vllm_does(vllm: Answers) -> dict[str, dict[str, Any]]:
    """The family W."""

    differs = {}
    for name, predicted in EXPECTED["vllm_cells"].items():
        answer, own = vllm[name], vllm[name]["engine"]
        told = answer["statistics"]
        requests = predict.for_vllm(EXPECTED, name)["workload"]["requests"]
        holds = {
            key: answer[key] == predicted[key]
            for key in (
                "steps",
                "schedule_sha256",
                "times_sha256",
                "pool_sha256",
                "rewritten_sha256",
                "rewritten_bytes_sha256",
            )
        } | {
            "statistics": summary_of(told) == predicted["statistics"],
            "requests": requests_digest(requests, told["requests"]) == predicted["requests_sha256"],
            "its own metrics": own["measured"].keys() == OF_VLLM
            and all(told[key] == value for key, value in own["measured"].items())
            and all(own[key] == value for key, value in predicted["engine"].items()),
        }
        differs[name] = sorted(key for key, same in holds.items() if not same)
    return {
        "W1": verdict(
            {name: not other for name, other in differs.items()},
            differs={name: other for name, other in differs.items() if other},
        )
    }


def what_stays(off_path: dict[str, Answers], landed_study: str) -> dict[str, dict[str, Any]]:
    """The family O."""

    compared = (
        "steps",
        "schedule_sha256",
        "times_sha256",
        "records_sha256",
        "answers_sha256",
        "oracle_rows",
        "oracle_sha256",
    )
    checks, rows = {}, 0
    for name in EXPECTED["off_path_cells"]:
        three = [{key: off_path[arm][name][key] for key in compared} for arm in OFF_PATH_ARMS]
        checks[name] = three[0]["oracle_rows"] > 0 and three[0] == three[1] == three[2]
        rows += three[0]["oracle_rows"]
    return {
        "O1": verdict(checks, rows_of_the_older_observer=rows),
        "O2": verdict({"its program finds its published results": "CHECK_OK" in landed_study}),
    }


def what_is_refused(refusals: Answers, ledger: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The families R and X."""

    def right(text: str) -> bool:
        attempts = refusals[text]["attempts"]
        return bool(attempts) and all(
            REFUSAL_WORDS[text] in (one["message"] or "") for one in attempts
        )

    checks = {text: right(text) for text in EXPECTED["refusals"]}
    last = EXPECTED["refusals"][-1]
    steps = [one.get("steps") for one in refusals[last]["attempts"]]
    checks[last] = checks[last] and steps == [["before the change", "after it"]]
    changes = {text: ledger["changes"].get(text) for text in EXPECTED["mutations"]}
    return {
        "R1": verdict(
            checks,
            messages={
                text: [one["message"] for one in refusals[text]["attempts"]] for text in checks
            },
        ),
        "X1": verdict(
            {
                text: one is not None and one["message"] is not None and one["ledger_unchanged"]
                for text, one in changes.items()
            },
            messages={text: one and one["message"] for text, one in changes.items()},
        ),
    }


def share_of_the_sink(answers: Iterable[dict[str, Any]]) -> Fraction:
    """Return the processor time of the observer in units of that of the step sink."""

    spent = [answer["processor_ns"] for answer in answers]
    return Fraction(sum(one["observer"] for one in spent), sum(one["sink"] for one in spent))


def processor_seconds(now: Answers) -> dict[str, float]:
    return {
        part: round(total(now, "processor_ns", part) / 1e9, 1)
        for part in ("engine", "observer", "sink", "study")
    }


def what_it_costs(now: Answers) -> dict[str, dict[str, Any]]:
    """The family P."""

    most = Fraction(EXPECTED["at_most_share_of_the_step_sink"])
    share = share_of_the_sink(now.values())
    return {"P1": verdict({"at most a tenth of the step sink": 0 < share <= most})}


# The controls


def stream_of_a_wrong_model(task: tuple[str, str]) -> str:
    """Return the digest of the operations that a wrong variant of the model predicts."""

    variant, name = task
    engine = predict.play(predict.for_sglang(EXPECTED, name), LANDED, **{variant: True})
    return predict.digest(engine.operations)


def wrong_models(now: Answers) -> dict[str, Any]:
    """The control C1."""

    tasks = [(variant, name) for variant in EXPECTED["cells_that_notice"] for name in CELLS]
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as pool:
        digests = dict(zip(tasks, pool.map(stream_of_a_wrong_model, tasks), strict=True))
    checks = {}
    for variant, noticed in EXPECTED["cells_that_notice"].items():
        found = [name for name in CELLS if digests[variant, name] != frozen_stream(name)]
        checks[f"{variant}: other operations in the frozen cells and in no other"] = (
            bool(noticed) and found == noticed
        )
        checks[f"{variant}: the engine does what the model says and not that"] = all(
            now[name]["operations_sha256"] == frozen_stream(name) != digests[variant, name]
            for name in noticed
        )
    return verdict(
        checks, cells={name: len(cells) for name, cells in EXPECTED["cells_that_notice"].items()}
    )


def frozen_stream(name: str) -> str:
    return CELLS[name]["predicted"]["operations_sha256"]


def both_ledgers(before: dict[str, Any], today: dict[str, Any]) -> dict[str, Any]:
    """The control C2."""

    return verdict(
        {
            f"the ledger of the baseline refuses the retraction of {RETRACTED}": (
                before["refused_at"] is not None and before["retracts"] == [RETRACTED]
            ),
            "today's ledger takes every step": (
                today["refused_at"] is None
                and today["steps"] == CELLS[EXPECTED["mutation_cell"]]["predicted"]["steps"] + 1
            ),
        },
        refused_at=before["refused_at"],
        message=before["message"],
    )


# For people who read the results


def rounded(part: int, whole: int) -> float:
    return round(part / whole, 6)


def row_of(answer: dict[str, Any], pages: int, page_tokens: int) -> dict[str, Any]:
    """Return a few measured numbers of a cell."""

    def of(tail: dict[str, Any] | None, key: str) -> Any:
        return None if tail is None else tail[key]

    told = answer["statistics"]
    span_ps = told["ended_at_ps"] - told["started_at_ps"]
    empty = told["fragmentation"]
    return {
        "steps": answer["steps"],
        "time_ps": span_ps,
        "evicted_tokens": told["evicted_blocks"] * page_tokens,
        "eviction_age_p50_ps": of(told["eviction_age_ps"], "p50"),
        "preemptions": told["preemptions"],
        "lost_tokens": told["lost_tokens"],
        "rewritten_tokens": told["rewritten_tokens"],
        "share_of_the_pool_in_use": rounded(told["live_block_ps"], span_ps * pages),
        "share_of_empty_slots": rounded(empty["numerator"], empty["denominator"]),
        "requests_that_waited": of(told["capacity_wait_ps"], "count") or 0,
        "longest_wait_ps": of(told["capacity_wait_ps"], "max"),
        "share_of_time_with_a_wait": rounded(told["blocked_ps"], span_ps),
        "ttft_p50_ps": told["ttft_ps"]["p50"],
        "ttft_p99_ps": told["ttft_ps"]["p99"],
        "inter_token_p50_ps": told["inter_token_ps"]["p50"],
        "longest_gap_ps": told["inter_token_ps"]["max"],
    }


def table(now: Answers) -> Answers:
    rows = {}
    for name, answer in now.items():
        settings = predict.for_sglang(EXPECTED, name)["engine"]
        size = settings["page_tokens"]
        found = answer["engine"]["hit_tokens"][0]
        rows[name] = row_of(answer, settings["pool_tokens"] // size, size) | {
            "share_of_prompts_found": rounded(found, CELLS[name]["predicted"]["prompt_tokens"]),
            "computed_twice": answer["computed_twice"],
        }
    return rows


def table_of_vllm(vllm: Answers) -> Answers:
    rows = {}
    for name, answer in vllm.items():
        settings = predict.for_vllm(EXPECTED, name)["engine"]
        found = answer["engine"]["admitted"][2]
        rows[name] = row_of(answer, settings["num_blocks"] - 1, settings["block_tokens"]) | {
            "share_of_prompts_found": rounded(found, CELLS[name]["predicted"]["prompt_tokens"])
        }
    return rows
