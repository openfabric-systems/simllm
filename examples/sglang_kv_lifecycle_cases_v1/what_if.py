"""Play the model of SGLang with one rule of vLLM, to see what this rule does.

    python what_if.py

The study says how SGLang's KV cache differs from that of vLLM. This program asks why. It is
not part of the frozen checks and decides nothing. ``RESULTS.md`` has its numbers in a table,
and a test compares them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import predict

#: an eviction takes the pages that are missing and no whole node of the tree
BY_PAGES = "by pages"
#: a request gets its room before the next one is looked up
ONE_BY_ONE = "one by one"
#: a request may start as soon as its prompt fits
NO_ROOM_FOR_OUTPUTS = "no room for outputs"
#: each rule in some cells in which the two engines differ
CHANGES = {
    BY_PAGES: ("tenants-8@16", "requests-1@16", "gap-240@16", "base@64"),
    ONE_BY_ONE: ("private-500@16", "groups-10@16"),
    NO_ROOM_FOR_OUTPUTS: ("answers-200@16", "answers-400@16", "answers-800@16"),
}


class Changed(predict.Engine):
    """SGLang's scheduler with one rule of vLLM."""

    def __init__(self, *args: Any, rule: str) -> None:
        super().__init__(*args, by_pages=rule == BY_PAGES)
        self.rule = rule

    def prefill(self) -> predict.Rows:
        if self.rule == NO_ROOM_FOR_OUTPUTS:
            self.share = 0
        return super().prefill()

    def add(self, request: predict.Request, rows: predict.Rows, budget: predict.Budget) -> str:
        outputs = request.outputs
        if self.rule == NO_ROOM_FOR_OUTPUTS:
            request.outputs = request.sampled + 1
        verdict = super().add(request, rows, budget)
        request.outputs = outputs
        if self.rule == ONE_BY_ONE and request not in self.waiting:
            self.make_room(sum(new for _, _, new in rows) + len(rows) * self.size)
        return verdict


def play(name: str, rule: str) -> dict[str, Any]:
    """Return a few numbers of a cell under a changed rule."""

    path = Path(__file__).with_name("expectations.json")
    frozen, constants = json.loads(path.read_text(encoding="utf-8")), predict.landed()
    cell = predict.for_sglang(frozen, name)
    gpu = constants["gpus"][cell["gpu"]]
    engine = Changed(
        cell,
        predict.expand(cell["workload"], constants["gaps"]),
        predict.vllm.Clockwork(constants["models"][cell["model"]], gpu, gpu["kv_rate_bps"]),
        rule=rule,
    )
    engine.run()
    told = predict.vllm.statistics(engine)
    prompts = frozen["cells"][name]["predicted"]["prompt_tokens"]
    return {
        "share_of_prompts_found": engine.found[False][2] / prompts,
        "preemptions": told["preemptions"],
        "ttft_p50_ps": told["ttft_ps"]["p50"],
    }


def main() -> None:
    for rule, names in CHANGES.items():
        for name in names:
            told = play(name, rule)
            found, retracted = told["share_of_prompts_found"], told["preemptions"]
            print(
                f"{rule}: {name} finds {found:.1%} of the prompts, retracts {retracted} times "
                f"and has a TTFT p50 of {told['ttft_p50_ps'] / 1e9:,.1f} ms"
            )


if __name__ == "__main__":
    main()
