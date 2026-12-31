"""Write the step records and results of a few runs that ask for no new feature.

    python off_path.py CODE_ROOT FOLDER

``run_study.py`` starts this twice, with the adapter of this tree and with the
one of the freeze commit, and compares the files. The stand-in engine is the
same in both.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

CODE_ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(CODE_ROOT))

from simllm.adapters.vllm_standin import StandinEngine, standin_config, standin_vllm
from simllm.backends.pipeline_step_sink import PipelineRuntimeStepSink
from simllm.core.runtime import CoarseDeviceProfile, CoarseDeviceRuntime
from simllm.core.step_io import step_result_to_json

EXPECTED = json.loads(
    (Path(__file__).resolve().parent / "expectations.json").read_text(encoding="utf-8")
)
WORKLOAD = EXPECTED["workload"]
PIPELINE = EXPECTED["engine_reference"]["pipeline"]


def run(folder: Path, width: int, stages: int, budget: int) -> None:
    name = f"tp{width}-pp{stages}-budget{budget}"
    with standin_vllm() as adapter:
        if not Path(adapter.__file__).is_relative_to(CODE_ROOT):
            raise RuntimeError(f"{adapter.__file__} is not the adapter of {CODE_ROOT}")
        adapter.configure(
            config=adapter.SimExecutorConfig(
                emit_sampled_request_ids=True, step_records_path=str(folder / f"{name}.records")
            ),
            step_sink=PipelineRuntimeStepSink(
                runtime=CoarseDeviceRuntime(
                    CoarseDeviceProfile(rnic_rate_bps=PIPELINE["rnic_rate_bps"])
                ),
                rank_map=tuple(PIPELINE["rank_map"]),
            )
            if stages == 2
            else None,
        )
        engine = StandinEngine(
            standin_config(
                tensor_parallel_size=width,
                pipeline_parallel_size=stages,
                max_num_batched_tokens=budget,
            ),
            adapter.SimExecutor,
        )
        for request in WORKLOAD["requests"]:
            engine.add_request(
                request["request_id"],
                range(3, 3 + request["prompt_tokens"]),
                request["output_tokens"],
            )
        engine.run_busy_loop()
    (folder / f"{name}.results").write_text(
        "".join(
            json.dumps(step_result_to_json(result)) + "\n"
            for result in engine.model_executor.step_results
        ),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    target = Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=True)
    for width, budget in product((1, 2, 4, 8), WORKLOAD["token_budgets"]):
        run(target, width, 1, budget)
    for budget in WORKLOAD["token_budgets"]:
        run(target, 1, 2, budget)
