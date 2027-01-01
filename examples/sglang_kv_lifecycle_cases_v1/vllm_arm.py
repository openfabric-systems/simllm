"""Run one cell in a live vLLM engine and hash its KV operations as ``engine_arm.py`` does.

    python vllm_arm.py JOB.json

The program of the study of vLLM runs the engine and measures it. This one only keeps the KV
operations that pass by. It has to run in an environment with vLLM 0.27.1.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

sys.dont_write_bytecode = True
STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY))

import kv_rows


def load(name: str, path: Path) -> ModuleType:
    """Import a program under a name of its own: both studies call theirs the same."""

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


predict = load("sglang_kv_lifecycle_cases_v1_predict", STUDY / "predict.py")
# this program puts its own folder first and imports the model that lies there
landed = load(
    "vllm_kv_lifecycle_cases_v1_engine_arm",
    STUDY.parent / "vllm_kv_lifecycle_cases_v1" / "engine_arm.py",
)


class Watch(landed.Watch):
    """Keep the KV operations of every step that the runtime executes."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.operations: list[tuple] = []
        self.accesses: list[tuple] = []
        self.steps_whose_layers_differ: list[int] = []

    def seen_execute(self, graph: Any) -> Any:
        from simllm.core import KvCacheWork

        works = [item.work for item in graph.operations if isinstance(item.work, KvCacheWork)]
        step, layers = self.record.step_index, self.sink.kv_pool.num_layers
        self.operations += kv_rows.of_the_pool(works)
        accesses, same = kv_rows.of_one_layer(
            kv_rows.of_the_layers(works, step), layers if self.record.scheduled else 0
        )
        self.accesses += accesses
        if not same:
            self.steps_whose_layers_differ.append(step)
        return super().seen_execute(graph)

    def answer(self) -> dict[str, Any]:
        return super().answer() | {
            "accesses_sha256": predict.digest(self.accesses),
            "steps_whose_layers_differ": self.steps_whose_layers_differ,
            "side_by_side": {
                "same_stream": predict.digest(predict.in_one_order(self.operations)),
                "same_requests": predict.digest(
                    predict.by_request(self.operations, self.accesses)
                ),
            },
        }


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(job["out"])
    os.environ.update(landed.SETTINGS)
    os.environ["VLLM_CACHE_ROOT"] = str(out / "cache")
    landed.Watch = Watch
    answer = landed.run(job, out)
    answer["identity"] = landed.engine_identity(job["engine_sources"])
    (out / "answer.json").write_text(
        json.dumps(answer, indent=1, sort_keys=True), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
