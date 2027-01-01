"""The KV service by layers in a live SGLang engine. Without SGLang these tests are skipped.

SGLang keeps its parallel state for a whole process, so every engine has a process of its own.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import fields
from importlib.util import find_spec
from pathlib import Path

import pytest
from sglang_kv_recording import (
    MODEL,
    REPOSITORY,
    RUNS,
    STUDY,
    cell_of,
    constants,
    load,
    study_program,
)

pytestmark = pytest.mark.skipif(find_spec("sglang") is None, reason="needs SGLang")


@pytest.fixture(scope="module")
def environment():
    """SGLang puts sockets into the temporary folder, and their names have to be short."""

    with tempfile.TemporaryDirectory(prefix="kv-", dir="/tmp") as folder:
        clean = {key: value for key, value in os.environ.items() if not key.startswith("SIMLLM")}
        yield clean | study_program("engine_arm").SETTINGS | {
            "PYTHONPATH": str(REPOSITORY),
            "TMPDIR": folder,
        }


def run(program, *arguments, environment):
    done = subprocess.run(
        [sys.executable, str(program), *map(str, arguments)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]


@pytest.mark.parametrize("name", RUNS)
def test_sglang_still_makes_the_recorded_calls(name, environment, tmp_path):
    path = tmp_path / "recording.json"
    run(Path(__file__).with_name("sglang_kv_recording.py"), name, path, environment=environment)
    found, tracked = json.loads(path.read_text(encoding="utf-8")), load(name)
    for recording in (found, tracked):
        recording.pop("source")  # names the version
    assert found == tracked


@pytest.mark.parametrize("name", ["pieces", "no-tree", "twins"])
def test_a_live_engine_does_what_the_model_says(name, environment, tmp_path):
    """The witness looks at SGLang's objects on its own, and agrees with the operations."""

    predict, cell = study_program("predict"), cell_of(name)
    (tmp_path / "model").mkdir()
    (tmp_path / "model/config.json").write_text(json.dumps(MODEL), encoding="utf-8")
    job = {
        "cell": cell,
        "gaps": [],
        "model": str(tmp_path / "model"),
        "model_config": MODEL,
        "gpu": constants()["gpus"][cell["gpu"]],
        "packages": str(REPOSITORY),
        "out": str(tmp_path),
        "older_observer": False,
        "keep_stream": False,
        "engine_sources": [],
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    run(STUDY / "engine_arm.py", path, environment=environment)
    answer = json.loads((tmp_path / "answer.json").read_text(encoding="utf-8"))
    wanted = json.loads(json.dumps(predict.predict(cell, constants())))
    for key in ("times_sha256", "pool_sha256", "operations_sha256", "accesses_sha256"):
        assert answer[key] == wanted[key], key
    told = answer["statistics"]
    assert {key: told[key] for key in wanted["statistics"]} == wanted["statistics"]
    assert answer["engine"] == wanted["engine"]
    seen = answer["witness"]
    assert seen["differences"] == []
    assert seen["pages_given_are_those_allocated"]
    assert seen["each_of_them_is_one_operation"] and seen["each_of_them_is_one_recompute"]
    assert seen["compared"]["steps"] == wanted["steps"] + 1


def test_the_refused_settings_are_sglangs():
    """A setting with another name would pass without a word."""

    from sglang.srt.server_args import ServerArgs

    from simllm.adapters.sglang import layer_kv

    asked = set()

    class Settings:
        def __getattr__(self, name):
            asked.add(name)
            return {"disable_overlap_schedule": True, "enable_priority_scheduling": True}.get(
                name, name == "disable_priority_preemption" or None
            )

    layer_kv.require_observable_engine(Settings())
    assert len(asked) == 18
    assert asked <= {item.name for item in fields(ServerArgs)}


def test_the_allocator_of_pages_is_sglangs_arithmetic():
    """The same requests get the same slots as from the allocator with its kernels.

    Without a GPU only its plain forms can run, which SGLang keeps for checks.
    """

    import torch
    from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator

    from simllm.adapters.sglang.paged_pool import paged_allocator

    pool = paged_allocator(size=32, page_size=4, dtype=torch.bfloat16, device="cpu", kvcache=None)
    assert isinstance(pool, PagedTokenToKVPoolAllocator)

    def lengths(*values):
        return torch.tensor(values, dtype=torch.int64)

    def extend(before, after, last):
        new = sum(after) - sum(before)
        before, after = lengths(*before), lengths(*after)
        return pool.alloc_extend(before, before, after, after, lengths(*last), new)

    def decode(after, last):
        return pool.alloc_decode(lengths(*after), lengths(*after), lengths(*last))

    # one request goes on within its page, and the other one starts
    assert extend([0], [6], [-1]).tolist() == [4, 5, 6, 7, 8, 9]
    assert extend([6, 0], [13, 3], [9, -1]).tolist() == [10, 11, 12, 13, 14, 15, 16, 20, 21, 22]
    assert pool.available_size() == 3 * 4
    # the thirteenth token was the first one of a page, and so is a fifth one
    assert decode([14, 4], [16, 22]).tolist() == [17, 23]
    assert decode([15, 5], [17, 23]).tolist() == [18, 24]
    assert pool.available_size() == 2 * 4
    # two pages are left, which is not enough for three, and nothing changes
    assert extend([0], [9], [-1]) is None
    assert decode([5, 9, 13], [7, 11, 15]) is None
    assert pool.available_size() == 2 * 4
    # what comes back is given out first
    pool.free(torch.tensor([20, 21, 22, 23]))
    assert decode([17], [19]).tolist() == [20]
    pool.clear()
    assert pool.available_size() == 32
