"""A study whose guard locks files of the repository says where its command gives its results.

Later work may change a locked file. Then the study ends as VOID on the newer code, and a
reader needs the commit to go back to. The history tells whether a page names the right one.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDIES = (
    "declared_collective_forms_v1",
    "dependency_dag_projection_v1",
    "deploy_service_coverage_v1",
    "fixed_cost_arm_isolation_v1",
    "kv_movement_v1",
    "mixed_moe_layers_v1",
    "sglang_kv_lifecycle_cases_v1",
    "vllm_adapter_completeness_v1",
    "vllm_kv_lifecycle_cases_v1",
    "vllm_layer_kv_service_v1",
)
CHANGED_LATER = (
    "declared_collective_forms_v1",
    "dependency_dag_projection_v1",
    "fixed_cost_arm_isolation_v1",
    "vllm_adapter_completeness_v1",
)
NUMBERS = {"three": 3, "four": 4, "seven": 7}


def git(*arguments: str, text: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, input=text, capture_output=True, check=True
    ).stdout


@lru_cache(maxsize=1)
def has_history() -> bool:
    try:
        return git("rev-parse", "--is-shallow-repository").strip() == b"false"
    except (OSError, subprocess.CalledProcessError):
        return False


def files_at(commit: str, names: list[str]) -> dict[str, bytes]:
    """The contents of some files at a commit."""

    answer = git("cat-file", "--batch", text="".join(f"{commit}:{n}\n" for n in names).encode())
    found = {}
    for name in names:
        header, _, answer = answer.partition(b"\n")
        assert not header.endswith(b"missing"), (commit, name)
        size = int(header.split()[2])
        found[name], answer = answer[:size], answer[size + 1 :]
    return found


def page(study: str) -> str:
    return " ".join((ROOT / "examples" / study / "RESULTS.md").read_text(encoding="utf-8").split())


def locked(study: str) -> dict[str, str]:
    expectations = ROOT / "examples" / study / "expectations.json"
    return json.loads(expectations.read_text(encoding="utf-8"))["locked_files_lf_sha256"]


def changed_at(commit: str, study: str) -> list[str]:
    files = files_at(commit, list(locked(study)))
    return [
        name
        for name, digest in locked(study).items()
        if hashlib.sha256(files[name]).hexdigest() != digest
    ]


@pytest.mark.parametrize("study", STUDIES)
def test_the_named_commit_has_the_results_and_every_locked_file(study):
    (commit,) = re.findall(r"gives these results at commit `([0-9a-f]{40})`", page(study))
    if not has_history():
        pytest.skip("needs the history of the repository")
    assert git("merge-base", commit, "HEAD").decode().strip() == commit
    results = f"examples/{study}/results.json"
    assert json.loads(files_at(commit, [results])[results]) == json.loads(
        (ROOT / results).read_text(encoding="utf-8")
    )
    assert changed_at(commit, study) == []


@pytest.mark.parametrize("study", CHANGED_LATER)
def test_the_page_counts_the_locked_files_that_later_work_changed(study):
    words = r"At commit `([0-9a-f]{40})`, where (\w+) of the (\d+) had changed"
    ((commit, count, of),) = re.findall(words, page(study))
    assert int(of) == len(locked(study))
    if not has_history():
        pytest.skip("needs the history of the repository")
    assert len(changed_at(commit, study)) == NUMBERS[count]
