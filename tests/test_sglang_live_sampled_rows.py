"""Unit tests for the SGL-22 pump output_ids growth observer and frozen expectations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simllm.adapters.sglang.pump import SglangSchedulerPump, chunked_prefill_refusal
from simllm.adapters.sglang.worker import SimWorkerConfig
from simllm.core import RequestPhase, ScheduledRequest, StepRecord, sampled_request_ids

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTATIONS_PATH = REPO_ROOT / "examples" / "sglang_live_sampled_rows_v1" / "expectations.json"
EXPECTATIONS_SHA256 = "637dd1e50a5e6430632274f3d1aff7a0392962894e4c46d69f9b4d390d993f21"


class _StubMode:
    def __init__(self, name: str) -> None:
        self._name = name

    def __str__(self) -> str:
        return self._name


class _StubScheduler:
    def __init__(self, steps: list[tuple[str, list[SimpleNamespace], set[str]]]) -> None:
        self._steps = list(steps)
        self.running_batch = None
        self.last_batch = None
        self.cur_batch_for_debug = None

    def get_next_batch_to_run(self, *, running_batch, last_batch):
        del last_batch
        if not self._steps:
            return SimpleNamespace(running_batch=running_batch, batch_to_run=None)
        mode, reqs, growing = self._steps.pop(0)
        batch = SimpleNamespace(
            forward_mode=_StubMode(mode),
            reqs=reqs,
            _growing=growing,
        )
        return SimpleNamespace(running_batch=running_batch, batch_to_run=batch)

    def run_batch(self, batch):
        return SimpleNamespace(batch=batch)

    def process_batch_result(self, batch, result):
        del result
        for req in batch.reqs:
            if req.rid in batch._growing:
                req.output_ids.append(512)

    def on_idle(self):
        return None


def test_pump_step_records_exact_output_ids_growth_in_batch_order():
    r_mid = SimpleNamespace(rid="c1", output_ids=[])
    r_dec = SimpleNamespace(rid="c0", output_ids=[512])
    scheduler = _StubScheduler(
        [
            ("ForwardMode.EXTEND", [r_mid], set()),
            ("ForwardMode.MIXED", [r_mid, r_dec], {"c0"}),
            ("ForwardMode.MIXED", [r_mid, r_dec], {"c1", "c0"}),
            ("ForwardMode.DECODE", [r_dec, r_mid], {"c0", "c1"}),
        ]
    )
    pump = SglangSchedulerPump(scheduler, attach_output_collector=False)

    s0 = pump.step()
    assert s0.ran_batch is True
    assert s0.output_grew_request_ids == ()

    s1 = pump.step()
    assert s1.output_grew_request_ids == ("c0",)

    s2 = pump.step()
    assert s2.output_grew_request_ids == ("c1", "c0")

    s3 = pump.step()
    assert s3.output_grew_request_ids == ("c0", "c1")

    s4 = pump.step()
    assert s4.ran_batch is False
    assert s4.output_grew_request_ids == ()


def test_chunked_prefill_and_sample_identity_refusals_remain_active():
    assert chunked_prefill_refusal(4, sample_identity=True) is None
    assert chunked_prefill_refusal(None, sample_identity=False) is None
    msg = chunked_prefill_refusal(4, sample_identity=False)
    assert msg is not None
    assert "SIMLLM_SGLANG_SAMPLE_IDENTITY=0" in msg

    with pytest.raises(TypeError, match="sample_identity must be a bool"):
        SimWorkerConfig(sample_identity=1)  # type: ignore[arg-type]

    ambiguous = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=(
            ScheduledRequest("a", RequestPhase.PREFILL, 4, 4),
            ScheduledRequest("b", RequestPhase.PREFILL, 4, 4),
        ),
        num_sampled=1,
    )
    with pytest.raises(ValueError):
        sampled_request_ids(ambiguous)


def test_sgl22_frozen_expectations_artifact_is_intact():
    raw = EXPECTATIONS_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTATIONS_SHA256
    payload = json.loads(raw.decode("utf-8"))
    assert payload["schema"] == "simllm-sglang-live-sampled-rows-expectations-v1"
    assert payload["task_id"] == "SGL-22"
    assert len(payload["cells"]) == 5
    assert payload["denominators"] == {
        "behavioral_families": 2,
        "behavioral_instances": 4,
        "exact_oracle_rows": 12,
        "fatal_guards": 5,
        "refusal_controls": 3,
        "total_reduced_intervals": 174,
    }
