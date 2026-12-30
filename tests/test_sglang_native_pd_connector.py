"""Unit and live-SGLang tests for the SGL-35 bufferless native P/D connector."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from simllm.adapters.sglang import pd_session, sglang_is_available
from simllm.adapters.sglang.pd_session import (
    SGLANG_DEFAULT_BOOTSTRAP_PORT,
    SGLANG_FAKE_BOOTSTRAP_HOST,
    SGLANG_NATIVE_PD_JOIN_MODE,
    SGLANG_NATIVE_PD_SEAM_STATUS,
    SGLANG_NATIVE_SEAM_STATUS,
    SGLANG_PD_JOIN_MODE,
    SglangDisaggregatedSession,
    SglangPdRequest,
    SglangPdSessionConfig,
)
from simllm.adapters.sglang.pump import (
    DisaggHandoffMetadata,
    SglangSchedulerPump,
    build_in_process_scheduler,
)
from simllm.compute import ModelDims
from simllm.core import (
    DeclaredKvHandoffPolicy,
    KvHandoffGeometry,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    StepResult,
)
from simllm.placement import SglangPoolArrangement

GRANITE_REVISION = "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"


def _cached_granite_snapshot() -> Path | None:
    override = os.environ.get("SIMLLM_SGLANG_GRANITE_MODEL_PATH")
    if override:
        candidate = Path(override)
        return candidate if candidate.is_dir() else None
    candidate = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--ibm-granite--granite-3.0-1b-a400m-instruct"
        / "snapshots"
        / GRANITE_REVISION
    )
    return candidate if candidate.is_dir() else None


def _dims() -> ModelDims:
    return ModelDims(
        num_layers=24,
        hidden_size=1024,
        intermediate_size=64,
        num_heads=2,
        num_kv_heads=1,
        head_size=64,
        vocab_size=49_155,
        dtype_bytes=2,
        num_experts=32,
        top_k=8,
        moe_intermediate_size=64,
        local_num_experts=32,
    )


def _geometry() -> KvHandoffGeometry:
    return KvHandoffGeometry(
        num_layers=24,
        num_kv_heads=8,
        head_size=64,
        element_bytes=2,
    )


def _arrangement(size: int) -> SglangPoolArrangement:
    return SglangPoolArrangement(
        enable_data_parallel_attention=True,
        attention_data_parallel_size=size,
        dense_data_parallel_size=size,
        expert_parallel_size=size,
    )


def _session_config(
    tmp_path: Path,
    *,
    model_path: Path | None = None,
    use_native_pd_connector: bool = False,
    project_remote_kv_length: bool = False,
    handoff_ps: int = 100_000_000,
) -> SglangPdSessionConfig:
    return SglangPdSessionConfig(
        model_path=tmp_path / "model" if model_path is None else model_path,
        workdir=tmp_path / "workdir",
        dims=_dims(),
        handoff_geometry=_geometry(),
        handoff_policy=DeclaredKvHandoffPolicy(handoff_ps),
        prefill_arrangement=_arrangement(8),
        decode_arrangement=_arrangement(8),
        prefill_engines=1,
        decode_engines=1,
        simulated_gpus_per_engine=8,
        context_length=64,
        max_total_tokens=512,
        max_running_requests=8,
        token_id=512,
        random_seed=173,
        project_remote_kv_length=project_remote_kv_length,
        use_native_pd_connector=use_native_pd_connector,
    )


class _Sender:
    def __init__(self) -> None:
        self.socket = object()


class _Channels:
    def __init__(self) -> None:
        self.send_to_tokenizer = _Sender()


class _Streamer:
    def __init__(self) -> None:
        self.send_to_detokenizer = _Sender()


@dataclass
class _StubReq:
    rid: str
    bootstrap_room: int
    output_ids: list[int] = field(default_factory=list)


@dataclass
class _StubDecodeRequest:
    req: _StubReq
    metadata_buffer_index: int


class _Matrix2D:
    def __init__(self, rows: int, cols: int) -> None:
        self._data = [[0 for _ in range(cols)] for _ in range(rows)]

    def __setitem__(self, index: tuple[int, int], value: int) -> None:
        r, c = index
        self._data[r][c] = int(value)

    def __getitem__(self, index: tuple[int, int]) -> int:
        r, c = index
        return self._data[r][c]


class _StubMetadataBuffers:
    def __init__(self, size: int = 8) -> None:
        self.output_ids = _Matrix2D(size, 4)
        self.cached_tokens = _Matrix2D(size, 4)
        self.bootstrap_room = _Matrix2D(size, 1)


class _StubPrefillScheduler:
    def __init__(self) -> None:
        self.disaggregation_mode = SimpleNamespace(value="prefill")
        self.calls: list[tuple[Any, ...]] = []
        self.waiting_queue: list[_StubReq] = []
        self.running_batch = "running-0"
        self.last_batch: Any = None
        self.cur_batch_for_debug: Any = None
        self.chunked_req = None
        self.enable_staging = False
        self.output_streamer = _Streamer()
        self.ipc_channels = _Channels()
        self._bootstrapped = [_StubReq("req-native-0", bootstrap_room=7)]
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            pop_bootstrapped=self._pop_bootstrapped
        )
        self.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=self._prepare_for_forward
        )

    def _pop_bootstrapped(self) -> list[_StubReq]:
        self.calls.append(("pop_bootstrapped",))
        rows = list(self._bootstrapped)
        self._bootstrapped.clear()
        return rows

    def _prepare_for_forward(self, batch: Any, chunked_req: Any = None) -> Any:
        del chunked_req
        self.calls.append(("prepare_for_forward", batch is not None))
        return batch

    def get_next_disagg_prefill_batch_to_run(
        self,
        *,
        running_batch: Any,
        last_batch: Any,
    ) -> Any:
        self.calls.append(
            ("get_next_disagg_prefill_batch_to_run", running_batch, last_batch)
        )
        if not self.waiting_queue:
            return SimpleNamespace(batch_to_run=None, running_batch=running_batch)
        reqs = list(self.waiting_queue)
        self.waiting_queue.clear()
        batch = SimpleNamespace(reqs=reqs, forward_mode="EXTEND")
        return SimpleNamespace(batch_to_run=batch, running_batch="running-1")

    def run_batch(self, batch: Any) -> Any:
        self.calls.append(("run_batch", tuple(r.rid for r in batch.reqs)))
        return "prefill-result"

    def process_batch_result(self, batch: Any, result: Any) -> None:
        self.calls.append(("process_batch_result", result))
        for req in batch.reqs:
            req.output_ids.append(512)

    def process_disagg_prefill_inflight_queue(self) -> None:
        self.calls.append(("process_disagg_prefill_inflight_queue",))
        payload = SimpleNamespace(
            rids=["req-native-0"],
            finished_reasons=[{"type": "length", "length": 0}],
            completion_tokens=[1],
            cached_tokens=[3],
            retraction_counts=[0],
            output_ids=[[512]],
        )
        self.output_streamer.send_to_detokenizer.send_output(payload)

    def on_idle(self) -> None:
        self.calls.append(("on_idle",))


class _StubDecodeTransferQueue:
    def __init__(self, metadata_buffers: _StubMetadataBuffers) -> None:
        self.metadata_buffers = metadata_buffers
        self.queue: list[_StubDecodeRequest] = []

    def extend(self, req_conns: list[_StubDecodeRequest]) -> None:
        self.queue.extend(req_conns)


class _StubDecodeScheduler:
    def __init__(self, *, room: int = 7) -> None:
        self.disaggregation_mode = SimpleNamespace(value="decode")
        self.calls: list[tuple[Any, ...]] = []
        self._engine_paused = False
        self.running_batch = "running-0"
        self.last_batch: Any = None
        self.cur_batch_for_debug: Any = None
        self.chunked_req = None
        self.output_streamer = _Streamer()
        self.ipc_channels = _Channels()
        self.disagg_metadata_buffers = _StubMetadataBuffers()
        self.disagg_decode_transfer_queue = _StubDecodeTransferQueue(
            self.disagg_metadata_buffers
        )
        self._pending = [
            _StubDecodeRequest(
                req=_StubReq("req-native-0", bootstrap_room=room),
                metadata_buffer_index=2,
            )
        ]
        self.disagg_decode_prealloc_queue = SimpleNamespace(
            prefetch_prefill_dp_rank_queries=self._prefetch
        )
        self.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=self._prepare_for_forward
        )

    def _prefetch(self) -> None:
        self.calls.append(("prefetch_prefill_dp_rank_queries",))

    def _prepare_for_forward(self, batch: Any, chunked_req: Any = None) -> Any:
        del chunked_req
        self.calls.append(("prepare_for_forward", batch is not None))
        return batch

    def process_decode_queue(self) -> None:
        self.calls.append(("process_decode_queue",))
        rows = list(self._pending)
        self._pending.clear()
        if rows:
            self.disagg_decode_transfer_queue.extend(rows)

    def get_next_disagg_decode_batch_to_run(self, *, running_batch: Any) -> Any:
        self.calls.append(("get_next_disagg_decode_batch_to_run", running_batch))
        if not self.disagg_decode_transfer_queue.queue:
            return SimpleNamespace(batch_to_run=None, running_batch=running_batch)
        dr = self.disagg_decode_transfer_queue.queue.pop(0)
        slot = dr.metadata_buffer_index
        tok = self.disagg_metadata_buffers.output_ids[slot, 0]
        dr.req.output_ids.append(tok)
        self.output_streamer.send_to_detokenizer.send_output(
            SimpleNamespace(
                rids=[dr.req.rid],
                finished_reasons=[None],
                completion_tokens=[1],
                cached_tokens=[self.disagg_metadata_buffers.cached_tokens[slot, 0]],
                retraction_counts=[0],
                output_ids=[[tok]],
            )
        )
        batch = SimpleNamespace(reqs=[dr.req], forward_mode="DECODE")
        return SimpleNamespace(batch_to_run=batch, running_batch="running-decode-1")

    def run_batch(self, batch: Any) -> Any:
        self.calls.append(("run_batch", tuple(r.rid for r in batch.reqs)))
        return "decode-result"

    def process_batch_result(self, batch: Any, result: Any) -> None:
        self.calls.append(("process_batch_result", result))
        for req in batch.reqs:
            req.output_ids.append(512)
            self.output_streamer.send_to_detokenizer.send_output(
                SimpleNamespace(
                    rids=[req.rid],
                    finished_reasons=[{"type": "length", "length": 2}],
                    completion_tokens=[len(req.output_ids)],
                    cached_tokens=[3],
                    retraction_counts=[0],
                    output_ids=[[512]],
                )
            )

    def on_idle(self) -> None:
        self.calls.append(("on_idle",))


class _FakeModalPoolEngine:
    """Stub process engine covering both driver-level and native connector modes."""

    instances: ClassVar[list[_FakeModalPoolEngine]] = []

    def __init__(self, config: Any, *, timeout_s: int) -> None:
        del timeout_s
        self.config = config
        self.role = config.role
        self.ordinal = config.ordinal
        self.engine_id = config.engine_id
        self.ranks = config.ranks
        self.tensor_parallel_ranks = config.tensor_parallel_ranks
        self.attention_data_parallel_ranks = config.attention_data_parallel_ranks
        self.dense_data_parallel_ranks = config.dense_data_parallel_ranks
        self.expert_parallel_ranks = config.expert_parallel_ranks
        self.process_id = 500 + len(type(self).instances)
        self.scheduler_type = "Scheduler"
        self.worker_type = "SimTpModelWorker"
        self.disaggregation_mode = (
            config.role.value if config.use_native_pd_connector else "null"
        )
        self.kv_buffer_bytes = 0
        self.records: list[StepRecord] = []
        self.results: list[StepResult] = []
        self.submissions: list[dict[str, Any]] = []
        self._active: dict[str, dict[str, Any]] = {}
        self._step_index = 0
        type(self).instances.append(self)

    @property
    def has_unfinished_requests(self) -> bool:
        return bool(self._active)

    def submit(
        self,
        *,
        request_id: str,
        input_token_ids: tuple[int, ...],
        max_new_tokens: int,
        **kwargs: Any,
    ) -> None:
        self.submissions.append(
            {
                "request_id": request_id,
                "input_token_ids": tuple(input_token_ids),
                "max_new_tokens": max_new_tokens,
                **kwargs,
            }
        )
        decode_steps = (
            max_new_tokens - 1
            if (self.config.use_native_pd_connector and self.role.value == "decode")
            else max_new_tokens
        )
        self._active[request_id] = {
            "prompt_len": len(input_token_ids),
            "remaining": decode_steps,
            "target_completions": max_new_tokens,
            "step_offset": 0,
            "bootstrap_token_id": kwargs.get("bootstrap_token_id", 512),
        }

    def step(self, now_ps: int) -> dict[str, Any]:
        rids = list(self._active)
        is_prefill = self.role.value == "prefill"
        scheduled = []
        for rid in rids:
            entry = self._active[rid]
            entry["step_offset"] += 1
            if is_prefill:
                scheduled.append(
                    ScheduledRequest(
                        rid,
                        RequestPhase.PREFILL,
                        entry["prompt_len"],
                        context_length=entry["prompt_len"],
                    )
                )
            else:
                ctx = (
                    entry["prompt_len"] + entry["step_offset"]
                    if self.config.use_native_pd_connector
                    else entry["step_offset"]
                )
                scheduled.append(
                    ScheduledRequest(
                        rid,
                        RequestPhase.DECODE,
                        1,
                        context_length=ctx,
                    )
                )
        record = StepRecord(
            step_index=self._step_index,
            virtual_time_ps=now_ps,
            scheduled=scheduled,
            num_sampled=len(rids),
            sampled_request_ids=list(rids),
        )
        self._step_index += 1
        self.records.append(record)
        latency = 20_000_000 if is_prefill else 10_000_000
        result = StepResult(
            step_index=record.step_index,
            step_latency_ps=latency,
            completed_at_ps=now_ps + latency,
        )
        self.results.append(result)
        completions = []
        emitted: dict[str, tuple[int, ...]] = {}
        for rid in rids:
            entry = self._active[rid]
            entry["remaining"] -= 1
            if entry["remaining"] == 0:
                self._active.pop(rid)
                completions.append(
                    SimpleNamespace(
                        request_id=rid,
                        output_token_count=entry["target_completions"],
                        cached_token_count=0,
                    )
                )
                if is_prefill:
                    emitted[rid] = (512,)
                elif self.config.use_native_pd_connector:
                    emitted[rid] = (
                        int(entry["bootstrap_token_id"]),
                        *(512 for _ in range(entry["target_completions"] - 1)),
                    )
                else:
                    emitted[rid] = tuple(
                        512 for _ in range(entry["target_completions"])
                    )
        return {
            "completed_at_ps": now_ps + latency,
            "record": record,
            "result": result,
            "completions": tuple(completions),
            "emitted_tokens": emitted,
            "token_id": 512,
        }

    def pricing_provenance(self) -> Any:
        return self.config.provider.pricing_provenance()

    def close(self) -> None:
        return None


def test_disagg_handoff_metadata_validates_fields() -> None:
    meta = DisaggHandoffMetadata(
        request_id="req-0",
        bootstrap_room=11,
        bootstrap_token_id=512,
        cached_tokens=4,
    )
    assert meta.bootstrap_room == 11
    assert meta.bootstrap_token_id == 512
    assert meta.cached_tokens == 4

    with pytest.raises(ValueError, match="bootstrap_room must be positive"):
        DisaggHandoffMetadata("req-0", 0, 512)
    with pytest.raises(TypeError, match="bootstrap_room must be a positive integer"):
        DisaggHandoffMetadata("req-0", True, 512)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bootstrap_token_id must be nonnegative"):
        DisaggHandoffMetadata("req-0", 1, -1)


def test_pump_unrolls_native_prefill_and_decode_loops_and_seeds_metadata() -> None:
    prefill = _StubPrefillScheduler()
    prefill_pump = SglangSchedulerPump(prefill)
    p_outcome = prefill_pump.step()

    assert prefill.calls == [
        ("pop_bootstrapped",),
        ("get_next_disagg_prefill_batch_to_run", "running-0", None),
        ("prepare_for_forward", True),
        ("run_batch", ("req-native-0",)),
        ("process_batch_result", "prefill-result"),
        ("process_disagg_prefill_inflight_queue",),
    ]
    assert p_outcome.ran_batch is True
    assert p_outcome.completions[0].request_id == "req-native-0"
    assert p_outcome.completions[0].output_token_count == 1
    assert prefill_pump.output_token_ids("req-native-0") == (512,)

    decode = _StubDecodeScheduler(room=7)
    decode_pump = SglangSchedulerPump(decode)
    decode_pump.register_disagg_handoff_metadata(
        request_id="req-native-0",
        bootstrap_room=7,
        bootstrap_token_id=512,
        cached_tokens=3,
    )
    d_outcome = decode_pump.step()

    assert decode.calls == [
        ("prefetch_prefill_dp_rank_queries",),
        ("process_decode_queue",),
        ("get_next_disagg_decode_batch_to_run", "running-0"),
        ("prepare_for_forward", True),
        ("run_batch", ("req-native-0",)),
        ("process_batch_result", "decode-result"),
    ]
    assert decode.disagg_metadata_buffers.output_ids[2, 0] == 512
    assert decode.disagg_metadata_buffers.cached_tokens[2, 0] == 3
    assert decode.disagg_metadata_buffers.bootstrap_room[2, 0] == 7
    assert d_outcome.ran_batch is True
    assert d_outcome.completions[0].output_token_count == 2
    assert decode_pump.output_token_ids("req-native-0") == (512, 512)


def test_decode_pump_fails_closed_on_missing_or_mismatched_handoff_metadata() -> None:
    unregistered = _StubDecodeScheduler(room=7)
    pump = SglangSchedulerPump(unregistered)
    with pytest.raises(RuntimeError, match="no registered native handoff metadata"):
        pump.step()

    mismatched = _StubDecodeScheduler(room=9)
    mismatch_pump = SglangSchedulerPump(mismatched)
    mismatch_pump.register_disagg_handoff_metadata(
        request_id="req-native-0",
        bootstrap_room=7,
        bootstrap_token_id=512,
    )
    with pytest.raises(RuntimeError, match="bootstrap_room 9 disagrees"):
        mismatch_pump.step()


def test_session_config_refuses_invalid_native_connector_combinations(
    tmp_path: Path,
) -> None:
    base = _session_config(tmp_path)
    with pytest.raises(TypeError, match="use_native_pd_connector must be a boolean"):
        SglangPdSessionConfig(
            **{**base.__dict__, "use_native_pd_connector": 1}
        )
    with pytest.raises(
        ValueError,
        match="cannot be combined with driver-level project_remote_kv_length",
    ):
        _session_config(
            tmp_path,
            use_native_pd_connector=True,
            project_remote_kv_length=True,
        )
    with pytest.raises(ValueError, match="unsupported disaggregation_mode"):
        build_in_process_scheduler(
            model_path="stub-model",
            disaggregation_mode="bogus",
        )


def test_session_native_connector_conserves_exact_request_id_and_driver_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeModalPoolEngine.instances = []
    monkeypatch.setattr(pd_session, "_ProcessPoolEngine", _FakeModalPoolEngine)

    req = SglangPdRequest("stable-req-0", (11, 12, 13, 14, 15, 16, 17, 18), 4, 0)

    with SglangDisaggregatedSession(
        _session_config(tmp_path / "native-100", use_native_pd_connector=True)
    ) as native_session:
        native_low = native_session.run_requests((req,)).requests[0]

    assert native_low.prefill_internal_request_id == "stable-req-0"
    assert native_low.decode_internal_request_id == "stable-req-0"
    assert native_low.join_metadata["join_mode"] == SGLANG_NATIVE_PD_JOIN_MODE
    assert (
        native_low.join_metadata["native_seam_status"]
        == SGLANG_NATIVE_PD_SEAM_STATUS
    )
    assert native_low.join_metadata["bootstrap_host"] == SGLANG_FAKE_BOOTSTRAP_HOST
    assert (
        native_low.join_metadata["bootstrap_port"] == SGLANG_DEFAULT_BOOTSTRAP_PORT
    )
    assert native_low.join_metadata["bootstrap_room"] == 1
    assert [
        row.scheduled[0].context_length for row in native_low.decode_records
    ] == [9, 10, 11, 12]
    assert native_low.timeline.decomposition_total_ps == native_low.timeline.ttft_ps

    with SglangDisaggregatedSession(
        _session_config(
            tmp_path / "native-200",
            use_native_pd_connector=True,
            handoff_ps=200_000_000,
        )
    ) as native_high_session:
        native_high = native_high_session.run_requests((req,)).requests[0]

    assert (
        native_high.timeline.ttft_ps - native_low.timeline.ttft_ps
        == 100_000_000
    )
    assert native_high.timeline.tpot_ps == native_low.timeline.tpot_ps

    with SglangDisaggregatedSession(
        _session_config(tmp_path / "driver-default")
    ) as default_session:
        driver_row = default_session.run_requests((req,)).requests[0]

    assert driver_row.join_metadata["join_mode"] == SGLANG_PD_JOIN_MODE
    assert driver_row.join_metadata["native_seam_status"] == SGLANG_NATIVE_SEAM_STATUS
    assert driver_row.prefill_internal_request_id != driver_row.decode_internal_request_id
    assert driver_row.timeline.tpot_ps == Fraction(10_000_000)


@pytest.mark.skipif(
    not sglang_is_available() or _cached_granite_snapshot() is None,
    reason="live pinned SGLang runtime and cached Granite snapshot are required",
)
def test_live_sglang_native_pd_connector_end_to_end(tmp_path: Path) -> None:
    model_path = _cached_granite_snapshot()
    assert model_path is not None

    req = SglangPdRequest(
        "live-native-req-0",
        (101, 102, 103, 104, 105, 106, 107, 108),
        4,
        0,
    )
    with SglangDisaggregatedSession(
        _session_config(
            tmp_path / "live-native",
            model_path=model_path,
            use_native_pd_connector=True,
            handoff_ps=100_000_000,
        )
    ) as session:
        assert session.prefill_engines[0].disaggregation_mode == "prefill"
        assert session.decode_engines[0].disaggregation_mode == "decode"
        assert session.prefill_engines[0].kv_buffer_bytes == 0
        assert session.decode_engines[0].kv_buffer_bytes == 0
        low = session.run_requests((req,)).requests[0]
        req_high = SglangPdRequest(
            "live-native-req-1",
            (201, 102, 103, 104, 105, 106, 107, 108),
            4,
            session.clock.now_ps,
        )
        high = session.run_requests(
            (req_high,),
            handoff_policy=DeclaredKvHandoffPolicy(200_000_000),
        ).requests[0]

    assert low.prefill_internal_request_id == "live-native-req-0"
    assert low.decode_internal_request_id == "live-native-req-0"
    assert low.join_metadata["join_mode"] == SGLANG_NATIVE_PD_JOIN_MODE
    assert len(low.prefill_records) == 1
    assert len(low.decode_records) == 4
    assert all(
        sreq.phase is RequestPhase.DECODE
        for rec in low.decode_records
        for sreq in rec.scheduled
    )
    assert [
        rec.scheduled[0].context_length for rec in low.decode_records
    ] == [9, 10, 11, 12]
    assert low.timeline.decomposition_total_ps == low.timeline.ttft_ps
    assert high.timeline.ttft_ps - low.timeline.ttft_ps == 100_000_000
    assert high.timeline.tpot_ps == low.timeline.tpot_ps
