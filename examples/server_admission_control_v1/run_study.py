"""Pre-registered CORE-32 server admission control study runner."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from simllm.adapters.vllm import (
    SimExecutorConfig,
    configure,
    latest_worker,
    reset_configuration,
)
from simllm.core import (
    SERVER_ADMISSION_CONTROL_AUTHORITY,
    BookkeepingLedger,
    BookkeepingScope,
    CoarseDeviceProfile,
    CoarseDeviceRuntime,
    CompletionReducer,
    ComputeWork,
    CreatedObjectKind,
    CreatedObjectRecord,
    CreatedObjectRef,
    ExecutionGraph,
    ExecutionOperation,
    FrameworkRequestArrival,
    ObjectOwner,
    OperationCorrelation,
    ProcessingStage,
    RequestBookkeeper,
    RequestPhase,
    RequestQueueBreakdown,
    RequestRateLimit,
    ScheduledRequest,
    ServerAdmissionPolicy,
    StagePhase,
    StageRecord,
    StepRecord,
    StepResult,
    TokenRateLimit,
    VirtualClock,
    bookkeeping_ledger_v3_from_json,
    bookkeeping_ledger_v3_to_json,
    project_request_queue_breakdowns,
)
from simllm.core.admission_control import PS_PER_SECOND
from simllm.preplay import (
    ForwardPhase,
    PreplayTrace,
    RequestArrival,
    StopReason,
    join_preplay_arrivals,
    read_preplay_trace,
    write_preplay_replay_run,
    write_preplay_trace,
)
from simllm.workload import AdmissionMode, RequestAdmissionGate

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_JSON = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD = STUDY_DIR / "expectations.md"
RESULT_SCHEMA = "simllm-server-admission-control-results-v1"
SERVICE_PS = 1_000_000

MODEL_RELATIVE_PATH = (
    Path("hub")
    / "models--ibm-granite--granite-3.0-1b-a400m-instruct"
    / "snapshots"
    / "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
)
GRANITE_FIXTURE = REPO_ROOT / "examples/preplay_trace_v1/granite_length_cap.jsonl"
TOKENS: dict[str, tuple[int, ...]] = {
    "r0": (38, 39, 40, 41),
    "r1": (61,),
    "r2": (62,),
    "r3": (63,),
    **{f"x{idx}": (64,) for idx in range(16)},
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git_cmd(*args: str, cwd: Path = REPO_ROOT) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _expect_raise(
    exc_type: type[BaseException],
    substr: str,
    fn: Any,
) -> bool:
    try:
        fn()
    except exc_type as exc:
        return substr.lower() in str(exc).lower()
    return False


def _hf_home() -> Path:
    env_val = os.environ.get("HF_HOME")
    base = Path(env_val) if env_val else (Path.home() / ".cache" / "huggingface")
    if not base.is_dir():
        raise RuntimeError("HF_HOME or default Hugging Face cache directory is missing")
    return base


def _model_path() -> Path:
    path = _hf_home() / MODEL_RELATIVE_PATH
    if not path.is_dir():
        raise RuntimeError("cached Granite snapshot directory is missing")
    return path


@contextmanager
def _engine_environment() -> Iterator[None]:
    values = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_USE_V1": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "SIMLLM_VLLM_WORKER_MODE": "skeleton",
        "SIMLLM_VLLM_MODE": "virtual",
    }
    previous = {name: os.environ.get(name) for name in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _write_fixed_trace(run_dir: Path) -> Path:
    granite = read_preplay_trace(GRANITE_FIXTURE)
    source = granite.requests[0]
    prefill = tuple(source.prefill_tokens[:2])
    prompt = tuple(token.token_id for token in prefill)
    route_template = source.prefill_tokens[0]
    requests = []
    for index, (request_id, output_tokens) in enumerate(TOKENS.items()):
        decode = tuple(
            replace(
                route_template,
                phase=ForwardPhase.DECODE,
                token_index=token_index,
                token_id=token_id,
            )
            for token_index, token_id in enumerate(output_tokens[:-1])
        )
        requests.append(
            replace(
                source,
                request_id=request_id,
                prompt_sha256=f"{(index % 15) + 1:x}" * 64,
                input_token_ids=prompt,
                max_new_tokens=len(output_tokens),
                stop_strings=(),
                output_text=f"synthetic {request_id}",
                output_token_ids=output_tokens,
                stop_reason=StopReason.LENGTH_CAP,
                matched_stop_string=None,
                prefill_tokens=prefill,
                decode_tokens=decode,
            )
        )
    trace = PreplayTrace(provenance=granite.provenance, requests=tuple(requests))
    return write_preplay_trace(
        run_dir / "fixed-trace.jsonl",
        trace.provenance,
        trace.requests,
    )


class _CoreMetricSink:
    def __init__(self, bookkeeper: RequestBookkeeper) -> None:
        self.bookkeeper = bookkeeper
        self.runtime = CoarseDeviceRuntime(CoarseDeviceProfile())
        self.reducer: CompletionReducer | None = None

    def bind_clock(self, clock: VirtualClock) -> None:
        self.reducer = CompletionReducer(
            clock,
            bookkeeping=self.bookkeeper.snapshot(),
        )

    def __call__(
        self, record: StepRecord, _observations: Any = None
    ) -> StepResult | None:
        if not record.scheduled:
            return None
        assert self.reducer is not None
        request_ids = tuple(req.request_id for req in record.scheduled)
        op = ExecutionOperation(
            operation_id=f"compute-{record.step_index}",
            rank=0,
            logical_queue="server-admission-compute",
            work=ComputeWork(
                "server-admission-step",
                nominal_duration_ps=SERVICE_PS,
            ),
            correlation=OperationCorrelation(request_ids=request_ids),
        )
        graph = ExecutionGraph(
            execution_id=f"server-admission-step-{record.step_index}",
            step_index=record.step_index,
            released_at_ps=record.virtual_time_ps,
            operations=(op,),
            completion_operation_ids=(op.operation_id,),
        )
        execution = self.runtime.execute(graph, bookkeeping=self.bookkeeper)
        assert self.runtime.last_report is not None
        return self.reducer.reduce(
            record, graph, execution, self.runtime.last_report
        )


@dataclass(frozen=True)
class _LiveVllmCell:
    ledger: BookkeepingLedger
    ledger_bytes: bytes
    step_stream_bytes: bytes
    breakdowns: dict[str, RequestQueueBreakdown]
    ttft_ps: dict[str, int]
    tokens: dict[str, tuple[int, ...]]
    submitted_ids: tuple[str, ...]
    rejected_ids: tuple[str, ...]


def _drive_live_vllm_cell(
    work_dir: Path,
    trace_path: Path,
    *,
    request_ids: tuple[str, ...],
    arrival_offset_ps: int,
    policy: ServerAdmissionPolicy | None,
    guards: dict[str, Any],
) -> _LiveVllmCell:
    from vllm import LLM, SamplingParams

    work_dir.mkdir(parents=True, exist_ok=False)
    bookkeeper = RequestBookkeeper()
    arrivals = tuple(
        RequestArrival(
            request_id=req_id,
            arrived_at_ps=0 if req_id == "r0" else arrival_offset_ps,
        )
        for req_id in request_ids
    )
    replay_run = join_preplay_arrivals(arrivals, trace_path, bookkeeper)
    replay_path = write_preplay_replay_run(
        replay_run, work_dir / "replay-run.json"
    )
    trace = read_preplay_trace(trace_path)
    requests = {
        req.request_id: req
        for req in trace.requests
        if req.request_id in set(request_ids)
    }
    stream_path = work_dir / "steps.jsonl"
    sink = _CoreMetricSink(bookkeeper)
    sim_cfg = SimExecutorConfig(
        mode="virtual",
        token_id=512,
        step_records_path=str(stream_path),
        replay_run_path=str(replay_path),
    )
    served: dict[str, list[int]] = {req_id: [] for req_id in request_ids}
    submitted_calls: list[str] = []
    llm: Any | None = None
    worker: Any | None = None
    reset_configuration()
    configure(step_sink=sink, config=sim_cfg)
    try:
        with _engine_environment():
            llm = LLM(
                model=str(_model_path()),
                worker_cls="simllm.adapters.vllm.SimWorker",
                enforce_eager=True,
                max_model_len=64,
                max_num_seqs=2,
                num_gpu_blocks_override=64,
                disable_log_stats=True,
                enable_chunked_prefill=False,
                enable_prefix_caching=False,
                async_scheduling=False,
            )
            worker = latest_worker()
            assert worker is not None and worker.replay is not None
            sink.bind_clock(worker.clock)
            gate = RequestAdmissionGate(
                worker.clock,
                bookkeeper,
                mode=AdmissionMode.ARRIVAL_GATED,
                policy=policy,
            )

            def submit(arrival: FrameworkRequestArrival) -> None:
                submitted_calls.append(arrival.request_id)
                req = requests[arrival.request_id]
                out_id = llm.llm_engine.add_request(
                    arrival.request_id,
                    {"prompt_token_ids": list(req.input_token_ids)},
                    SamplingParams(
                        temperature=0.0,
                        max_tokens=len(req.output_token_ids),
                        min_tokens=0,
                        stop=[],
                        detokenize=False,
                    ),
                    arrival_time=arrival.arrived_at_ps / PS_PER_SECOND,
                )
                assert out_id == arrival.request_id

            while gate.has_pending or llm.llm_engine.has_unfinished_requests():
                gate.admit_ready(submit)
                if llm.llm_engine.has_unfinished_requests():
                    outputs = llm.llm_engine.step()
                    finished_now: list[str] = []
                    for output in outputs:
                        req_id = output.request_id
                        cum = tuple(output.outputs[0].token_ids)
                        prev = tuple(served[req_id])
                        served[req_id].extend(cum[len(prev) :])
                        if output.finished:
                            finished_now.append(req_id)
                    if policy is not None and not policy.is_disabled and finished_now:
                        gate.complete_requests(finished_now)
                elif gate.has_pending:
                    gate.advance_to_next_event()
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()
        reset_configuration()

    assert sink.reducer is not None and worker is not None
    snap = bookkeeper.snapshot()
    roundtrip = bookkeeping_ledger_v3_from_json(bookkeeping_ledger_v3_to_json(snap))
    bds = {
        row.request_id: row
        for row in sink.reducer.first_token_queue_breakdowns(roundtrip)
    }
    first_ttfts: dict[str, int] = {}
    for res in worker.step_results:
        for m in res.request_metrics:
            if m.token_index == 1:
                first_ttfts[m.request_id] = m.ttft_ps
                bd = bds[m.request_id]
                assert bd.scheduler_queue_ps is not None
                conserved = (
                    bd.arrival_gate_hold_ps
                    + bd.policy_queue_ps
                    + bd.scheduler_queue_ps
                    + bd.device_critical_queue_ps
                    == m.attribution.queue_ps
                    and m.attribution.total_ps == m.ttft_ps
                )
                if conserved:
                    guards["conservation_checked"] += 1
                else:
                    guards["conservation_failures"] += 1

    # G3 + G5 checks on this live vLLM cell
    admitted_set = set(gate.admitted_request_ids)
    rejected_set = set(gate.rejected_request_ids)
    if (
        tuple(submitted_calls) != gate.admitted_request_ids
        or (admitted_set & rejected_set)
        or (policy is not None and not policy.is_disabled and gate.in_flight_count != 0)
    ):
        guards["scheduler_authority_ok"] = False
        guards["zero_leakage_ok"] = False
    for rej_id in rejected_set:
        if bds[rej_id].scheduler_entered_at_ps is not None:
            guards["zero_leakage_ok"] = False

    return _LiveVllmCell(
        ledger=snap,
        ledger_bytes=_canonical_json_bytes(bookkeeping_ledger_v3_to_json(snap)),
        step_stream_bytes=stream_path.read_bytes(),
        breakdowns=bds,
        ttft_ps=first_ttfts,
        tokens={k: tuple(v) for k, v in served.items() if v},
        submitted_ids=tuple(submitted_calls),
        rejected_ids=gate.rejected_request_ids,
    )


def _make_req(
    req_id: str,
    arrived_at_ps: int,
    *,
    prompt_tokens: int | None = None,
) -> CreatedObjectRecord:
    meta = () if prompt_tokens is None else (("prompt_tokens", prompt_tokens),)
    return CreatedObjectRecord(
        ref=CreatedObjectRef(
            CreatedObjectKind.FRAMEWORK_REQUEST, f"request:{req_id}"
        ),
        owner=ObjectOwner.FRAMEWORK,
        created_at_ps=arrived_at_ps,
        scope=BookkeepingScope(
            correlation=OperationCorrelation(request_ids=(req_id,))
        ),
        native_id=req_id,
        metadata=meta,
    )


def _drive_core_fifo_server(
    records: tuple[CreatedObjectRecord, ...],
    policy: ServerAdmissionPolicy | None,
    *,
    service_ps: int,
    scheduler_concurrency: int = 1,
    guards: dict[str, Any],
) -> tuple[
    dict[str, RequestQueueBreakdown],
    dict[str, int],
    RequestAdmissionGate,
    BookkeepingLedger,
]:
    bk = RequestBookkeeper()
    bk.extend(records)
    clock = VirtualClock()
    reducer = CompletionReducer(clock, bookkeeping=bk.snapshot())
    rt = CoarseDeviceRuntime(CoarseDeviceProfile())
    gate = RequestAdmissionGate(
        clock,
        bk,
        mode=AdmissionMode.ARRIVAL_GATED,
        policy=policy,
    )
    waiting: list[str] = []
    step_idx = 0
    first_ttft: dict[str, int] = {}
    while gate.has_pending or waiting:
        gate.admit_ready(lambda a: waiting.append(a.request_id))
        if waiting:
            batch = waiting[:scheduler_concurrency]
            del waiting[:scheduler_concurrency]
            op = ExecutionOperation(
                operation_id=f"c-{step_idx}",
                rank=0,
                logical_queue="c0",
                work=ComputeWork("step", nominal_duration_ps=service_ps),
                correlation=OperationCorrelation(request_ids=tuple(batch)),
            )
            rec = StepRecord(
                step_index=step_idx,
                virtual_time_ps=clock.now_ps,
                scheduled=[
                    ScheduledRequest(
                        rid, RequestPhase.PREFILL, 1, context_length=1
                    )
                    for rid in batch
                ],
                num_sampled=len(batch),
                sampled_request_ids=list(batch),
            )
            graph = ExecutionGraph(
                f"core-step-{step_idx}",
                step_idx,
                clock.now_ps,
                (op,),
                (op.operation_id,),
            )
            res = rt.execute(graph, bookkeeping=bk)
            assert rt.last_report is not None
            step_res = reducer.reduce(rec, graph, res, rt.last_report)
            for m in step_res.request_metrics:
                first_ttft[m.request_id] = m.ttft_ps
            if policy is not None and not policy.is_disabled:
                gate.complete_requests(batch)
            step_idx += 1
        elif gate.has_pending:
            gate.advance_to_next_event()

    snap = bk.snapshot()
    roundtrip = bookkeeping_ledger_v3_from_json(bookkeeping_ledger_v3_to_json(snap))
    bds = {
        row.request_id: row
        for row in reducer.first_token_queue_breakdowns(roundtrip)
    }
    for rid, ttft in first_ttft.items():
        bd = bds[rid]
        assert bd.scheduler_queue_ps is not None
        if (
            bd.arrival_gate_hold_ps
            + bd.policy_queue_ps
            + bd.scheduler_queue_ps
            + bd.device_critical_queue_ps
            + service_ps
            == ttft
        ):
            guards["conservation_checked"] += 1
        else:
            guards["conservation_failures"] += 1
    if policy is not None and not policy.is_disabled and gate.in_flight_count != 0:
        guards["zero_leakage_ok"] = False
    return bds, first_ttft, gate, snap


def _row_dict(
    bd: RequestQueueBreakdown, ttft_ps: int
) -> dict[str, int]:
    assert bd.scheduler_queue_ps is not None
    return {
        "arrival_gate_hold_ps": bd.arrival_gate_hold_ps,
        "policy_queue_ps": bd.policy_queue_ps,
        "scheduler_queue_ps": bd.scheduler_queue_ps,
        "ttft_ps": ttft_ps,
    }


def run_campaign(output_dir: Path) -> dict[str, Any]:
    started_wall = time.monotonic()
    if output_dir.exists():
        raise SystemExit(f"output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    work_root = output_dir / "work"
    work_root.mkdir()

    frozen = json.loads(EXPECTATIONS_JSON.read_text(encoding="utf-8"))
    guards: dict[str, Any] = {
        "conservation_checked": 0,
        "conservation_failures": 0,
        "scheduler_authority_ok": True,
        "transactional_refusal_ok": True,
        "zero_leakage_ok": True,
    }

    # --- G1: Pre-registration lineage and hashes ---
    rel_json = "examples/server_admission_control_v1/expectations.json"
    rel_md = "examples/server_admission_control_v1/expectations.md"
    rel_attr = "examples/server_admission_control_v1/.gitattributes"
    commits = _git_cmd("log", "--reverse", "--format=%H", "--", rel_json).splitlines()
    freeze_commit = commits[-1] if commits else ""
    allowed_freeze_files = {rel_json, rel_md, rel_attr}
    all_freeze_commits_pure = bool(commits) and all(
        set(
            _git_cmd(
                "diff-tree", "--no-commit-id", "--name-only", "-r", c
            ).splitlines()
        ).issubset(allowed_freeze_files)
        for c in commits
    )
    head_commit = _git_cmd("rev-parse", "HEAD")
    is_ancestor = (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", freeze_commit, "HEAD"],
            cwd=REPO_ROOT,
            check=False,
        ).returncode
        == 0
        if freeze_commit
        else False
    )
    json_sha_disk = _sha256_file(EXPECTATIONS_JSON)
    md_sha_disk = _sha256_file(EXPECTATIONS_MD)
    json_sha_git = (
        _sha256_bytes(
            subprocess.run(
                ["git", "cat-file", "-p", f"{freeze_commit}:{rel_json}"],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
            ).stdout
        )
        if freeze_commit
        else ""
    )
    md_sha_git = (
        _sha256_bytes(
            subprocess.run(
                ["git", "cat-file", "-p", f"{freeze_commit}:{rel_md}"],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
            ).stdout
        )
        if freeze_commit
        else ""
    )
    g1_ok = (
        bool(freeze_commit)
        and freeze_commit != head_commit
        and is_ancestor
        and all_freeze_commits_pure
        and json_sha_disk == json_sha_git
        and md_sha_disk == md_sha_git
    )

    # --- G2: Input dependency digests + ALL_AT_ONCE / ARRIVAL_GATED disabled identity ---
    deps_ok = all(
        _sha256_file(REPO_ROOT / rel_p) == exp_sha
        for rel_p, exp_sha in frozen["input_dependencies_sha256"].items()
    )
    bk_aao_none = RequestBookkeeper()
    bk_aao_dis = RequestBookkeeper()
    for bk_tmp in (bk_aao_none, bk_aao_dis):
        bk_tmp.extend((_make_req("b1", 500), _make_req("b0", 0)))
    g_aao_none = RequestAdmissionGate(
        VirtualClock(7), bk_aao_none, mode=AdmissionMode.ALL_AT_ONCE
    )
    g_aao_dis = RequestAdmissionGate(
        VirtualClock(7),
        bk_aao_dis,
        mode=AdmissionMode.ALL_AT_ONCE,
        policy=ServerAdmissionPolicy.disabled(),
    )
    aao_none_ids: list[str] = []
    aao_dis_ids: list[str] = []
    g_aao_none.admit_ready(lambda a: aao_none_ids.append(a.request_id))
    g_aao_dis.admit_ready(lambda a: aao_dis_ids.append(a.request_id))
    aao_identical = (
        aao_none_ids == aao_dis_ids == ["b1", "b0"]
        and _canonical_json_bytes(
            bookkeeping_ledger_v3_to_json(bk_aao_none.snapshot())
        )
        == _canonical_json_bytes(
            bookkeeping_ledger_v3_to_json(bk_aao_dis.snapshot())
        )
    )

    # --- Live vLLM runs for E1, E2, B1, and B3.1 ---
    vllm_version = importlib.metadata.version("vllm")
    trace_path = _write_fixed_trace(work_root)
    base_reqs = ("r0", "r1", "r2", "r3")

    cell_none = _drive_live_vllm_cell(
        work_root / "vllm_none_750",
        trace_path,
        request_ids=base_reqs,
        arrival_offset_ps=750_000,
        policy=None,
        guards=guards,
    )
    cell_disabled = _drive_live_vllm_cell(
        work_root / "vllm_disabled_750",
        trace_path,
        request_ids=base_reqs,
        arrival_offset_ps=750_000,
        policy=ServerAdmissionPolicy.disabled(),
        guards=guards,
    )
    e1_obs = {
        "bookkeeping_byte_identical": (
            cell_none.ledger_bytes == cell_disabled.ledger_bytes
        ),
        "rows": {
            rid: _row_dict(cell_disabled.breakdowns[rid], cell_disabled.ttft_ps[rid])
            for rid in base_reqs
        },
        "step_stream_byte_identical": (
            cell_none.step_stream_bytes == cell_disabled.step_stream_bytes
        ),
    }
    e1_ok = (
        e1_obs
        == frozen["exact_oracles"][
            "E1_disabled_policy_arrival_gated_baseline_identity"
        ]
    )
    g2_ok = (
        deps_ok
        and aao_identical
        and e1_obs["bookkeeping_byte_identical"]
        and e1_obs["step_stream_byte_identical"]
    )

    cell_cap4 = _drive_live_vllm_cell(
        work_root / "vllm_cap4_750",
        trace_path,
        request_ids=base_reqs,
        arrival_offset_ps=750_000,
        policy=ServerAdmissionPolicy(max_in_flight_requests=4),
        guards=guards,
    )
    cell_cap3 = _drive_live_vllm_cell(
        work_root / "vllm_cap3_750",
        trace_path,
        request_ids=base_reqs,
        arrival_offset_ps=750_000,
        policy=ServerAdmissionPolicy(max_in_flight_requests=3),
        guards=guards,
    )
    cell_cap2 = _drive_live_vllm_cell(
        work_root / "vllm_cap2_750",
        trace_path,
        request_ids=base_reqs,
        arrival_offset_ps=750_000,
        policy=ServerAdmissionPolicy(max_in_flight_requests=2),
        guards=guards,
    )
    cell_cap1 = _drive_live_vllm_cell(
        work_root / "vllm_cap1_750",
        trace_path,
        request_ids=base_reqs,
        arrival_offset_ps=750_000,
        policy=ServerAdmissionPolicy(max_in_flight_requests=1),
        guards=guards,
    )
    cell_cap3_1250 = _drive_live_vllm_cell(
        work_root / "vllm_cap3_1250",
        trace_path,
        request_ids=base_reqs,
        arrival_offset_ps=1_250_000,
        policy=ServerAdmissionPolicy(max_in_flight_requests=3),
        guards=guards,
    )

    e2_obs = {
        "rows": {
            rid: _row_dict(cell_cap3.breakdowns[rid], cell_cap3.ttft_ps[rid])
            for rid in base_reqs
        }
    }
    e2_ok = (
        e2_obs
        == frozen["exact_oracles"][
            "E2_live_vllm_three_way_queue_separation_cap3"
        ]
    )

    # B1.1, B1.2, B1.3
    pol_sums = {
        cap: sum(c.breakdowns[r].policy_queue_ps for r in ("r1", "r2", "r3"))
        for cap, c in ((4, cell_cap4), (3, cell_cap3), (2, cell_cap2))
    }
    sch_sums = {
        cap: sum(
            c.breakdowns[r].scheduler_queue_ps or 0 for r in ("r1", "r2", "r3")
        )
        for cap, c in ((4, cell_cap4), (3, cell_cap3), (2, cell_cap2))
    }
    b1_1_ok = (
        pol_sums[4] < pol_sums[3] < pol_sums[2]
        and sch_sums[4] > sch_sums[3] > sch_sums[2] == 0
        and cell_cap4.ttft_ps == cell_cap3.ttft_ps == cell_cap2.ttft_ps
        and cell_cap4.tokens == cell_cap3.tokens == cell_cap2.tokens
    )
    b1_2_ok = (
        all(
            (cell_cap1.breakdowns[r].scheduler_queue_ps or 0) == 0
            for r in base_reqs
        )
        and all(
            cell_cap1.ttft_ps[r] > cell_cap2.ttft_ps[r]
            for r in ("r1", "r2", "r3")
        )
        and cell_cap1.breakdowns["r1"].policy_queue_ps == 3_000_000
        and cell_cap1.breakdowns["r2"].policy_queue_ps == 4_000_000
        and cell_cap1.breakdowns["r3"].policy_queue_ps == 5_000_000
    )
    b1_3_ok = (
        all(
            cell_cap3_1250.breakdowns[r].arrival_gate_hold_ps
            == cell_cap3.breakdowns[r].arrival_gate_hold_ps + 500_000
            for r in ("r1", "r2", "r3")
        )
        and cell_cap3_1250.breakdowns["r3"].policy_queue_ps == 1_000_000
        and cell_cap3_1250.breakdowns["r3"].scheduler_queue_ps == 1_000_000
    )

    # B3.1: Live vLLM isolation under 0, 4, and 16 rejected over-limit arrivals
    b31_cells: dict[int, _LiveVllmCell] = {}
    for rej_k in (0, 4, 16):
        extra = tuple(f"x{idx}" for idx in range(rej_k))
        ptoks = {
            **{r: 2 for r in base_reqs},
            **{x: 32 for x in extra},
        }
        b31_cells[rej_k] = _drive_live_vllm_cell(
            work_root / f"vllm_b31_rej_{rej_k}",
            trace_path,
            request_ids=base_reqs + extra,
            arrival_offset_ps=750_000,
            policy=ServerAdmissionPolicy(
                max_in_flight_requests=3,
                max_prompt_tokens=8,
                prompt_tokens_by_request=ptoks,
            ),
            guards=guards,
        )
    b3_1_ok = (
        len(b31_cells[0].rejected_ids) == 0
        and len(b31_cells[4].rejected_ids) == 4
        and len(b31_cells[16].rejected_ids) == 16
        and all(
            b31_cells[k].ttft_ps == cell_cap3.ttft_ps
            and b31_cells[k].tokens == cell_cap3.tokens
            and all(
                _row_dict(b31_cells[k].breakdowns[r], b31_cells[k].ttft_ps[r])
                == _row_dict(cell_cap3.breakdowns[r], cell_cap3.ttft_ps[r])
                for r in base_reqs
            )
            for k in (0, 4, 16)
        )
    )

    # --- E3: Exact integer RequestRateLimit pacing ---
    e3_bds, e3_ttft, _, _ = _drive_core_fifo_server(
        tuple(_make_req(f"q{i}", 0) for i in range(4)),
        ServerAdmissionPolicy(
            request_rate_limit=RequestRateLimit(
                rate_requests_per_second=1_000_000, burst_requests=2
            )
        ),
        service_ps=100_000,
        guards=guards,
    )
    e3_obs = {
        "rows": {
            f"q{i}": _row_dict(e3_bds[f"q{i}"], e3_ttft[f"q{i}"])
            for i in range(4)
        }
    }
    e3_ok = (
        e3_obs
        == frozen["exact_oracles"][
            "E3_exact_integer_request_token_bucket_pacing"
        ]
    )

    # --- E4: Prompt-token rate bucket, max_prompt_tokens, max_deferred_requests, and timeout ---
    bk_e4 = RequestBookkeeper()
    bk_e4.extend(
        (
            _make_req("t0", 0, prompt_tokens=60),
            _make_req("t_big", 0, prompt_tokens=90),
            _make_req("t1", 0, prompt_tokens=60),
            _make_req("t2", 0, prompt_tokens=60),
            _make_req("t_drop", 0, prompt_tokens=50),
        )
    )
    clk_e4 = VirtualClock()
    pol_e4 = ServerAdmissionPolicy(
        token_rate_limit=TokenRateLimit(
            rate_tokens_per_second=10_000_000, burst_tokens=100
        ),
        max_prompt_tokens=80,
        max_deferred_requests=2,
        max_policy_wait_ps=5_000_000,
    )
    gate_e4 = RequestAdmissionGate(
        clk_e4, bk_e4, mode=AdmissionMode.ARRIVAL_GATED, policy=pol_e4
    )
    e4_admitted: list[str] = []
    while gate_e4.has_pending:
        newly = gate_e4.admit_ready(lambda a: e4_admitted.append(a.request_id))
        if newly:
            gate_e4.complete_requests([a.request_id for a in newly])
        if gate_e4.has_pending:
            gate_e4.advance_to_next_event()
    project_request_queue_breakdowns(
        bookkeeping_ledger_v3_from_json(
            bookkeeping_ledger_v3_to_json(bk_e4.snapshot())
        )
    )
    e4_obs = {
        "outcomes": {
            o.request_id: {
                "decided_at_ps": o.decided_at_ps,
                "decision": o.decision.value,
                "policy_queue_ps": o.policy_queue_ps,
                "reason": (
                    None
                    if o.rejection_reason is None
                    else o.rejection_reason.value
                ),
            }
            for o in gate_e4.outcomes
        }
    }
    e4_ok = (
        e4_obs
        == frozen["exact_oracles"][
            "E4_prompt_token_bucket_and_immediate_plus_timeout_rejection"
        ]
    )

    # --- E5: Policy priority and explicit deferral window ---
    prio_map = {"held": 0, "high": 1, "low": 10}
    e5_bds, e5_ttft, e5_gate, _ = _drive_core_fifo_server(
        (_make_req("low", 0), _make_req("high", 0), _make_req("held", 0)),
        ServerAdmissionPolicy(
            max_in_flight_requests=1,
            priority_key=lambda a: prio_map[a.request_id],
            defer_until_fn=lambda a, now: (
                3_000_000 if a.request_id == "held" else now
            ),
        ),
        service_ps=1_000_000,
        guards=guards,
    )
    e5_obs = {
        "admitted_order": list(e5_gate.admitted_request_ids),
        "rows": {
            rid: {
                "policy_queue_ps": e5_bds[rid].policy_queue_ps,
                "scheduler_queue_ps": e5_bds[rid].scheduler_queue_ps,
                "ttft_ps": e5_ttft[rid],
            }
            for rid in ("held", "high", "low")
        },
    }
    e5_ok = (
        e5_obs
        == frozen["exact_oracles"][
            "E5_policy_priority_and_explicit_deferral_window"
        ]
    )

    # --- B2.1, B2.2, B2.3: Rate limit and burst sweeps ---
    b21_slopes: dict[int, int] = {}
    for rate in (500_000, 1_000_000, 2_000_000):
        bds_r, _, _, _ = _drive_core_fifo_server(
            tuple(_make_req(f"r{i}", 0) for i in range(8)),
            ServerAdmissionPolicy(
                request_rate_limit=RequestRateLimit(
                    rate_requests_per_second=rate, burst_requests=1
                )
            ),
            service_ps=100_000,
            guards=guards,
        )
        diffs = {
            bds_r[f"r{i}"].policy_queue_ps - bds_r[f"r{i - 1}"].policy_queue_ps
            for i in range(1, 8)
        }
        assert len(diffs) == 1
        b21_slopes[rate] = next(iter(diffs))
    b2_1_ok = (
        b21_slopes[500_000]
        == 2 * b21_slopes[1_000_000]
        == 4 * b21_slopes[2_000_000]
        == 2_000_000
    )

    b22_zero_counts: dict[int, int] = {}
    b22_means: dict[int, float] = {}
    for burst in (1, 2, 4):
        bds_b, _, _, _ = _drive_core_fifo_server(
            tuple(_make_req(f"b{i}", 0) for i in range(8)),
            ServerAdmissionPolicy(
                request_rate_limit=RequestRateLimit(
                    rate_requests_per_second=1_000_000, burst_requests=burst
                )
            ),
            service_ps=50_000,
            guards=guards,
        )
        waits = [bds_b[f"b{i}"].policy_queue_ps for i in range(8)]
        b22_zero_counts[burst] = sum(1 for w in waits if w == 0)
        b22_means[burst] = sum(waits) / len(waits)
    b2_2_ok = (
        b22_zero_counts == {1: 1, 2: 2, 4: 4}
        and b22_means[1] > b22_means[2] > b22_means[4]
    )

    b23_waits: dict[int, int] = {}
    for ptok in (20, 40, 80):
        bds_t, _, _, _ = _drive_core_fifo_server(
            (
                _make_req("lead", 0, prompt_tokens=100),
                _make_req("follow", 0, prompt_tokens=ptok),
            ),
            ServerAdmissionPolicy(
                token_rate_limit=TokenRateLimit(
                    rate_tokens_per_second=10_000_000, burst_tokens=100
                )
            ),
            service_ps=100_000,
            guards=guards,
        )
        assert bds_t["follow"].scheduler_queue_ps == 0
        b23_waits[ptok] = bds_t["follow"].policy_queue_ps
    b2_3_ok = 4 * b23_waits[20] == 2 * b23_waits[40] == b23_waits[80] == 8_000_000

    # --- B3.2 and B3.3: max_deferred_requests and max_policy_wait_ps sweeps ---
    b32_counts: dict[int, tuple[int, int]] = {}
    for qcap in (0, 1, 2, 4):
        _, _, gate_q, _ = _drive_core_fifo_server(
            tuple(_make_req(f"d{i}", 0) for i in range(6)),
            ServerAdmissionPolicy(
                max_in_flight_requests=1,
                max_deferred_requests=qcap,
            ),
            service_ps=500_000,
            guards=guards,
        )
        b32_counts[qcap] = (
            len(gate_q.admitted_request_ids),
            len(gate_q.rejected_request_ids),
        )
    b3_2_ok = b32_counts == {0: (1, 5), 1: (2, 4), 2: (3, 3), 4: (5, 1)}

    b33_admitted: dict[int, int] = {}
    b33_within_bound = True
    for wcap in (500_000, 1_500_000, 3_500_000):
        bds_w, _, gate_w, _ = _drive_core_fifo_server(
            tuple(_make_req(f"w{i}", 0) for i in range(6)),
            ServerAdmissionPolicy(
                request_rate_limit=RequestRateLimit(
                    rate_requests_per_second=1_000_000, burst_requests=1
                ),
                max_policy_wait_ps=wcap,
            ),
            service_ps=100_000,
            guards=guards,
        )
        b33_admitted[wcap] = len(gate_w.admitted_request_ids)
        for aid in gate_w.admitted_request_ids:
            if bds_w[aid].policy_queue_ps > wcap:
                b33_within_bound = False
    b3_3_ok = b33_within_bound and b33_admitted == {
        500_000: 1,
        1_500_000: 2,
        3_500_000: 4,
    }

    # --- B4.1, B4.2, B4.3: Deferral, priority, and composed regime crossover ---
    b41_rows: dict[int, tuple[int, int, int, int]] = {}
    for min_def in (0, 500_000, 1_500_000):
        bds_d, ttft_d, _, _ = _drive_core_fifo_server(
            (_make_req("single", 100_000),),
            ServerAdmissionPolicy(min_deferral_ps=min_def),
            service_ps=400_000,
            guards=guards,
        )
        row_s = bds_d["single"]
        assert row_s.scheduler_queue_ps is not None
        b41_rows[min_def] = (
            row_s.arrival_gate_hold_ps,
            row_s.policy_queue_ps,
            row_s.scheduler_queue_ps,
            ttft_d["single"],
        )
    b4_1_ok = (
        b41_rows[0] == (0, 0, 0, 400_000)
        and b41_rows[500_000] == (0, 500_000, 0, 900_000)
        and b41_rows[1_500_000] == (0, 1_500_000, 0, 1_900_000)
    )

    cohort_b42 = tuple(_make_req(f"p{i}", 0) for i in range(4))
    _, ttft_fifo, _, _ = _drive_core_fifo_server(
        cohort_b42,
        ServerAdmissionPolicy(max_in_flight_requests=1),
        service_ps=1_000_000,
        guards=guards,
    )
    prio_b42 = {"p0": 5, "p1": 5, "p2": 5, "p3": 0}
    _, ttft_prio, _, _ = _drive_core_fifo_server(
        cohort_b42,
        ServerAdmissionPolicy(
            max_in_flight_requests=1,
            priority_key=lambda a: prio_b42[a.request_id],
        ),
        service_ps=1_000_000,
        guards=guards,
    )
    b4_2_ok = (
        ttft_prio["p3"] < ttft_fifo["p3"]
        and max(ttft_prio.values()) == max(ttft_fifo.values()) == 4_000_000
    )

    # Composed RequestRateLimit (1 req / 1,000,000 ps, burst=1) + max_in_flight_requests=1:
    # fast service (300,000 ps) is rate-bound (second request waits 1,000,000 ps);
    # slow service (2,500,000 ps) is concurrency-bound (second request waits 2,500,000 ps).
    bds_fast, _, _, _ = _drive_core_fifo_server(
        (_make_req("c0", 0), _make_req("c1", 0)),
        ServerAdmissionPolicy(
            request_rate_limit=RequestRateLimit(1_000_000, 1),
            max_in_flight_requests=1,
        ),
        service_ps=300_000,
        guards=guards,
    )
    bds_slow, _, _, _ = _drive_core_fifo_server(
        (_make_req("c0", 0), _make_req("c1", 0)),
        ServerAdmissionPolicy(
            request_rate_limit=RequestRateLimit(1_000_000, 1),
            max_in_flight_requests=1,
        ),
        service_ps=2_500_000,
        guards=guards,
    )
    b4_3_ok = (
        bds_fast["c1"].policy_queue_ps == 1_000_000
        and bds_slow["c1"].policy_queue_ps == 2_500_000
    )

    # --- R1..R8: Refusal and corruption controls ---
    refusal_results: dict[str, bool] = {}

    # R1: Active policy with ALL_AT_ONCE rejected.
    refusal_results["R1_active_policy_with_all_at_once_mode_rejected"] = (
        _expect_raise(
            ValueError,
            "ARRIVAL_GATED",
            lambda: RequestAdmissionGate(
                VirtualClock(),
                RequestBookkeeper(),
                mode=AdmissionMode.ALL_AT_ONCE,
                policy=ServerAdmissionPolicy(max_in_flight_requests=1),
            ),
        )
    )

    # R2: Invalid rate, burst, or cap parameters rejected.
    refusal_results["R2_invalid_rate_burst_or_cap_parameters_rejected"] = (
        _expect_raise(ValueError, "positive", lambda: RequestRateLimit(0, 1))
        and _expect_raise(ValueError, "positive", lambda: RequestRateLimit(10, 0))
        and _expect_raise(ValueError, "positive", lambda: TokenRateLimit(0, 10))
        and _expect_raise(
            ValueError,
            "positive",
            lambda: ServerAdmissionPolicy(max_in_flight_requests=0),
        )
        and _expect_raise(
            ValueError,
            "nonnegative",
            lambda: ServerAdmissionPolicy(max_deferred_requests=-1),
        )
    )

    # R3: Missing prompt_tokens under token policy rejected.
    bk_r3 = RequestBookkeeper()
    bk_r3.append(_make_req("no_tok", 0))
    refusal_results["R3_missing_prompt_tokens_under_token_policy_rejected"] = (
        _expect_raise(
            ValueError,
            "prompt_tokens",
            lambda: RequestAdmissionGate(
                VirtualClock(),
                bk_r3,
                mode=AdmissionMode.ARRIVAL_GATED,
                policy=ServerAdmissionPolicy(max_prompt_tokens=64),
            ),
        )
    )

    # R4: Unknown or duplicate request completion rejected without mutating in_flight_ids.
    bk_r4 = RequestBookkeeper()
    bk_r4.extend((_make_req("u0", 0), _make_req("u1", 0)))
    gate_r4 = RequestAdmissionGate(
        VirtualClock(),
        bk_r4,
        mode=AdmissionMode.ARRIVAL_GATED,
        policy=ServerAdmissionPolicy(max_in_flight_requests=2),
    )
    gate_r4.admit_ready(lambda _a: None)
    before_inf = gate_r4.in_flight_request_ids
    r4_unk = _expect_raise(
        ValueError,
        "non-in-flight",
        lambda: gate_r4.complete_requests(["u0", "ghost"]),
    )
    r4_unchanged = gate_r4.in_flight_request_ids == before_inf
    gate_r4.complete_requests(["u0"])
    r4_dup = _expect_raise(
        ValueError,
        "more than once",
        lambda: gate_r4.complete_requests(["u0"]),
    )
    if not r4_unchanged:
        guards["transactional_refusal_ok"] = False
    refusal_results["R4_unknown_or_duplicate_request_completion_rejected"] = (
        r4_unk and r4_unchanged and r4_dup
    )

    # R5: defer_until_fn returning timestamp before policy entry rejected atomically.
    bk_r5 = RequestBookkeeper()
    bk_r5.append(_make_req("bad_def", 1_000))
    clk_r5 = VirtualClock(1_000)
    snap_r5 = bk_r5.snapshot()
    gate_r5 = RequestAdmissionGate(
        clk_r5,
        bk_r5,
        mode=AdmissionMode.ARRIVAL_GATED,
        policy=ServerAdmissionPolicy(defer_until_fn=lambda _a, _now: 500),
    )
    r5_ok = _expect_raise(
        ValueError,
        "before policy entry",
        lambda: gate_r5.admit_ready(lambda _a: None),
    )
    if bk_r5.snapshot() != snap_r5:
        guards["transactional_refusal_ok"] = False
        r5_ok = False
    refusal_results["R5_defer_until_before_policy_entry_rejected"] = r5_ok

    # R6: Failed add_request callback rolls back tokens, slots, and bookkeeping.
    bk_r6 = RequestBookkeeper()
    bk_r6.append(_make_req("cb_fail", 0, prompt_tokens=50))
    snap_r6 = bk_r6.snapshot()
    gate_r6 = RequestAdmissionGate(
        VirtualClock(),
        bk_r6,
        mode=AdmissionMode.ARRIVAL_GATED,
        policy=ServerAdmissionPolicy(
            request_rate_limit=RequestRateLimit(1_000, 1),
            token_rate_limit=TokenRateLimit(10_000, 100),
            max_in_flight_requests=1,
        ),
    )

    def _boom(_arrival: FrameworkRequestArrival) -> None:
        raise RuntimeError("engine add_request failed")

    r6_raised = _expect_raise(
        RuntimeError, "add_request failed", lambda: gate_r6.admit_ready(_boom)
    )
    r6_clean = (
        bk_r6.snapshot() == snap_r6
        and gate_r6.in_flight_count == 0
        and gate_r6.admitted_request_ids == ()
        and len(gate_r6.ready()) == 1
    )
    if not r6_clean:
        guards["transactional_refusal_ok"] = False
    refusal_results[
        "R6_failed_add_request_callback_rolls_back_tokens_and_slots"
    ] = r6_raised and r6_clean

    # R7: Tampered bookkeeping stage order rejected by project_request_queue_breakdowns.
    bad_bk = RequestBookkeeper()
    bad_bk.extend(entry.fact for entry in bk_e4.snapshot().entries)
    bad_bk.append(
        StageRecord(
            stage=ProcessingStage.SCHEDULER,
            phase=StagePhase.ENTERED,
            timestamp_ps=0,
            scope=BookkeepingScope(
                correlation=OperationCorrelation(request_ids=("t_big",))
            ),
            object_refs=(
                CreatedObjectRef(
                    CreatedObjectKind.FRAMEWORK_REQUEST, "request:t_big"
                ),
            ),
        )
    )
    refusal_results[
        "R7_tampered_bookkeeping_stage_order_rejected_by_queue_projection"
    ] = _expect_raise(
        ValueError,
        "rejected request",
        lambda: project_request_queue_breakdowns(bad_bk.snapshot()),
    )

    # R8: Advancing idle clock while a policy-admissible request is ready rejected.
    bk_r8 = RequestBookkeeper()
    bk_r8.extend((_make_req("a0", 0), _make_req("a1", 10_000)))
    clk_r8 = VirtualClock(0)
    gate_r8 = RequestAdmissionGate(
        clk_r8,
        bk_r8,
        mode=AdmissionMode.ARRIVAL_GATED,
        policy=ServerAdmissionPolicy(max_in_flight_requests=2),
    )
    r8_raised = _expect_raise(
        RuntimeError,
        "admit ready requests",
        gate_r8.advance_to_next_event,
    )
    r8_clean = clk_r8.now_ps == 0
    if not r8_clean:
        guards["transactional_refusal_ok"] = False
    refusal_results[
        "R8_advance_while_policy_admissible_request_ready_rejected"
    ] = r8_raised and r8_clean

    g3_ok = (
        vllm_version == frozen["authority"]["vllm_version"]
        and bool(guards["scheduler_authority_ok"])
    )
    g4_ok = (
        guards["conservation_checked"] >= 40
        and guards["conservation_failures"] == 0
    )
    g5_ok = bool(guards["zero_leakage_ok"])
    g6_ok = bool(guards["transactional_refusal_ok"])

    fatal_guards = {
        "G1_preregistration_lineage_and_hashes": g1_ok,
        "G2_disabled_policy_and_baseline_identity": g2_ok,
        "G3_live_vllm_scheduler_authority_no_duplication": g3_ok,
        "G4_three_stage_queue_partition_zero_ps_conservation": g4_ok,
        "G5_rejected_request_zero_resource_leakage": g5_ok,
        "G6_transactional_no_mutation_on_refusal": g6_ok,
    }
    exact_oracles = {
        "E1_disabled_policy_arrival_gated_baseline_identity": e1_ok,
        "E2_live_vllm_three_way_queue_separation_cap3": e2_ok,
        "E3_exact_integer_request_token_bucket_pacing": e3_ok,
        "E4_prompt_token_bucket_and_immediate_plus_timeout_rejection": e4_ok,
        "E5_policy_priority_and_explicit_deferral_window": e5_ok,
    }
    behavioral_status = {
        "B1.1_live_vllm_cap_sweep_shifts_scheduler_wait_into_policy_wait_at_invariant_ttft": b1_1_ok,
        "B1.2_live_vllm_cap1_below_max_num_seqs_serializes_in_policy_queue": b1_2_ok,
        "B1.3_live_vllm_arrival_offset_stagger_moves_gate_hold_separately": b1_3_ok,
        "B2.1_request_rate_doubling_halves_post_burst_policy_wait_slope": b2_1_ok,
        "B2.2_burst_size_sweep_grows_zero_wait_prefix_and_lowers_mean_wait": b2_2_ok,
        "B2.3_token_rate_limit_scales_policy_wait_linearly_with_prompt_tokens": b2_3_ok,
        "B3.1_rejected_over_limit_arrivals_leave_live_vllm_admitted_traffic_invariant": b3_1_ok,
        "B3.2_deferral_queue_cap_sweep_trades_tail_drop_rejections_for_completions": b3_2_ok,
        "B3.3_policy_wait_timeout_sweep_expands_bounded_admitted_completions": b3_3_ok,
        "B4.1_explicit_min_deferral_shifts_policy_wait_and_ttft_one_for_one": b4_1_ok,
        "B4.2_policy_priority_reordering_lowers_high_priority_tail_ttft_below_fifo": b4_2_ok,
        "B4.3_composed_rate_and_concurrency_policy_switches_binding_regime": b4_3_ok,
    }

    all_guards = all(fatal_guards.values())
    all_oracles = all(exact_oracles.values())
    all_behav = all(behavioral_status.values())
    all_refusals = all(refusal_results.values())
    behav_passed = sum(1 for v in behavioral_status.values() if v)
    verdict = (
        "VOID"
        if not all_guards
        else (
            "PASS"
            if (all_oracles and all_behav and all_refusals)
            else "FAIL"
        )
    )
    wall_s = round(time.monotonic() - started_wall, 3)

    shutil.rmtree(work_root, ignore_errors=True)
    payload = {
        "schema": RESULT_SCHEMA,
        "tasks": ["CORE-32"],
        "authority": SERVER_ADMISSION_CONTROL_AUTHORITY,
        "calibration_claim": False,
        "verdict": verdict,
        "provenance": {
            "freeze_commit": freeze_commit,
            "run_head_commit": head_commit,
            "expectations_json_sha256": json_sha_disk,
            "expectations_md_sha256": md_sha_disk,
            "vllm_version": vllm_version,
            "wall_seconds": wall_s,
        },
        "fatal_guards": fatal_guards,
        "guard_diagnostics": guards,
        "exact_oracles": {
            "status": exact_oracles,
            "observations": {
                "E1_disabled_policy_arrival_gated_baseline_identity": e1_obs,
                "E2_live_vllm_three_way_queue_separation_cap3": e2_obs,
                "E3_exact_integer_request_token_bucket_pacing": e3_obs,
                "E4_prompt_token_bucket_and_immediate_plus_timeout_rejection": e4_obs,
                "E5_policy_priority_and_explicit_deferral_window": e5_obs,
            },
        },
        "behavioral_instances": {
            "score": {
                "passed": behav_passed,
                "total": len(behavioral_status),
            },
            "status": behavioral_status,
            "observations": {
                "B1_cap_sweep_policy_sum_ps": {
                    str(k): v for k, v in pol_sums.items()
                },
                "B1_cap_sweep_scheduler_sum_ps": {
                    str(k): v for k, v in sch_sums.items()
                },
                "B1_offset_1250_r3": _row_dict(
                    cell_cap3_1250.breakdowns["r3"], cell_cap3_1250.ttft_ps["r3"]
                ),
                "B2_rate_slopes_ps": {
                    str(k): v for k, v in b21_slopes.items()
                },
                "B2_burst_zero_wait_counts": {
                    str(k): v for k, v in b22_zero_counts.items()
                },
                "B2_token_rate_waits_ps": {
                    str(k): v for k, v in b23_waits.items()
                },
                "B3_deferral_cap_admitted_rejected": {
                    str(k): list(v) for k, v in b32_counts.items()
                },
                "B3_timeout_admitted_counts": {
                    str(k): v for k, v in b33_admitted.items()
                },
                "B4_min_deferral_rows_ps": {
                    str(k): list(v) for k, v in b41_rows.items()
                },
                "B4_priority_vs_fifo_p3_ttft_ps": {
                    "fifo_ps": ttft_fifo["p3"],
                    "priority_ps": ttft_prio["p3"],
                },
                "B4_regime_crossover_c1_policy_ps": {
                    "fast_rate_bound_ps": bds_fast["c1"].policy_queue_ps,
                    "slow_concurrency_bound_ps": bds_slow["c1"].policy_queue_ps,
                },
            },
        },
        "refusal_controls": {
            "passed": sum(1 for v in refusal_results.values() if v),
            "total": len(refusal_results),
            "status": refusal_results,
        },
    }
    _write_json(output_dir / "results.json", payload)
    _write_json(
        output_dir / "summary.json",
        {
            "verdict": verdict,
            "fatal_guards_passed": sum(1 for v in fatal_guards.values() if v),
            "fatal_guards_total": len(fatal_guards),
            "exact_oracles_passed": sum(
                1 for v in exact_oracles.values() if v
            ),
            "exact_oracles_total": len(exact_oracles),
            "behavioral_score": {
                "passed": behav_passed,
                "total": len(behavioral_status),
            },
            "refusal_controls_passed": sum(
                1 for v in refusal_results.values() if v
            ),
            "refusal_controls_total": len(refusal_results),
            "wall_seconds": wall_s,
        },
    )
    if verdict != "PASS":
        raise SystemExit(1)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    run_campaign(args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
