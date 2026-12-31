"""Pre-registered WORK-1, WORK-2, and WORK-4 workload completeness study runner."""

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
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from simllm.adapters.vllm import (
    SimExecutorConfig,
    configure,
    latest_worker,
    reset_configuration,
)
from simllm.core import (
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
    RequestBookkeeper,
    StepRecord,
    StepResult,
    VirtualClock,
    WorkloadLevel,
    bookkeeping_ledger_v3_to_json,
    resolve_precision_config,
)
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
from simllm.workload import (
    MMPP_ARRIVALS_AUTHORITY,
    SERVER_INGRESS_COORDINATOR_AUTHORITY,
    SHARED_PREFIX_PROMPTS_AUTHORITY,
    AdmissionMode,
    FixedLengths,
    HashedTokenPrompts,
    MmppArrivals,
    PoissonArrivals,
    RequestAdmissionGate,
    ServerIngressCoordinator,
    ServerIngressMode,
    SharedPrefixPrompts,
    WorkloadSpec,
    realize_generation_requests,
)
from simllm.workload.serving import PICOSECONDS_PER_SECOND as PS_PER_SECOND

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_JSON = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD = STUDY_DIR / "expectations.md"
RESULT_SCHEMA = "simllm-workload-prefix-mmpp-ingress-results-v1"
STEP_SERVICE_PS = 1_000_000
PER_TOKEN_PREFILL_PS = 100_000

MODEL_RELATIVE_PATH = (
    Path("hub")
    / "models--ibm-granite--granite-3.0-1b-a400m-instruct"
    / "snapshots"
    / "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
)
GRANITE_FIXTURE = REPO_ROOT / "examples/preplay_trace_v1/granite_length_cap.jsonl"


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


def _lcp(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    count = 0
    for ta, tb in zip(a, b, strict=False):
        if ta != tb:
            break
        count += 1
    return count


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


@contextmanager
def _count_wall_sleeps(counter: dict[str, int]) -> Iterator[None]:
    orig_sleep = time.sleep

    def _tracked_sleep(seconds: float) -> None:
        counter["calls"] += 1
        orig_sleep(seconds)

    time.sleep = _tracked_sleep
    try:
        yield
    finally:
        time.sleep = orig_sleep


def _make_req(req_id: str, arrived_at_ps: int) -> CreatedObjectRecord:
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
    )


class _TokenProportionalSink:
    def __init__(
        self,
        bookkeeper: RequestBookkeeper,
        *,
        fixed_step_ps: int | None = None,
    ) -> None:
        self.bookkeeper = bookkeeper
        self.fixed_step_ps = fixed_step_ps
        self.runtime = CoarseDeviceRuntime(CoarseDeviceProfile())
        self.reducer: CompletionReducer | None = None

    def bind_clock(self, clock: VirtualClock) -> None:
        self.reducer = CompletionReducer(
            clock, bookkeeping=self.bookkeeper.snapshot()
        )

    def __call__(
        self, record: StepRecord, _observations: Any = None
    ) -> StepResult | None:
        if not record.scheduled:
            return None
        assert self.reducer is not None
        dur_ps = (
            self.fixed_step_ps
            if self.fixed_step_ps is not None
            else max(1, record.total_new_tokens) * PER_TOKEN_PREFILL_PS
        )
        req_ids = tuple(r.request_id for r in record.scheduled)
        op = ExecutionOperation(
            operation_id=f"c-{record.step_index}",
            rank=0,
            logical_queue="workload-study-c0",
            work=ComputeWork("step", nominal_duration_ps=dur_ps),
            correlation=OperationCorrelation(request_ids=req_ids),
        )
        graph = ExecutionGraph(
            execution_id=f"workload-step-{record.step_index}",
            step_index=record.step_index,
            released_at_ps=record.virtual_time_ps,
            operations=(op,),
            completion_operation_ids=(op.operation_id,),
        )
        res = self.runtime.execute(graph, bookkeeping=self.bookkeeper)
        assert self.runtime.last_report is not None
        return self.reducer.reduce(record, graph, res, self.runtime.last_report)


def _run_vllm_prefix_sequence(
    work_dir: Path,
    prompts: list[tuple[str, tuple[int, ...]]],
) -> tuple[dict[str, int], dict[str, int]]:
    """Submit synthetic prompts sequentially into one live prefix-caching vLLM engine."""

    from vllm import LLM, SamplingParams

    work_dir.mkdir(parents=True, exist_ok=False)
    bk = RequestBookkeeper()
    for req_id, _ in prompts:
        bk.append(_make_req(req_id, 0))
    sink = _TokenProportionalSink(bk)
    reset_configuration()
    configure(
        step_sink=sink,
        config=SimExecutorConfig(mode="virtual", token_id=512),
    )
    llm: Any | None = None
    worker: Any | None = None
    ttfts: dict[str, int] = {}
    try:
        with _engine_environment():
            llm = LLM(
                model=str(_model_path()),
                worker_cls="simllm.adapters.vllm.SimWorker",
                enforce_eager=True,
                max_model_len=128,
                max_num_seqs=2,
                block_size=16,
                num_gpu_blocks_override=128,
                disable_log_stats=True,
                enable_chunked_prefill=False,
                enable_prefix_caching=True,
                async_scheduling=False,
            )
            worker = latest_worker()
            assert worker is not None
            sink.bind_clock(worker.clock)
            for req_id, tok_ids in prompts:
                submitted_at = worker.clock.now_ps
                llm.llm_engine.add_request(
                    req_id,
                    {"prompt_token_ids": list(tok_ids)},
                    SamplingParams(
                        temperature=0.0,
                        max_tokens=1,
                        min_tokens=1,
                        stop=[],
                        detokenize=False,
                    ),
                )
                while llm.llm_engine.has_unfinished_requests():
                    llm.llm_engine.step()
                ttfts[req_id] = worker.clock.now_ps - submitted_at
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()
        reset_configuration()

    assert worker is not None
    sched_tokens: dict[str, int] = {}
    for rec in worker.step_records:
        for s in rec.scheduled:
            sched_tokens[s.request_id] = (
                sched_tokens.get(s.request_id, 0) + s.num_new_tokens
            )
    return sched_tokens, ttfts


def _write_fixed_trace(
    run_dir: Path, token_specs: dict[str, tuple[int, ...]]
) -> Path:
    granite = read_preplay_trace(GRANITE_FIXTURE)
    source = granite.requests[0]
    prefill = tuple(source.prefill_tokens[:2])
    prompt = tuple(token.token_id for token in prefill)
    route_template = source.prefill_tokens[0]
    requests = []
    for index, (request_id, output_tokens) in enumerate(token_specs.items()):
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
        run_dir / "fixed-trace.jsonl", trace.provenance, trace.requests
    )


def _run_vllm_ingress_cell(
    work_dir: Path,
    trace_path: Path,
    *,
    arrivals_ps: dict[str, int],
    max_num_seqs: int,
    use_raw_gate: bool,
    ingress_mode: ServerIngressMode = ServerIngressMode.SIMULATED_SERVER,
    ingress_service_ps: int = 0,
    dispatch_quantum_ps: int = 0,
    max_in_flight: int | None = None,
    sleep_counter: dict[str, int],
    guards: dict[str, Any],
) -> tuple[bytes, bytes, dict[str, Any], dict[str, int]]:
    from vllm import LLM, SamplingParams

    work_dir.mkdir(parents=True, exist_ok=False)
    bk = RequestBookkeeper()
    req_arrivals = tuple(
        RequestArrival(request_id=rid, arrived_at_ps=aps)
        for rid, aps in arrivals_ps.items()
    )
    replay_run = join_preplay_arrivals(req_arrivals, trace_path, bk)
    replay_path = write_preplay_replay_run(
        replay_run, work_dir / "replay-run.json"
    )
    trace = read_preplay_trace(trace_path)
    req_by_id = {
        r.request_id: r for r in trace.requests if r.request_id in arrivals_ps
    }
    stream_path = work_dir / "steps.jsonl"
    sink = _TokenProportionalSink(bk, fixed_step_ps=STEP_SERVICE_PS)
    reset_configuration()
    configure(
        step_sink=sink,
        config=SimExecutorConfig(
            mode="virtual",
            token_id=512,
            step_records_path=str(stream_path),
            replay_run_path=str(replay_path),
        ),
    )
    llm: Any | None = None
    worker: Any | None = None
    coord: ServerIngressCoordinator | None = None
    raw_gate: RequestAdmissionGate | None = None
    try:
        with _engine_environment(), _count_wall_sleeps(sleep_counter):
            llm = LLM(
                model=str(_model_path()),
                worker_cls="simllm.adapters.vllm.SimWorker",
                enforce_eager=True,
                max_model_len=64,
                max_num_seqs=max_num_seqs,
                num_gpu_blocks_override=64,
                disable_log_stats=True,
                enable_chunked_prefill=False,
                enable_prefix_caching=False,
                async_scheduling=False,
            )
            worker = latest_worker()
            assert worker is not None
            sink.bind_clock(worker.clock)

            def submit(arrival: FrameworkRequestArrival) -> None:
                req = req_by_id[arrival.request_id]
                llm.llm_engine.add_request(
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

            if use_raw_gate:
                raw_gate = RequestAdmissionGate(
                    worker.clock, bk, mode=AdmissionMode.ARRIVAL_GATED
                )
                while (
                    raw_gate.has_pending
                    or llm.llm_engine.has_unfinished_requests()
                ):
                    raw_gate.admit_ready(submit)
                    if llm.llm_engine.has_unfinished_requests():
                        llm.llm_engine.step()
                    elif raw_gate.has_pending:
                        raw_gate.advance_to_next_arrival()
            else:
                coord = ServerIngressCoordinator(
                    worker.clock,
                    bk,
                    mode=ingress_mode,
                    per_request_ingress_service_ps=ingress_service_ps,
                    dispatch_quantum_ps=dispatch_quantum_ps,
                    max_in_flight_requests=max_in_flight,
                )
                while (
                    coord.has_pending
                    or llm.llm_engine.has_unfinished_requests()
                ):
                    coord.admit_ready(submit)
                    if llm.llm_engine.has_unfinished_requests():
                        outputs = llm.llm_engine.step()
                        fin = [o.request_id for o in outputs if o.finished]
                        if fin:
                            coord.complete_requests(fin)
                    elif coord.has_pending:
                        coord.advance_to_next_event()
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()
        reset_configuration()

    assert worker is not None
    first_sched: dict[str, int] = {}
    for rec in worker.step_records:
        for s in rec.scheduled:
            first_sched.setdefault(s.request_id, rec.virtual_time_ps)
    first_ttft: dict[str, int] = {}
    for res in worker.step_results:
        for m in res.request_metrics:
            if m.token_index == 1:
                first_ttft[m.request_id] = m.ttft_ps

    bds: dict[str, Any] = {}
    if coord is not None:
        for row in coord.project_queue_breakdowns(first_sched):
            bds[row.request_id] = row
            assert row.framework_scheduler_queue_ps is not None
            if (
                row.coordinator_queue_ps
                + row.framework_scheduler_queue_ps
                + STEP_SERVICE_PS
                == first_ttft[row.request_id]
            ):
                guards["conservation_checked"] += 1
            else:
                guards["conservation_failures"] += 1

    ledger_bytes = _canonical_json_bytes(
        bookkeeping_ledger_v3_to_json(bk.snapshot())
    )
    return ledger_bytes, stream_path.read_bytes(), bds, first_ttft


def _simulate_deterministic_fcfs_waits(
    arrivals_s: np.ndarray, service_ps: int
) -> tuple[float, float]:
    arr_ps = np.rint(arrivals_s * 1_000_000_000_000.0).astype(np.int64)
    waits = np.empty(len(arr_ps), dtype=np.int64)
    free_ps = 0
    for i, a_ps in enumerate(arr_ps):
        start_ps = max(a_ps, free_ps)
        waits[i] = start_ps - a_ps
        free_ps = start_ps + service_ps
    return float(np.mean(waits)), float(np.percentile(waits, 95))


def _empirical_window_idc(arrivals_s: np.ndarray, window_s: float) -> float:
    t_max = float(arrivals_s[-1])
    n_bins = int(t_max // window_s)
    if n_bins < 10:
        raise AssertionError("insufficient windows for empirical IDC")
    clipped = arrivals_s[arrivals_s < n_bins * window_s]
    counts, _ = np.histogram(
        clipped, bins=n_bins, range=(0.0, n_bins * window_s)
    )
    mean_c = float(np.mean(counts))
    var_c = float(np.var(counts, ddof=1))
    return var_c / mean_c


def run_campaign(output_dir: Path) -> dict[str, Any]:
    started_wall = time.monotonic()
    if output_dir.exists():
        raise SystemExit(f"output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    work_root = output_dir / "work"
    work_root.mkdir()

    frozen = json.loads(EXPECTATIONS_JSON.read_text(encoding="utf-8"))
    sleep_counter = {"calls": 0}
    guards: dict[str, Any] = {
        "conservation_checked": 0,
        "conservation_failures": 0,
        "transactional_refusal_ok": True,
    }

    # --- G1: Pre-registration lineage and hashes ---
    rel_json = "examples/workload_prefix_mmpp_ingress_v1/expectations.json"
    rel_md = "examples/workload_prefix_mmpp_ingress_v1/expectations.md"
    rel_attr = "examples/workload_prefix_mmpp_ingress_v1/.gitattributes"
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

    deps_ok = all(
        _sha256_file(REPO_ROOT / rel_p) == exp_sha
        for rel_p, exp_sha in frozen["input_dependencies_sha256"].items()
    )

    # --- E1: SharedPrefixPrompts zero-prefix identity ---
    ids_16 = tuple(f"req-{i}" for i in range(16))
    hashed_reqs = realize_generation_requests(
        ids_16,
        arrivals=PoissonArrivals(25.0, seed=5),
        prompt_lengths=FixedLengths(48),
        output_lengths=FixedLengths(4),
        prompt_builder=HashedTokenPrompts(2048, seed=7, first_token_id=10),
    )
    shared_zero_reqs = realize_generation_requests(
        ids_16,
        arrivals=PoissonArrivals(25.0, seed=5),
        prompt_lengths=FixedLengths(48),
        output_lengths=FixedLengths(4),
        prompt_builder=SharedPrefixPrompts(2048, seed=7, first_token_id=10),
    )
    e1_obs = {
        "byte_identical_to_hashed_token_prompts": (
            hashed_reqs == shared_zero_reqs
        ),
        "request_count": len(shared_zero_reqs),
    }
    e1_ok = (
        e1_obs
        == frozen["exact_oracles"][
            "E1_zero_prefix_hashed_prompt_off_path_identity"
        ]
    )

    # --- E2 + B1: Live vLLM 0.27.1 prefix caching with system pools and multi-turn sessions ---
    vllm_version = importlib.metadata.version("vllm")
    e2_builder = SharedPrefixPrompts(
        vocab_size=2048,
        seed=3,
        first_token_id=16,
        num_system_prompts=2,
        system_prefix_tokens=32,
        turns_per_session=3,
        turn_history_tokens=16,
        session_overrides={
            "s0_t0": (0, 0),
            "s0_t1": (0, 1),
            "s0_t2": (0, 2),
            "s1_t0": (1, 0),
            "s2_t0": (2, 0),
        },
    )
    e2_prompts = [
        ("s0_t0", e2_builder("s0_t0", 48, 0)),
        ("s0_t1", e2_builder("s0_t1", 64, 1)),
        ("s0_t2", e2_builder("s0_t2", 80, 2)),
        ("s1_t0", e2_builder("s1_t0", 48, 3)),
        ("s2_t0", e2_builder("s2_t0", 48, 4)),
    ]
    p_map = dict(e2_prompts)
    e2_sched, _ = _run_vllm_prefix_sequence(work_root / "e2_prefix", e2_prompts)
    e2_obs = {
        "lcp_s0_t0_s0_t1": _lcp(p_map["s0_t0"], p_map["s0_t1"]),
        "lcp_s0_t0_s2_t0": _lcp(p_map["s0_t0"], p_map["s2_t0"]),
        "lcp_s0_t1_s0_t2": _lcp(p_map["s0_t1"], p_map["s0_t2"]),
        "scheduled_new_tokens": e2_sched,
    }
    e2_ok = (
        e2_obs
        == frozen["exact_oracles"][
            "E2_live_vllm_system_pool_and_multiturn_block_cache_hits"
        ]
    )

    # B1.1: System-prompt pool count sweep {1, 2, 4, 8}
    b11_tokens: dict[int, int] = {}
    b11_ttfts: dict[int, int] = {}
    for n_pools in (1, 2, 4, 8):
        b_pool = SharedPrefixPrompts(
            vocab_size=2048,
            seed=11,
            first_token_id=16,
            num_system_prompts=n_pools,
            system_prefix_tokens=32,
            turns_per_session=1,
        )
        seq = [(f"p{n_pools}_r{i}", b_pool(f"r{i}", 48, i)) for i in range(16)]
        sch_p, ttft_p = _run_vllm_prefix_sequence(
            work_root / f"b11_pools_{n_pools}", seq
        )
        b11_tokens[n_pools] = sum(sch_p.values())
        b11_ttfts[n_pools] = sum(ttft_p.values())
    b1_1_ok = (
        b11_tokens[1] < b11_tokens[2] < b11_tokens[4] < b11_tokens[8]
        and b11_ttfts[1] < b11_ttfts[2] < b11_ttfts[4] < b11_ttfts[8]
    )

    # B1.2: Multi-turn session (4 turns) cached hit ratio progression
    b_mt = SharedPrefixPrompts(
        vocab_size=2048,
        seed=19,
        first_token_id=16,
        num_system_prompts=1,
        system_prefix_tokens=16,
        turns_per_session=4,
        turn_history_tokens=16,
    )
    mt_lens = (32, 48, 64, 80)
    mt_seq = [
        (f"mt_{t}", b_mt(f"mt_{t}", mt_lens[t], t)) for t in range(4)
    ]
    mt_sched, _ = _run_vllm_prefix_sequence(work_root / "b12_multiturn", mt_seq)
    mt_hit_ratios = [
        (mt_lens[t] - mt_sched[f"mt_{t}"]) / mt_lens[t] for t in range(4)
    ]
    b1_2_ok = (
        mt_hit_ratios[0]
        < mt_hit_ratios[1]
        < mt_hit_ratios[2]
        < mt_hit_ratios[3]
    )

    # B1.3: System prefix length sweep {0, 16, 32, 48} on follower scheduled tokens
    b13_follower_toks: dict[int, int] = {}
    for sys_len in (0, 16, 32, 48):
        b_sl = SharedPrefixPrompts(
            vocab_size=2048,
            seed=23,
            first_token_id=16,
            num_system_prompts=1,
            system_prefix_tokens=sys_len,
            turns_per_session=1,
        )
        pair_seq = [
            ("lead", b_sl("lead", 64, 0)),
            ("follow", b_sl("follow", 64, 1)),
        ]
        sch_sl, _ = _run_vllm_prefix_sequence(
            work_root / f"b13_sys_{sys_len}", pair_seq
        )
        b13_follower_toks[sys_len] = sch_sl["follow"]
    b1_3_ok = (
        b13_follower_toks[0]
        > b13_follower_toks[16]
        > b13_follower_toks[32]
        > b13_follower_toks[48]
    )

    # --- E3 + B2: MmppArrivals closed forms and burst congestion ---
    mmpp_burst = MmppArrivals(20.0, 180.0, 2.0, 6.0, seed=101)
    mmpp_hom = MmppArrivals(60.0, 60.0, 2.0, 6.0, seed=101)
    e3_obs = {
        "bursty_asymptotic_idc": mmpp_burst.asymptotic_idc,
        "bursty_stationary_rate_rps": mmpp_burst.stationary_mean_rate_rps,
        "homogeneous_asymptotic_idc": mmpp_hom.asymptotic_idc,
        "homogeneous_stationary_rate_rps": mmpp_hom.stationary_mean_rate_rps,
    }
    e3_ok = (
        e3_obs
        == frozen["exact_oracles"][
            "E3_mmpp_closed_form_stationary_rate_and_asymptotic_idc"
        ]
    )

    contrasts = {
        "1_to_1": MmppArrivals(60.0, 60.0, 2.0, 6.0, seed=303),
        "3_to_1": MmppArrivals(40.0, 120.0, 2.0, 6.0, seed=303),
        "9_to_1": MmppArrivals(20.0, 180.0, 2.0, 6.0, seed=303),
    }
    b21_emp_rates: dict[str, float] = {}
    b21_emp_idcs: dict[str, float] = {}
    b22_waits: dict[str, tuple[float, float]] = {}
    for label, proc in contrasts.items():
        ts = proc.times(20_000)
        b21_emp_rates[label] = float(len(ts) / ts[-1])
        b21_emp_idcs[label] = _empirical_window_idc(ts, window_s=5.0)
        b22_waits[label] = _simulate_deterministic_fcfs_waits(
            ts[:5_000], service_ps=12_000_000_000
        )
    b2_1_ok = (
        all(abs(r - 60.0) / 60.0 <= 0.05 for r in b21_emp_rates.values())
        and b21_emp_idcs["1_to_1"]
        < b21_emp_idcs["3_to_1"]
        < b21_emp_idcs["9_to_1"]
    )
    b2_2_ok = (
        b22_waits["1_to_1"][0] < b22_waits["3_to_1"][0] < b22_waits["9_to_1"][0]
        and b22_waits["1_to_1"][1]
        < b22_waits["3_to_1"][1]
        < b22_waits["9_to_1"][1]
    )

    mod_scales = {
        "fast": MmppArrivals(20.0, 180.0, 8.0, 24.0, seed=404),
        "mid": MmppArrivals(20.0, 180.0, 2.0, 6.0, seed=404),
        "slow": MmppArrivals(20.0, 180.0, 0.5, 1.5, seed=404),
    }
    b23_mean_waits: dict[str, float] = {}
    for label, proc in mod_scales.items():
        ts_m = proc.times(12_000)
        b23_mean_waits[label], _ = _simulate_deterministic_fcfs_waits(
            ts_m, service_ps=12_000_000_000
        )
    b2_3_ok = (
        mod_scales["fast"].asymptotic_idc
        < mod_scales["mid"].asymptotic_idc
        < mod_scales["slow"].asymptotic_idc
        and b23_mean_waits["fast"]
        < b23_mean_waits["mid"]
        < b23_mean_waits["slow"]
    )

    # --- E4, E5, and B3: ServerIngressCoordinator ---
    bk_ug_gate = RequestBookkeeper()
    bk_ug_coord = RequestBookkeeper()
    for bk_tmp in (bk_ug_gate, bk_ug_coord):
        bk_tmp.extend((_make_req("u1", 800), _make_req("u0", 0)))
    ug_g_order: list[str] = []
    ug_c_order: list[str] = []
    RequestAdmissionGate(
        VirtualClock(5), bk_ug_gate, mode=AdmissionMode.ALL_AT_ONCE
    ).admit_ready(lambda a: ug_g_order.append(a.request_id))
    with _count_wall_sleeps(sleep_counter):
        ServerIngressCoordinator(
            VirtualClock(5), bk_ug_coord, mode=ServerIngressMode.UNGATED_SERVER
        ).admit_ready(lambda a: ug_c_order.append(a.request_id))

    trace_e4 = _write_fixed_trace(
        work_root / "trace_e4",
        {"r0": (38, 39, 40, 41), "r1": (61,), "r2": (62,), "r3": (63,)},
    )
    arr_e4 = {"r0": 0, "r1": 750_000, "r2": 750_000, "r3": 750_000}
    raw_l_bytes, raw_s_bytes, _, _ = _run_vllm_ingress_cell(
        work_root / "e4_raw_gate",
        trace_e4,
        arrivals_ps=arr_e4,
        max_num_seqs=2,
        use_raw_gate=True,
        sleep_counter=sleep_counter,
        guards=guards,
    )
    ipg_l_bytes, ipg_s_bytes, _, _ = _run_vllm_ingress_cell(
        work_root / "e4_inproc_coord",
        trace_e4,
        arrivals_ps=arr_e4,
        max_num_seqs=2,
        use_raw_gate=False,
        ingress_mode=ServerIngressMode.IN_PROCESS_GATE,
        sleep_counter=sleep_counter,
        guards=guards,
    )
    e4_obs = {
        "in_process_gate_bookkeeping_byte_identical": (
            raw_l_bytes == ipg_l_bytes
        ),
        "in_process_gate_step_stream_byte_identical": (
            raw_s_bytes == ipg_s_bytes
        ),
        "ungated_server_bookkeeping_byte_identical": (
            _canonical_json_bytes(
                bookkeeping_ledger_v3_to_json(bk_ug_gate.snapshot())
            )
            == _canonical_json_bytes(
                bookkeeping_ledger_v3_to_json(bk_ug_coord.snapshot())
            )
        ),
        "ungated_server_order_preserved": (
            ug_g_order == ug_c_order == ["u1", "u0"]
        ),
    }
    e4_ok = (
        e4_obs
        == frozen["exact_oracles"][
            "E4_server_ingress_identity_modes_preserve_baselines"
        ]
    )

    trace_e5 = _write_fixed_trace(
        work_root / "trace_e5",
        {"r0": (60,), "r1": (61,), "r2": (62,), "r3": (63,)},
    )
    _, _, e5_bds, e5_ttft = _run_vllm_ingress_cell(
        work_root / "e5_sim_server",
        trace_e5,
        arrivals_ps={"r0": 0, "r1": 0, "r2": 0, "r3": 0},
        max_num_seqs=2,
        use_raw_gate=False,
        ingress_mode=ServerIngressMode.SIMULATED_SERVER,
        ingress_service_ps=150_000,
        dispatch_quantum_ps=500_000,
        sleep_counter=sleep_counter,
        guards=guards,
    )
    e5_obs = {
        "rows": {
            rid: {
                "coordinator_queue_ps": e5_bds[rid].coordinator_queue_ps,
                "framework_scheduler_queue_ps": (
                    e5_bds[rid].framework_scheduler_queue_ps
                ),
                "ttft_ps": e5_ttft[rid],
            }
            for rid in ("r0", "r1", "r2", "r3")
        },
        "wall_sleep_calls": sleep_counter["calls"],
    }
    e5_ok = (
        e5_obs
        == frozen["exact_oracles"][
            "E5_live_vllm_simulated_server_coordinator_vs_scheduler_queue_split"
        ]
    )

    # B3.1: Ingress service sweep {0, 100_000, 300_000} ps without wall sleeps
    b31_coord_sums: dict[int, int] = {}
    t_b31_start = time.monotonic()
    with _count_wall_sleeps(sleep_counter):
        for svc_ps in (0, 100_000, 300_000):
            bk_s = RequestBookkeeper()
            bk_s.extend(tuple(_make_req(f"s{i}", 0) for i in range(8)))
            clk_s = VirtualClock()
            c_s = ServerIngressCoordinator(
                clk_s,
                bk_s,
                mode=ServerIngressMode.SIMULATED_SERVER,
                per_request_ingress_service_ps=svc_ps,
            )
            first_map: dict[str, int] = {}
            while c_s.has_pending:
                adm = c_s.admit_ready(lambda _a: None)
                for a in adm:
                    first_map[a.request_id] = clk_s.now_ps
                if adm:
                    c_s.complete_requests([a.request_id for a in adm])
                if c_s.has_pending:
                    c_s.advance_to_next_event()
            b31_coord_sums[svc_ps] = sum(
                row.coordinator_queue_ps
                for row in c_s.project_queue_breakdowns(first_map)
            )
    b31_wall_s = time.monotonic() - t_b31_start
    b3_1_ok = (
        b31_coord_sums[0] < b31_coord_sums[100_000] < b31_coord_sums[300_000]
        and b31_wall_s < 5.0
        and sleep_counter["calls"] == 0
    )

    # B3.2: Dispatch quantum alignment sweep {0, 250_000, 1_000_000} ps
    b32_align_sums: dict[int, int] = {}
    with _count_wall_sleeps(sleep_counter):
        for q_ps in (0, 250_000, 1_000_000):
            bk_q = RequestBookkeeper()
            bk_q.extend(tuple(_make_req(f"q{i}", 0) for i in range(4)))
            clk_q = VirtualClock()
            c_q = ServerIngressCoordinator(
                clk_q,
                bk_q,
                mode=ServerIngressMode.SIMULATED_SERVER,
                per_request_ingress_service_ps=100_000,
                dispatch_quantum_ps=q_ps,
            )
            first_q: dict[str, int] = {}
            while c_q.has_pending:
                adm = c_q.admit_ready(lambda _a: None)
                for a in adm:
                    first_q[a.request_id] = clk_q.now_ps
                if adm:
                    c_q.complete_requests([a.request_id for a in adm])
                if c_q.has_pending:
                    c_q.advance_to_next_event()
            b32_align_sums[q_ps] = sum(
                row.quantum_align_ps
                for row in c_q.project_queue_breakdowns(first_q)
            )
    b3_2_ok = (
        0 == b32_align_sums[0] < b32_align_sums[250_000] < b32_align_sums[1_000_000]
    )

    # B3.3: Live vLLM (max_num_seqs=1) + ServerIngressCoordinator(max_in_flight=2, service=200_000)
    trace_b33 = _write_fixed_trace(
        work_root / "trace_b33",
        {"r0": (38, 39), "r1": (61,), "r2": (62,)},
    )
    _, _, b33_bds, b33_ttft = _run_vllm_ingress_cell(
        work_root / "b33_sim_cap2",
        trace_b33,
        arrivals_ps={"r0": 0, "r1": 0, "r2": 0},
        max_num_seqs=1,
        use_raw_gate=False,
        ingress_mode=ServerIngressMode.SIMULATED_SERVER,
        ingress_service_ps=200_000,
        max_in_flight=2,
        sleep_counter=sleep_counter,
        guards=guards,
    )
    b3_3_ok = (
        b33_bds["r0"].coordinator_queue_ps == 200_000
        and b33_bds["r0"].framework_scheduler_queue_ps == 0
        and b33_bds["r1"].coordinator_queue_ps == 1_200_000
        and b33_bds["r1"].framework_scheduler_queue_ps == 1_000_000
        and b33_bds["r2"].coordinator_queue_ps == 2_200_000
        and b33_bds["r2"].framework_scheduler_queue_ps == 1_000_000
        and b33_ttft == {"r0": 1_200_000, "r1": 3_200_000, "r2": 4_200_000}
    )

    # --- R1..R8: Refusal and corruption controls ---
    refusal_results: dict[str, bool] = {}

    refusal_results["R1_shared_prefix_exceeding_prompt_length_rejected"] = (
        _expect_raise(
            ValueError,
            "shorter than required shared prefix",
            lambda: SharedPrefixPrompts(
                1024, system_prefix_tokens=32, turns_per_session=2, turn_history_tokens=16
            )("r1", 40, 1),
        )
    )
    refusal_results[
        "R2_invalid_shared_prefix_vocab_or_pool_parameters_rejected"
    ] = (
        _expect_raise(ValueError, ">= 1", lambda: SharedPrefixPrompts(0))
        and _expect_raise(
            ValueError,
            "inside the vocabulary",
            lambda: SharedPrefixPrompts(64, first_token_id=64),
        )
        and _expect_raise(
            ValueError,
            ">= 1",
            lambda: SharedPrefixPrompts(64, num_system_prompts=0),
        )
        and _expect_raise(
            ValueError,
            "pool_selection",
            lambda: SharedPrefixPrompts(64, pool_selection="random"),
        )
    )
    refusal_results["R3_invalid_mmpp_rates_or_initial_state_rejected"] = (
        _expect_raise(
            ValueError, "positive", lambda: MmppArrivals(0.0, 10.0, 1.0, 1.0)
        )
        and _expect_raise(
            ValueError,
            ">= low_rate_rps",
            lambda: MmppArrivals(20.0, 10.0, 1.0, 1.0),
        )
        and _expect_raise(
            ValueError,
            "initial_state",
            lambda: MmppArrivals(10.0, 20.0, 1.0, 1.0, initial_state="mid"),
        )
    )
    refusal_results[
        "R4_mmpp_combined_with_fixed_trace_precision_override_rejected"
    ] = _expect_raise(
        ValueError,
        "workload",
        lambda: WorkloadSpec(
            arrivals=mmpp_burst,
            prompt_lengths=FixedLengths(16),
            output_lengths=FixedLengths(4),
            precision=resolve_precision_config(
                workload=WorkloadLevel.FIXED_TRACE
            ),
        ),
    )
    refusal_results[
        "R5_invalid_server_ingress_mode_or_negative_service_rejected"
    ] = (
        _expect_raise(
            ValueError,
            "unsupported server ingress mode",
            lambda: ServerIngressCoordinator(
                VirtualClock(), RequestBookkeeper(), mode="sleep-server"  # type: ignore[arg-type]
            ),
        )
        and _expect_raise(
            ValueError,
            "nonnegative",
            lambda: ServerIngressCoordinator(
                VirtualClock(),
                RequestBookkeeper(),
                per_request_ingress_service_ps=-1,
            ),
        )
        and _expect_raise(
            ValueError,
            "identity mode",
            lambda: ServerIngressCoordinator(
                VirtualClock(),
                RequestBookkeeper(),
                mode=ServerIngressMode.UNGATED_SERVER,
                per_request_ingress_service_ps=100,
            ),
        )
    )
    refusal_results["R6_wall_clock_sleep_injection_in_server_ingress_rejected"] = (
        _expect_raise(
            ValueError,
            "wall-clock sleeps are forbidden",
            lambda: ServerIngressCoordinator(
                VirtualClock(),
                RequestBookkeeper(),
                use_wall_clock_sleep=True,
            ),
        )
    )

    bk_r7 = RequestBookkeeper()
    bk_r7.append(_make_req("r_fail", 0))
    snap_r7 = bk_r7.snapshot()
    coord_r7 = ServerIngressCoordinator(
        VirtualClock(),
        bk_r7,
        mode=ServerIngressMode.SIMULATED_SERVER,
    )
    r7_raised = _expect_raise(
        RuntimeError,
        "handoff boom",
        lambda: coord_r7.admit_ready(
            lambda _a: (_ for _ in ()).throw(RuntimeError("handoff boom"))
        ),
    )
    r7_clean = (
        bk_r7.snapshot() == snap_r7
        and coord_r7.admitted_request_ids == ()
        and coord_r7.in_flight_count == 0
    )
    if not r7_clean:
        guards["transactional_refusal_ok"] = False
    refusal_results[
        "R7_failed_ingress_handoff_callback_leaves_state_unmutated"
    ] = r7_raised and r7_clean

    bk_r8 = RequestBookkeeper()
    bk_r8.extend((_make_req("i0", 0), _make_req("i1", 10_000)))
    clk_r8 = VirtualClock(0)
    coord_r8 = ServerIngressCoordinator(
        clk_r8,
        bk_r8,
        mode=ServerIngressMode.SIMULATED_SERVER,
    )
    r8_raised = _expect_raise(
        RuntimeError,
        "admit ready requests",
        coord_r8.advance_to_next_event,
    )
    r8_clean = clk_r8.now_ps == 0
    if not r8_clean:
        guards["transactional_refusal_ok"] = False
    refusal_results["R8_advance_while_ingress_dispatch_ready_rejected"] = (
        r8_raised and r8_clean
    )

    g2_ok = (
        deps_ok
        and e1_obs["byte_identical_to_hashed_token_prompts"]
        and all(e4_obs.values())
    )
    g3_ok = vllm_version == frozen["authority"]["vllm_version"] and e2_ok and e5_ok
    g4_ok = sleep_counter["calls"] == 0
    g5_ok = (
        guards["conservation_checked"] >= 10
        and guards["conservation_failures"] == 0
    )
    g6_ok = bool(guards["transactional_refusal_ok"])

    fatal_guards = {
        "G1_preregistration_lineage_and_hashes": g1_ok,
        "G2_identity_modes_and_baseline_digests": g2_ok,
        "G3_live_vllm_scheduler_and_prefix_cache_authority": g3_ok,
        "G4_zero_wall_clock_sleep_in_simulated_server_ingress": g4_ok,
        "G5_coordinator_plus_framework_queue_zero_ps_conservation": g5_ok,
        "G6_transactional_no_mutation_on_refusal": g6_ok,
    }
    exact_oracles = {
        "E1_zero_prefix_hashed_prompt_off_path_identity": e1_ok,
        "E2_live_vllm_system_pool_and_multiturn_block_cache_hits": e2_ok,
        "E3_mmpp_closed_form_stationary_rate_and_asymptotic_idc": e3_ok,
        "E4_server_ingress_identity_modes_preserve_baselines": e4_ok,
        "E5_live_vllm_simulated_server_coordinator_vs_scheduler_queue_split": e5_ok,
    }
    behavioral_status = {
        "B1.1_system_pool_count_sweep_scales_live_vllm_uncached_tokens_and_ttft": b1_1_ok,
        "B1.2_multiturn_session_progression_raises_live_vllm_prefix_hit_ratio": b1_2_ok,
        "B1.3_system_prefix_length_sweep_reduces_follower_uncached_tokens": b1_3_ok,
        "B2.1_mmpp_contrast_sweep_preserves_stationary_rate_and_raises_empirical_idc": b2_1_ok,
        "B2.2_mmpp_burst_contrast_amplifies_mean_and_p95_fcfs_queue_wait": b2_2_ok,
        "B2.3_mmpp_slower_modulation_lengthens_bursts_and_raises_queue_wait": b2_3_ok,
        "B3.1_ingress_service_sweep_raises_coordinator_wait_with_zero_wall_sleeps": b3_1_ok,
        "B3.2_dispatch_quantum_sweep_raises_alignment_wait_monotonically": b3_2_ok,
        "B3.3_live_vllm_ingress_plus_inflight_cap_separates_coordinator_and_scheduler_wait": b3_3_ok,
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
        "tasks": ["WORK-1", "WORK-2", "WORK-4"],
        "authorities": {
            "ingress_coordinator": SERVER_INGRESS_COORDINATOR_AUTHORITY,
            "mmpp_arrivals": MMPP_ARRIVALS_AUTHORITY,
            "shared_prefix_prompts": SHARED_PREFIX_PROMPTS_AUTHORITY,
        },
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
        "guard_diagnostics": {
            **guards,
            "wall_sleep_calls": sleep_counter["calls"],
        },
        "exact_oracles": {
            "status": exact_oracles,
            "observations": {
                "E1_zero_prefix_hashed_prompt_off_path_identity": e1_obs,
                "E2_live_vllm_system_pool_and_multiturn_block_cache_hits": e2_obs,
                "E3_mmpp_closed_form_stationary_rate_and_asymptotic_idc": e3_obs,
                "E4_server_ingress_identity_modes_preserve_baselines": e4_obs,
                "E5_live_vllm_simulated_server_coordinator_vs_scheduler_queue_split": e5_obs,
            },
        },
        "behavioral_instances": {
            "score": {
                "passed": behav_passed,
                "total": len(behavioral_status),
            },
            "status": behavioral_status,
            "observations": {
                "B1_pool_sweep_scheduled_tokens": {
                    str(k): v for k, v in b11_tokens.items()
                },
                "B1_multiturn_hit_ratios": [round(x, 6) for x in mt_hit_ratios],
                "B1_prefix_len_follower_tokens": {
                    str(k): v for k, v in b13_follower_toks.items()
                },
                "B2_empirical_rates_rps": {
                    k: round(v, 4) for k, v in b21_emp_rates.items()
                },
                "B2_empirical_window_idcs": {
                    k: round(v, 4) for k, v in b21_emp_idcs.items()
                },
                "B2_fcfs_mean_p95_waits_ps": {
                    k: [round(v[0], 1), round(v[1], 1)]
                    for k, v in b22_waits.items()
                },
                "B2_modulation_mean_waits_ps": {
                    k: round(v, 1) for k, v in b23_mean_waits.items()
                },
                "B3_ingress_service_coord_sums_ps": {
                    str(k): v for k, v in b31_coord_sums.items()
                },
                "B3_quantum_align_sums_ps": {
                    str(k): v for k, v in b32_align_sums.items()
                },
                "B3_inflight_cap_ttft_ps": b33_ttft,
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
