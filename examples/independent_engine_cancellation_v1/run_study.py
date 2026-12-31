"""Execute and score the pre-registered CORE-69 pending-step cancellation and recovery study.

All fatal guards (G1-G8), exact closed-form oracles (E1-E6), prospective
behavioral instances (B1-B4, 12 instances), and refusal controls (R1-R10) are
evaluated and scored in strictly separate classes against frozen expectations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
EXPECTATIONS_JSON = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD = STUDY_DIR / "expectations.md"
TRACE_PATH = REPO_ROOT / "examples/preplay_trace_v1/granite_length_cap.jsonl"
NVLINK_PROFILE_PATH = (
    REPO_ROOT
    / "examples/a100_nvlink_packet_v1/candidate-profile-pre-traf70.json"
)
RESULT_SCHEMA = "simllm-independent-engine-cancellation-results-v1"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _current_rss_bytes() -> int:
    try:
        for line in (
            Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
        ):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) * 1024


def _peak_rss_bytes(sampled_max: int) -> int:
    ru = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    return max(sampled_max, _current_rss_bytes(), ru)


def _git_cmd(*args: str, cwd: Path = REPO_ROOT) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _git_blob(commit: str, rel_path: str) -> bytes:
    proc = subprocess.run(
        ["git", "show", f"{commit}:{rel_path}"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    return proc.stdout


def _find_htsim_rnic(cli_value: str | None) -> Path:
    if cli_value:
        candidate = Path(cli_value).resolve()
        if candidate.is_file():
            return candidate
        raise SystemExit(f"--htsim-rnic binary does not exist: {candidate}")
    env_bin = os.environ.get("SIMLLM_HTSIM_RNIC")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin).resolve()
    which_bin = shutil.which("htsim_rnic")
    if which_bin:
        return Path(which_bin).resolve()
    local_bin = (
        REPO_ROOT / "third_party/htsim/sim/_build_rnic/datacenter/htsim_rnic"
    )
    if local_bin.is_file():
        return local_bin.resolve()
    raise SystemExit(
        "htsim_rnic binary not found; pass --htsim-rnic or set SIMLLM_HTSIM_RNIC"
    )


def _granite_dims() -> Any:
    from simllm.compute import ModelDims

    return ModelDims(
        num_layers=24,
        hidden_size=1024,
        intermediate_size=64,
        num_heads=2,
        num_kv_heads=1,
        head_size=64,
        vocab_size=49155,
        dtype_bytes=2,
        num_experts=32,
        top_k=8,
        moe_intermediate_size=64,
        local_num_experts=32,
    )


def _prompt_tokens(length: int, *, offset: int = 0) -> tuple[int, ...]:
    for line in TRACE_PATH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("row_type") == "request":
            tokens = tuple(row["input_token_ids"])
            if len(tokens) < offset + length:
                raise RuntimeError(
                    "frozen prompt trace is shorter than requested"
                )
            return tokens[offset : offset + length]
    raise RuntimeError("frozen prompt trace has no request row")


def _flow_cfg(
    frozen: dict[str, Any],
    node_count: int,
    link_rate_bps: int,
    *,
    budget_ps: int | None = None,
) -> Any:
    from simllm.backends import FlowSessionConfig

    b = frozen["backend"]
    return FlowSessionConfig(
        profile=b["profile"],
        node_count=node_count,
        link_rate_bps=link_rate_bps,
        effective_hardware_sha256=b["effective_hardware_sha256"],
        policy_context_token=b["policy_context_token"],
        seed=b["seed"],
        wall_timeout_s=float(b["wall_timeout_s"]),
        max_events=int(b["max_events_per_call"]),
        simulation_budget_ps=(
            int(b["simulation_budget_ps"]) if budget_ps is None else budget_ps
        ),
    )


def _make_switched_peer_runtime(
    *,
    engine_ranks: dict[str, tuple[int, ...]],
    ranks: int = 8,
    rate: int = 25_000_000_000,
) -> tuple[Any, Any]:
    from simllm.backends import SharedPeerPacketRuntime
    from simllm.backends.htsim_nvlink import (
        NvlinkAlignedOptions,
        NvlinkFifoPlacement,
        NvlinkSwitchConfig,
        NvlinkSwitchMode,
        load_nvlink_candidate_profile,
    )
    from simllm.backends.peer_step import PeerPacketConfig
    from simllm.placement import (
        FabricLink,
        FabricNodePlacement,
        FabricTopologyManifest,
        GpuFabricPlacement,
        PeerFabric,
        PeerPortPlacement,
        PeerRoute,
        PlacementManifest,
        RankPlacement,
    )

    ports, links, routes = [], [], []
    for r in range(ranks):
        ports.extend(
            (
                PeerPortPlacement(f"gpu{r}-p", gpu_rank=r),
                PeerPortPlacement(f"switch-p{r}", switch_id="peer-switch"),
            )
        )
        links.append(
            FabricLink(f"link{r}", f"gpu{r}-p", f"switch-p{r}", rate * 8, 1000)
        )
    for src in range(ranks):
        for dst in range(ranks):
            if src != dst:
                routes.append(
                    PeerRoute(src, dst, ((f"link{src}", f"link{dst}"),))
                )
    peer_fabric = PeerFabric(
        "peer-domain",
        "node-0",
        tuple(ports),
        tuple(links),
        tuple(routes),
        switch_input_buffer_bytes=262_144,
    )
    base = load_nvlink_candidate_profile(NVLINK_PROFILE_PATH)
    profile = replace(
        base,
        tx=replace(
            base.tx,
            links_per_peer=1,
            per_link_rate_bytes_per_second=rate,
            endpoint_egress_rate_bytes_per_second=rate,
            credits_per_destination=256,
        ),
        rx=replace(
            base.rx,
            ingress_rate_bytes_per_second=rate,
            buffer_capacity_bytes=262_144,
            credit_return_latency_ps=0,
        ),
        switch=NvlinkSwitchConfig(
            mode=NvlinkSwitchMode.QUEUED,
            fifo_placement=NvlinkFifoPlacement.INPUT,
            service_rate_bytes_per_second=rate,
            buffer_capacity_bytes=262_144,
            arbitration="fifo",
            head_of_line_blocking=True,
        ),
    )
    placement = PlacementManifest(
        ranks=[RankPlacement(r, "node-0", r) for r in range(ranks)]
    )
    node = FabricNodePlacement(
        "node-0",
        "serving",
        tuple(
            GpuFabricPlacement(r, f"gpu{r}", "node-0", f"pcie{r}", f"nic{r}")
            for r in range(ranks)
        ),
        (),
    )
    topology = FabricTopologyManifest(
        nodes=[node], peer_fabrics=(peer_fabric,)
    )
    cfg = PeerPacketConfig(
        topology,
        (("peer-domain", profile),),
        options=NvlinkAlignedOptions(),
    )
    shared = SharedPeerPacketRuntime(
        cfg,
        placement,
        engine_ranks=engine_ranks,
        capture_critical_path=True,
    )
    return shared, placement


def _child_pids_for_self() -> list[int]:
    me = os.getpid()
    found: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return found
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            status = (entry / "status").read_text(encoding="utf-8")
        except OSError:
            continue
        ppid = None
        state = ""
        for line in status.splitlines():
            if line.startswith("PPid:"):
                ppid = int(line.split()[1])
            elif line.startswith("State:"):
                state = line.split()[1]
        if ppid == me and state != "Z":
            found.append(pid)
    return found


def _check_timeline_conservation(timeline: Any) -> bool:
    ttft = timeline.ttft_ps
    prefill_wait = timeline.prefill_eligible_at_ps - timeline.admitted_at_ps
    prefill_svc = (
        timeline.prefill_completed_at_ps - timeline.prefill_eligible_at_ps
    )
    handoff_dur = (
        timeline.handoff.completed_at_ps - timeline.prefill_completed_at_ps
    )
    decode_wait = (
        timeline.decode_eligible_at_ps - timeline.handoff.completed_at_ps
    )
    first_dec_svc = (
        timeline.decode_token_completed_at_ps[0]
        - timeline.decode_eligible_at_ps
    )
    return (
        ttft
        == prefill_wait
        + prefill_svc
        + handoff_dur
        + decode_wait
        + first_dec_svc
    )


def _nonnull_allocated_blocks(engine: Any) -> list[tuple[int, int]]:
    pool = (
        engine.llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_manager.coordinator.block_pool
    )
    return [
        (blk.block_id, blk.ref_cnt)
        for blk in pool.blocks[1:]
        if blk.ref_cnt != 0
    ]


def _block_ref_and_in_free_queue(
    engine: Any, block_id: int
) -> tuple[int, bool]:
    pool = (
        engine.llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_manager.coordinator.block_pool
    )
    ref_cnt = pool.blocks[block_id].ref_cnt
    free_ids = {blk.block_id for blk in pool.free_block_queue.get_all_free_blocks()}
    return ref_cnt, (block_id in free_ids)


def _expect_raise(
    exc_type: type[BaseException] | tuple[type[BaseException], ...],
    substr: str,
    fn: Any,
) -> bool:
    try:
        fn()
    except exc_type as err:
        return substr in str(err)
    return False


def _build_single_vllm_engine(
    *,
    engine_id: str,
    model: str,
    revision: str,
    workdir: Path,
    dims: Any,
    clock: Any,
    tp_size: int = 8,
    max_model_len: int = 64,
    num_gpu_blocks: int = 64,
    max_num_seqs: int = 1,
    enable_prefix_caching: bool = False,
    sink_profile: str = "rnic-nn-fluid",
    linkspeed_bps: int = 400_000_000_000,
    use_shared_fabric: bool = False,
    reducer: Any = None,
) -> Any:
    from types import SimpleNamespace

    from vllm import LLM

    from simllm.adapters.vllm.executor import (
        SimExecutorConfig,
        configure,
        latest_executor,
        reset_configuration,
    )
    from simllm.backends import HtsimStepSink, HtsimStepSinkConfig
    from simllm.compute import (
        GPU_ENVELOPES,
        HostInitiationModel,
        RooflineProvider,
    )
    from simllm.placement import declared_manifest

    reset_configuration()
    placement = declared_manifest(
        tp=tp_size, nodes=1, gpus_per_node=tp_size
    )
    provider = RooflineProvider(efficiency=0.7)
    gpu = GPU_ENVELOPES["b100"]
    host = HostInitiationModel.ideal()
    fluid_env = sink_profile == "rnic-nn-fluid" and not use_shared_fabric
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile=sink_profile,
            linkspeed_bps=linkspeed_bps,
            tp_ranks=placement.group_ranks(0, "tp"),
            dims=dims,
            workdir=workdir / engine_id / "steps",
            provider=provider,
            gpu=gpu,
            host_model=host,
            placement_manifest=(None if use_shared_fabric else placement),
            collective_fixed_cost_envelope=(
                "intra-node-fixed-cost-v1" if fluid_env else None
            ),
            collective_fixed_cost_arm=("lower" if fluid_env else "off"),
        ),
        request_metric_reducer=reducer,
    )
    exec_cfg = SimExecutorConfig(
        mode="virtual",
        gpu=gpu.name,
        token_id=512,
        step_records_path=(
            workdir / engine_id / "step-records.jsonl"
        ).as_posix(),
    )
    configure(
        step_sink=sink,
        compute_provider=provider,
        gpu=gpu,
        host_model=host,
        config=exec_cfg,
        clock=clock,
    )
    try:
        llm = LLM(
            model=model,
            revision=revision,
            skip_tokenizer_init=True,
            tensor_parallel_size=tp_size,
            dtype="bfloat16",
            enforce_eager=True,
            distributed_executor_backend="simllm.adapters.vllm.SimExecutor",
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            num_gpu_blocks_override=num_gpu_blocks,
            disable_log_stats=True,
            enable_chunked_prefill=False,
            enable_prefix_caching=enable_prefix_caching,
            async_scheduling=False,
            disable_hybrid_kv_cache_manager=True,
        )
        executor = latest_executor()
        if executor is None:
            raise RuntimeError("vLLM did not construct SimExecutor")
    finally:
        reset_configuration()
    return SimpleNamespace(
        engine_id=engine_id,
        llm=llm,
        executor=executor,
        step_sink=sink,
        placement=placement,
    )


def _shutdown_single_engines(*engines: Any) -> None:
    from simllm.adapters.vllm.executor import reset_configuration

    for eng in engines:
        eng.llm.llm_engine.engine_core.shutdown()
    reset_configuration()


def run_campaign(output_dir: Path, rnic_bin: Path) -> dict[str, Any]:
    started_wall = time.monotonic()
    sampled_max_rss = _current_rss_bytes()

    if output_dir.exists():
        raise SystemExit(f"output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    frozen = json.loads(EXPECTATIONS_JSON.read_text(encoding="utf-8"))

    import torch
    import vllm
    from huggingface_hub import try_to_load_from_cache
    from vllm import SamplingParams
    from vllm.v1.engine.core_client import InprocClient

    from simllm.adapters.vllm.independent import (
        NativeEngineCompletion,
        native_engine_state,
    )
    from simllm.adapters.vllm.pd_session import (
        VllmDisaggregatedSession,
        VllmPdRequest,
        VllmPdSessionConfig,
    )
    from simllm.backends import (
        FlowSession,
        HtsimRequestMetricReducer,
        SharedCollectiveFabricRuntime,
    )
    from simllm.core import (
        INDEPENDENT_CANCELLATION_AUTHORITY,
        DeclaredKvHandoffPolicy,
        EngineCancellationAuthority,
        EngineStepRuntime,
        EventPhase,
        IndependentCompositionPolicy,
        KvHandoffGeometry,
        VirtualClock,
    )
    from simllm.placement import disaggregated_manifests
    from simllm.traffic.shared_kv_handoff import SharedKvHandoffRuntime

    guard_tracker: dict[str, Any] = {
        "sole_clock_ok": True,
        "zero_early_pub_ok": True,
        "pre_due_checks": 0,
        "early_cache_releases": 0,
        "teardown_block_leaks": 0,
        "exact_once_ok": True,
        "duplicate_completion_events": 0,
        "duplicate_request_metrics": 0,
        "timeline_conservation_ok": True,
        "no_retry_mutated_ok": True,
        "clean_teardown_ok": True,
    }

    # --- G1: Pre-registration lineage and hashes ---
    rel_json = "examples/independent_engine_cancellation_v1/expectations.json"
    rel_md = "examples/independent_engine_cancellation_v1/expectations.md"
    rel_attr = "examples/independent_engine_cancellation_v1/.gitattributes"
    log_commits = _git_cmd(
        "log", "--reverse", "--format=%H", "--", rel_json
    ).splitlines()
    freeze_commit = log_commits[0] if log_commits else ""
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
    freeze_files = (
        set(
            _git_cmd(
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "-r",
                freeze_commit,
            ).splitlines()
        )
        if freeze_commit
        else set()
    )
    json_sha_disk = _sha256_file(EXPECTATIONS_JSON)
    md_sha_disk = _sha256_file(EXPECTATIONS_MD)
    json_sha_git = (
        _sha256_bytes(_git_blob(freeze_commit, rel_json))
        if freeze_commit
        else ""
    )
    md_sha_git = (
        _sha256_bytes(_git_blob(freeze_commit, rel_md))
        if freeze_commit
        else ""
    )
    g1_ok = (
        bool(freeze_commit)
        and freeze_commit != head_commit
        and is_ancestor
        and freeze_files <= {rel_json, rel_md, rel_attr}
        and rel_json in freeze_files
        and rel_md in freeze_files
        and json_sha_disk == json_sha_git
        and md_sha_disk == md_sha_git
    )

    # --- G2 (part 1): Tracked prerequisite hashes ---
    dep_mismatches: dict[str, tuple[str, str]] = {}
    for rel_dep, exp_sha in frozen["input_dependencies_sha256"].items():
        obs_sha = _sha256_file(REPO_ROOT / rel_dep)
        if obs_sha != exp_sha:
            dep_mismatches[rel_dep] = (exp_sha, obs_sha)

    # --- G3: Live in-process vLLM and pinned htsim_rnic identity ---
    nat_env = frozen["native_environment"]
    cached_cfg = try_to_load_from_cache(
        nat_env["checkpoint"],
        "config.json",
        revision=nat_env["checkpoint_revision"],
    )
    cfg_sha = (
        _sha256_file(Path(cached_cfg))
        if isinstance(cached_cfg, str) and Path(cached_cfg).is_file()
        else ""
    )
    htsim_git_dir = REPO_ROOT / "third_party/htsim/.git"
    htsim_sub_commit = (
        _git_cmd("rev-parse", "HEAD", cwd=REPO_ROOT / "third_party/htsim")
        if htsim_git_dir.exists()
        else _git_cmd("ls-tree", "HEAD", "third_party/htsim").split()[2]
    )
    rnic_sha = _sha256_file(rnic_bin)
    with FlowSession(
        _flow_cfg(frozen, 2, 400_000_000_000, budget_ps=50_000_000),
        (str(rnic_bin), "--flow-session"),
        session_id="g3-core69-handshake",
        time_origin_ps=0,
    ) as probe_sess:
        probe_open = probe_sess is not None

    granite = _granite_dims()
    geom = KvHandoffGeometry(24, 8, 64, 2)
    p8 = _prompt_tokens(8, offset=0)
    p16 = _prompt_tokens(16, offset=0)
    p32 = p16 + tuple((tok + 31) % 30_000 + 200 for tok in p16)
    p16_alt = tuple((tok + 17) % 30_000 + 100 for tok in p16)

    def _obs_guard(phase: str, engine: Any, _state: dict[str, Any]) -> None:
        clk = getattr(engine.executor, "clock", None)
        owner = getattr(clk, "_engine_step_owner", None)
        if not callable(owner) or owner() is None:
            guard_tracker["sole_clock_ok"] = False
        if phase == "submitted":
            if (
                len(engine.executor.step_results)
                != len(engine.executor.step_records) - 1
            ):
                guard_tracker["zero_early_pub_ok"] = False
            guard_tracker["pre_due_checks"] += 1

    def _verify_session_teardown_clean(sess: VllmDisaggregatedSession) -> None:
        for eng in (*sess.prefill_engines, *sess.decode_engines):
            if _nonnull_allocated_blocks(eng):
                guard_tracker["teardown_block_leaks"] += 1
        rt = sess.engine_runtime
        if rt is not None:
            completed_keys = [
                (ev.execution_id, ev.operation_id)
                for ev in rt.events
                if ev.phase is EventPhase.COMPLETED
            ]
            if len(completed_keys) != len(set(completed_keys)):
                guard_tracker["duplicate_completion_events"] += 1
                guard_tracker["exact_once_ok"] = False
            ca = rt.cancellation_authority
            if ca is not None:
                seen_res_keys = [
                    (r.engine_id, r.request_id) for r in ca.resolutions
                ]
                if len(seen_res_keys) != len(set(seen_res_keys)):
                    guard_tracker["exact_once_ok"] = False
        for red in sess.request_metric_reducers.values():
            seen_tok = [
                (m.request_id, m.token_index)
                for eng in (*sess.prefill_engines, *sess.decode_engines)
                for res in eng.executor.step_results
                for m in res.request_metrics
            ]
            if len(seen_tok) != len(set(seen_tok)):
                guard_tracker["duplicate_request_metrics"] += 1
                guard_tracker["exact_once_ok"] = False
            _ = red

    # --- E1 + G2 + E3 (late cancellation): Compatibility baseline ---
    e1_exp = frozen["exact_oracles"]["E1_compatibility_baseline"]
    cfg_e1_ser = VllmPdSessionConfig(
        model=nat_env["checkpoint"],
        model_revision=nat_env["checkpoint_revision"],
        workdir=output_dir / "work/e1_ser",
        dims=granite,
        handoff_geometry=geom,
        handoff_policy=DeclaredKvHandoffPolicy(e1_exp["handoff_ps"]),
        prefill_engines=2,
        decode_engines=2,
        tensor_parallel_size=8,
        max_model_len=64,
        num_gpu_blocks_override=64,
        max_num_seqs=1,
        engine_timing="serialized",
    )
    cfg_e1_ind = replace(
        cfg_e1_ser,
        workdir=output_dir / "work/e1_ind",
        engine_timing="independent",
    )
    cfg_e1_opt = replace(
        cfg_e1_ind,
        workdir=output_dir / "work/e1_opt",
        composition=IndependentCompositionPolicy(
            allow_pending_cancellation=True
        ),
    )
    reqs_e1 = (
        VllmPdRequest("e1-r0", p8, 4, 0),
        VllmPdRequest("e1-r1", p8, 4, 0),
    )
    with VllmDisaggregatedSession(cfg_e1_ser) as s_ser:
        res_e1_ser = s_ser.run_requests(reqs_e1)
    with VllmDisaggregatedSession(
        cfg_e1_ind, completion_observer=_obs_guard
    ) as s_ind:
        inproc_ok = all(
            type(eng.llm.llm_engine.engine_core) is InprocClient
            for eng in (*s_ind.prefill_engines, *s_ind.decode_engines)
        )
        res_e1_ind = s_ind.run_requests(reqs_e1)
        e1_ind_end = s_ind.clock.now_ps
        _verify_session_teardown_clean(s_ind)
    with VllmDisaggregatedSession(
        cfg_e1_opt, completion_observer=_obs_guard
    ) as s_opt:
        res_e1_opt = s_opt.run_requests(reqs_e1)
        e1_opt_end = s_opt.clock.now_ps
        # Late cancellation for E3 at 600,000,000 > 507,232,000 ps.
        assert s_opt.engine_runtime is not None
        s_opt.engine_runtime.advance_to(600_000_000)
        before_late = [
            (
                native_engine_state(eng.llm.llm_engine),
                len(eng.executor.step_results),
            )
            for eng in (*s_opt.prefill_engines, *s_opt.decode_engines)
        ]
        late_res = s_opt.cancel_requests(["e1-r0"])[0]
        after_late = [
            (
                native_engine_state(eng.llm.llm_engine),
                len(eng.executor.step_results),
            )
            for eng in (*s_opt.prefill_engines, *s_opt.decode_engines)
        ]
        late_mutations = 0 if before_late == after_late else 1
        _verify_session_teardown_clean(s_opt)

    for r in (*res_e1_ser.requests, *res_e1_ind.requests, *res_e1_opt.requests):
        if not _check_timeline_conservation(r.timeline):
            guard_tracker["timeline_conservation_ok"] = False

    r0_ind = res_e1_ind.requests[0]
    e1_obs = {
        "prefill_service_ps": (
            r0_ind.timeline.prefill_completed_at_ps
            - r0_ind.timeline.prefill_eligible_at_ps
        ),
        "decode_service_ps": (
            r0_ind.timeline.decode_token_completed_at_ps[0]
            - r0_ind.timeline.decode_eligible_at_ps
        ),
        "handoff_ps": r0_ind.timeline.handoff.total_ps,
        "ttft_ps": r0_ind.timeline.ttft_ps,
        "tpot_ps": int(r0_ind.timeline.tpot_ps),
        "independent_2p2d_last_completion_ps": e1_ind_end,
    }
    e1_pass = (
        e1_obs == e1_exp
        and e1_opt_end == e1_ind_end
        and [r.to_comparison_json() for r in res_e1_opt.requests]
        == [r.to_comparison_json() for r in res_e1_ind.requests]
    )
    comp_tokens_match = [
        r.decode_token_ids for r in res_e1_ind.requests
    ] == [r.decode_token_ids for r in res_e1_ser.requests]
    g2_ok = not dep_mismatches and e1_pass and comp_tokens_match
    g3_ok = (
        vllm.__version__ == nat_env["vllm_version"]
        and inproc_ok
        and cfg_sha == nat_env["model_config_sha256"]
        and not torch.cuda.is_initialized()
        and htsim_sub_commit == frozen["backend"]["source_commit"]
        and probe_open
    )
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    # --- E2 + B1: In-flight decode cancellation, timing x target length sweep ---
    e2_exp = frozen["exact_oracles"][
        "E2_inflight_decode_cancellation_and_zero_early_cache_release"
    ]

    def _run_1p1d_decode_cancel(
        label: str,
        *,
        r0_max_tokens: int,
        cancel_at_ps: int | None,
    ) -> dict[str, Any]:
        cfg = VllmPdSessionConfig(
            model=nat_env["checkpoint"],
            model_revision=nat_env["checkpoint_revision"],
            workdir=output_dir / f"work/b1_{label}",
            dims=granite,
            handoff_geometry=geom,
            handoff_policy=DeclaredKvHandoffPolicy(100_000_000),
            prefill_engines=1,
            decode_engines=1,
            tensor_parallel_size=8,
            max_model_len=32,
            prefill_num_gpu_blocks_override=64,
            num_gpu_blocks_override=2,
            max_num_seqs=1,
            engine_timing="independent",
            composition=IndependentCompositionPolicy(
                allow_pending_cancellation=True,
                allow_request_metric_reducer=True,
            ),
            enable_request_metric_reducer=True,
        )
        reqs = (
            VllmPdRequest("r0", p8, r0_max_tokens, 0),
            VllmPdRequest("r1", p8, 4, 0),
        )
        early_releases = 0
        with VllmDisaggregatedSession(
            cfg, completion_observer=_obs_guard
        ) as sess:
            active = sess.start_requests(reqs)
            if cancel_at_ps is not None:
                active.advance_to(cancel_at_ps)
                dec_eng = sess.decode_engines[0]
                ref_before, free_before = _block_ref_and_in_free_queue(
                    dec_eng, 1
                )
                sess.cancel_requests(["r0"])
                ref_after, free_after = _block_ref_and_in_free_queue(dec_eng, 1)
                if (
                    ref_before < 1
                    or free_before
                    or ref_after < 1
                    or free_after
                ):
                    early_releases += 1
                    guard_tracker["early_cache_releases"] += 1
            outcome = active.finish()
            _verify_session_teardown_clean(sess)
        for comp in outcome.completed_requests:
            if not _check_timeline_conservation(comp.timeline):
                guard_tracker["timeline_conservation_ok"] = False
        r1_comp = next(
            r
            for r in outcome.completed_requests
            if r.timeline.request_id == "r1"
        )
        r0_canc = (
            outcome.cancelled_requests[0]
            if outcome.cancelled_requests
            else None
        )
        return {
            "makespan_ps": outcome.completed_at_ps,
            "r1_ttft_ps": r1_comp.timeline.ttft_ps,
            "r1_decode_eligible_at_ps": r1_comp.timeline.decode_eligible_at_ps,
            "r0_cancelled": r0_canc,
            "early_cache_releases": early_releases,
        }

    # Decode Step k midpoint timestamps:
    # Step 0: [195,424,000, 273,376,000) -> 220,000,000
    # Step 1: [273,376,000, 351,328,000) -> 300,000,000
    # Step 2: [351,328,000, 429,280,000) -> 380,000,000
    b1_table: dict[tuple[int, str], dict[str, Any]] = {}
    for r0_tok in (4, 6):
        for arm_name, t_c in (
            ("step0", 220_000_000),
            ("step1", 300_000_000),
            ("step2", 380_000_000),
            ("uncancelled", None),
        ):
            b1_table[(r0_tok, arm_name)] = _run_1p1d_decode_cancel(
                f"tok{r0_tok}_{arm_name}",
                r0_max_tokens=r0_tok,
                cancel_at_ps=t_c,
            )

    b14_early = _run_1p1d_decode_cancel(
        "b14_205ms", r0_max_tokens=4, cancel_at_ps=205_000_000
    )
    b14_late = _run_1p1d_decode_cancel(
        "b14_260ms", r0_max_tokens=4, cancel_at_ps=260_000_000
    )
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    e2_c = b1_table[(4, "step0")]
    e2_u = b1_table[(4, "uncancelled")]
    assert e2_c["r0_cancelled"] is not None
    e2_obs = {
        "cancel_requested_at_ps": 220_000_000,
        "cancelled_makespan_ps": e2_c["makespan_ps"],
        "cancelled_r0_cache_released_at_ps": (
            e2_c["r0_cancelled"].resolution.cache_released_at_ps
        ),
        "cancelled_r0_emitted_decode_tokens": len(
            e2_c["r0_cancelled"].emitted_decode_token_ids
        ),
        "cancelled_r1_decode_eligible_at_ps": e2_c["r1_decode_eligible_at_ps"],
        "cancelled_r1_ttft_ps": e2_c["r1_ttft_ps"],
        "early_cache_releases": e2_c["early_cache_releases"],
        "makespan_reduction_ps": e2_u["makespan_ps"] - e2_c["makespan_ps"],
        "r1_ttft_reduction_ps": e2_u["r1_ttft_ps"] - e2_c["r1_ttft_ps"],
        "uncancelled_makespan_ps": e2_u["makespan_ps"],
        "uncancelled_r1_ttft_ps": e2_u["r1_ttft_ps"],
    }
    e2_pass = e2_obs == e2_exp

    b1_1_ok = (
        b1_table[(4, "step0")]["r1_ttft_ps"]
        < b1_table[(4, "step1")]["r1_ttft_ps"]
        < b1_table[(4, "step2")]["r1_ttft_ps"]
        < b1_table[(4, "uncancelled")]["r1_ttft_ps"]
        and b1_table[(4, "step0")]["makespan_ps"]
        < b1_table[(4, "step1")]["makespan_ps"]
        < b1_table[(4, "step2")]["makespan_ps"]
        < b1_table[(4, "uncancelled")]["makespan_ps"]
    )
    b1_2_ok = (
        b1_table[(6, "step0")]["r1_ttft_ps"]
        < b1_table[(6, "step1")]["r1_ttft_ps"]
        < b1_table[(6, "step2")]["r1_ttft_ps"]
        < b1_table[(6, "uncancelled")]["r1_ttft_ps"]
        and b1_table[(6, "step0")]["makespan_ps"]
        < b1_table[(6, "step1")]["makespan_ps"]
        < b1_table[(6, "step2")]["makespan_ps"]
        < b1_table[(6, "uncancelled")]["makespan_ps"]
    )
    b1_3_ok = (
        b1_table[(6, "uncancelled")]["r1_ttft_ps"]
        - b1_table[(6, "step0")]["r1_ttft_ps"]
    ) > (
        b1_table[(4, "uncancelled")]["r1_ttft_ps"]
        - b1_table[(4, "step0")]["r1_ttft_ps"]
    )
    b1_4_ok = (
        b14_early["r0_cancelled"] is not None
        and b14_late["r0_cancelled"] is not None
        and b14_early["r0_cancelled"].resolution.resolved_at_ps == 273_376_000
        and b14_late["r0_cancelled"].resolution.resolved_at_ps == 273_376_000
        and b14_early["r0_cancelled"].resolution.cache_released_at_ps
        == 273_376_000
        and b14_late["r0_cancelled"].resolution.cache_released_at_ps
        == 273_376_000
        and b14_early["makespan_ps"] == b14_late["makespan_ps"]
    )

    # --- E3: Duplicate cancellation and same-time due race exact-once ---
    e3_exp = frozen["exact_oracles"][
        "E3_race_duplicate_and_late_cancellation_exact_once"
    ]
    cfg_e3_base = VllmPdSessionConfig(
        model=nat_env["checkpoint"],
        model_revision=nat_env["checkpoint_revision"],
        workdir=output_dir / "work/e3_dup",
        dims=granite,
        handoff_geometry=geom,
        handoff_policy=DeclaredKvHandoffPolicy(100_000_000),
        prefill_engines=1,
        decode_engines=1,
        tensor_parallel_size=8,
        max_model_len=64,
        num_gpu_blocks_override=64,
        max_num_seqs=1,
        engine_timing="independent",
        composition=IndependentCompositionPolicy(
            allow_pending_cancellation=True,
            allow_request_metric_reducer=True,
        ),
        enable_request_metric_reducer=True,
    )
    with VllmDisaggregatedSession(
        cfg_e3_base, completion_observer=_obs_guard
    ) as s_dup:
        act_dup = s_dup.start_requests((VllmPdRequest("r0", p8, 4, 0),))
        act_dup.advance_to(220_000_000)
        s_dup.cancel_requests(["r0"])
        act_dup.advance_to(250_000_000)
        s_dup.cancel_requests(["r0"])
        act_dup.finish()
        assert s_dup.engine_runtime is not None
        s_dup.engine_runtime.advance_to(300_000_000)
        dup_final = s_dup.cancel_requests(["r0"])[0]
        assert s_dup.cancellation_authority is not None
        dup_term_count = s_dup.cancellation_authority.terminal_resolution_count(
            request_id="r0"
        )
        _verify_session_teardown_clean(s_dup)

    with VllmDisaggregatedSession(
        replace(cfg_e3_base, workdir=output_dir / "work/e3_race1"),
        completion_observer=_obs_guard,
    ) as s_race1:
        act_r1 = s_race1.start_requests((VllmPdRequest("r0", p8, 1, 0),))
        act_r1.advance_to(273_376_000, retire_due_at_target=False)
        s_race1.cancel_requests(["r0"])
        out_r1 = act_r1.finish()
        assert s_race1.cancellation_authority is not None
        res_r1 = s_race1.cancellation_authority.resolution_for(
            "simllm-decode-0", "r0"
        )
        dec_completed_evs_r1 = [
            ev
            for ev in s_race1.engine_runtime.events
            if ev.execution_id == "engine-service:simllm-decode-0"
            and ev.phase is EventPhase.COMPLETED
        ]
        dup_comp_r1 = len(dec_completed_evs_r1) - len(
            {ev.operation_id for ev in dec_completed_evs_r1}
        )
        _verify_session_teardown_clean(s_race1)

    with VllmDisaggregatedSession(
        replace(cfg_e3_base, workdir=output_dir / "work/e3_race4"),
        completion_observer=_obs_guard,
    ) as s_race4:
        act_r4 = s_race4.start_requests((VllmPdRequest("r0", p8, 4, 0),))
        act_r4.advance_to(273_376_000, retire_due_at_target=False)
        s_race4.cancel_requests(["r0"])
        out_r4 = act_r4.finish()
        assert s_race4.cancellation_authority is not None
        res_r4 = s_race4.cancellation_authority.resolution_for(
            "simllm-decode-0", "r0"
        )
        sched_dec_steps_r4 = sum(
            1
            for rec in s_race4.decode_engines[0].executor.step_records
            if rec.scheduled
        )
        _verify_session_teardown_clean(s_race4)

    assert dup_final is not None
    assert res_r1 is not None and res_r4 is not None
    assert late_res is not None
    e3_obs = {
        "due_race_1tok_duplicate_completions": dup_comp_r1,
        "due_race_1tok_emitted_tokens": len(
            out_r1.completed_requests[0].decode_token_ids
        ),
        "due_race_1tok_outcome": res_r1.outcome,
        "due_race_4tok_cache_released_at_ps": res_r4.cache_released_at_ps,
        "due_race_4tok_decode_steps_executed": sched_dec_steps_r4,
        "due_race_4tok_emitted_tokens": len(
            out_r4.cancelled_requests[0].emitted_decode_token_ids
        ),
        "due_race_4tok_outcome": res_r4.outcome,
        "duplicate_cancel_ignored_count": dup_final.duplicate_ignored_count,
        "duplicate_cancel_resolved_at_ps": dup_final.resolved_at_ps,
        "duplicate_cancel_terminal_resolutions": dup_term_count,
        "late_cancel_emitted_tokens": len(
            res_e1_opt.requests[0].decode_token_ids
        ),
        "late_cancel_outcome": late_res.outcome,
        "late_cancel_state_mutations": late_mutations,
    }
    e3_pass = e3_obs == e3_exp
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    # --- E4 + B3.1: Co-batched multi-sequence selective cancellation ---
    e4_exp = frozen["exact_oracles"][
        "E4_cobatched_multiseq_selective_cancellation"
    ]

    def _run_cobatched_cancel(
        label: str,
        *,
        max_num_seqs: int,
        req_count: int,
        cancel_ids: tuple[str, ...],
        cancel_at_ps: int | None,
    ) -> dict[str, Any]:
        cfg = VllmPdSessionConfig(
            model=nat_env["checkpoint"],
            model_revision=nat_env["checkpoint_revision"],
            workdir=output_dir / f"work/ms_{label}",
            dims=granite,
            handoff_geometry=geom,
            handoff_policy=DeclaredKvHandoffPolicy(100_000_000),
            prefill_engines=1,
            decode_engines=1,
            tensor_parallel_size=8,
            max_model_len=64,
            num_gpu_blocks_override=64,
            max_num_seqs=max_num_seqs,
            engine_timing="independent",
            composition=IndependentCompositionPolicy(
                allow_multi_sequence=True,
                allow_pending_cancellation=True,
                allow_request_metric_reducer=True,
            ),
            enable_request_metric_reducer=True,
        )
        reqs = tuple(VllmPdRequest(f"r{i}", p8, 4, 0) for i in range(req_count))
        early_rel = 0
        with VllmDisaggregatedSession(
            cfg, completion_observer=_obs_guard
        ) as sess:
            act = sess.start_requests(reqs)
            if cancel_at_ps is not None and cancel_ids:
                act.advance_to(cancel_at_ps)
                dec_eng = sess.decode_engines[0]
                alloc_before = _nonnull_allocated_blocks(dec_eng)
                sess.cancel_requests(cancel_ids)
                alloc_after = _nonnull_allocated_blocks(dec_eng)
                if len(alloc_before) < req_count or alloc_after != alloc_before:
                    early_rel += 1
                    guard_tracker["early_cache_releases"] += 1
            out = act.finish()
            dec_step_latencies = [
                res.step_latency_ps
                for res in sess.decode_engines[0].executor.step_results
                if res.step_latency_ps > 0
            ]
            _verify_session_teardown_clean(sess)
        for comp in out.completed_requests:
            if not _check_timeline_conservation(comp.timeline):
                guard_tracker["timeline_conservation_ok"] = False
        return {
            "outcome": out,
            "early_cache_releases": early_rel,
            "decode_step_latencies": dec_step_latencies,
        }

    e4_c = _run_cobatched_cancel(
        "e4_canc",
        max_num_seqs=2,
        req_count=2,
        cancel_ids=("r0",),
        cancel_at_ps=250_000_000,
    )
    e4_u = _run_cobatched_cancel(
        "e4_uncanc",
        max_num_seqs=2,
        req_count=2,
        cancel_ids=(),
        cancel_at_ps=None,
    )
    r0_e4 = e4_c["outcome"].cancelled_requests[0]
    r1_e4 = e4_c["outcome"].completed_requests[0]
    r1_e4_u = next(
        r
        for r in e4_u["outcome"].completed_requests
        if r.timeline.request_id == "r1"
    )
    e4_obs = {
        "cancel_requested_at_ps": 250_000_000,
        "cancelled_makespan_ps": e4_c["outcome"].completed_at_ps,
        "early_cache_releases": e4_c["early_cache_releases"],
        "makespan_reduction_ps": (
            e4_u["outcome"].completed_at_ps - e4_c["outcome"].completed_at_ps
        ),
        "r0_cache_released_at_ps": r0_e4.resolution.cache_released_at_ps,
        "r0_emitted_decode_tokens": len(r0_e4.emitted_decode_token_ids),
        "r1_surviving_tpot_ps": int(r1_e4.timeline.tpot_ps),
        "r1_ttft_ps": r1_e4.timeline.ttft_ps,
        "uncancelled_makespan_ps": e4_u["outcome"].completed_at_ps,
        "uncancelled_r1_tpot_ps": int(r1_e4_u.timeline.tpot_ps),
    }
    e4_pass = e4_obs == e4_exp

    # B3.1: max_num_seqs=4, 4 co-batched requests r0..r3; cancel {3, 2, 0} mid-Decode-Step-0.
    # Prefill 4x8=32 tokens (153,960,000 ps) + 100,000,000 handoff = 253,960,000 ps;
    # Decode Step 0 (4 tokens = 85,392,000 ps) -> [253,960,000, 339,352,000), midpoint 290,000,000 ps.
    b31_c3 = _run_cobatched_cancel(
        "b31_c3",
        max_num_seqs=4,
        req_count=4,
        cancel_ids=("r0", "r1", "r2"),
        cancel_at_ps=290_000_000,
    )
    b31_c2 = _run_cobatched_cancel(
        "b31_c2",
        max_num_seqs=4,
        req_count=4,
        cancel_ids=("r0", "r1"),
        cancel_at_ps=290_000_000,
    )
    b31_c0 = _run_cobatched_cancel(
        "b31_c0",
        max_num_seqs=4,
        req_count=4,
        cancel_ids=(),
        cancel_at_ps=None,
    )
    b3_1_ok = (
        b31_c3["decode_step_latencies"][1] == 77_952_000
        and b31_c2["decode_step_latencies"][1] == 80_664_000
        and b31_c0["decode_step_latencies"][1] == 85_392_000
        and b31_c3["decode_step_latencies"][1]
        < b31_c2["decode_step_latencies"][1]
        < b31_c0["decode_step_latencies"][1]
    )
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    # --- B2: In-flight packetized KV handoff + producer retention cancellation ---
    def _run_b2_handoff_cancel(
        label: str,
        *,
        prompt_len: int,
        rate_bps: int,
        cancel_inflight: bool,
    ) -> dict[str, Any]:
        dep = disaggregated_manifests(
            prefill_nodes=1,
            decode_nodes=1,
            gpus_per_node=8,
            render_physical_topology=False,
        )
        enodes = {
            "simllm-prefill-0": "prefill-node-0",
            "simllm-decode-0": "decode-node-0",
        }
        handoff = SharedKvHandoffRuntime(
            _flow_cfg(
                frozen, 16, rate_bps, budget_ps=2_000_000_000
            ),
            (str(rnic_bin), "--flow-session"),
            session_id=f"b2-{label}",
            deployment=dep,
            engine_nodes=enodes,
            pcie_submission_ps=int(frozen["backend"]["pcie_submission_ps"]),
        )
        cfg = VllmPdSessionConfig(
            model=nat_env["checkpoint"],
            model_revision=nat_env["checkpoint_revision"],
            workdir=output_dir / f"work/b2_{label}",
            dims=granite,
            handoff_geometry=geom,
            handoff_policy=handoff,
            prefill_engines=1,
            decode_engines=1,
            tensor_parallel_size=8,
            max_model_len=32,
            prefill_num_gpu_blocks_override=2,
            num_gpu_blocks_override=64,
            max_num_seqs=1,
            engine_timing="independent",
            composition=IndependentCompositionPolicy(
                retain_producer_kv_blocks=True,
                allow_pending_cancellation=True,
            ),
        )
        ptoks = p8 if prompt_len == 8 else p16
        cp_expected = 95_424_000 if prompt_len == 8 else 114_936_000
        reqs = (
            VllmPdRequest("r0", ptoks, 3, 0),
            VllmPdRequest("r1", ptoks, 2, 0),
        )
        early_dma_rel = 0
        with VllmDisaggregatedSession(
            cfg, completion_observer=_obs_guard
        ) as sess:
            act = sess.start_requests(reqs)
            if cancel_inflight:
                # Advance 15,000,000 ps into (C_p, C_join) where packetized KV transfer is active.
                t_mid = cp_expected + 15_000_000
                act.advance_to(t_mid)
                pref_eng = sess.prefill_engines[0]
                ref_b, free_b = _block_ref_and_in_free_queue(pref_eng, 1)
                sess.cancel_requests(["r0"])
                ref_a, free_a = _block_ref_and_in_free_queue(pref_eng, 1)
                if ref_b != 1 or free_b or ref_a != 1 or free_a:
                    early_dma_rel += 1
                    guard_tracker["early_cache_releases"] += 1
            out = act.finish()
            leases = list(
                sess._producer_retentions["simllm-prefill-0"].history
            )
            dec_steps_r0 = sum(
                1
                for batch in out.decode_batches
                if "r0" in batch
            )
            _verify_session_teardown_clean(sess)
        for comp in out.completed_requests:
            if not _check_timeline_conservation(comp.timeline):
                guard_tracker["timeline_conservation_ok"] = False
        r1_res = next(
            r
            for r in out.completed_requests
            if r.timeline.request_id == "r1"
        )
        r0_lease = next(
            ls for ls in leases if ls.session_request_id == "r0"
        )
        return {
            "outcome": out,
            "r0_lease": r0_lease,
            "r0_decode_steps": dec_steps_r0,
            "r1_prefill_eligible_at_ps": r1_res.timeline.prefill_eligible_at_ps,
            "r1_completed_at_ps": r1_res.timeline.decode_token_completed_at_ps[-1],
            "makespan_ps": out.completed_at_ps,
            "early_dma_releases": early_dma_rel,
        }

    b2_8_400 = _run_b2_handoff_cancel(
        "8_400g", prompt_len=8, rate_bps=400_000_000_000, cancel_inflight=True
    )
    b2_8_200 = _run_b2_handoff_cancel(
        "8_200g", prompt_len=8, rate_bps=200_000_000_000, cancel_inflight=True
    )
    b2_16_200 = _run_b2_handoff_cancel(
        "16_200g",
        prompt_len=16,
        rate_bps=200_000_000_000,
        cancel_inflight=True,
    )
    b2_16_200_unc = _run_b2_handoff_cancel(
        "16_200g_unc",
        prompt_len=16,
        rate_bps=200_000_000_000,
        cancel_inflight=False,
    )
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    c_join_8_400 = b2_8_400["r0_lease"].handoff_completed_at_ps
    c_join_8_200 = b2_8_200["r0_lease"].handoff_completed_at_ps
    c_join_16_200 = b2_16_200["r0_lease"].handoff_completed_at_ps
    b2_1_ok = (
        b2_8_400["early_dma_releases"] == 0
        and b2_8_400["r0_lease"].released_at_ps == c_join_8_400
        and b2_8_400["r0_decode_steps"] == 0
        and b2_8_400["r1_prefill_eligible_at_ps"] == c_join_8_400
    )
    b2_2_ok = (
        c_join_8_200 is not None
        and c_join_8_400 is not None
        and c_join_8_200 > c_join_8_400
        and (
            b2_8_200["r0_lease"].released_at_ps
            - b2_8_200["r0_lease"].retained_at_ps
        )
        > (
            b2_8_400["r0_lease"].released_at_ps
            - b2_8_400["r0_lease"].retained_at_ps
        )
    )
    b2_3_ok = (
        c_join_16_200 is not None
        and c_join_8_200 is not None
        and (
            b2_16_200["r0_lease"].released_at_ps
            - b2_16_200["r0_lease"].retained_at_ps
        )
        > (
            b2_8_200["r0_lease"].released_at_ps
            - b2_8_200["r0_lease"].retained_at_ps
        )
        and b2_16_200["r0_decode_steps"] == 0
        and b2_16_200["makespan_ps"] < b2_16_200_unc["makespan_ps"]
    )

    # --- E5 + B3.2 + B3.3: Deferred prefix-cache reset at due boundary ---
    e5_exp = frozen["exact_oracles"]["E5_deferred_cache_reset_at_due_boundary"]

    def _drive_bridge_until_idle(
        rt: EngineStepRuntime, bridge: NativeEngineCompletion
    ) -> list[Any]:
        emitted: list[Any] = []
        while bridge.has_work or rt.has_pending_work:
            rt.complete_due()
            if not bridge.has_work and not rt.has_pending_work:
                break
            if bridge.pending is None and bridge.has_work:
                bridge.submit(lambda outs, _rec: emitted.extend(outs))
            due = rt.next_completion_ps
            if due == rt.clock.now_ps:
                continue
            if due is not None:
                rt.advance_to(due)
        return emitted

    def _run_prefix_reset_case(
        label: str,
        *,
        do_reset: bool,
        prompt_tokens: tuple[int, ...] = p16,
    ) -> dict[str, Any]:
        clk = VirtualClock()
        comp = IndependentCompositionPolicy(
            allow_multi_sequence=True,
            allow_pending_cancellation=True,
        )
        rt = EngineStepRuntime(clk, composition=comp)
        eng = _build_single_vllm_engine(
            engine_id=f"e5-{label}",
            model=nat_env["checkpoint"],
            revision=nat_env["checkpoint_revision"],
            workdir=output_dir / f"work/e5_{label}",
            dims=granite,
            clock=clk,
            tp_size=8,
            max_model_len=64,
            num_gpu_blocks=64,
            max_num_seqs=1,
            enable_prefix_caching=True,
        )
        sp1 = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            min_tokens=1,
            ignore_eos=True,
            detokenize=False,
        )
        early_rel = 0
        try:
            bridge = NativeEngineCompletion(
                eng, rt, observer=_obs_guard, composition=comp
            )
            # Step 0: r0 populates prefix-cached 16-token block(s).
            eng.llm.llm_engine.add_request(
                "r0", list(prompt_tokens), sp1, arrival_time=0.0
            )
            _drive_bridge_until_idle(rt, bridge)
            t_after_r0 = clk.now_ps
            if len(prompt_tokens) == 16:
                assert t_after_r0 == 114_936_000

            # Step 1: r1 (distinct 16 tokens) runs while reset is staged mid-step.
            eng.llm.llm_engine.add_request(
                "r1",
                list(p16_alt),
                sp1,
                arrival_time=clk.now_ps / 1_000_000_000_000,
            )
            rcpt1 = bridge.submit(lambda _o, _r: None)
            reset_at_ps = (
                150_000_000
                if len(prompt_tokens) == 16
                else t_after_r0 + 35_064_000
            )
            rt.advance_to(reset_at_ps)
            if do_reset:
                alloc_b = _nonnull_allocated_blocks(eng)
                eng.llm.llm_engine.reset_prefix_cache()
                alloc_a = _nonnull_allocated_blocks(eng)
                if not alloc_b or alloc_a != alloc_b:
                    early_rel += 1
                    guard_tracker["early_cache_releases"] += 1
            assert rcpt1.completed_at_ps is not None
            rt.advance_to(rcpt1.completed_at_ps)
            rt.complete_due()
            _drive_bridge_until_idle(rt, bridge)

            # r2 (matching prompt_tokens) tests whether prefix cache was reset at t_due.
            rec_idx_before_r2 = len(eng.executor.step_records)
            res_idx_before_r2 = len(eng.executor.step_results)
            eng.llm.llm_engine.add_request(
                "r2",
                list(prompt_tokens),
                sp1,
                arrival_time=clk.now_ps / 1_000_000_000_000,
            )
            _drive_bridge_until_idle(rt, bridge)
            r2_records = [
                r
                for r in eng.executor.step_records[rec_idx_before_r2:]
                if r.scheduled
            ]
            r2_results = [
                r
                for r in eng.executor.step_results[res_idx_before_r2:]
                if r.step_latency_ps > 0
            ]
            assert rt.cancellation_authority is not None
            resets = rt.cancellation_authority.reset_resolutions
            if _nonnull_allocated_blocks(eng):
                guard_tracker["teardown_block_leaks"] += 1
            bridge.close()
            rt.close()
        finally:
            _shutdown_single_engines(eng)
        return {
            "early_cache_releases": early_rel,
            "r2_scheduled_tokens": r2_records[0].total_new_tokens,
            "r2_step_latency_ps": r2_results[0].step_latency_ps,
            "reset_resolutions": resets,
        }

    e5_res = _run_prefix_reset_case("reset", do_reset=True, prompt_tokens=p16)
    b32_reset = _run_prefix_reset_case(
        "b32_reset", do_reset=True, prompt_tokens=p32
    )
    b32_hit = _run_prefix_reset_case(
        "no_reset_hit", do_reset=False, prompt_tokens=p32
    )
    rr0 = e5_res["reset_resolutions"][0]
    e5_obs = {
        "early_cache_releases": e5_res["early_cache_releases"],
        "post_reset_r2_scheduled_tokens": e5_res["r2_scheduled_tokens"],
        "post_reset_r2_step_latency_ps": e5_res["r2_step_latency_ps"],
        "reset_requested_at_ps": rr0.requested_at_ps,
        "reset_resolved_at_ps": rr0.resolved_at_ps,
        "reset_succeeded": rr0.succeeded,
    }
    e5_pass = e5_obs == e5_exp
    b3_2_ok = (
        b32_reset["r2_scheduled_tokens"] > b32_hit["r2_scheduled_tokens"]
        and b32_reset["r2_step_latency_ps"] > b32_hit["r2_step_latency_ps"]
    )

    # B3.3: reset_prefix_cache(reset_running_requests=True) mid-step preempts at t_due and recomputes.
    def _run_reset_running_case(
        label: str, *, reset_running: bool
    ) -> tuple[int, int]:
        clk = VirtualClock()
        comp = IndependentCompositionPolicy(
            allow_multi_sequence=True,
            allow_pending_cancellation=True,
        )
        rt = EngineStepRuntime(clk, composition=comp)
        eng = _build_single_vllm_engine(
            engine_id=f"b33-{label}",
            model=nat_env["checkpoint"],
            revision=nat_env["checkpoint_revision"],
            workdir=output_dir / f"work/b33_{label}",
            dims=granite,
            clock=clk,
            tp_size=8,
            max_model_len=64,
            num_gpu_blocks=64,
            max_num_seqs=1,
            enable_prefix_caching=True,
        )
        sp4 = SamplingParams(
            temperature=0.0,
            max_tokens=4,
            min_tokens=4,
            ignore_eos=True,
            detokenize=False,
        )
        early_rel = 0
        try:
            bridge = NativeEngineCompletion(
                eng, rt, observer=_obs_guard, composition=comp
            )
            eng.llm.llm_engine.add_request(
                "rlong", list(p16), sp4, arrival_time=0.0
            )
            # Step 0 prefill -> 114,936,000 ps.
            rcpt0 = bridge.submit(lambda _o, _r: None)
            assert rcpt0.completed_at_ps is not None
            rt.advance_to(rcpt0.completed_at_ps)
            rt.complete_due()
            # Step 1 decode [114,936,000, 192,888,000) -> stage reset_running_requests=True at 150ms.
            rcpt1 = bridge.submit(lambda _o, _r: None)
            rt.advance_to(150_000_000)
            if reset_running:
                alloc_b = _nonnull_allocated_blocks(eng)
                running_b = len(
                    eng.llm.llm_engine.engine_core.engine_core.scheduler.running
                )
                eng.llm.llm_engine.reset_prefix_cache(
                    reset_running_requests=True
                )
                alloc_a = _nonnull_allocated_blocks(eng)
                running_a = len(
                    eng.llm.llm_engine.engine_core.engine_core.scheduler.running
                )
                if (
                    not alloc_b
                    or alloc_a != alloc_b
                    or running_b != 1
                    or running_a != 1
                ):
                    early_rel += 1
                    guard_tracker["early_cache_releases"] += 1
            assert rcpt1.completed_at_ps is not None
            rt.advance_to(rcpt1.completed_at_ps)
            rt.complete_due()
            _drive_bridge_until_idle(rt, bridge)
            finish_ps = clk.now_ps
            if _nonnull_allocated_blocks(eng):
                guard_tracker["teardown_block_leaks"] += 1
            bridge.close()
            rt.close()
        finally:
            _shutdown_single_engines(eng)
        return finish_ps, early_rel

    t_reset_running, er_b33 = _run_reset_running_case(
        "reset_running", reset_running=True
    )
    t_no_reset_running, _ = _run_reset_running_case(
        "no_reset", reset_running=False
    )
    b3_3_ok = er_b33 == 0 and t_reset_running > t_no_reset_running
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    # --- B4: Shared collective fabric dynamic cancellation and post-failure recovery ---
    dims_b4 = replace(granite, num_layers=2)

    def _run_b4_shared_fabric(
        label: str,
        *,
        active_engines: tuple[str, ...],
        cancel_e1_at_ps: int | None = None,
        fail_at_ps: int | None = None,
    ) -> dict[str, Any]:
        comp_b4 = IndependentCompositionPolicy(
            allow_shared_collective_fabric=True,
            allow_pending_cancellation=True,
            allow_request_metric_reducer=True,
        )
        endpoints = {eid: (0, 1, 2, 3) for eid in active_engines}
        offsets = {eid: idx * 100_000 for idx, eid in enumerate(active_engines)}
        fab = SharedCollectiveFabricRuntime(
            _flow_cfg(frozen, 4, 100_000_000_000, budget_ps=2_000_000_000),
            (str(rnic_bin), "--flow-session"),
            session_id=f"b4-{label}",
            engine_endpoints=endpoints,
            engine_tag_offsets=offsets,
        )
        clk = VirtualClock()
        rt = EngineStepRuntime(clk, composition=comp_b4)
        rt.register_shared_authority(fab)
        engines: dict[str, Any] = {}
        bridges: dict[str, NativeEngineCompletion] = {}
        reducers: dict[str, HtsimRequestMetricReducer] = {}
        token_times: dict[str, list[int]] = {eid: [] for eid in active_engines}
        sp2 = SamplingParams(
            temperature=0.0,
            max_tokens=2,
            min_tokens=2,
            ignore_eos=True,
            detokenize=False,
        )
        try:
            for eid in active_engines:
                red = HtsimRequestMetricReducer({})
                reducers[eid] = red
                eng = _build_single_vllm_engine(
                    engine_id=eid,
                    model=nat_env["checkpoint"],
                    revision=nat_env["checkpoint_revision"],
                    workdir=output_dir / f"work/b4_{label}",
                    dims=dims_b4,
                    clock=clk,
                    tp_size=4,
                    max_model_len=64,
                    num_gpu_blocks=64,
                    max_num_seqs=1,
                    sink_profile="rnic-nn",
                    linkspeed_bps=100_000_000_000,
                    use_shared_fabric=True,
                    reducer=red,
                )
                engines[eid] = eng
                bridges[eid] = NativeEngineCompletion(
                    eng,
                    rt,
                    observer=_obs_guard,
                    composition=comp_b4,
                    shared_fabric=fab,
                )
                if eid == "e0":
                    iid = eng.llm.llm_engine.add_request(
                        "e0-req", list(p8), sp2, arrival_time=0.0
                    )
                else:
                    eng.llm.llm_engine.engine_core.engine_core.scheduler.max_num_batched_tokens = 16
                    iid = eng.llm.llm_engine.add_request(
                        "e1-req", list(p32), sp2, arrival_time=0.0
                    )
                red.register_arrival(iid, 0)

            cancelled_done = False
            while any(b.has_work for b in bridges.values()) or rt.has_pending_work:
                rt.complete_due()
                if (
                    not any(b.has_work for b in bridges.values())
                    and not rt.has_pending_work
                ):
                    break
                for eid in active_engines:
                    b = bridges[eid]
                    if b.pending is None and b.has_work:
                        b.submit(
                            lambda outs, _rec, _e=eid: token_times[_e].extend(
                                clk.now_ps
                                for out in outs
                                if out.outputs and out.outputs[0].token_ids
                            )
                        )
                if rt.next_completion_ps == clk.now_ps:
                    continue
                ext_cands: list[int] = []
                if (
                    cancel_e1_at_ps is not None
                    and not cancelled_done
                    and cancel_e1_at_ps > clk.now_ps
                ):
                    ext_cands.append(cancel_e1_at_ps)
                if fail_at_ps is not None and fail_at_ps > clk.now_ps:
                    ext_cands.append(fail_at_ps)
                ext_dl = min(ext_cands) if ext_cands else None
                nxt = rt.progress_shared(external_deadline_ps=ext_dl)
                if nxt == clk.now_ps:
                    continue
                all_cands = list(ext_cands)
                if nxt is not None:
                    all_cands.append(nxt)
                rt.advance_to(min(all_cands))
                if fail_at_ps is not None and clk.now_ps == fail_at_ps:
                    rec_fail = rt.abort_pending_on_failure(
                        "injected shared-fabric fault"
                    )
                    for b in bridges.values():
                        b.abort_on_failure(rec_fail.reason)
                    children_after = len(_child_pids_for_self())
                    rt.close()
                    return {
                        "aborted": True,
                        "live_children_after_abort": children_after,
                        "failure_records": len(
                            rt.cancellation_authority.failure_records
                        ),
                    }
                if (
                    cancel_e1_at_ps is not None
                    and not cancelled_done
                    and clk.now_ps == cancel_e1_at_ps
                ):
                    engines["e1"].llm.llm_engine.abort_request(["e1-req"])
                    cancelled_done = True

            e0_ttft = token_times["e0"][0]
            e0_tpot = token_times["e0"][1] - token_times["e0"][0]
            for eng in engines.values():
                if _nonnull_allocated_blocks(eng):
                    guard_tracker["teardown_block_leaks"] += 1
            for b in bridges.values():
                b.close()
            rt.close()
            return {
                "aborted": False,
                "e0_ttft_ps": e0_ttft,
                "e0_tpot_ps": e0_tpot,
                "makespan_ps": clk.now_ps,
            }
        finally:
            _shutdown_single_engines(*engines.values())

    b4_iso_pre = _run_b4_shared_fabric("iso_pre", active_engines=("e0",))
    b4_cont_pre = _run_b4_shared_fabric(
        "cont_pre", active_engines=("e1", "e0")
    )
    b4_canc_e1 = _run_b4_shared_fabric(
        "canc_e1",
        active_engines=("e1", "e0"),
        cancel_e1_at_ps=10_000_000,
    )
    b4_fail = _run_b4_shared_fabric(
        "fail_mid",
        active_engines=("e1", "e0"),
        fail_at_ps=10_000_000,
    )
    b4_iso_post = _run_b4_shared_fabric("iso_post", active_engines=("e0",))
    b4_cont_post = _run_b4_shared_fabric(
        "cont_post", active_engines=("e1", "e0")
    )
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    b4_1_ok = b4_canc_e1["e0_tpot_ps"] < b4_cont_pre["e0_tpot_ps"]
    b4_2_ok = (
        b4_fail["aborted"]
        and b4_fail["live_children_after_abort"] == 0
        and b4_fail["failure_records"] == 1
        and b4_iso_post["e0_ttft_ps"] == b4_iso_pre["e0_ttft_ps"]
        and b4_iso_post["e0_tpot_ps"] == b4_iso_pre["e0_tpot_ps"]
        and b4_cont_post["e0_ttft_ps"] == b4_cont_pre["e0_ttft_ps"]
        and b4_cont_post["e0_tpot_ps"] == b4_cont_pre["e0_tpot_ps"]
    )

    # --- E6: Pending failure abort and fresh-session recovery ---
    e6_exp = frozen["exact_oracles"][
        "E6_pending_failure_abort_and_fresh_session_recovery"
    ]
    dep_e6 = disaggregated_manifests(
        prefill_nodes=2,
        decode_nodes=2,
        gpus_per_node=8,
        render_physical_topology=False,
    )
    enodes_e6 = {
        "simllm-prefill-0": "prefill-node-0",
        "simllm-prefill-1": "prefill-node-1",
        "simllm-decode-0": "decode-node-0",
        "simllm-decode-1": "decode-node-1",
    }
    handoff_e6 = SharedKvHandoffRuntime(
        _flow_cfg(frozen, 32, 400_000_000_000, budget_ps=2_000_000_000),
        (str(rnic_bin), "--flow-session"),
        session_id="e6-fault-handoff",
        deployment=dep_e6,
        engine_nodes=enodes_e6,
        pcie_submission_ps=int(frozen["backend"]["pcie_submission_ps"]),
    )
    peer_e6, _ = _make_switched_peer_runtime(
        engine_ranks={
            "simllm-prefill-0": tuple(range(8)),
            "simllm-prefill-1": tuple(range(8)),
            "simllm-decode-0": tuple(range(8)),
            "simllm-decode-1": tuple(range(8)),
        },
        ranks=8,
    )
    cfg_e6_fault = VllmPdSessionConfig(
        model=nat_env["checkpoint"],
        model_revision=nat_env["checkpoint_revision"],
        workdir=output_dir / "work/e6_fault",
        dims=granite,
        handoff_geometry=geom,
        handoff_policy=handoff_e6,
        prefill_engines=2,
        decode_engines=2,
        tensor_parallel_size=8,
        max_model_len=64,
        num_gpu_blocks_override=64,
        max_num_seqs=1,
        engine_timing="independent",
        composition=IndependentCompositionPolicy(
            allow_peer_packet=True,
            allow_pending_cancellation=True,
        ),
        shared_peer_packet=peer_e6,
    )
    with VllmDisaggregatedSession(
        cfg_e6_fault, completion_observer=_obs_guard
    ) as s_e6:
        act_e6 = s_e6.start_requests(reqs_e1)
        act_e6.advance_to(40_000_000)
        fail_rec_e6 = s_e6.abort_on_failure("injected fault at 40,000,000 ps")
        live_children_e6 = len(_child_pids_for_self())
        active_extents_e6 = sum(
            len(snap.live_extent_tokens) + len(snap.live_attempt_tokens)
            for dom_sess in peer_e6.domain_sessions
            for _, snap in dom_sess.port_snapshots(final=True)
        )
        restored_clean_e6 = all(
            not b._restorations
            and b.core.step_fn == b.core.step
            and "abort_request" not in vars(b.frontend)
            and "abort_requests" not in vars(b.core)
            for b in s_e6._completion_bridges.values()
        )
        p0_bridge = s_e6._completion_bridges["simllm-prefill-0"]
        retry_rejected_e6 = (
            _expect_raise(
                RuntimeError,
                "CORE-69",
                lambda: p0_bridge.submit(lambda _o, _r: None),
            )
            and _expect_raise(
                RuntimeError,
                "CORE-69",
                lambda: p0_bridge.core.scheduler.schedule(False),
            )
            and _expect_raise(
                RuntimeError,
                "CORE-69",
                lambda: s_e6.run_requests(
                    (VllmPdRequest("retry-r", p8, 1, 40_000_000),)
                ),
            )
        )
        assert s_e6.cancellation_authority is not None
        term_fail_records_e6 = len(
            s_e6.cancellation_authority.failure_records
        )

    # Fresh session in the same process reproduces E1 at 0 ps residual.
    cfg_e6_fresh = replace(
        cfg_e1_opt,
        workdir=output_dir / "work/e6_fresh",
    )
    with VllmDisaggregatedSession(
        cfg_e6_fresh, completion_observer=_obs_guard
    ) as s_fresh:
        res_fresh = s_fresh.run_requests(reqs_e1)
        fresh_makespan = s_fresh.clock.now_ps
        _verify_session_teardown_clean(s_fresh)
    fresh_ttft = res_fresh.requests[0].timeline.ttft_ps

    e6_obs = {
        "active_extents_after_abort": active_extents_e6,
        "failed_at_ps": fail_rec_e6.failed_at_ps,
        "fresh_session_makespan_ps": fresh_makespan,
        "fresh_session_ttft_ps": fresh_ttft,
        "live_children_after_abort": live_children_e6,
        "restored_bindings_clean": restored_clean_e6,
        "retry_on_mutated_scheduler_rejected": retry_rejected_e6,
        "terminal_failure_records": term_fail_records_e6,
    }
    e6_pass = e6_obs == e6_exp
    if not (
        retry_rejected_e6
        and restored_clean_e6
        and live_children_e6 == 0
        and active_extents_e6 == 0
    ):
        guard_tracker["no_retry_mutated_ok"] = False
        guard_tracker["clean_teardown_ok"] = False
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    # --- Refusal controls (R1-R10) ---
    refusal_results: dict[str, bool] = {}

    def _with_single_bridge(
        label: str,
        composition: IndependentCompositionPolicy | None,
        body: Any,
    ) -> bool:
        clk = VirtualClock()
        rt = EngineStepRuntime(clk, composition=composition)
        eng = _build_single_vllm_engine(
            engine_id=f"ref-{label}",
            model=nat_env["checkpoint"],
            revision=nat_env["checkpoint_revision"],
            workdir=output_dir / f"work/ref_{label}",
            dims=granite,
            clock=clk,
            tp_size=8,
            max_model_len=64,
            num_gpu_blocks=64,
            max_num_seqs=1,
        )
        sp2 = SamplingParams(
            temperature=0.0,
            max_tokens=2,
            min_tokens=2,
            ignore_eos=True,
            detokenize=False,
        )
        try:
            bridge = NativeEngineCompletion(
                eng, rt, composition=composition
            )
            eng.llm.llm_engine.add_request(
                "r0", list(p8), sp2, arrival_time=0.0
            )
            return bool(body(clk, rt, eng, bridge))
        finally:
            try:
                bridge._restore()
            except BaseException:  # noqa: BLE001, S110
                pass
            _shutdown_single_engines(eng)

    # R1: default composition=None rejects pending abort and reset with CORE-69 before mutation.
    def _check_r1(_clk: Any, _rt: Any, eng: Any, bridge: Any) -> bool:
        bridge.submit(lambda _o, _r: None)
        snap = native_engine_state(eng.llm.llm_engine)
        ok_abort = _expect_raise(
            RuntimeError,
            "CORE-69",
            lambda: eng.llm.llm_engine.abort_request(["r0"]),
        )
        return ok_abort and native_engine_state(eng.llm.llm_engine) == snap

    def _check_r1_reset(_clk: Any, _rt: Any, eng: Any, bridge: Any) -> bool:
        bridge.submit(lambda _o, _r: None)
        snap = native_engine_state(eng.llm.llm_engine)
        ok_rst = _expect_raise(
            RuntimeError,
            "CORE-69",
            lambda: eng.llm.llm_engine.reset_prefix_cache(),
        )
        return ok_rst and native_engine_state(eng.llm.llm_engine) == snap

    refusal_results[
        "R1_default_composition_none_rejects_pending_abort_and_reset_core69"
    ] = _with_single_bridge("r1a", None, _check_r1) and _with_single_bridge(
        "r1b", None, _check_r1_reset
    )

    # R2: composition with allow_pending_cancellation=False rejects pending ops with CORE-69.
    comp_off = IndependentCompositionPolicy(allow_pending_cancellation=False)
    refusal_results[
        "R2_composition_without_cancellation_opt_in_rejects_pending_ops_core69"
    ] = _with_single_bridge(
        "r2a", comp_off, _check_r1
    ) and _with_single_bridge("r2b", comp_off, _check_r1_reset)

    # R3: pending close without explicit failure abort rejects with CORE-69.
    comp_on = IndependentCompositionPolicy(allow_pending_cancellation=True)

    def _check_r3a(_clk: Any, rt: Any, _eng: Any, bridge: Any) -> bool:
        bridge.submit(lambda _o, _r: None)
        return _expect_raise(RuntimeError, "CORE-69", rt.close)

    def _check_r3b(_clk: Any, _rt: Any, _eng: Any, bridge: Any) -> bool:
        bridge.submit(lambda _o, _r: None)
        return _expect_raise(RuntimeError, "CORE-69", bridge.close)

    refusal_results[
        "R3_pending_close_without_explicit_abort_rejects_core69"
    ] = _with_single_bridge(
        "r3a", comp_on, _check_r3a
    ) and _with_single_bridge("r3b", comp_on, _check_r3b)

    # R4 & R5 & R8: retry on failed mutated scheduler rejects (R4); clock advance/complete after fault rejects (R5); duplicate failure abort idempotent (R8).
    def _check_r4_r5_r8(
        _clk: Any, rt: Any, eng: Any, bridge: Any
    ) -> tuple[bool, bool, bool]:
        rcpt = bridge.submit(lambda _o, _r: None)
        rt.advance_to(10_000_000)
        rec1 = bridge.abort_on_failure("r4-r5-r8 fault")
        rec2 = bridge.abort_on_failure("duplicate abort ignored")
        assert rt.cancellation_authority is not None
        r8_ok = (
            rec2 is rec1
            and len(rt.cancellation_authority.failure_records) == 1
            and eng.executor.step_results == []
        )
        r4_ok = (
            _expect_raise(
                RuntimeError,
                "CORE-69",
                lambda: bridge.submit(lambda _o, _r: None),
            )
            and _expect_raise(
                RuntimeError,
                "CORE-69",
                lambda: eng.llm.llm_engine.engine_core.engine_core.scheduler.schedule(
                    False
                ),
            )
            and _expect_raise(
                RuntimeError,
                "CORE-69",
                lambda: eng.llm.llm_engine.step(),
            )
        )
        r5_ok = (
            _expect_raise(
                RuntimeError, "poisoned", lambda: rt.advance_to(20_000_000)
            )
            and _expect_raise(
                RuntimeError, "poisoned", lambda: rt.complete(rcpt)
            )
            and _expect_raise(RuntimeError, "poisoned", rt.complete_due)
        )
        rt.close()
        return r4_ok, r5_ok, r8_ok

    r458_holder: dict[str, tuple[bool, bool, bool]] = {}
    _with_single_bridge(
        "r458",
        comp_on,
        lambda c, r, e, b: (
            r458_holder.__setitem__("v", _check_r4_r5_r8(c, r, e, b)) or True
        ),
    )
    refusal_results[
        "R4_retry_on_failed_mutated_scheduler_rejects_fail_closed"
    ] = r458_holder["v"][0]
    refusal_results[
        "R5_clock_advance_or_complete_after_unrecovered_fault_rejects"
    ] = r458_holder["v"][1]
    refusal_results[
        "R8_duplicate_failure_abort_is_idempotent_without_second_record"
    ] = r458_holder["v"][2]

    # R6: unknown or blank request_id cancellation rejects cleanly without mutating in-flight step.
    def _check_r6(_clk: Any, rt: Any, eng: Any, bridge: Any) -> bool:
        rcpt = bridge.submit(lambda _o, _r: None)
        snap = native_engine_state(eng.llm.llm_engine)
        ok_blank = _expect_raise(
            ValueError,
            "CORE-69",
            lambda: eng.llm.llm_engine.abort_request([""]),
        )
        ok_ws = _expect_raise(
            ValueError,
            "CORE-69",
            lambda: eng.llm.llm_engine.abort_request(["   "]),
        )
        ok_unk = _expect_raise(
            ValueError,
            "CORE-69",
            lambda: eng.llm.llm_engine.abort_request(["nonexistent-req"]),
        )
        unchanged = native_engine_state(eng.llm.llm_engine) == snap
        assert rcpt.completed_at_ps is not None
        rt.advance_to(rcpt.completed_at_ps)
        rt.complete_due()
        return ok_blank and ok_ws and ok_unk and unchanged

    refusal_results[
        "R6_unknown_or_blank_request_id_cancellation_rejects_cleanly"
    ] = _with_single_bridge("r6", comp_on, _check_r6)

    # R7: pending sleep while step in flight rejects without cache mutation.
    def _check_r7(_clk: Any, _rt: Any, eng: Any, bridge: Any) -> bool:
        bridge.submit(lambda _o, _r: None)
        snap = native_engine_state(eng.llm.llm_engine)
        ok_slp = _expect_raise(
            RuntimeError,
            "CORE-69",
            lambda: eng.llm.llm_engine.sleep(),
        )
        return (
            ok_slp
            and native_engine_state(eng.llm.llm_engine) == snap
            and eng.executor.step_results == []
        )

    refusal_results[
        "R7_pending_sleep_while_step_in_flight_rejects_without_cache_mutation"
    ] = _with_single_bridge("r7", comp_on, _check_r7)

    # R9: foreign engine or foreign clock cancellation authority rejects.
    clk_for_a = VirtualClock()
    rt_for_a = EngineStepRuntime(clk_for_a, composition=comp_on)
    ca_for_a = rt_for_a.cancellation_authority
    assert ca_for_a is not None
    r9_dup_ca = _expect_raise(
        ValueError,
        "CORE-69",
        lambda: EngineCancellationAuthority(rt_for_a),
    )
    r9_unreg_eng = _expect_raise(
        RuntimeError,
        "CORE-69",
        lambda: ca_for_a.check_or_record_duplicate("foreign-engine", "r0"),
    )

    def _check_r9_foreign_clock(
        _clk: Any, _rt: Any, eng: Any, bridge: Any
    ) -> bool:
        bridge.close()
        return _expect_raise(
            RuntimeError,
            "CORE-69",
            lambda: NativeEngineCompletion(
                eng,
                _rt,
                composition=comp_on,
                cancellation_authority=ca_for_a,
            ),
        )

    r9_foreign_bridge = _with_single_bridge(
        "r9", comp_on, _check_r9_foreign_clock
    )
    rt_for_a.close()
    refusal_results[
        "R9_foreign_engine_or_foreign_clock_cancellation_authority_rejects"
    ] = r9_dup_ca and r9_unreg_eng and r9_foreign_bridge

    # R10: pending mutation outside cancellation authority still poisons under allow_pending_cancellation=True.
    def _check_r10(_clk: Any, rt: Any, eng: Any, bridge: Any) -> bool:
        rcpt = bridge.submit(lambda _o, _r: None)
        # Directly tamper with in-flight request state outside EngineCancellationAuthority.
        req_obj = next(
            iter(
                eng.llm.llm_engine.engine_core.engine_core.scheduler.requests.values()
            )
        )
        req_obj.num_computed_tokens += 1
        assert rcpt.completed_at_ps is not None
        poisoned = _expect_raise(
            RuntimeError,
            "changed",
            lambda: (rt.advance_to(rcpt.completed_at_ps), rt.complete_due()),
        )
        return (
            poisoned
            and rt.failure is not None
            and eng.executor.step_results == []
        )

    refusal_results[
        "R10_pending_mutation_outside_cancellation_authority_still_poisons"
    ] = _with_single_bridge("r10", comp_on, _check_r10)

    elapsed_wall = time.monotonic() - started_wall
    peak_rss = _peak_rss_bytes(sampled_max_rss)
    final_children = _child_pids_for_self()

    g4_ok = (
        guard_tracker["sole_clock_ok"]
        and guard_tracker["zero_early_pub_ok"]
        and guard_tracker["pre_due_checks"] > 0
    )
    g5_ok = (
        guard_tracker["early_cache_releases"] == 0
        and guard_tracker["teardown_block_leaks"] == 0
        and guard_tracker["timeline_conservation_ok"]
    )
    g6_ok = (
        guard_tracker["exact_once_ok"]
        and guard_tracker["duplicate_completion_events"] == 0
        and guard_tracker["duplicate_request_metrics"] == 0
    )
    g7_ok = (
        guard_tracker["no_retry_mutated_ok"]
        and guard_tracker["clean_teardown_ok"]
        and not final_children
    )
    g8_ok = (
        elapsed_wall <= float(frozen["limits"]["wall_seconds"])
        and peak_rss <= int(frozen["limits"]["max_current_rss_bytes"])
    )

    fatal_guards = {
        "G1_preregistration_lineage_and_hashes": g1_ok,
        "G2_tracked_baseline_and_default_off_preservation": g2_ok,
        "G3_live_inproc_vllm_and_pinned_rnic_identity": g3_ok,
        "G4_sole_clock_and_zero_premature_publication": g4_ok,
        "G5_zero_early_cache_release_and_zero_block_leak": g5_ok,
        "G6_exact_once_resolution_and_zero_duplicate_metrics": g6_ok,
        "G7_no_retry_on_mutated_scheduler_and_clean_teardown": g7_ok,
        "G8_host_wall_and_memory_envelope": g8_ok,
    }
    exact_oracles = {
        "E1_compatibility_baseline": e1_pass,
        "E2_inflight_decode_cancellation_and_zero_early_cache_release": e2_pass,
        "E3_race_duplicate_and_late_cancellation_exact_once": e3_pass,
        "E4_cobatched_multiseq_selective_cancellation": e4_pass,
        "E5_deferred_cache_reset_at_due_boundary": e5_pass,
        "E6_pending_failure_abort_and_fresh_session_recovery": e6_pass,
    }
    behavioral_instances = {
        "B1.1_r0_4tok_cancellation_timing_sweep": b1_1_ok,
        "B1.2_r0_6tok_cancellation_timing_sweep": b1_2_ok,
        "B1.3_longer_target_6tok_vs_4tok_saves_more_queued_ttft": b1_3_ok,
        "B1.4_same_step_distinct_cancel_timestamps_converge_at_due": b1_4_ok,
        "B2.1_inflight_handoff_cancellation_retains_producer_block_until_join": b2_1_ok,
        "B2.2_200g_vs_400g_handoff_cancellation_holds_producer_block_longer": b2_2_ok,
        "B2.3_16tok_vs_8tok_handoff_cancellation_holds_longer_and_cuts_makespan": b2_3_ok,
        "B3.1_multiseq4_selective_cancellation_3_2_0_decode_step_ladder": b3_1_ok,
        "B3.2_deferred_prefix_reset_increases_matching_prefill_work": b3_2_ok,
        "B3.3_deferred_reset_running_requests_preempts_at_due_and_recomputes": b3_3_ok,
        "B4.1_shared_fabric_e1_cancellation_reduces_e0_tpot": b4_1_ok,
        "B4.2_shared_fabric_failure_abort_and_zero_drift_recovery": b4_2_ok,
    }

    all_guards_ok = all(fatal_guards.values())
    all_oracles_ok = all(exact_oracles.values())
    all_behav_ok = all(behavioral_instances.values())
    all_refusals_ok = all(refusal_results.values())
    behav_passed = sum(1 for v in behavioral_instances.values() if v)
    verdict = (
        "VOID"
        if not all_guards_ok
        else (
            "PASS"
            if (all_oracles_ok and all_behav_ok and all_refusals_ok)
            else "FAIL"
        )
    )

    payload = {
        "schema": RESULT_SCHEMA,
        "task": "CORE-69",
        "authority": INDEPENDENT_CANCELLATION_AUTHORITY,
        "calibration_claim": False,
        "verdict": verdict,
        "provenance": {
            "freeze_commit": freeze_commit,
            "run_head_commit": head_commit,
            "expectations_json_sha256": json_sha_disk,
            "expectations_md_sha256": md_sha_disk,
            "htsim_source_commit": htsim_sub_commit,
            "htsim_rnic_sha256": rnic_sha,
            "effective_hardware_sha256": frozen["backend"][
                "effective_hardware_sha256"
            ],
            "vllm_version": vllm.__version__,
            "model_config_sha256": cfg_sha,
            "wall_seconds": round(elapsed_wall, 3),
            "peak_rss_bytes": peak_rss,
            "live_children_after_exit": final_children,
        },
        "fatal_guards": fatal_guards,
        "exact_oracles": {
            "status": exact_oracles,
            "observations": {
                "E1_compatibility_baseline": e1_obs,
                "E2_inflight_decode_cancellation_and_zero_early_cache_release": e2_obs,
                "E3_race_duplicate_and_late_cancellation_exact_once": e3_obs,
                "E4_cobatched_multiseq_selective_cancellation": e4_obs,
                "E5_deferred_cache_reset_at_due_boundary": e5_obs,
                "E6_pending_failure_abort_and_fresh_session_recovery": e6_obs,
            },
        },
        "behavioral_instances": {
            "score": (
                None
                if not all_guards_ok
                else {
                    "passed": behav_passed,
                    "total": len(behavioral_instances),
                }
            ),
            "status": behavioral_instances,
            "observations": {
                "B1_timing_and_length_sweep": {
                    f"tok{tok}_{arm}": {
                        "makespan_ps": row["makespan_ps"],
                        "r1_ttft_ps": row["r1_ttft_ps"],
                    }
                    for (tok, arm), row in sorted(b1_table.items())
                },
                "B1.4_same_step_timestamps": {
                    "cancel_205ms_resolved_at_ps": (
                        b14_early["r0_cancelled"].resolution.resolved_at_ps
                    ),
                    "cancel_260ms_resolved_at_ps": (
                        b14_late["r0_cancelled"].resolution.resolved_at_ps
                    ),
                },
                "B2_handoff_retention_cancellation": {
                    "8_400g_c_join_ps": c_join_8_400,
                    "8_200g_c_join_ps": c_join_8_200,
                    "16_200g_c_join_ps": c_join_16_200,
                    "16_200g_cancelled_makespan_ps": b2_16_200["makespan_ps"],
                    "16_200g_uncancelled_makespan_ps": b2_16_200_unc[
                        "makespan_ps"
                    ],
                },
                "B3_multiseq_and_cache_reset": {
                    "multiseq4_step1_cancel3_ps": b31_c3[
                        "decode_step_latencies"
                    ][1],
                    "multiseq4_step1_cancel2_ps": b31_c2[
                        "decode_step_latencies"
                    ][1],
                    "multiseq4_step1_cancel0_ps": b31_c0[
                        "decode_step_latencies"
                    ][1],
                    "prefix_reset_r2_step_ps": b32_reset["r2_step_latency_ps"],
                    "prefix_hit_r2_step_ps": b32_hit["r2_step_latency_ps"],
                    "reset_running_finish_ps": t_reset_running,
                    "no_reset_running_finish_ps": t_no_reset_running,
                },
                "B4_shared_fabric_cancellation_and_recovery": {
                    "isolated_pre": b4_iso_pre,
                    "contended_pre": b4_cont_pre,
                    "e1_cancelled": b4_canc_e1,
                    "failure_abort": b4_fail,
                    "isolated_post": b4_iso_post,
                    "contended_post": b4_cont_post,
                },
            },
        },
        "refusal_controls": {
            "passed": sum(1 for v in refusal_results.values() if v),
            "total": len(refusal_results),
            "status": refusal_results,
        },
        "guard_diagnostics": guard_tracker,
    }
    shutil.rmtree(output_dir / "work", ignore_errors=True)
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
            "behavioral_score": payload["behavioral_instances"]["score"],
            "refusal_controls_passed": payload["refusal_controls"]["passed"],
            "refusal_controls_total": payload["refusal_controls"]["total"],
            "wall_seconds": payload["provenance"]["wall_seconds"],
            "peak_rss_bytes": peak_rss,
        },
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh directory outside tracked study files for scored outputs.",
    )
    parser.add_argument(
        "--htsim-rnic",
        type=str,
        default=None,
        help="Path to pinned htsim_rnic binary supporting --flow-session.",
    )
    args = parser.parse_args(argv)
    rnic_bin = _find_htsim_rnic(args.htsim_rnic)
    result = run_campaign(args.output_dir.resolve(), rnic_bin)
    print(json.dumps(result["verdict"]))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
