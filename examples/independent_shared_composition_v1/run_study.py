"""Execute and score the pre-registered CORE-70 independent shared composition study.

All fatal guards (G1-G8), exact closed-form oracles (E1-E6), prospective
behavioral instances (B1-B4, 16 instances), and refusal controls (R1-R10) are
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
from types import SimpleNamespace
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
RESULT_SCHEMA = "simllm-independent-shared-composition-results-v1"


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
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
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


def _one_layer_dims(frozen: dict[str, Any]) -> Any:
    from simllm.compute import ModelDims

    d = frozen["exact_oracles"]["E2_disjoint_shared_collective_fabric"]["dims"]
    return ModelDims(
        num_layers=d["num_layers"],
        hidden_size=d["hidden_size"],
        intermediate_size=d["intermediate_size"],
        num_heads=d["num_heads"],
        num_kv_heads=d["num_kv_heads"],
        head_size=d["head_size"],
        vocab_size=d["vocab_size"],
        dtype_bytes=d["dtype_bytes"],
    )


def _prompt_tokens(length: int) -> tuple[int, ...]:
    for line in TRACE_PATH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("row_type") == "request":
            tokens = tuple(row["input_token_ids"])
            if len(tokens) < length:
                raise RuntimeError("frozen prompt trace is shorter than requested")
            return tokens[:length]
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
    switch_rate: int = 25_000_000_000,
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
            service_rate_bytes_per_second=switch_rate,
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


def _drive_dynamic_step_sequences(
    runtime: Any,
    engine_plans: dict[str, tuple[int, Any, Any, list[Any], dict[str, Any]]],
    guard_tracker: dict[str, Any],
) -> dict[str, list[Any]]:
    """Drive multi-step per-engine sequences over one EngineStepRuntime."""
    from simllm.core import DynamicEngineStepReceipt

    published: dict[str, list[Any]] = {eid: [] for eid in engine_plans}
    cursors: dict[str, int] = dict.fromkeys(engine_plans, 0)
    next_eligible: dict[str, int] = {
        eid: plan[0] for eid, plan in engine_plans.items()
    }
    in_flight: dict[str, tuple[Any, Any, Any, tuple[Any, ...]]] = {}

    while any(
        cursors[eid] < len(engine_plans[eid][3]) for eid in engine_plans
    ) or runtime.has_pending_work:
        owner = getattr(runtime.clock, "_engine_step_owner", None)
        if not callable(owner) or owner() is not runtime:
            guard_tracker["sole_clock_ok"] = False
        runtime.progress_shared()
        runtime.complete_due()
        if (
            all(
                cursors[eid] >= len(engine_plans[eid][3])
                for eid in engine_plans
            )
            and not runtime.has_pending_work
        ):
            break

        for eid, (_, sink, red, specs, kw) in engine_plans.items():
            if eid in in_flight or cursors[eid] >= len(specs):
                continue
            if next_eligible[eid] > runtime.clock.now_ps:
                continue
            idx = cursors[eid]
            make_rec = specs[idx]
            rec = make_rec(idx, runtime.clock.now_ps)
            counts_before = (
                len(sink.outcomes),
                len(sink.locality_outcomes),
                len(sink.collective_registration_outcomes),
                len(sink.packet_breakdowns),
                (0, 0)
                if red is None
                else (len(red._consumed_step_indices), len(red.totals())),
            )
            dyn = sink.prepare_dynamic_independent(rec, engine_id=eid, **kw)
            counts_after_prep = (
                len(sink.outcomes),
                len(sink.locality_outcomes),
                len(sink.collective_registration_outcomes),
                len(sink.packet_breakdowns),
                (0, 0)
                if red is None
                else (len(red._consumed_step_indices), len(red.totals())),
            )
            if counts_after_prep != counts_before:
                guard_tracker["zero_early_pub_ok"] = False

            def _pub(
                resolved: Any,
                res: Any,
                *,
                _eid: str = eid,
                _sink: Any = sink,
                _dyn: Any = dyn,
            ) -> None:
                out = _sink.publish_dynamic_independent(_dyn, runtime, resolved)
                published[_eid].append(out)
                in_flight.pop(_eid, None)
                cursors[_eid] += 1
                next_eligible[_eid] = runtime.clock.now_ps

            rcpt = runtime.submit_dynamic(
                eid,
                rec,
                driver=dyn,
                guard=dyn.validate,
                publish=_pub,
                publications=(sink.dynamic_publication(dyn),),
            )
            guard_tracker["dynamic_receipts_checked"] += 1
            if not isinstance(rcpt, DynamicEngineStepReceipt):
                guard_tracker["dynamic_none_while_inflight_ok"] = False
            if (
                kw.get("shared_fabric") is not None
                or kw.get("shared_peer") is not None
            ) and rcpt.completed_at_ps is not None:
                guard_tracker["dynamic_none_while_inflight_ok"] = False
            in_flight[eid] = (rcpt, sink, red, counts_before)
            if runtime.next_completion_ps == runtime.clock.now_ps:
                break

        if runtime.next_completion_ps == runtime.clock.now_ps:
            continue
        future_arrivals = [
            next_eligible[eid]
            for eid in engine_plans
            if eid not in in_flight
            and cursors[eid] < len(engine_plans[eid][3])
            and next_eligible[eid] > runtime.clock.now_ps
        ]
        ext = min(future_arrivals) if future_arrivals else None
        nxt = runtime.progress_shared(external_deadline_ps=ext)
        if nxt == runtime.clock.now_ps:
            continue
        for rcpt, sink, red, counts in in_flight.values():
            if rcpt.completed_at_ps is None:
                cur = (
                    len(sink.outcomes),
                    len(sink.locality_outcomes),
                    len(sink.collective_registration_outcomes),
                    len(sink.packet_breakdowns),
                    (0, 0)
                if red is None
                else (len(red._consumed_step_indices), len(red.totals())),
                )
                if cur != counts:
                    guard_tracker["zero_early_pub_ok"] = False
                guard_tracker["pre_due_checks"] += 1
        candidates = [x for x in (ext, nxt) if x is not None]
        if not candidates:
            raise RuntimeError("dynamic step sequence driver stalled")
        runtime.advance_to(min(candidates))

    return published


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


def _check_reducer_conservation(reducer: Any) -> bool:
    for tot in reducer.totals():
        if tot.ttft_media.total_ps != tot.ttft_ps:
            return False
        if tot.ttft_attribution.total_ps != tot.ttft_ps:
            return False
        if tot.token_count > 1:
            assert tot.tpot_ps is not None
            dec_total = int(tot.tpot_ps * (tot.token_count - 1))
            if tot.decode_media.total_ps != dec_total:
                return False
            if tot.decode_attribution.total_ps != dec_total:
                return False
    return True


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
    from vllm.v1.engine.core_client import InprocClient

    import simllm.adapters.vllm.independent as indep_mod
    from simllm.adapters.vllm.executor import SimExecutor, SimExecutorConfig
    from simllm.adapters.vllm.independent import NativeEngineCompletion
    from simllm.adapters.vllm.pd_session import (
        VllmDisaggregatedSession,
        VllmPdRequest,
        VllmPdSessionConfig,
    )
    from simllm.backends import (
        FlowSession,
        HtsimRequestMetricReducer,
        HtsimStepSink,
        HtsimStepSinkConfig,
        SharedCollectiveFabricRuntime,
        SharedCollectiveRegistrationAuthority,
    )
    from simllm.compute import (
        GPU_ENVELOPES,
        HostInitiationModel,
        RooflineProvider,
    )
    from simllm.core import (
        CollectiveWork,
        DeclaredKvHandoffPolicy,
        EngineStepRuntime,
        IndependentCompositionPolicy,
        KvHandoffGeometry,
        PublicationBinding,
        RequestPhase,
        ScheduledRequest,
        StepRecord,
        VirtualClock,
    )
    from simllm.placement import (
        PlacementManifest,
        RankPlacement,
        disaggregated_manifests,
    )
    from simllm.preplay import (
        JoinedRequest,
        PreplayReplayRun,
        RoutingReference,
        TraceArtifactReference,
        write_preplay_replay_run,
    )
    from simllm.preplay.schema import StopReason
    from simllm.traffic.shared_kv_handoff import SharedKvHandoffRuntime

    guard_tracker: dict[str, Any] = {
        "sole_clock_ok": True,
        "zero_early_pub_ok": True,
        "pre_due_checks": 0,
        "dynamic_receipts_checked": 0,
        "dynamic_none_while_inflight_ok": True,
        "byte_conservation_ok": True,
        "timeline_conservation_ok": True,
        "attribution_conservation_ok": True,
        "zero_active_extents_ok": True,
    }

    # --- G1: Pre-registration lineage and hashes ---
    rel_json = "examples/independent_shared_composition_v1/expectations.json"
    rel_md = "examples/independent_shared_composition_v1/expectations.md"
    rel_attr = "examples/independent_shared_composition_v1/.gitattributes"
    log_commits = _git_cmd("log", "--reverse", "--format=%H", "--", rel_json).splitlines()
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
                "diff-tree", "--no-commit-id", "--name-only", "-r", freeze_commit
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
        _sha256_bytes(_git_blob(freeze_commit, rel_md)) if freeze_commit else ""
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

    # --- G3: Live vLLM and pinned htsim_rnic identity ---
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
        session_id="g3-handshake",
        time_origin_ps=0,
    ) as probe_sess:
        probe_open = probe_sess is not None

    # --- E1 + G2 (part 2): Default composition=None preservation ---
    granite = _granite_dims()
    geom = KvHandoffGeometry(24, 8, 64, 2)
    p8 = _prompt_tokens(8)
    p16 = _prompt_tokens(16)
    e1_exp = frozen["exact_oracles"]["E1_compatibility_baseline"]

    def _obs_guard(phase: str, engine: Any, state: dict[str, Any]) -> None:
        rt = getattr(engine.executor, "clock", None)
        owner = getattr(rt, "_engine_step_owner", None)
        if not callable(owner) or owner() is None:
            guard_tracker["sole_clock_ok"] = False
        if phase == "submitted":
            # At submission, step_records incremented by 1 while step_results has not published yet.
            if len(engine.executor.step_results) != len(engine.executor.step_records) - 1:
                guard_tracker["zero_early_pub_ok"] = False
            guard_tracker["pre_due_checks"] += 1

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
    reqs_2p2d = (
        VllmPdRequest("e1-r0", p8, 4, 0),
        VllmPdRequest("e1-r1", p8, 4, 0),
    )
    with VllmDisaggregatedSession(cfg_e1_ser) as s_ser:
        res_e1_ser = s_ser.run_requests(reqs_2p2d)
    with VllmDisaggregatedSession(
        cfg_e1_ind, completion_observer=_obs_guard
    ) as s_ind:
        inproc_ok = all(
            type(eng.llm.llm_engine.engine_core) is InprocClient
            for eng in (*s_ind.prefill_engines, *s_ind.decode_engines)
        )
        res_e1_ind = s_ind.run_requests(reqs_2p2d)
        e1_ind_end = s_ind.clock.now_ps
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    for r in (*res_e1_ser.requests, *res_e1_ind.requests):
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
    e1_pass = e1_obs == e1_exp
    comp_tokens_match = [
        r.decode_token_ids for r in res_e1_ind.requests
    ] == [r.decode_token_ids for r in res_e1_ser.requests]
    g2_ok = not dep_mismatches and e1_pass and comp_tokens_match
    g3_ok = (
        vllm.__version__ == nat_env["vllm_version"]
        and inproc_ok
        and (torch.cuda.is_initialized() is False)
        and cfg_sha == nat_env["model_config_sha256"]
        and htsim_sub_commit == frozen["backend"]["source_commit"]
        and probe_open
    )

    # --- E2 + B1: Shared collective fabric ---
    dims_1l = _one_layer_dims(frozen)
    comp_fab = IndependentCompositionPolicy(
        allow_shared_collective_fabric=True,
        allow_request_metric_reducer=True,
    )
    e2_exp = frozen["exact_oracles"]["E2_disjoint_shared_collective_fabric"]
    e2_obs: dict[str, dict[str, Any]] = {"200g": {}, "400g": {}}
    e2_all_match = True
    for rate_key, rate_bps in (("200g", 200_000_000_000), ("400g", 400_000_000_000)):
        for m_str in ("8", "16", "32"):
            m_tok = int(m_str)
            fab = SharedCollectiveFabricRuntime(
                _flow_cfg(frozen, 8, rate_bps, budget_ps=200_000_000),
                (str(rnic_bin), "--flow-session"),
                session_id=f"e2-{rate_key}-{m_tok}",
                engine_endpoints={"e0": (0, 1, 2, 3), "e1": (4, 5, 6, 7)},
            )
            clk = VirtualClock()
            rt = EngineStepRuntime(clk, composition=comp_fab)
            rt.register_shared_authority(fab)
            plans: dict[str, tuple[int, Any, Any, list[Any], dict[str, Any]]] = {}
            sinks_cell = {}
            reds_cell = {}
            for eid in ("e0", "e1"):
                red = HtsimRequestMetricReducer({f"{eid}-r": 0})
                sink = HtsimStepSink(
                    HtsimStepSinkConfig(
                        profile="rnic-nn",
                        linkspeed_bps=rate_bps,
                        tp_ranks=(0, 1, 2, 3),
                        dims=dims_1l,
                        workdir=output_dir / f"work/e2_{rate_key}_{m_tok}/{eid}",
                        provider=RooflineProvider(efficiency=0.7),
                        gpu=GPU_ENVELOPES["b100"],
                        host_model=HostInitiationModel.ideal(),
                        placement_manifest=None,
                        emit_packet_breakdown=True,
                    ),
                    request_metric_reducer=red,
                )
                sinks_cell[eid] = sink
                reds_cell[eid] = red
                plans[eid] = (
                    0,
                    sink,
                    red,
                    [
                        lambda idx, now, _e=eid, _m=m_tok: StepRecord(
                            step_index=idx,
                            virtual_time_ps=now,
                            num_sampled=1,
                            scheduled=[
                                ScheduledRequest(
                                    f"{_e}-r",
                                    RequestPhase.PREFILL,
                                    _m,
                                    context_length=_m,
                                )
                            ],
                        )
                    ],
                    {"composition": comp_fab, "shared_fabric": fab},
                )
            pub = _drive_dynamic_step_sequences(rt, plans, guard_tracker)
            rt.close()
            for eid in ("e0", "e1"):
                if not _check_reducer_conservation(reds_cell[eid]):
                    guard_tracker["attribution_conservation_ok"] = False
                loc = sinks_cell[eid].locality_outcomes[0]
                expected_ring_bytes = 2 * 3 * (m_tok * 1024 * 2) * 2
                if loc.fabric_directed_bytes != expected_ring_bytes:
                    guard_tracker["byte_conservation_ok"] = False
            loc0 = sinks_cell["e0"].locality_outcomes[0]
            out0 = sinks_cell["e0"].outcomes[0]
            cell_row = {
                "compute_ps": loc0.compute_service_ps,
                "directed_bytes_per_engine": loc0.fabric_directed_bytes,
                "flows_per_engine": out0.num_flows,
                "makespan_ps": pub["e0"][0].step_latency_ps,
                "per_collective_fabric_ps": loc0.fabric_phase_service_ps[1],
            }
            e2_obs[rate_key][m_str] = cell_row
            if (
                cell_row != e2_exp[rate_key][m_str]
                or pub["e1"][0].step_latency_ps != cell_row["makespan_ps"]
            ):
                e2_all_match = False

    # B1 co-resident sweep: load in {1, 2, 3}, M in {8, 16, 32}, rate in {200G, 400G}
    # Each engine runs 1 prefill (M tokens) + 1 decode (M tokens so TPOT is also payload-scaled).
    b1_grid: dict[tuple[str, int, int], dict[str, int]] = {}
    for rate_key, rate_bps in (("200g", 200_000_000_000), ("400g", 400_000_000_000)):
        for load in (1, 2, 3):
            for m_tok in (8, 16, 32):
                eids = tuple(f"e{i}" for i in range(load))
                fab = SharedCollectiveFabricRuntime(
                    _flow_cfg(frozen, 4, rate_bps, budget_ps=400_000_000),
                    (str(rnic_bin), "--flow-session"),
                    session_id=f"b1-{rate_key}-l{load}-m{m_tok}",
                    engine_endpoints=dict.fromkeys(eids, (0, 1, 2, 3)),
                    engine_tag_offsets={
                        f"e{i}": i * 100_000 for i in range(load)
                    },
                )
                clk = VirtualClock()
                rt = EngineStepRuntime(clk, composition=comp_fab)
                rt.register_shared_authority(fab)
                plans = {}
                sinks_b1 = {}
                reds_b1 = {}
                for eid in eids:
                    red = HtsimRequestMetricReducer({f"{eid}-r": 0})
                    sink = HtsimStepSink(
                        HtsimStepSinkConfig(
                            profile="rnic-nn",
                            linkspeed_bps=rate_bps,
                            tp_ranks=(0, 1, 2, 3),
                            dims=dims_1l,
                            workdir=output_dir
                            / f"work/b1_{rate_key}_l{load}_m{m_tok}/{eid}",
                            provider=RooflineProvider(efficiency=0.7),
                            gpu=GPU_ENVELOPES["b100"],
                            host_model=HostInitiationModel.ideal(),
                            placement_manifest=None,
                            emit_packet_breakdown=True,
                        ),
                        request_metric_reducer=red,
                    )
                    sinks_b1[eid] = sink
                    reds_b1[eid] = red
                    plans[eid] = (
                        0,
                        sink,
                        red,
                        [
                            lambda idx, now, _e=eid, _m=m_tok: StepRecord(
                                step_index=idx,
                                virtual_time_ps=now,
                                num_sampled=1,
                                scheduled=[
                                    ScheduledRequest(
                                        f"{_e}-r",
                                        RequestPhase.PREFILL,
                                        _m,
                                        context_length=_m,
                                    )
                                ],
                            ),
                            lambda idx, now, _e=eid, _m=m_tok: StepRecord(
                                step_index=idx,
                                virtual_time_ps=now,
                                num_sampled=1,
                                scheduled=[
                                    ScheduledRequest(
                                        f"{_e}-r",
                                        RequestPhase.DECODE,
                                        2 * _m,
                                        context_length=3 * _m,
                                    )
                                ],
                            ),
                        ],
                        {"composition": comp_fab, "shared_fabric": fab},
                    )
                _drive_dynamic_step_sequences(rt, plans, guard_tracker)
                rt.close()
                for eid in eids:
                    if not _check_reducer_conservation(reds_b1[eid]):
                        guard_tracker["attribution_conservation_ok"] = False
                max_fab_svc = max(
                    sum(sinks_b1[eid].locality_outcomes[0].fabric_phase_service_ps)
                    for eid in eids
                )
                max_ttft = max(
                    reds_b1[eid].totals()[0].ttft_ps for eid in eids
                )
                max_tpot = max(
                    int(reds_b1[eid].totals()[0].tpot_ps) for eid in eids
                )
                max_ttft_fab = max(
                    reds_b1[eid].totals()[0].ttft_media.fabric_ps
                    for eid in eids
                )
                max_step0_ms = max(
                    sinks_b1[eid].outcomes[0].makespan_ps for eid in eids
                )
                step0_compute = sinks_b1["e0"].locality_outcomes[0].compute_service_ps
                b1_grid[(rate_key, load, m_tok)] = {
                    "fabric_service_ps": max_fab_svc,
                    "ttft_ps": max_ttft,
                    "tpot_ps": max_tpot,
                    "ttft_fabric_ps": max_ttft_fab,
                    "step0_makespan_ps": max_step0_ms,
                    "step0_compute_ps": step0_compute,
                }

    # Live 24-layer Granite vLLM TP=4 load=1 (1P1D) vs load=2 (2P2D) on SharedCollectiveFabricRuntime.
    live_fab_metrics: dict[tuple[str, int], dict[str, int]] = {}
    for rate_key, rate_bps in (("400g", 400_000_000_000), ("200g", 200_000_000_000)):
        for load in (1, 2):
            eids_vllm = [f"simllm-prefill-{i}" for i in range(load)] + [
                f"simllm-decode-{i}" for i in range(load)
            ]
            fab_live = SharedCollectiveFabricRuntime(
                _flow_cfg(frozen, 4, rate_bps, budget_ps=8_000_000_000),
                (str(rnic_bin), "--flow-session"),
                session_id=f"b1-live-{rate_key}-l{load}",
                engine_endpoints=dict.fromkeys(eids_vllm, (0, 1, 2, 3)),
                engine_tag_offsets={
                    eid: idx * 100_000 for idx, eid in enumerate(eids_vllm)
                },
            )
            cfg_lf = VllmPdSessionConfig(
                model=nat_env["checkpoint"],
                model_revision=nat_env["checkpoint_revision"],
                workdir=output_dir / f"work/b1_live_{rate_key}_l{load}",
                dims=granite,
                handoff_geometry=geom,
                handoff_policy=DeclaredKvHandoffPolicy.off(),
                prefill_engines=load,
                decode_engines=load,
                tensor_parallel_size=4,
                max_model_len=32,
                num_gpu_blocks_override=32,
                max_num_seqs=1,
                engine_timing="independent",
                composition=comp_fab,
                shared_collective_fabric=fab_live,
                enable_request_metric_reducer=False,
                emit_packet_breakdown=False,
                sink_profile="rnic-nn",
                sink_linkspeed_bps=rate_bps,
            )
            if load == 1:
                reqs_lf = (VllmPdRequest("lf-0", p8, 2, 0),)
            else:
                t2_arr = live_fab_metrics[(rate_key, 1)]["max_ttft_ps"]
                reqs_lf = (
                    VllmPdRequest("lf-0", p8, 2, 0),
                    VllmPdRequest("lf-1", p8, 2, 0),
                    VllmPdRequest("lf-2", p8, 1, t2_arr),
                )
            with VllmDisaggregatedSession(cfg_lf) as s_lf:
                res_lf = s_lf.run_requests(reqs_lf)
            scored_lf = [
                r for r in res_lf.requests if r.timeline.tpot_ps is not None
            ]
            live_fab_metrics[(rate_key, load)] = {
                "max_ttft_ps": max(r.timeline.ttft_ps for r in scored_lf),
                "max_tpot_ps": max(
                    int(r.timeline.tpot_ps) for r in scored_lf
                ),
            }
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    # B1.6: Mid-flight arrival late completion (t_arr_1 = 7,200,000 > compute_ps = 5,266,000).
    fab_mid = SharedCollectiveFabricRuntime(
        _flow_cfg(frozen, 4, 400_000_000_000, budget_ps=400_000_000),
        (str(rnic_bin), "--flow-session"),
        session_id="b1-midflight",
        engine_endpoints={"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
        engine_tag_offsets={"e0": 0, "e1": 100_000},
    )
    clk_mid = VirtualClock()
    rt_mid = EngineStepRuntime(clk_mid, composition=comp_fab)
    rt_mid.register_shared_authority(fab_mid)
    plans_mid = {}
    for eid, arr_ps in (("e0", 0), ("e1", 7_200_000)):
        s_m = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn",
                linkspeed_bps=400_000_000_000,
                tp_ranks=(0, 1, 2, 3),
                dims=dims_1l,
                workdir=output_dir / f"work/b1_mid/{eid}",
                provider=RooflineProvider(efficiency=0.7),
                gpu=GPU_ENVELOPES["b100"],
                host_model=HostInitiationModel.ideal(),
                placement_manifest=None,
            )
        )
        plans_mid[eid] = (
            arr_ps,
            s_m,
            None,
            [
                lambda idx, now, _e=eid: StepRecord(
                    step_index=idx,
                    virtual_time_ps=now,
                    num_sampled=1,
                    scheduled=[
                        ScheduledRequest(
                            f"{_e}-r",
                            RequestPhase.PREFILL,
                            32,
                            context_length=32,
                        )
                    ],
                )
            ],
            {"composition": comp_fab, "shared_fabric": fab_mid},
        )
    pub_mid = _drive_dynamic_step_sequences(rt_mid, plans_mid, guard_tracker)
    rt_mid.close()
    t0_midflight_fab = pub_mid["e0"][0].completed_at_ps
    t0_isolated_fab = e2_exp["400g"]["32"]["makespan_ps"]

    b1_1_ok = (
        all(
            b1_grid[("400g", 1, m)][k]
            < b1_grid[("400g", 2, m)][k]
            < b1_grid[("400g", 3, m)][k]
            for m in (8, 16, 32)
            for k in ("fabric_service_ps", "ttft_ps", "tpot_ps")
        )
        and live_fab_metrics[("400g", 1)]["max_ttft_ps"]
        < live_fab_metrics[("400g", 2)]["max_ttft_ps"]
        and live_fab_metrics[("400g", 1)]["max_tpot_ps"]
        < live_fab_metrics[("400g", 2)]["max_tpot_ps"]
    )
    b1_2_ok = (
        all(
            b1_grid[("200g", 1, m)][k]
            < b1_grid[("200g", 2, m)][k]
            < b1_grid[("200g", 3, m)][k]
            for m in (8, 16, 32)
            for k in ("fabric_service_ps", "ttft_ps", "tpot_ps")
        )
        and live_fab_metrics[("200g", 1)]["max_ttft_ps"]
        < live_fab_metrics[("200g", 2)]["max_ttft_ps"]
        and live_fab_metrics[("200g", 1)]["max_tpot_ps"]
        < live_fab_metrics[("200g", 2)]["max_tpot_ps"]
    )
    b1_3_ok = all(
        b1_grid[("400g", 2, 8)][k]
        < b1_grid[("400g", 2, 16)][k]
        < b1_grid[("400g", 2, 32)][k]
        for k in ("fabric_service_ps", "ttft_fabric_ps", "ttft_ps", "tpot_ps")
    )
    b1_4_ok = all(
        b1_grid[("200g", 2, 8)][k]
        < b1_grid[("200g", 2, 16)][k]
        < b1_grid[("200g", 2, 32)][k]
        for k in ("fabric_service_ps", "ttft_fabric_ps", "ttft_ps", "tpot_ps")
    )
    b1_5_ok = all(
        b1_grid[("200g", ld, m)]["fabric_service_ps"]
        > b1_grid[("400g", ld, m)]["fabric_service_ps"]
        and b1_grid[("200g", ld, m)]["ttft_ps"]
        > b1_grid[("400g", ld, m)]["ttft_ps"]
        and b1_grid[("200g", ld, m)]["tpot_ps"]
        > b1_grid[("400g", ld, m)]["tpot_ps"]
        and (
            b1_grid[("200g", ld, m)]["ttft_fabric_ps"]
            - b1_grid[("400g", ld, m)]["ttft_fabric_ps"]
        )
        == (
            b1_grid[("200g", ld, m)]["step0_makespan_ps"]
            - b1_grid[("400g", ld, m)]["step0_makespan_ps"]
        )
        for ld in (1, 2, 3)
        for m in (8, 16, 32)
    )
    b1_6_ok = t0_midflight_fab > t0_isolated_fab

    # --- E6 + B2: Shared peer-packet isolation and contention ---
    comp_peer = IndependentCompositionPolicy(
        allow_peer_packet=True,
        allow_request_metric_reducer=True,
    )

    def _run_peer_case(
        label: str,
        engine_ranks: dict[str, tuple[int, ...]],
        arrivals: list[tuple[str, int, int]],
        *,
        rate: int = 25_000_000_000,
    ) -> tuple[dict[str, list[Any]], dict[str, Any], dict[str, Any]]:
        peer_rt, _ = _make_switched_peer_runtime(
            engine_ranks=engine_ranks,
            ranks=8,
            rate=rate,
            switch_rate=rate,
        )
        clk_p = VirtualClock()
        rt_p = EngineStepRuntime(clk_p, composition=comp_peer)
        rt_p.register_shared_authority(peer_rt)
        plans_p = {}
        sinks_p = {}
        reds_p = {}
        pl4 = PlacementManifest(
            ranks=[RankPlacement(r, "node-0", r) for r in range(4)]
        )
        for eid, arr_ps, m_tok in arrivals:
            red = HtsimRequestMetricReducer({f"{eid}-r": arr_ps})
            sink = HtsimStepSink(
                HtsimStepSinkConfig(
                    profile="rnic-nn-fluid",
                    tp_ranks=(0, 1, 2, 3),
                    dims=dims_1l,
                    workdir=output_dir / f"work/peer_{label}/{eid}",
                    provider=RooflineProvider(efficiency=0.7),
                    gpu=GPU_ENVELOPES["b100"],
                    host_model=HostInitiationModel.ideal(),
                    placement_manifest=pl4,
                    emit_packet_breakdown=True,
                ),
                request_metric_reducer=red,
            )
            sinks_p[eid] = sink
            reds_p[eid] = red
            plans_p[eid] = (
                arr_ps,
                sink,
                red,
                [
                    lambda idx, now, _e=eid, _m=m_tok: StepRecord(
                        step_index=idx,
                        virtual_time_ps=now,
                        num_sampled=1,
                        scheduled=[
                            ScheduledRequest(
                                f"{_e}-r",
                                RequestPhase.PREFILL,
                                _m,
                                context_length=_m,
                            )
                        ],
                    ),
                    lambda idx, now, _e=eid, _m=m_tok: StepRecord(
                        step_index=idx,
                        virtual_time_ps=now,
                        num_sampled=1,
                        scheduled=[
                            ScheduledRequest(
                                f"{_e}-r",
                                RequestPhase.DECODE,
                                _m,
                                context_length=2 * _m,
                            )
                        ],
                    ),
                ],
                {"composition": comp_peer, "shared_peer": peer_rt},
            )
        pub_p = _drive_dynamic_step_sequences(rt_p, plans_p, guard_tracker)
        rt_p.close()
        for dom_sess in peer_rt.domain_sessions:
            for _, snap in dom_sess.port_snapshots(final=True):
                if snap.live_extent_tokens or snap.live_attempt_tokens:
                    guard_tracker["zero_active_extents_ok"] = False
        for red in reds_p.values():
            if not _check_reducer_conservation(red):
                guard_tracker["attribution_conservation_ok"] = False
        return pub_p, sinks_p, reds_p

    pub_p_iso8, sinks_p_iso8, reds_p_iso8 = _run_peer_case(
        "iso8", {"e0": (0, 1, 2, 3)}, [("e0", 0, 8)]
    )
    pub_p_dis8, sinks_p_dis8, reds_p_dis8 = _run_peer_case(
        "dis8",
        {"e0": (0, 1, 2, 3), "e1": (4, 5, 6, 7)},
        [("e0", 0, 8), ("e1", 0, 8)],
    )
    e6_obs = {
        "active_extents_after_drain": (
            0 if guard_tracker["zero_active_extents_ok"] else 1
        ),
        "disjoint_matches_isolated_residual_ps": max(
            abs(
                pub_p_dis8["e0"][0].step_latency_ps
                - pub_p_iso8["e0"][0].step_latency_ps
            ),
            abs(
                pub_p_dis8["e1"][0].step_latency_ps
                - pub_p_iso8["e0"][0].step_latency_ps
            ),
        ),
        "reducer_nvlink_attribution_residual_ps": abs(
            reds_p_dis8["e0"].totals()[0].ttft_media.nvlink_ps
            - sinks_p_dis8["e0"].locality_outcomes[0].nvlink_service_ps
        ),
    }
    e6_pass = e6_obs == frozen["exact_oracles"]["E6_shared_peer_packet_isolation"]

    _pub_p_c8, sinks_p_c8, reds_p_c8 = _run_peer_case(
        "c8",
        {"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
        [("e0", 0, 8), ("e1", 0, 8)],
    )
    pub_p_iso32, _sinks_p_iso32, _ = _run_peer_case(
        "iso32", {"e0": (0, 1, 2, 3)}, [("e0", 0, 32)]
    )
    pub_p_mid32, _, _ = _run_peer_case(
        "mid32",
        {"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
        [("e0", 0, 32), ("e1", 200_000, 32)],
    )
    _pub_p_c32, sinks_p_c32, reds_p_c32 = _run_peer_case(
        "c32",
        {"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
        [("e0", 0, 32), ("e1", 0, 32)],
    )
    _pub_p_slow8, sinks_p_slow8, reds_p_slow8 = _run_peer_case(
        "slow8",
        {"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
        [("e0", 0, 8), ("e1", 0, 8)],
        rate=12_500_000_000,
    )

    # Live vLLM TP=4 Granite 1-engine vs 2-engine co-resident on SharedPeerPacketRuntime.
    live_peer_metrics: dict[int, dict[str, int]] = {}
    for load in (1, 2):
        eids_vp = [f"simllm-prefill-{i}" for i in range(load)] + [
            f"simllm-decode-{i}" for i in range(load)
        ]
        peer_live, _ = _make_switched_peer_runtime(
            engine_ranks=dict.fromkeys(eids_vp, (0, 1, 2, 3)),
            ranks=8,
            rate=250_000_000,
            switch_rate=50_000_000,
        )
        cfg_lp = VllmPdSessionConfig(
            model=nat_env["checkpoint"],
            model_revision=nat_env["checkpoint_revision"],
            workdir=output_dir / f"work/b2_live_l{load}",
            dims=replace(granite, num_layers=1),
            handoff_geometry=geom,
            handoff_policy=DeclaredKvHandoffPolicy.off(),
            prefill_engines=load,
            decode_engines=load,
            tensor_parallel_size=4,
            max_model_len=32,
            num_gpu_blocks_override=32,
            max_num_seqs=1,
            engine_timing="independent",
            composition=comp_peer,
            shared_peer_packet=peer_live,
            enable_request_metric_reducer=True,
            emit_packet_breakdown=False,
        )
        reqs_lp = tuple(
            VllmPdRequest(f"lp-{i}", _prompt_tokens(2), 2, 0)
            for i in range(load)
        )
        with VllmDisaggregatedSession(cfg_lp) as s_lp:
            res_lp = s_lp.run_requests(reqs_lp)
            for red in s_lp.request_metric_reducers.values():
                if not _check_reducer_conservation(red):
                    guard_tracker["attribution_conservation_ok"] = False
        for dom_sess in peer_live.domain_sessions:
            for _, snap in dom_sess.port_snapshots(final=True):
                if snap.live_extent_tokens or snap.live_attempt_tokens:
                    guard_tracker["zero_active_extents_ok"] = False
        live_peer_metrics[load] = {
            "max_ttft_ps": max(r.timeline.ttft_ps for r in res_lp.requests),
            "max_tpot_ps": max(int(r.timeline.tpot_ps) for r in res_lp.requests),
        }
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    b2_1_ok = (
        max(
            sinks_p_c8[e].locality_outcomes[0].nvlink_service_ps
            for e in ("e0", "e1")
        )
        > sinks_p_iso8["e0"].locality_outcomes[0].nvlink_service_ps
        and max(
            reds_p_c8[e].totals()[0].ttft_media.nvlink_ps for e in ("e0", "e1")
        )
        > reds_p_iso8["e0"].totals()[0].ttft_media.nvlink_ps
        and live_peer_metrics[2]["max_ttft_ps"]
        > live_peer_metrics[1]["max_ttft_ps"]
        and live_peer_metrics[2]["max_tpot_ps"]
        > live_peer_metrics[1]["max_tpot_ps"]
    )
    b2_2_ok = (
        pub_p_mid32["e0"][0].completed_at_ps
        > pub_p_iso32["e0"][0].completed_at_ps
    )
    b2_3_ok = (
        max(
            sinks_p_c32[e].locality_outcomes[0].nvlink_service_ps
            for e in ("e0", "e1")
        )
        > max(
            sinks_p_c8[e].locality_outcomes[0].nvlink_service_ps
            for e in ("e0", "e1")
        )
        and max(reds_p_c32[e].totals()[0].ttft_ps for e in ("e0", "e1"))
        > max(reds_p_c8[e].totals()[0].ttft_ps for e in ("e0", "e1"))
        and max(int(reds_p_c32[e].totals()[0].tpot_ps) for e in ("e0", "e1"))
        > max(int(reds_p_c8[e].totals()[0].tpot_ps) for e in ("e0", "e1"))
    )
    b2_4_ok = (
        max(
            sinks_p_slow8[e].locality_outcomes[0].nvlink_service_ps
            for e in ("e0", "e1")
        )
        > max(
            sinks_p_c8[e].locality_outcomes[0].nvlink_service_ps
            for e in ("e0", "e1")
        )
        and max(
            reds_p_slow8[e].totals()[0].ttft_media.nvlink_ps
            for e in ("e0", "e1")
        )
        > max(
            reds_p_c8[e].totals()[0].ttft_media.nvlink_ps for e in ("e0", "e1")
        )
        and reds_p_slow8["e0"].totals()[0].ttft_media.kernel_ps
        == reds_p_c8["e0"].totals()[0].ttft_media.kernel_ps
    )

    # --- E3: Collective registration visibility and reducer ---
    e3_exp = frozen["exact_oracles"]["E3_registration_visibility_and_reducer"]
    comp_reg = IndependentCompositionPolicy(
        allow_collective_registration=True,
        allow_request_metric_reducer=True,
    )
    pl4 = PlacementManifest(
        ranks=[RankPlacement(r, "node-0", r) for r in range(4)]
    )
    red_e3_1l = HtsimRequestMetricReducer({"r": 0})
    sink_e3_1l = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1, 2, 3),
            dims=dims_1l,
            workdir=output_dir / "work/e3_1l",
            provider=RooflineProvider(efficiency=0.7),
            gpu=GPU_ENVELOPES["b100"],
            host_model=HostInitiationModel.ideal(),
            placement_manifest=pl4,
            collective_registration=frozen["authority"][
                "collective_registration_model"
            ],
            emit_packet_breakdown=True,
        ),
        request_metric_reducer=red_e3_1l,
    )
    rt_e3_1l = EngineStepRuntime(VirtualClock(), composition=comp_reg)
    _drive_dynamic_step_sequences(
        rt_e3_1l,
        {
            "e0": (
                0,
                sink_e3_1l,
                red_e3_1l,
                [
                    lambda idx, now: StepRecord(
                        step_index=idx,
                        virtual_time_ps=now,
                        num_sampled=1,
                        scheduled=[
                            ScheduledRequest(
                                "r", RequestPhase.PREFILL, 8, context_length=8
                            )
                        ],
                    ),
                    lambda idx, now: StepRecord(
                        step_index=idx,
                        virtual_time_ps=now,
                        num_sampled=1,
                        scheduled=[
                            ScheduledRequest(
                                "r", RequestPhase.DECODE, 1, context_length=9
                            )
                        ],
                    ),
                ],
                {"composition": comp_reg},
            )
        },
        guard_tracker,
    )
    rt_e3_1l.close()
    if not _check_reducer_conservation(red_e3_1l):
        guard_tracker["attribution_conservation_ok"] = False

    # Live 24-layer Granite vLLM registration on Step 0 (+960ms) and 0 on decode Step 1..
    cfg_e3_live = VllmPdSessionConfig(
        model=nat_env["checkpoint"],
        model_revision=nat_env["checkpoint_revision"],
        workdir=output_dir / "work/e3_live",
        dims=granite,
        handoff_geometry=geom,
        handoff_policy=DeclaredKvHandoffPolicy(100_000_000),
        prefill_engines=1,
        decode_engines=1,
        tensor_parallel_size=8,
        max_model_len=32,
        num_gpu_blocks_override=32,
        max_num_seqs=1,
        engine_timing="independent",
        composition=comp_reg,
        collective_registration=frozen["authority"][
            "collective_registration_model"
        ],
        enable_request_metric_reducer=True,
        emit_packet_breakdown=False,
    )
    with VllmDisaggregatedSession(cfg_e3_live) as s_e3:
        res_e3 = s_e3.run_requests((VllmPdRequest("e3-r0", p8, 2, 0),))
        dec_sink_e3 = s_e3.decode_engines[0].step_sink
        dec_red_e3 = s_e3.request_metric_reducers["simllm-decode-0"]
        if not _check_reducer_conservation(dec_red_e3):
            guard_tracker["attribution_conservation_ok"] = False

    direct_reg = SharedCollectiveRegistrationAuthority(
        frozen["authority"]["collective_registration_model"]
    )
    work_e3 = CollectiveWork(
        collective="all-reduce", ranks=(0, 1, 2, 3), payload_bytes=16384
    )
    _w0, _c0, _ = direct_reg.reserve_collective(
        work_e3, "step-0:op0", step_index=0, at_ps=0
    )
    vis_at_15 = len(direct_reg.visible_events(e3_exp["in_flight_arrival_at_ps"]))
    w1, c1, _ = direct_reg.reserve_collective(
        work_e3,
        "step-0:op0",
        step_index=0,
        at_ps=e3_exp["in_flight_arrival_at_ps"],
    )
    e3_obs = {
        "channels_per_communicator": (
            sink_e3_1l.collective_registration_outcomes[0].channels_per_communicator
        ),
        "cost_per_identity_ps": (
            sink_e3_1l.collective_registration_outcomes[0].registration_cost_ps
        ),
        "one_layer_first_step_registration_ps": (
            sink_e3_1l.collective_registration_outcomes[0].charged_ps
        ),
        "one_layer_subsequent_step_registration_ps": (
            sink_e3_1l.collective_registration_outcomes[1].charged_ps
        ),
        "granite_24_layer_first_step_registration_ps": (
            dec_sink_e3.collective_registration_outcomes[0].charged_ps
        ),
        "granite_24_layer_subsequent_step_registration_ps": (
            dec_sink_e3.collective_registration_outcomes[1].charged_ps
        ),
        "in_flight_arrival_at_ps": e3_exp["in_flight_arrival_at_ps"],
        "in_flight_expected_wait_ps": w1,
    }
    e3_pass = (
        e3_obs == e3_exp
        and vis_at_15 == 0
        and c1 == 0
        and red_e3_1l.totals()[0].ttft_media.collective_registration_ps
        == e3_exp["one_layer_first_step_registration_ps"]
        and red_e3_1l.totals()[0].decode_media.collective_registration_ps == 0
        and dec_red_e3.totals()[0].ttft_media.collective_registration_ps
        == e3_exp["granite_24_layer_first_step_registration_ps"]
        and dec_red_e3.totals()[0].decode_media.collective_registration_ps == 0
        and res_e3.requests[0].timeline.ttft_ps
        == e1_exp["ttft_ps"]
        + 2 * e3_exp["granite_24_layer_first_step_registration_ps"]
    )

    # --- E4 + B3 + G6: Native producer-buffer retention ---
    e4_exp = frozen["exact_oracles"]["E4_native_producer_buffer_retention"]
    g6_all_ok = True

    def _run_retention_cell(
        label: str,
        *,
        prefill_engines: int,
        decode_engines: int,
        prefill_blocks: int,
        retain: bool,
        prompt_len: int,
        rate_bps: int,
        req_count: int = 2,
    ) -> tuple[Any, list[Any], list[tuple[int, str, dict[str, Any]]]]:
        dep = disaggregated_manifests(
            prefill_nodes=prefill_engines,
            decode_nodes=decode_engines,
            gpus_per_node=8,
            render_physical_topology=False,
        )
        enodes = {
            f"simllm-prefill-{i}": f"prefill-node-{i}"
            for i in range(prefill_engines)
        }
        enodes.update(
            {
                f"simllm-decode-{i}": f"decode-node-{i}"
                for i in range(decode_engines)
            }
        )
        handoff = SharedKvHandoffRuntime(
            _flow_cfg(
                frozen,
                8 * (prefill_engines + decode_engines),
                rate_bps,
                budget_ps=2_000_000_000,
            ),
            (str(rnic_bin), "--flow-session"),
            session_id=f"e4-{label}",
            deployment=dep,
            engine_nodes=enodes,
            pcie_submission_ps=int(frozen["backend"]["pcie_submission_ps"]),
        )
        cache_trace: list[tuple[int, str, dict[str, Any]]] = []

        def _obs_ret(phase: str, eng: Any, st: dict[str, Any]) -> None:
            _obs_guard(phase, eng, st)
            if eng.engine_id == "simllm-prefill-0":
                cache_trace.append(
                    (eng.executor.clock.now_ps, phase, st["cache"])
                )

        cfg = VllmPdSessionConfig(
            model=nat_env["checkpoint"],
            model_revision=nat_env["checkpoint_revision"],
            workdir=output_dir / f"work/e4_{label}",
            dims=granite,
            handoff_geometry=geom,
            handoff_policy=handoff,
            prefill_engines=prefill_engines,
            decode_engines=decode_engines,
            tensor_parallel_size=8,
            max_model_len=e4_exp["max_model_len"],
            prefill_num_gpu_blocks_override=prefill_blocks,
            num_gpu_blocks_override=e4_exp["decode_blocks"],
            max_num_seqs=1,
            engine_timing="independent",
            composition=IndependentCompositionPolicy(
                retain_producer_kv_blocks=retain
            ),
        )
        ptoks = p8 if prompt_len == 8 else p16
        reqs = tuple(
            VllmPdRequest(f"r{i}", ptoks, 2, 0) for i in range(req_count)
        )
        leases: list[Any] = []
        with VllmDisaggregatedSession(cfg, completion_observer=_obs_ret) as sess:
            res_c = sess.run_requests(reqs)
            if retain:
                for h in sess._producer_retentions.values():
                    if h.has_unreleased_blocks:
                        nonlocal g6_all_ok
                        g6_all_ok = False
                    leases.extend(h.history)
            for p_eng in sess.prefill_engines:
                pool = (
                    p_eng.llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_manager.coordinator.block_pool
                )
                # block 0 is null_block; every non-null block must have ref_cnt == 0 at teardown.
                if any(blk.ref_cnt != 0 for blk in pool.blocks[1:]):
                    g6_all_ok = False
        for r in res_c.requests:
            if not _check_timeline_conservation(r.timeline):
                guard_tracker["timeline_conservation_ok"] = False
        return res_c, leases, cache_trace

    res_unret_8_200, _, _ = _run_retention_cell(
        "tight_unret_8_200g",
        prefill_engines=1,
        decode_engines=2,
        prefill_blocks=e4_exp["tight_prefill_blocks"],
        retain=False,
        prompt_len=8,
        rate_bps=200_000_000_000,
    )
    res_ample_8_200, _, _ = _run_retention_cell(
        "ample_ret_8_200g",
        prefill_engines=1,
        decode_engines=2,
        prefill_blocks=e4_exp["ample_prefill_blocks"],
        retain=True,
        prompt_len=8,
        rate_bps=200_000_000_000,
    )
    tight_cells_obs: dict[str, dict[str, int]] = {}
    tight_results: dict[str, Any] = {}
    for cell_key, plen, rbps in (
        ("8_200g", 8, 200_000_000_000),
        ("8_400g", 8, 400_000_000_000),
        ("16_200g", 16, 200_000_000_000),
        ("16_400g", 16, 400_000_000_000),
    ):
        res_tc, leases_tc, trace_tc = _run_retention_cell(
            f"tight_ret_{cell_key}",
            prefill_engines=1,
            decode_engines=2,
            prefill_blocks=e4_exp["tight_prefill_blocks"],
            retain=True,
            prompt_len=plen,
            rate_bps=rbps,
        )
        res_un_ctrl, _, _ = (
            (res_unret_8_200, [], [])
            if cell_key == "8_200g"
            else _run_retention_cell(
                f"tight_unret_{cell_key}",
                prefill_engines=1,
                decode_engines=2,
                prefill_blocks=e4_exp["tight_prefill_blocks"],
                retain=False,
                prompt_len=plen,
                rate_bps=rbps,
            )
        )
        r0_tc, r1_tc = res_tc.requests[0], res_tc.requests[1]
        r1_un = res_un_ctrl.requests[1]
        cp = (
            r0_tc.timeline.prefill_completed_at_ps
            - r0_tc.timeline.prefill_eligible_at_ps
        )
        c_join = r0_tc.timeline.handoff.completed_at_ps
        # Verify G6 cache state across [Cp, C_join).
        retired_at_cp = [
            c for ts, ph, c in trace_tc if ts == cp and ph == "retired"
        ]
        if (
            not retired_at_cp
            or [1, 1] not in retired_at_cp[-1]["blocks"]
            or 1 in retired_at_cp[-1]["free_queue"]
            or leases_tc[0].retained_at_ps != cp
            or leases_tc[0].handoff_completed_at_ps != c_join
            or leases_tc[0].released_at_ps != c_join
        ):
            g6_all_ok = False
        tight_cells_obs[cell_key] = {
            "prefill_service_ps": cp,
            "r0_join_completed_at_ps": c_join,
            "r1_prefill_eligible_at_ps": r1_tc.timeline.prefill_eligible_at_ps,
            "r1_ttft_shift_vs_unretained_ps": (
                r1_tc.timeline.ttft_ps - r1_un.timeline.ttft_ps
            ),
        }
        tight_results[cell_key] = (res_tc, res_un_ctrl)

    # B3.4: Destination-port sharing (2P1D shared decode vs 2P2D disjoint decode, 3 requests r0, r1, r2).
    res_2p2d_share, _, _ = _run_retention_cell(
        "b34_2p2d_disjoint",
        prefill_engines=2,
        decode_engines=2,
        prefill_blocks=e4_exp["tight_prefill_blocks"],
        retain=True,
        prompt_len=8,
        rate_bps=200_000_000_000,
        req_count=3,
    )
    res_2p1d_share, _, _ = _run_retention_cell(
        "b34_2p1d_shared",
        prefill_engines=2,
        decode_engines=1,
        prefill_blocks=e4_exp["tight_prefill_blocks"],
        retain=True,
        prompt_len=8,
        rate_bps=200_000_000_000,
        req_count=3,
    )
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    e4_pass = (
        tight_cells_obs == e4_exp["tight_retained_cells"]
        and res_unret_8_200.requests[1].timeline.prefill_eligible_at_ps
        == e4_exp["tight_unretained_r1_prefill_eligible_8_200g_ps"]
        and res_ample_8_200.requests[1].timeline.prefill_eligible_at_ps
        == e4_exp["ample_retained_r1_prefill_eligible_8_200g_ps"]
    )
    b3_1_ok = (
        tight_results["8_200g"][0].requests[1].timeline.ttft_ps
        > res_unret_8_200.requests[1].timeline.ttft_ps
        == res_ample_8_200.requests[1].timeline.ttft_ps
    )
    b3_2_ok = (
        tight_results["8_200g"][0].requests[1].timeline.ttft_ps
        > tight_results["8_400g"][0].requests[1].timeline.ttft_ps
        and tight_results["16_200g"][0].requests[1].timeline.ttft_ps
        > tight_results["16_400g"][0].requests[1].timeline.ttft_ps
    )
    b3_3_ok = (
        tight_cells_obs["16_200g"]["r1_ttft_shift_vs_unretained_ps"]
        > tight_cells_obs["8_200g"]["r1_ttft_shift_vs_unretained_ps"]
        and tight_cells_obs["16_400g"]["r1_ttft_shift_vs_unretained_ps"]
        > tight_cells_obs["8_400g"]["r1_ttft_shift_vs_unretained_ps"]
    )
    b3_4_ok = (
        res_2p1d_share.requests[0].timeline.handoff.total_ps
        > res_2p2d_share.requests[0].timeline.handoff.total_ps
        and res_2p1d_share.requests[2].timeline.prefill_eligible_at_ps
        > res_2p2d_share.requests[2].timeline.prefill_eligible_at_ps
    )

    # --- E5 + B4: Multi-sequence, joined replay, and paced virtual-delta ---
    e5_exp = frozen["exact_oracles"]["E5_multi_sequence_replay_and_paced"]
    ms_obs: dict[str, dict[str, int]] = {}
    reqs_4 = tuple(VllmPdRequest(f"ms-r{i}", p8, 4, 0) for i in range(4))
    for mseq in (1, 2, 4):
        cfg_ms = VllmPdSessionConfig(
            model=nat_env["checkpoint"],
            model_revision=nat_env["checkpoint_revision"],
            workdir=output_dir / f"work/e5_ms_{mseq}",
            dims=granite,
            handoff_geometry=geom,
            handoff_policy=DeclaredKvHandoffPolicy(e5_exp["handoff_ps"]),
            prefill_engines=1,
            decode_engines=1,
            tensor_parallel_size=8,
            max_model_len=64,
            num_gpu_blocks_override=64,
            max_num_seqs=mseq,
            engine_timing="independent",
            composition=IndependentCompositionPolicy(
                allow_multi_sequence=True
            ),
        )
        with VllmDisaggregatedSession(cfg_ms, completion_observer=_obs_guard) as s_ms:
            res_ms = s_ms.run_requests(reqs_4)
            end_ms = s_ms.clock.now_ps
        for r in res_ms.requests:
            if not _check_timeline_conservation(r.timeline):
                guard_tracker["timeline_conservation_ok"] = False
        r0_m = res_ms.requests[0]
        row_ms: dict[str, int] = {
            "prefill_service_ps": (
                r0_m.timeline.prefill_completed_at_ps
                - r0_m.timeline.prefill_eligible_at_ps
            ),
            "decode_service_ps": (
                r0_m.timeline.decode_token_completed_at_ps[0]
                - r0_m.timeline.decode_eligible_at_ps
            ),
            "last_completion_ps": end_ms,
        }
        if mseq == 2:
            row_ms["wave0_ttft_ps"] = res_ms.requests[0].timeline.ttft_ps
            row_ms["wave1_ttft_ps"] = res_ms.requests[2].timeline.ttft_ps
        elif mseq == 4:
            row_ms["all_ttft_ps"] = res_ms.requests[3].timeline.ttft_ps
        ms_obs[str(mseq)] = row_ms

    # Serialized max_num_seqs=2 comparison for B4.1 (860,248,000 < 875,184,000 ps).
    cfg_ms2_ser = VllmPdSessionConfig(
        model=nat_env["checkpoint"],
        model_revision=nat_env["checkpoint_revision"],
        workdir=output_dir / "work/e5_ms2_ser",
        dims=granite,
        handoff_geometry=geom,
        handoff_policy=DeclaredKvHandoffPolicy(e5_exp["handoff_ps"]),
        prefill_engines=1,
        decode_engines=1,
        tensor_parallel_size=8,
        max_model_len=64,
        num_gpu_blocks_override=64,
        max_num_seqs=2,
        engine_timing="serialized",
    )
    with VllmDisaggregatedSession(cfg_ms2_ser) as s_ms2_ser:
        s_ms2_ser.run_requests(reqs_4)
        ms2_ser_end = s_ms2_ser.clock.now_ps

    # Joined 2-request replay trace (r0 -> [38], r1 -> [61, 62, 63, 64]) derived from frozen header.
    trace_lines = TRACE_PATH.read_text(encoding="utf-8").splitlines()
    header_line = trace_lines[0]
    base_req_row = json.loads(trace_lines[1])
    base_fwd_lines = [
        ln for ln in trace_lines[2:] if json.loads(ln).get("row_type") == "forward-token"
    ]
    two_req_trace = output_dir / "work/e5_replay_trace.jsonl"
    two_req_trace.parent.mkdir(parents=True, exist_ok=True)
    r0_row = dict(base_req_row, request_id="r0", max_new_tokens=1, output_token_ids=[38])
    r1_row = dict(
        base_req_row,
        request_id="r1",
        max_new_tokens=4,
        output_token_ids=[61, 62, 63, 64],
    )
    trace_out_lines = [header_line, json.dumps(r0_row, sort_keys=True)]
    for fl in base_fwd_lines:
        frow = json.loads(fl)
        frow["request_id"] = "r0"
        trace_out_lines.append(json.dumps(frow, sort_keys=True))
    trace_out_lines.append(json.dumps(r1_row, sort_keys=True))
    last_routing = json.loads(base_fwd_lines[-1])["routing"]
    for fl in base_fwd_lines:
        frow = json.loads(fl)
        frow["request_id"] = "r1"
        trace_out_lines.append(json.dumps(frow, sort_keys=True))
    for dec_idx, tok_val in enumerate((61, 62, 63)):
        trace_out_lines.append(
            json.dumps(
                {
                    "phase": "decode",
                    "request_id": "r1",
                    "routing": last_routing,
                    "row_type": "forward-token",
                    "schema": "simllm-preplay-trace-v1",
                    "token_id": tok_val,
                    "token_index": dec_idx,
                },
                sort_keys=True,
            )
        )
    trace_out_lines.append(
        json.dumps(
            {
                "decode_forward_token_count": 3,
                "prefill_forward_token_count": 2 * len(base_fwd_lines),
                "request_count": 2,
                "row_type": "footer",
                "schema": "simllm-preplay-trace-v1",
            },
            sort_keys=True,
        )
    )
    two_req_trace.write_text("\n".join(trace_out_lines) + "\n", encoding="utf-8")
    two_sha = _sha256_file(two_req_trace)
    replay_run_path = output_dir / "work/e5_replay_run.json"
    write_preplay_replay_run(
        PreplayReplayRun(
            trace=TraceArtifactReference(
                path=two_req_trace.as_posix(), sha256=two_sha
            ),
            requests=(
                JoinedRequest(
                    request_id="r0",
                    arrived_at_ps=0,
                    output_length=1,
                    stop_reason=StopReason.LENGTH_CAP,
                    output_token_ids=(38,),
                    routing_reference=RoutingReference(
                        trace_sha256=two_sha, request_id="r0"
                    ),
                    bookkeeping_object_id="req:r0",
                ),
                JoinedRequest(
                    request_id="r1",
                    arrived_at_ps=0,
                    output_length=4,
                    stop_reason=StopReason.LENGTH_CAP,
                    output_token_ids=(61, 62, 63, 64),
                    routing_reference=RoutingReference(
                        trace_sha256=two_sha, request_id="r1"
                    ),
                    bookkeeping_object_id="req:r1",
                ),
            ),
        ),
        replay_run_path,
    )

    def _obs_replay(phase: str, eng: Any, st: dict[str, Any]) -> None:
        _obs_guard(phase, eng, st)
        if (
            phase == "submitted"
            and eng.executor.replay is not None
            and len(eng.executor.step_results) == 0
        ):
            # At Step 0 submission, replay.snapshot() must still show 0 served tokens!
            snap = eng.executor.replay.snapshot()
            if any(toks for _, toks in snap.served_token_ids):
                guard_tracker["zero_early_pub_ok"] = False

    cfg_rep_base = VllmPdSessionConfig(
        model=nat_env["checkpoint"],
        model_revision=nat_env["checkpoint_revision"],
        workdir=output_dir / "work/e5_rep_base",
        dims=granite,
        handoff_geometry=geom,
        handoff_policy=DeclaredKvHandoffPolicy(e5_exp["handoff_ps"]),
        prefill_engines=2,
        decode_engines=1,
        tensor_parallel_size=8,
        max_model_len=64,
        num_gpu_blocks_override=64,
        max_num_seqs=1,
        engine_timing="independent",
    )
    with VllmDisaggregatedSession(cfg_rep_base) as s_rb:
        res_rb = s_rb.run_requests(
            (
                VllmPdRequest("r0", p8, 4, 0),
                VllmPdRequest("r1", p8, 4, 0),
            )
        )
    cfg_rep_join = VllmPdSessionConfig(
        model=nat_env["checkpoint"],
        model_revision=nat_env["checkpoint_revision"],
        workdir=output_dir / "work/e5_rep_join",
        dims=granite,
        handoff_geometry=geom,
        handoff_policy=DeclaredKvHandoffPolicy(e5_exp["handoff_ps"]),
        prefill_engines=2,
        decode_engines=1,
        tensor_parallel_size=8,
        max_model_len=64,
        num_gpu_blocks_override=64,
        max_num_seqs=1,
        engine_timing="independent",
        composition=IndependentCompositionPolicy(allow_replay=True),
        replay_run_paths={"simllm-decode-0": replay_run_path.as_posix()},
    )
    with VllmDisaggregatedSession(
        cfg_rep_join, completion_observer=_obs_replay
    ) as s_rj:
        res_rj = s_rj.run_requests(
            (
                VllmPdRequest("r0", p8, 1, 0),
                VllmPdRequest("r1", p8, 4, 0),
            )
        )

    # Paced 2P2D overlapping virtual-delta check.
    paced_sleeps_sec: list[float] = []
    cfg_paced = VllmPdSessionConfig(
        model=nat_env["checkpoint"],
        model_revision=nat_env["checkpoint_revision"],
        workdir=output_dir / "work/e5_paced",
        dims=granite,
        handoff_geometry=geom,
        handoff_policy=DeclaredKvHandoffPolicy(e5_exp["handoff_ps"]),
        prefill_engines=2,
        decode_engines=2,
        tensor_parallel_size=8,
        max_model_len=64,
        num_gpu_blocks_override=64,
        max_num_seqs=1,
        engine_timing="independent",
        executor_mode="paced",
        composition=IndependentCompositionPolicy(
            allow_paced=True, pace_sleep=paced_sleeps_sec.append
        ),
    )
    with VllmDisaggregatedSession(cfg_paced) as s_pc:
        s_pc.run_requests(reqs_2p2d)
        paced_total_ps = s_pc.engine_runtime.total_paced_sleep_ps
        paced_end_ps = s_pc.clock.now_ps
        summed_engine_ps = sum(
            sr.step_latency_ps
            for eng in (*s_pc.prefill_engines, *s_pc.decode_engines)
            for sr in eng.executor.step_results
        )
    sampled_max_rss = max(sampled_max_rss, _current_rss_bytes())

    rep_obs = {
        "r0_early_stop_tokens": list(res_rj.requests[0].decode_token_ids),
        "r1_full_tokens": list(res_rj.requests[1].decode_token_ids),
        "r1_ttft_reduction_ps": (
            res_rb.requests[1].timeline.ttft_ps
            - res_rj.requests[1].timeline.ttft_ps
        ),
    }
    e5_pass = (
        ms_obs == e5_exp["multi_sequence_1p1d_4req_8tok"]
        and rep_obs == e5_exp["replay_early_stop_1_vs_4_tokens"]
        and paced_total_ps == paced_end_ps < summed_engine_ps
    )
    b4_1_ok = (
        ms_obs["1"]["last_completion_ps"]
        > ms_obs["2"]["last_completion_ps"]
        > ms_obs["4"]["last_completion_ps"]
        and ms_obs["2"]["last_completion_ps"] < ms2_ser_end
    )
    b4_2_ok = (
        res_rj.requests[1].timeline.ttft_ps
        < res_rb.requests[1].timeline.ttft_ps
        and rep_obs == e5_exp["replay_early_stop_1_vs_4_tokens"]
    )

    # --- Refusal controls R1-R10 ---
    refusal_results: dict[str, bool] = {}

    def _expect_raise(exc_type: type[BaseException], substr: str, fn: Any) -> bool:
        try:
            fn()
        except exc_type as err:
            return substr in str(err)
        return False

    # R1: default composition=None preserves CORE-68 rejections.
    refusal_results["R1_default_composition_none_preserves_core68_rejections"] = (
        _expect_raise(
            NotImplementedError,
            "CORE-70",
            lambda: VllmPdSessionConfig(
                model=nat_env["checkpoint"],
                workdir=output_dir / "work/r1a",
                dims=granite,
                handoff_geometry=geom,
                handoff_policy=DeclaredKvHandoffPolicy(100_000_000),
                engine_timing="independent",
                max_num_seqs=2,
            ),
        )
        and _expect_raise(
            NotImplementedError,
            "CORE-70",
            lambda: VllmPdSessionConfig(
                model=nat_env["checkpoint"],
                workdir=output_dir / "work/r1b",
                dims=granite,
                handoff_geometry=geom,
                handoff_policy=DeclaredKvHandoffPolicy(100_000_000),
                engine_timing="independent",
                executor_mode="paced",
            ),
        )
    )

    # R2: producer retention without shared PendingKvHandoffPolicy rejects.
    refusal_results[
        "R2_producer_retention_without_shared_pending_handoff_rejects"
    ] = _expect_raise(
        NotImplementedError,
        "PendingKvHandoffPolicy",
        lambda: VllmPdSessionConfig(
            model=nat_env["checkpoint"],
            workdir=output_dir / "work/r2",
            dims=granite,
            handoff_geometry=geom,
            handoff_policy=DeclaredKvHandoffPolicy(100_000_000),
            max_num_seqs=1,
            engine_timing="independent",
            composition=IndependentCompositionPolicy(
                retain_producer_kv_blocks=True
            ),
        ),
    )

    # Helper stub for R3-R6 NativeEngineCompletion checks.
    stub_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tuple(range(8)),
            dims=granite,
            workdir=output_dir / "work/r_stub",
            placement_manifest=PlacementManifest(
                ranks=[RankPlacement(r, "n0", r) for r in range(8)]
            ),
            collective_fixed_cost_envelope="intra-node-fixed-cost-v1",
            collective_fixed_cost_arm="lower",
        )
    )

    def _stub_engine(
        *,
        pp: int = 1,
        async_sched: bool = False,
        spec: object = None,
        structured: bool = False,
        fake_client: bool = False,
    ) -> tuple[Any, Any]:
        clk_s = VirtualClock()
        rt_s = EngineStepRuntime(
            clk_s,
            composition=IndependentCompositionPolicy(allow_multi_sequence=True),
        )
        ex = object.__new__(SimExecutor)
        ex.config = SimExecutorConfig(mode="virtual")
        ex.replay = None
        ex.clock = clk_s
        ex.step_records = []
        ex.step_results = []
        ex.step_sink = stub_sink
        ex.compute_provider = stub_sink.config.provider
        ex.gpu = stub_sink.config.gpu
        ex.host_model = stub_sink.config.host_model
        ex.dims = granite
        ex.token_id = 512
        ex.world_size = 8
        ex._pending_output = None
        ex._runtime = SimpleNamespace(
            is_authority=True,
            clock=clk_s,
            step_records=ex.step_records,
            step_results=ex.step_results,
            step_sink=stub_sink,
            config=ex.config,
            gpu=ex.gpu,
            host_model=ex.host_model,
            step_index=0,
            translator=SimpleNamespace(),
            _validate_host_model_selection=lambda: None,
            translate=lambda so: None,
            settle=lambda *a: None,
            drain=lambda *a: None,
        )
        reqs = {}
        if structured:
            reqs["req-s"] = SimpleNamespace(
                structured_output_request=object(),
                mm_features=None,
                pooling_params=None,
                lora_request=None,
                prompt_embeds=None,
                resumable=False,
            )
        sched = SimpleNamespace(
            requests=reqs,
            schedule=lambda *a: None,
            get_grammar_bitmask=lambda *a: None,
            update_from_output=lambda *a: {},
            has_requests=lambda: False,
        )
        vcfg = SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp,
                data_parallel_size=1,
                tensor_parallel_size=8,
            ),
            scheduler_config=SimpleNamespace(
                async_scheduling=async_sched,
                policy="fcfs",
                max_num_seqs=1,
                enable_chunked_prefill=False,
            ),
            cache_config=SimpleNamespace(
                enable_prefix_caching=False, block_size=16
            ),
            speculative_config=spec,
        )
        core = SimpleNamespace(
            model_executor=ex,
            scheduler=sched,
            async_scheduling=async_sched,
            log_stats=False,
            check_for_draft_tokens=bool(spec),
            post_step=lambda *a: None,
            _should_throttle_prefills=lambda: False,
            capture_iteration_details=lambda *a: None,
            log_error_detail=lambda *a: None,
            _process_aborts_queue=lambda: None,
            _attach_iteration_details=lambda *a: None,
            abort_requests=lambda *a: None,
            reset_prefix_cache=lambda *a: None,
            reset_mm_cache=lambda *a: None,
            reset_encoder_cache=lambda *a: None,
            shutdown=lambda *a: None,
        )
        core.step = lambda: ({}, False)
        core.step_fn = core.step
        if fake_client:
            client: Any = SimpleNamespace(
                engine_core=core,
                get_output=lambda: None,
                abort_requests=lambda *a: None,
            )
        else:
            client = object.__new__(InprocClient)
            client.engine_core = core
        fe = SimpleNamespace(
            engine_core=client,
            vllm_config=vcfg,
            log_stats=False,
            output_processor=SimpleNamespace(
                request_states={},
                process_outputs=lambda *a: None,
                update_scheduler_stats=lambda *a: None,
            ),
            step=list,
            abort_request=lambda *a: None,
            reset_prefix_cache=lambda *a: None,
            reset_mm_cache=lambda *a: None,
            reset_encoder_cache=lambda *a: None,
            sleep=lambda *a: None,
        )
        eng = SimpleNamespace(
            engine_id="stub",
            llm=SimpleNamespace(llm_engine=fe),
            executor=ex,
            step_sink=stub_sink,
        )
        return eng, rt_s

    refusal_results["R3_vllm8_structured_output_rejects_naming_owner"] = (
        _expect_raise(
            NotImplementedError,
            "VLLM-8",
            lambda: NativeEngineCompletion(*_stub_engine(structured=True)),
        )
    )
    refusal_results["R4_vllm8_speculative_decoding_rejects_naming_owner"] = (
        _expect_raise(
            NotImplementedError,
            "VLLM-8",
            lambda: NativeEngineCompletion(*_stub_engine(spec=object())),
        )
    )
    refusal_results["R5_vllm10_pipeline_parallel_and_async_reject_naming_owner"] = (
        _expect_raise(
            NotImplementedError,
            "VLLM-10",
            lambda: NativeEngineCompletion(*_stub_engine(pp=2)),
        )
        and _expect_raise(
            NotImplementedError,
            "VLLM-10",
            lambda: NativeEngineCompletion(*_stub_engine(async_sched=True)),
        )
    )
    orig_pin = indep_mod.PINNED_VLLM_VERSION
    try:
        indep_mod.PINNED_VLLM_VERSION = "0.0.0-invalid"
        r6_ver = _expect_raise(
            NotImplementedError,
            "CORE-70",
            lambda: NativeEngineCompletion(*_stub_engine()),
        )
    finally:
        indep_mod.PINNED_VLLM_VERSION = orig_pin
    r6_cli = _expect_raise(
        NotImplementedError,
        "CORE-70",
        lambda: NativeEngineCompletion(*_stub_engine(fake_client=True)),
    )
    refusal_results["R6_unpinned_vllm_version_or_non_inproc_client_rejects"] = (
        r6_ver and r6_cli
    )

    # R7 + R8: mutation poisoning and close with pending dynamic work or retained send.
    peer_r7, _ = _make_switched_peer_runtime(
        engine_ranks={"e0": (0, 1, 2, 3)}, ranks=4
    )
    rt_r7 = EngineStepRuntime(VirtualClock(), composition=comp_peer)
    rt_r7.register_shared_authority(peer_r7)
    sink_r7 = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1, 2, 3),
            dims=dims_1l,
            workdir=output_dir / "work/r7",
            placement_manifest=pl4,
        )
    )
    rec_r7 = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        num_sampled=1,
        scheduled=[
            ScheduledRequest("r", RequestPhase.PREFILL, 8, context_length=8)
        ],
    )
    dyn_r7 = sink_r7.prepare_dynamic_independent(
        rec_r7, engine_id="e0", composition=comp_peer, shared_peer=peer_r7
    )
    mut_box = [1]
    rt_r7.submit_dynamic(
        "e0",
        rec_r7,
        driver=dyn_r7,
        guard=dyn_r7.validate,
        publish=lambda a, b: sink_r7.publish_dynamic_independent(dyn_r7, rt_r7, a),
        publications=(
            sink_r7.dynamic_publication(dyn_r7),
            PublicationBinding(object(), mut_box, lambda box: tuple(box)),
        ),
    )
    mut_box[0] = 2
    r7_ok = (
        _expect_raise(
            RuntimeError,
            "prepared publication values changed",
            rt_r7.progress_shared,
        )
        and sink_r7.outcomes == []
    )
    refusal_results[
        "R7_pending_mutation_poisons_dynamic_shared_step_without_publication"
    ] = r7_ok

    peer_r8, _ = _make_switched_peer_runtime(
        engine_ranks={"e0": (0, 1, 2, 3)}, ranks=4
    )
    rt_r8 = EngineStepRuntime(VirtualClock(), composition=comp_peer)
    rt_r8.register_shared_authority(peer_r8)
    sink_r8 = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1, 2, 3),
            dims=dims_1l,
            workdir=output_dir / "work/r8",
            placement_manifest=pl4,
        )
    )
    dyn_r8 = sink_r8.prepare_dynamic_independent(
        rec_r7, engine_id="e0", composition=comp_peer, shared_peer=peer_r8
    )
    rt_r8.submit_dynamic(
        "e0",
        rec_r7,
        driver=dyn_r8,
        guard=dyn_r8.validate,
        publish=lambda a, b: sink_r8.publish_dynamic_independent(dyn_r8, rt_r8, a),
        publications=(sink_r8.dynamic_publication(dyn_r8),),
    )
    r8_dyn_ok = (
        _expect_raise(RuntimeError, "CORE-69", rt_r8.close)
        and sink_r8.outcomes == []
    )
    # Retained producer send block active on VllmDisaggregatedSession shutdown rejects CORE-69.
    from simllm.adapters.vllm.pd_connector import SimPdProducerRetentionHandle

    bare_sess = object.__new__(VllmDisaggregatedSession)
    bare_sess._closed = False
    bare_sess._shared_handoff = None
    bare_sess.engine_runtime = EngineStepRuntime(
        VirtualClock(),
        composition=IndependentCompositionPolicy(
            retain_producer_kv_blocks=True
        ),
    )
    bare_sess._completion_bridges = {}
    bare_sess.prefill_engines = []
    bare_sess.decode_engines = []
    h_r8 = SimPdProducerRetentionHandle("simllm-prefill-0", lambda: 0)
    h_r8.retain("r0", "r0-int", [1])
    bare_sess._producer_retentions = {"simllm-prefill-0": h_r8}
    bare_sess._registered_producer_engines = set()
    r8_ret_ok = _expect_raise(RuntimeError, "CORE-69", bare_sess.shutdown)
    refusal_results[
        "R8_close_with_pending_dynamic_work_or_retained_send_rejects_core69"
    ] = (r8_dyn_ok and r8_ret_ok)

    # R9: shared fabric tag collision or invalid endpoint mapping rejects.
    r9_ep_ok = _expect_raise(
        ValueError,
        "out of",
        lambda: SharedCollectiveFabricRuntime(
            _flow_cfg(frozen, 4, 400_000_000_000, budget_ps=50_000_000),
            (str(rnic_bin), "--flow-session"),
            session_id="r9-ep",
            engine_endpoints={"e0": (0, 1, 2, 9)},
        ),
    )
    fab_r9 = SharedCollectiveFabricRuntime(
        _flow_cfg(frozen, 4, 400_000_000_000, budget_ps=50_000_000),
        (str(rnic_bin), "--flow-session"),
        session_id="r9-col",
        engine_endpoints={"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
    )
    rt_r9 = EngineStepRuntime(VirtualClock(), composition=comp_fab)
    rt_r9.register_shared_authority(fab_r9)
    s_r9a = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn",
            tp_ranks=(0, 1, 2, 3),
            dims=dims_1l,
            workdir=output_dir / "work/r9a",
        )
    )
    s_r9b = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn",
            tp_ranks=(0, 1, 2, 3),
            dims=dims_1l,
            workdir=output_dir / "work/r9b",
        )
    )
    r9_col_ok = (
        _expect_raise(
            ValueError,
            "tag collision",
            lambda: _drive_dynamic_step_sequences(
                rt_r9,
                {
                    "e0": (
                        0,
                        s_r9a,
                        None,
                        [
                            lambda idx, now: StepRecord(
                                step_index=idx,
                                virtual_time_ps=now,
                                num_sampled=1,
                                scheduled=[
                                    ScheduledRequest(
                                        "a",
                                        RequestPhase.PREFILL,
                                        8,
                                        context_length=8,
                                    )
                                ],
                            )
                        ],
                        {"composition": comp_fab, "shared_fabric": fab_r9},
                    ),
                    "e1": (
                        0,
                        s_r9b,
                        None,
                        [
                            lambda idx, now: StepRecord(
                                step_index=idx,
                                virtual_time_ps=now,
                                num_sampled=1,
                                scheduled=[
                                    ScheduledRequest(
                                        "b",
                                        RequestPhase.PREFILL,
                                        8,
                                        context_length=8,
                                    )
                                ],
                            )
                        ],
                        {"composition": comp_fab, "shared_fabric": fab_r9},
                    ),
                },
                guard_tracker,
            ),
        )
        and s_r9a.outcomes == []
        and s_r9b.outcomes == []
    )
    refusal_results[
        "R9_shared_fabric_tag_collision_or_invalid_endpoint_mapping_rejects"
    ] = (r9_ep_ok and r9_col_ok)

    # R10: replay unjoined request or token mismatch rejects before mutation.
    with VllmDisaggregatedSession(
        replace(cfg_rep_join, workdir=output_dir / "work/r10_unjoined")
    ) as s_r10a:
        r10_a = (
            _expect_raise(
                RuntimeError,
                "missing from the joined replay",
                lambda: s_r10a.run_requests(
                    (VllmPdRequest("unjoined", p8, 1, 0),)
                ),
            )
            and s_r10a.decode_engines[0].executor.step_results == []
        )
    with VllmDisaggregatedSession(
        replace(cfg_rep_join, workdir=output_dir / "work/r10_mismatch")
    ) as s_r10b:
        r10_b = (
            _expect_raise(
                RuntimeError,
                "max_tokens=1",
                lambda: s_r10b.run_requests((VllmPdRequest("r0", p8, 4, 0),)),
            )
            and s_r10b.decode_engines[0].executor.step_results == []
        )
    refusal_results[
        "R10_replay_unjoined_request_or_token_mismatch_rejects_before_mutation"
    ] = (r10_a and r10_b and not _child_pids_for_self())

    elapsed_wall = time.monotonic() - started_wall
    peak_rss = _peak_rss_bytes(sampled_max_rss)

    g4_ok = (
        guard_tracker["sole_clock_ok"]
        and guard_tracker["zero_early_pub_ok"]
        and guard_tracker["pre_due_checks"] > 0
    )
    g5_ok = (
        guard_tracker["byte_conservation_ok"]
        and guard_tracker["timeline_conservation_ok"]
        and guard_tracker["attribution_conservation_ok"]
        and guard_tracker["zero_active_extents_ok"]
    )
    g7_ok = (
        guard_tracker["dynamic_receipts_checked"] > 0
        and guard_tracker["dynamic_none_while_inflight_ok"]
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
        "G5_byte_packet_request_and_attribution_conservation": g5_ok,
        "G6_native_producer_block_retention_lifecycle": g6_all_ok,
        "G7_zero_constant_prepricing_of_shared_contention": g7_ok,
        "G8_host_wall_and_memory_envelope": g8_ok,
    }
    exact_oracles = {
        "E1_compatibility_baseline": e1_pass,
        "E2_disjoint_shared_collective_fabric": e2_all_match,
        "E3_registration_visibility_and_reducer": e3_pass,
        "E4_native_producer_buffer_retention": e4_pass,
        "E5_multi_sequence_replay_and_paced": e5_pass,
        "E6_shared_peer_packet_isolation": e6_pass,
    }
    behavioral_instances = {
        "B1.1_400g_load_scaling_and_live_granite": b1_1_ok,
        "B1.2_200g_load_scaling_and_live_granite": b1_2_ok,
        "B1.3_400g_message_size_scaling_under_load2": b1_3_ok,
        "B1.4_200g_message_size_scaling_under_load2": b1_4_ok,
        "B1.5_rate_scaling_200g_vs_400g_and_fabric_attribution": b1_5_ok,
        "B1.6_midflight_arrival_late_completion": b1_6_ok,
        "B2.1_peer_packet_2engine_contention_and_live_granite": b2_1_ok,
        "B2.2_peer_packet_midflight_late_completion": b2_2_ok,
        "B2.3_peer_packet_payload_quadrupling_scaling": b2_3_ok,
        "B2.4_peer_packet_rate_halving_kernel_invariance": b2_4_ok,
        "B3.1_tight_retention_delays_r1_vs_unretained_and_ample": b3_1_ok,
        "B3.2_tight_retention_200g_exceeds_400g_stall": b3_2_ok,
        "B3.3_tight_retention_16tok_exceeds_8tok_stall": b3_3_ok,
        "B3.4_destination_port_sharing_2p1d_vs_2p2d_delays_r2": b3_4_ok,
        "B4.1_multiseq_1_2_4_makespan_reduction_and_vs_serialized": b4_1_ok,
        "B4.2_joined_replay_early_stop_reduces_queued_ttft": b4_2_ok,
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
        "task": "CORE-70",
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
            "live_children_after_exit": _child_pids_for_self(),
        },
        "fatal_guards": fatal_guards,
        "exact_oracles": {
            "status": exact_oracles,
            "observations": {
                "E1_compatibility_baseline": e1_obs,
                "E2_disjoint_shared_collective_fabric": e2_obs,
                "E3_registration_visibility_and_reducer": e3_obs,
                "E4_native_producer_buffer_retention": {
                    "tight_retained_cells": tight_cells_obs,
                    "tight_unretained_r1_prefill_eligible_8_200g_ps": (
                        res_unret_8_200.requests[1].timeline.prefill_eligible_at_ps
                    ),
                    "ample_retained_r1_prefill_eligible_8_200g_ps": (
                        res_ample_8_200.requests[1].timeline.prefill_eligible_at_ps
                    ),
                },
                "E5_multi_sequence_replay_and_paced": {
                    "multi_sequence_1p1d_4req_8tok": ms_obs,
                    "serialized_max_num_seqs_2_last_completion_ps": ms2_ser_end,
                    "replay_early_stop_1_vs_4_tokens": rep_obs,
                    "paced_2p2d": {
                        "total_paced_sleep_ps": paced_total_ps,
                        "makespan_ps": paced_end_ps,
                        "sum_engine_step_latencies_ps": summed_engine_ps,
                    },
                },
                "E6_shared_peer_packet_isolation": e6_obs,
            },
        },
        "behavioral_instances": {
            "score": (
                None
                if not all_guards_ok
                else {"passed": behav_passed, "total": len(behavioral_instances)}
            ),
            "status": behavioral_instances,
            "observations": {
                "B1_grid": {
                    f"{rk}_load{ld}_m{m}": row
                    for (rk, ld, m), row in sorted(b1_grid.items())
                },
                "B1_live_granite_tp4": {
                    f"{rk}_load{ld}": row
                    for (rk, ld), row in sorted(live_fab_metrics.items())
                },
                "B1_midflight": {
                    "e0_isolated_completed_at_ps": t0_isolated_fab,
                    "e0_midflight_completed_at_ps": t0_midflight_fab,
                    "e1_arrival_at_ps": 7_200_000,
                },
                "B2_peer_packet": {
                    "isolated_8_nvlink_ps": (
                        sinks_p_iso8["e0"].locality_outcomes[0].nvlink_service_ps
                    ),
                    "contended_8_nvlink_ps": max(
                        sinks_p_c8[e].locality_outcomes[0].nvlink_service_ps
                        for e in ("e0", "e1")
                    ),
                    "contended_32_nvlink_ps": max(
                        sinks_p_c32[e].locality_outcomes[0].nvlink_service_ps
                        for e in ("e0", "e1")
                    ),
                    "contended_slow_8_nvlink_ps": max(
                        sinks_p_slow8[e].locality_outcomes[0].nvlink_service_ps
                        for e in ("e0", "e1")
                    ),
                    "isolated_32_completed_at_ps": (
                        pub_p_iso32["e0"][0].completed_at_ps
                    ),
                    "midflight_32_completed_at_ps": (
                        pub_p_mid32["e0"][0].completed_at_ps
                    ),
                    "live_granite_tp4": {
                        f"load{ld}": row
                        for ld, row in sorted(live_peer_metrics.items())
                    },
                },
                "B3_destination_sharing_2p1d_vs_2p2d": {
                    "disjoint_2p2d_r0_handoff_duration_ps": (
                        res_2p2d_share.requests[0].timeline.handoff.total_ps
                    ),
                    "shared_2p1d_r0_handoff_duration_ps": (
                        res_2p1d_share.requests[0].timeline.handoff.total_ps
                    ),
                    "disjoint_2p2d_r2_prefill_eligible_at_ps": (
                        res_2p2d_share.requests[2].timeline.prefill_eligible_at_ps
                    ),
                    "shared_2p1d_r2_prefill_eligible_at_ps": (
                        res_2p1d_share.requests[2].timeline.prefill_eligible_at_ps
                    ),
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
            "exact_oracles_passed": sum(1 for v in exact_oracles.values() if v),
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
