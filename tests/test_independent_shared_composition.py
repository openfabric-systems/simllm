"""Unit and live integration tests for CORE-70 independent shared composition."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from simllm.backends import (
    SHARED_COLLECTIVE_FABRIC_AUTHORITY,
    SHARED_PEER_PACKET_AUTHORITY,
    SHARED_REGISTRATION_AUTHORITY,
    FlowSessionConfig,
    HtsimRequestMetricReducer,
    HtsimStepSink,
    HtsimStepSinkConfig,
    SharedCollectiveFabricRuntime,
    SharedCollectiveRegistrationAuthority,
    SharedPeerPacketRuntime,
)
from simllm.backends.htsim_nvlink import (
    NvlinkAlignedOptions,
    NvlinkFifoPlacement,
    NvlinkSwitchConfig,
    NvlinkSwitchMode,
    load_nvlink_candidate_profile,
)
from simllm.backends.peer_step import PeerPacketConfig
from simllm.compute import (
    GPU_ENVELOPES,
    HostInitiationModel,
    ModelDims,
    RooflineProvider,
)
from simllm.core import (
    DeclaredKvHandoffPolicy,
    DynamicEngineStepReceipt,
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
    FabricLink,
    FabricNodePlacement,
    FabricTopologyManifest,
    GpuFabricPlacement,
    PeerFabric,
    PeerPortPlacement,
    PeerRoute,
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

REPO_ROOT = Path(__file__).resolve().parents[1]
NVLINK_PROFILE_PATH = (
    REPO_ROOT
    / "examples/a100_nvlink_packet_v1/candidate-profile-pre-traf70.json"
)
TRACE_PATH = REPO_ROOT / "examples/preplay_trace_v1/granite_length_cap.jsonl"
MODEL_ID = "ibm-granite/granite-3.0-1b-a400m-instruct"
MODEL_REVISION = "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"


EFFECTIVE_HW_SHA256 = (
    "252f6a502fe8f0ced3b8848a924a03f27a53acaa9123eea4b692ef7e71c668ae"
)


def _flow_cfg(
    node_count: int,
    link_rate_bps: int,
    *,
    budget_ps: int = 200_000_000,
) -> FlowSessionConfig:
    return FlowSessionConfig(
        profile="rnic-nn",
        node_count=node_count,
        link_rate_bps=link_rate_bps,
        effective_hardware_sha256=EFFECTIVE_HW_SHA256,
        policy_context_token=9001,
        seed=1,
        wall_timeout_s=60.0,
        max_events=1_000_000,
        simulation_budget_ps=budget_ps,
    )


def _find_htsim_rnic() -> str | None:
    env_bin = os.environ.get("SIMLLM_HTSIM_RNIC")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("htsim_rnic")
    if found:
        return found
    candidate = (
        REPO_ROOT
        / "third_party/htsim/sim/_build_rnic/datacenter/htsim_rnic"
    )
    if candidate.is_file():
        return str(candidate)
    return None


def _can_load_live_granite() -> bool:
    try:
        from simllm.adapters.vllm.executor import vllm_is_available
    except Exception:  # noqa: BLE001
        return False
    if not vllm_is_available():
        return False
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            MODEL_ID, "config.json", revision=MODEL_REVISION
        )
        return isinstance(cached, str) and Path(cached).is_file()
    except Exception:  # noqa: BLE001
        return False


def _one_layer_tp4_dims() -> ModelDims:
    return ModelDims(
        num_layers=1,
        hidden_size=1024,
        intermediate_size=2048,
        num_heads=8,
        num_kv_heads=8,
        head_size=128,
        vocab_size=4096,
        dtype_bytes=2,
    )


def _granite_dims() -> ModelDims:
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


def _prompt_tokens(count: int) -> tuple[int, ...]:
    for line in TRACE_PATH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("row_type") == "request":
            return tuple(row["input_token_ids"][:count])
    raise RuntimeError("missing prompt row in granite_length_cap.jsonl")


def _make_switched_peer_runtime(
    *,
    engine_ranks: dict[str, tuple[int, ...]],
    ranks: int = 8,
    rate: int = 25_000_000_000,
    switch_rate: int = 25_000_000_000,
    capture_critical_path: bool = True,
) -> tuple[SharedPeerPacketRuntime, PlacementManifest]:
    ports, links, routes = [], [], []
    for rank in range(ranks):
        ports.extend(
            (
                PeerPortPlacement(f"gpu{rank}-p", gpu_rank=rank),
                PeerPortPlacement(f"switch-p{rank}", switch_id="peer-switch"),
            )
        )
        links.append(
            FabricLink(
                f"link{rank}",
                f"gpu{rank}-p",
                f"switch-p{rank}",
                rate * 8,
                1000,
            )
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
    switch_cfg = NvlinkSwitchConfig(
        mode=NvlinkSwitchMode.QUEUED,
        fifo_placement=NvlinkFifoPlacement.INPUT,
        service_rate_bytes_per_second=switch_rate,
        buffer_capacity_bytes=262_144,
        arbitration="fifo",
        head_of_line_blocking=True,
    )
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
        switch=switch_cfg,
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
    peer_cfg = PeerPacketConfig(
        topology,
        (("peer-domain", profile),),
        options=NvlinkAlignedOptions(),
    )
    shared_peer = SharedPeerPacketRuntime(
        peer_cfg,
        placement,
        engine_ranks=engine_ranks,
        capture_critical_path=capture_critical_path,
    )
    return shared_peer, placement


def _drive_sink_steps(
    runtime: EngineStepRuntime,
    submissions: list[tuple[int, str, HtsimStepSink, StepRecord, dict]],
) -> dict[str, list]:
    """Drive dynamic sink steps over one EngineStepRuntime and check pre-due silence."""
    published: dict[str, list] = {}
    pending_steps: dict[str, object] = {}
    remaining = sorted(submissions, key=lambda row: row[0])
    while remaining or runtime.has_pending_work:
        runtime.progress_shared()
        runtime.complete_due()
        if not remaining and not runtime.has_pending_work:
            break
        while remaining and remaining[0][0] == runtime.clock.now_ps:
            _, eid, sink, rec, kw = remaining.pop(0)
            before_counts = (
                len(sink.outcomes),
                len(sink.locality_outcomes),
                len(sink.collective_registration_outcomes),
                len(sink.packet_breakdowns),
            )
            dyn = sink.prepare_dynamic_independent(rec, engine_id=eid, **kw)
            assert (
                len(sink.outcomes),
                len(sink.locality_outcomes),
                len(sink.collective_registration_outcomes),
                len(sink.packet_breakdowns),
            ) == before_counts

            def _pub(
                resolved,
                res,
                *,
                _eid=eid,
                _sink=sink,
                _dyn=dyn,
            ) -> None:
                out = _sink.publish_dynamic_independent(_dyn, runtime, resolved)
                published.setdefault(_eid, []).append(out)
                pending_steps.pop(_eid, None)

            rcpt = runtime.submit_dynamic(
                eid,
                rec,
                driver=dyn,
                guard=dyn.validate,
                publish=_pub,
                publications=(sink.dynamic_publication(dyn),),
            )
            assert isinstance(rcpt, DynamicEngineStepReceipt)
            if rec.scheduled and (
                kw.get("shared_fabric") is not None
                or kw.get("shared_peer") is not None
            ):
                assert rcpt.completed_at_ps is None
            pending_steps[eid] = (rcpt, sink, before_counts)
            if runtime.next_completion_ps == runtime.clock.now_ps:
                break
        if runtime.next_completion_ps == runtime.clock.now_ps:
            continue
        ext = remaining[0][0] if remaining else None
        nxt = runtime.progress_shared(external_deadline_ps=ext)
        if nxt == runtime.clock.now_ps:
            continue
        for rcpt, sink, counts in pending_steps.values():
            if rcpt.completed_at_ps is None:
                assert (
                    len(sink.outcomes),
                    len(sink.locality_outcomes),
                    len(sink.collective_registration_outcomes),
                    len(sink.packet_breakdowns),
                ) == counts
        candidates = [x for x in (ext, nxt) if x is not None]
        assert candidates, "driver stalled without candidate timestamps"
        runtime.advance_to(min(candidates))
    return published


def test_shared_registration_in_flight_visibility_and_paced_delta(tmp_path):
    assert SHARED_REGISTRATION_AUTHORITY == "simllm-shared-collective-registration-v1"
    reg = SharedCollectiveRegistrationAuthority("nccl-channel-registration-v1")
    sleeps: list[float] = []
    comp = IndependentCompositionPolicy(
        allow_collective_registration=True,
        allow_request_metric_reducer=True,
        allow_paced=True,
        pace_sleep=sleeps.append,
    )
    clock = VirtualClock()
    runtime = EngineStepRuntime(clock, composition=comp, paced=True)
    runtime.register_shared_authority(reg)

    dims = _one_layer_tp4_dims()
    placement = PlacementManifest(
        ranks=[RankPlacement(r, "node-0", r) for r in range(4)]
    )
    reducers = {
        eid: HtsimRequestMetricReducer({f"{eid}-req": arrival})
        for eid, arrival in (("e0", 0), ("e1", 15_000_000))
    }
    sinks = {
        eid: HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0, 1, 2, 3),
                dims=dims,
                workdir=tmp_path / eid,
                provider=RooflineProvider(efficiency=0.7),
                gpu=GPU_ENVELOPES["b100"],
                host_model=HostInitiationModel.ideal(),
                placement_manifest=placement,
                emit_packet_breakdown=True,
            ),
            request_metric_reducer=reducers[eid],
        )
        for eid in ("e0", "e1")
    }
    rec0 = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        num_sampled=1,
        scheduled=[
            ScheduledRequest("e0-req", RequestPhase.PREFILL, 8, context_length=8)
        ],
    )
    rec1 = StepRecord(
        step_index=0,
        virtual_time_ps=15_000_000,
        num_sampled=1,
        scheduled=[
            ScheduledRequest("e1-req", RequestPhase.PREFILL, 8, context_length=8)
        ],
    )
    published = _drive_sink_steps(
        runtime,
        [
            (
                0,
                "e0",
                sinks["e0"],
                rec0,
                {"composition": comp, "shared_registration": reg},
            ),
            (
                15_000_000,
                "e1",
                sinks["e1"],
                rec1,
                {"composition": comp, "shared_registration": reg},
            ),
        ],
    )
    runtime.close()

    # e0 charges 2 * 20,000,000 = 40,000,000 ps on Step 0.
    assert sinks["e0"].collective_registration_outcomes[0].charged_ps == 40_000_000
    # e1 arrives at 15,000,000 ps: its first collective reaches identity 0 after
    # compute_0 (2,624,000 ps) at 17,624,000 ps while e0's first registration
    # [2,624,000, 22,624,000] is still in flight -> waits 5,000,000 ps without double charge!
    assert sinks["e1"].collective_registration_outcomes[0].charged_ps == 0
    assert (
        sinks["e1"].locality_outcomes[0].registration_phase_cost_ps[1]
        == 5_000_000
    )
    t0 = reducers["e0"].totals()[0]
    assert t0.ttft_media.collective_registration_ps == 40_000_000
    # Paced runtime sleeps exact shared virtual-clock delta, less than summed latencies.
    summed = (
        published["e0"][0].step_latency_ps + published["e1"][0].step_latency_ps
    )
    assert runtime.total_paced_sleep_ps == clock.now_ps < summed
    assert len(sleeps) == len(runtime.paced_sleeps_ps)

    # Also check direct reserve_collective exact 15ms -> 5ms visibility boundary.
    direct_reg = SharedCollectiveRegistrationAuthority(
        "nccl-channel-registration-v1"
    )
    from simllm.core import CollectiveWork

    work = CollectiveWork(
        collective="allreduce",
        ranks=(0, 1, 2, 3),
        payload_bytes=16384,
    )
    w0, c0, _ = direct_reg.reserve_collective(
        work, "step-0:layer0_attn_ar", step_index=0, at_ps=0
    )
    assert (w0, c0) == (20_000_000, 20_000_000)
    assert direct_reg.visible_events(15_000_000) == ()
    w1, c1, _ = direct_reg.reserve_collective(
        work, "step-0:layer0_attn_ar", step_index=0, at_ps=15_000_000
    )
    assert (w1, c1) == (5_000_000, 0)
    assert len(direct_reg.visible_events(20_000_000)) == 1


def test_shared_peer_packet_disjoint_and_contended_midflight(tmp_path):
    assert SHARED_PEER_PACKET_AUTHORITY == "simllm-shared-peer-packet-v1"
    dims = _one_layer_tp4_dims()
    comp = IndependentCompositionPolicy(
        allow_peer_packet=True,
        allow_request_metric_reducer=True,
    )

    def _run_peer(
        label: str,
        engine_ranks: dict[str, tuple[int, ...]],
        arrivals: list[tuple[str, int, int]],
        *,
        rate: int = 25_000_000_000,
    ):
        peer, _ = _make_switched_peer_runtime(
            engine_ranks=engine_ranks,
            ranks=8,
            rate=rate,
            switch_rate=rate,
        )
        clock = VirtualClock()
        rt = EngineStepRuntime(clock, composition=comp)
        rt.register_shared_authority(peer)
        sinks = {}
        reducers = {}
        subs = []
        for eid, arr_ps, tokens in arrivals:
            red = HtsimRequestMetricReducer({f"{eid}-r": arr_ps})
            placement = PlacementManifest(
                ranks=[RankPlacement(r, "node-0", r) for r in range(4)]
            )
            sink = HtsimStepSink(
                HtsimStepSinkConfig(
                    profile="rnic-nn-fluid",
                    tp_ranks=(0, 1, 2, 3),
                    dims=dims,
                    workdir=tmp_path / label / eid,
                    provider=RooflineProvider(efficiency=0.7),
                    gpu=GPU_ENVELOPES["b100"],
                    host_model=HostInitiationModel.ideal(),
                    placement_manifest=placement,
                    emit_packet_breakdown=True,
                ),
                request_metric_reducer=red,
            )
            sinks[eid] = sink
            reducers[eid] = red
            rec = StepRecord(
                step_index=0,
                virtual_time_ps=arr_ps,
                num_sampled=1,
                scheduled=[
                    ScheduledRequest(
                        f"{eid}-r",
                        RequestPhase.PREFILL,
                        tokens,
                        context_length=tokens,
                    )
                ],
            )
            subs.append(
                (
                    arr_ps,
                    eid,
                    sink,
                    rec,
                    {"composition": comp, "shared_peer": peer},
                )
            )
        pub = _drive_sink_steps(rt, subs)
        rt.close()
        for sess in peer.domain_sessions:
            for _, snap in sess.port_snapshots(final=True):
                assert snap.live_extent_tokens == ()
                assert snap.live_attempt_tokens == ()
        return pub, sinks, reducers

    # Disjoint (0..3) and (4..7) on 8-GPU switch match isolated 0 ps residual.
    pub_iso, sinks_iso, _ = _run_peer(
        "iso", {"e0": (0, 1, 2, 3)}, [("e0", 0, 8)]
    )
    pub_dis, sinks_dis, red_dis = _run_peer(
        "dis",
        {"e0": (0, 1, 2, 3), "e1": (4, 5, 6, 7)},
        [("e0", 0, 8), ("e1", 0, 8)],
    )
    assert (
        pub_dis["e0"][0].step_latency_ps
        == pub_dis["e1"][0].step_latency_ps
        == pub_iso["e0"][0].step_latency_ps
    )
    assert (
        red_dis["e0"].totals()[0].ttft_media.nvlink_ps
        == sinks_dis["e0"].locality_outcomes[0].nvlink_service_ps
    )

    # Co-resident contention on queued switch ports (0..3), mid-flight arrival, size & rate scaling.
    sinks_q1 = sinks_iso
    _pub_q2, sinks_q2, red_q2 = _run_peer(
        "q2",
        {"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
        [("e0", 0, 8), ("e1", 0, 8)],
    )
    assert (
        sinks_q2["e0"].locality_outcomes[0].nvlink_service_ps
        > sinks_q1["e0"].locality_outcomes[0].nvlink_service_ps
    )
    # Mid-flight: e0 compute_0 is 2,633,000 ps for M=32; e1 arriving at 200,000 ps injects mid-flight.
    pub_q1_32, _sinks_q1_32, _ = _run_peer(
        "q1_32", {"e0": (0, 1, 2, 3)}, [("e0", 0, 32)]
    )
    pub_mid_32, _, _ = _run_peer(
        "mid_32",
        {"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
        [("e0", 0, 32), ("e1", 200_000, 32)],
    )
    assert (
        pub_mid_32["e0"][0].completed_at_ps
        > pub_q1_32["e0"][0].completed_at_ps
    )
    _pub_q2_32, sinks_q2_32, _ = _run_peer(
        "q2_32",
        {"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
        [("e0", 0, 32), ("e1", 0, 32)],
    )
    assert (
        sinks_q2_32["e0"].locality_outcomes[0].nvlink_service_ps
        > sinks_q2["e0"].locality_outcomes[0].nvlink_service_ps
    )
    _pub_slow, sinks_slow, red_slow = _run_peer(
        "q2_slow",
        {"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
        [("e0", 0, 8), ("e1", 0, 8)],
        rate=12_500_000_000,
    )
    assert (
        sinks_slow["e0"].locality_outcomes[0].nvlink_service_ps
        > sinks_q2["e0"].locality_outcomes[0].nvlink_service_ps
    )
    assert (
        red_slow["e0"].totals()[0].ttft_media.kernel_ps
        == red_q2["e0"].totals()[0].ttft_media.kernel_ps
    )


def test_shared_collective_fabric_exact_disjoint_and_contended(tmp_path):
    rnic = _find_htsim_rnic()
    if rnic is None:
        pytest.skip("htsim_rnic binary is not configured")
    assert (
        SHARED_COLLECTIVE_FABRIC_AUTHORITY
        == "simllm-shared-collective-fabric-v1"
    )
    dims = _one_layer_tp4_dims()
    comp = IndependentCompositionPolicy(
        allow_shared_collective_fabric=True,
        allow_request_metric_reducer=True,
    )

    # E2 check at 400G and 200G for M=8 and M=32 + B1 load/midflight check.
    for rate, m_tok, exp_makespan, exp_coll in (
        (400_000_000_000, 8, 31_244_800, 12_998_400),
        (200_000_000_000, 16, 35_244_400, 14_995_200),
        (400_000_000_000, 32, 34_258_000, 14_496_000),
    ):
        fab = SharedCollectiveFabricRuntime(
            _flow_cfg(8, rate),
            (rnic, "--flow-session"),
            session_id=f"dis-{rate}-{m_tok}",
            engine_endpoints={"e0": (0, 1, 2, 3), "e1": (4, 5, 6, 7)},
        )
        clock = VirtualClock()
        rt = EngineStepRuntime(clock, composition=comp)
        rt.register_shared_authority(fab)
        sinks = {}
        reducers = {}
        subs = []
        for eid in ("e0", "e1"):
            red = HtsimRequestMetricReducer({f"{eid}-r": 0})
            sink = HtsimStepSink(
                HtsimStepSinkConfig(
                    profile="rnic-nn",
                    linkspeed_bps=rate,
                    tp_ranks=(0, 1, 2, 3),
                    dims=dims,
                    workdir=tmp_path / f"dis_{rate}_{m_tok}" / eid,
                    provider=RooflineProvider(efficiency=0.7),
                    gpu=GPU_ENVELOPES["b100"],
                    host_model=HostInitiationModel.ideal(),
                    placement_manifest=None,
                    emit_packet_breakdown=True,
                ),
                request_metric_reducer=red,
            )
            sinks[eid] = sink
            reducers[eid] = red
            rec = StepRecord(
                step_index=0,
                virtual_time_ps=0,
                num_sampled=1,
                scheduled=[
                    ScheduledRequest(
                        f"{eid}-r",
                        RequestPhase.PREFILL,
                        m_tok,
                        context_length=m_tok,
                    )
                ],
            )
            subs.append(
                (
                    0,
                    eid,
                    sink,
                    rec,
                    {"composition": comp, "shared_fabric": fab},
                )
            )
        pub = _drive_sink_steps(rt, subs)
        rt.close()
        for eid in ("e0", "e1"):
            assert pub[eid][0].step_latency_ps == exp_makespan
            loc = sinks[eid].locality_outcomes[0]
            assert loc.fabric_phase_service_ps == (
                0,
                exp_coll,
                exp_coll,
            )
            assert sinks[eid].outcomes[0].num_flows == 48

    # Mid-flight late completion (B1.6) & tag-collision refusal (R9).
    fab_mid = SharedCollectiveFabricRuntime(
        _flow_cfg(4, 400_000_000_000),
        (rnic, "--flow-session"),
        session_id="midflight",
        engine_endpoints={"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
        engine_tag_offsets={"e0": 0, "e1": 100_000},
    )
    clock_mid = VirtualClock()
    rt_mid = EngineStepRuntime(clock_mid, composition=comp)
    rt_mid.register_shared_authority(fab_mid)
    subs_mid = []
    for eid, arr in (("e0", 0), ("e1", 7_200_000)):
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn",
                linkspeed_bps=400_000_000_000,
                tp_ranks=(0, 1, 2, 3),
                dims=dims,
                workdir=tmp_path / "mid" / eid,
                provider=RooflineProvider(efficiency=0.7),
                gpu=GPU_ENVELOPES["b100"],
                host_model=HostInitiationModel.ideal(),
                placement_manifest=None,
            )
        )
        rec = StepRecord(
            step_index=0,
            virtual_time_ps=arr,
            num_sampled=1,
            scheduled=[
            ScheduledRequest(
                f"{eid}-r", RequestPhase.PREFILL, 32, context_length=32
            )
        ],
        )
        subs_mid.append(
            (arr, eid, sink, rec, {"composition": comp, "shared_fabric": fab_mid})
        )
    pub_mid = _drive_sink_steps(rt_mid, subs_mid)
    rt_mid.close()
    assert pub_mid["e0"][0].completed_at_ps > 34_258_000

    # R9: invalid endpoint mapping & tag collision refusal.
    with pytest.raises(ValueError, match="out of"):
        SharedCollectiveFabricRuntime(
            _flow_cfg(4, 400_000_000_000),
            (rnic, "--flow-session"),
            session_id="bad-ep",
            engine_endpoints={"e0": (0, 1, 2, 9)},
        )
    fab_col = SharedCollectiveFabricRuntime(
        _flow_cfg(4, 400_000_000_000),
        (rnic, "--flow-session"),
        session_id="tag-collision",
        engine_endpoints={"e0": (0, 1, 2, 3), "e1": (0, 1, 2, 3)},
    )
    clock_col = VirtualClock()
    rt_col = EngineStepRuntime(clock_col, composition=comp)
    rt_col.register_shared_authority(fab_col)
    s0 = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn",
            tp_ranks=(0, 1, 2, 3),
            dims=dims,
            workdir=tmp_path / "col0",
        )
    )
    s1 = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn",
            tp_ranks=(0, 1, 2, 3),
            dims=dims,
            workdir=tmp_path / "col1",
        )
    )
    with pytest.raises(ValueError, match="tag collision"):
        _drive_sink_steps(
            rt_col,
            [
                (
                    0,
                    "e0",
                    s0,
                    StepRecord(
                        step_index=0,
                        virtual_time_ps=0,
                        num_sampled=1,
                        scheduled=[
                            ScheduledRequest(
                                "a", RequestPhase.PREFILL, 8, context_length=8
                            )
                        ],
                    ),
                    {"composition": comp, "shared_fabric": fab_col},
                ),
                (
                    0,
                    "e1",
                    s1,
                    StepRecord(
                        step_index=0,
                        virtual_time_ps=0,
                        num_sampled=1,
                        scheduled=[
                            ScheduledRequest(
                                "b", RequestPhase.PREFILL, 8, context_length=8
                            )
                        ],
                    ),
                    {"composition": comp, "shared_fabric": fab_col},
                ),
            ],
        )


def test_dynamic_mutation_poisoning_and_pending_close_refusals(tmp_path):
    dims = _one_layer_tp4_dims()
    comp = IndependentCompositionPolicy(allow_peer_packet=True)
    peer, _ = _make_switched_peer_runtime(
        engine_ranks={"e0": (0, 1, 2, 3)}, ranks=4
    )
    clock = VirtualClock()
    rt = EngineStepRuntime(clock, composition=comp)
    rt.register_shared_authority(peer)
    placement = PlacementManifest(
        ranks=[RankPlacement(r, "node-0", r) for r in range(4)]
    )
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1, 2, 3),
            dims=dims,
            workdir=tmp_path / "mut",
            placement_manifest=placement,
        )
    )
    rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        num_sampled=1,
        scheduled=[
            ScheduledRequest("r", RequestPhase.PREFILL, 8, context_length=8)
        ],
    )
    dyn = sink.prepare_dynamic_independent(
        rec, engine_id="e0", composition=comp, shared_peer=peer
    )
    mutable_box = [1]
    rt.submit_dynamic(
        "e0",
        rec,
        driver=dyn,
        guard=dyn.validate,
        publish=lambda resolved, res: sink.publish_dynamic_independent(
            dyn, rt, resolved
        ),
        publications=(
            sink.dynamic_publication(dyn),
            PublicationBinding(
                object(), mutable_box, lambda box: tuple(box)
            ),
        ),
    )
    # R8: cannot close while dynamic work is pending.
    with pytest.raises(RuntimeError, match="CORE-69"):
        rt.close()
    assert sink.outcomes == []

    # R7: mutating bound pending payload poisons without publication.
    peer2, _ = _make_switched_peer_runtime(
        engine_ranks={"e0": (0, 1, 2, 3)}, ranks=4
    )
    rt2 = EngineStepRuntime(VirtualClock(), composition=comp)
    rt2.register_shared_authority(peer2)
    sink2 = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1, 2, 3),
            dims=dims,
            workdir=tmp_path / "mut2",
            placement_manifest=placement,
        )
    )
    dyn2 = sink2.prepare_dynamic_independent(
        rec, engine_id="e0", composition=comp, shared_peer=peer2
    )
    box2 = [1]
    rt2.submit_dynamic(
        "e0",
        rec,
        driver=dyn2,
        guard=dyn2.validate,
        publish=lambda resolved, res: sink2.publish_dynamic_independent(
            dyn2, rt2, resolved
        ),
        publications=(
            sink2.dynamic_publication(dyn2),
            PublicationBinding(object(), box2, lambda b: tuple(b)),
        ),
    )
    box2[0] = 99
    with pytest.raises(RuntimeError, match="prepared publication values changed"):
        rt2.progress_shared()
    assert sink2.outcomes == []


def test_refusal_controls_without_live_weights(tmp_path):
    from simllm.adapters.vllm.pd_session import VllmPdSessionConfig

    dims = _granite_dims()
    geom = KvHandoffGeometry(24, 8, 64, 2)
    # R1: default composition=None preserves CORE-68 rejections.
    with pytest.raises(NotImplementedError, match="CORE-70"):
        VllmPdSessionConfig(
            model=MODEL_ID,
            workdir=tmp_path / "r1",
            dims=dims,
            handoff_geometry=geom,
            handoff_policy=DeclaredKvHandoffPolicy(100_000_000),
            engine_timing="independent",
            max_num_seqs=2,
        )
    # R2: retain_producer_kv_blocks without shared PendingKvHandoffPolicy rejects.
    with pytest.raises(NotImplementedError, match="PendingKvHandoffPolicy"):
        VllmPdSessionConfig(
            model=MODEL_ID,
            workdir=tmp_path / "r2",
            dims=dims,
            handoff_geometry=geom,
            handoff_policy=DeclaredKvHandoffPolicy(100_000_000),
            max_num_seqs=1,
            engine_timing="independent",
            composition=IndependentCompositionPolicy(
                retain_producer_kv_blocks=True
            ),
        )


def test_live_vllm_producer_retention_multiseq_replay_and_owner_refusals(
    monkeypatch, tmp_path
):
    if not _can_load_live_granite():
        pytest.skip("live vLLM 0.27.1 or cached Granite config unavailable")
    rnic = _find_htsim_rnic()
    if rnic is None:
        pytest.skip("htsim_rnic binary is not configured")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    import simllm.adapters.vllm.independent as indep_mod
    from simllm.adapters.vllm.executor import SimExecutor, SimExecutorConfig
    from simllm.adapters.vllm.independent import NativeEngineCompletion
    from simllm.adapters.vllm.pd_session import (
        VllmDisaggregatedSession,
        VllmPdRequest,
        VllmPdSessionConfig,
    )

    dims = _granite_dims()
    geom = KvHandoffGeometry(24, 8, 64, 2)
    p8 = _prompt_tokens(8)

    # E4 + G6: tight producer retention shifts r1 prefill_eligible_at_ps to r0 C_join (119,587,200 ps).
    deployment = disaggregated_manifests(
        prefill_nodes=1,
        decode_nodes=2,
        gpus_per_node=8,
        render_physical_topology=False,
    )
    handoff = SharedKvHandoffRuntime(
        _flow_cfg(24, 200_000_000_000, budget_ps=2_000_000_000),
        (rnic, "--flow-session"),
        session_id="test-e4-tight",
        deployment=deployment,
        engine_nodes={
            "simllm-prefill-0": "prefill-node-0",
            "simllm-decode-0": "decode-node-0",
            "simllm-decode-1": "decode-node-1",
        },
        pcie_submission_ps=20_000_000,
    )
    observed_prefill_cache: list[tuple[int, str, dict]] = []

    def _obs(phase: str, engine: object, state: dict) -> None:
        if getattr(engine, "engine_id", "") == "simllm-prefill-0":
            observed_prefill_cache.append(
                (engine.executor.clock.now_ps, phase, state["cache"])
            )

    cfg_ret = VllmPdSessionConfig(
        model=MODEL_ID,
        model_revision=MODEL_REVISION,
        workdir=tmp_path / "e4_tight",
        dims=dims,
        handoff_geometry=geom,
        handoff_policy=handoff,
        prefill_engines=1,
        decode_engines=2,
        tensor_parallel_size=8,
        max_model_len=32,
        prefill_num_gpu_blocks_override=2,
        num_gpu_blocks_override=64,
        max_num_seqs=1,
        engine_timing="independent",
        composition=IndependentCompositionPolicy(
            retain_producer_kv_blocks=True
        ),
    )
    with VllmDisaggregatedSession(cfg_ret, completion_observer=_obs) as sess:
        res = sess.run_requests(
            (
                VllmPdRequest("r0", p8, 2, 0),
                VllmPdRequest("r1", p8, 2, 0),
            )
        )
        handle = sess._producer_retentions["simllm-prefill-0"]
        assert len(handle.history) == 2
        assert handle.history[0].retained_at_ps == 95_424_000
        assert handle.history[0].handoff_completed_at_ps == 119_587_200
        assert handle.history[0].released_at_ps == 119_587_200
        assert not handle.has_unreleased_blocks
    assert res.requests[0].timeline.handoff.completed_at_ps == 119_587_200
    assert res.requests[1].timeline.prefill_eligible_at_ps == 119_587_200
    # G6: during [95,424,000, 119,587,200), block 1 stayed ref_cnt == 1 and out of free_queue.
    mid_caches = [
        c
        for ts, ph, c in observed_prefill_cache
        if ts == 95_424_000 and ph == "retired"
    ]
    assert mid_caches
    assert [1, 1] in mid_caches[-1]["blocks"]
    assert 1 not in mid_caches[-1]["free_queue"]

    # E5: joined replay early-stop [38] vs 4-token baseline + R10 refusals.
    trace_sha = (
        __import__("hashlib").sha256(TRACE_PATH.read_bytes()).hexdigest()
    )
    replay_file = tmp_path / "joined_replay.json"
    write_preplay_replay_run(
        PreplayReplayRun(
            trace=TraceArtifactReference(
                path=TRACE_PATH.as_posix(),
                sha256=trace_sha,
            ),
            requests=(
                JoinedRequest(
                    request_id="length-cap",
                    arrived_at_ps=0,
                    output_length=1,
                    output_token_ids=(38,),
                    stop_reason=StopReason.LENGTH_CAP,
                    routing_reference=RoutingReference(
                        trace_sha256=trace_sha,
                        request_id="length-cap",
                    ),
                    bookkeeping_object_id="req:length-cap",
                ),
            ),
        ),
        replay_file,
    )
    comp_rep = IndependentCompositionPolicy(
        allow_replay=True, allow_multi_sequence=True
    )
    cfg_rep = VllmPdSessionConfig(
        model=MODEL_ID,
        model_revision=MODEL_REVISION,
        workdir=tmp_path / "e5_rep",
        dims=dims,
        handoff_geometry=geom,
        handoff_policy=DeclaredKvHandoffPolicy(100_000_000),
        prefill_engines=1,
        decode_engines=1,
        tensor_parallel_size=8,
        max_model_len=64,
        num_gpu_blocks_override=64,
        max_num_seqs=1,
        engine_timing="independent",
        composition=comp_rep,
        replay_run_paths={"simllm-decode-0": replay_file.as_posix()},
    )
    with VllmDisaggregatedSession(cfg_rep) as sess_rep:
        out_rep = sess_rep.run_requests((VllmPdRequest("length-cap", p8, 1, 0),))
        assert out_rep.requests[0].decode_token_ids == (38,)

    # R10: unjoined request & token-count mismatch reject before mutation.
    with VllmDisaggregatedSession(
        replace(cfg_rep, workdir=tmp_path / "r10_unjoined")
    ) as sess_bad1:
        with pytest.raises(RuntimeError, match="missing from the joined replay"):
            sess_bad1.run_requests((VllmPdRequest("unjoined", p8, 1, 0),))
        assert sess_bad1.decode_engines[0].executor.step_results == []

    with VllmDisaggregatedSession(
        replace(cfg_rep, workdir=tmp_path / "r10_mismatch")
    ) as sess_bad2:
        with pytest.raises(RuntimeError, match="max_tokens=1"):
            sess_bad2.run_requests((VllmPdRequest("length-cap", p8, 4, 0),))
        assert sess_bad2.decode_engines[0].executor.step_results == []

    # R3, R4, R5, R6: VLLM-8 / VLLM-10 / pinned-version refusals on NativeEngineCompletion.
    sink_stub = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tuple(range(8)),
            dims=dims,
            workdir=tmp_path / "stub_sink",
            placement_manifest=PlacementManifest(
                ranks=[RankPlacement(r, "n0", r) for r in range(8)]
            ),
            collective_fixed_cost_envelope="intra-node-fixed-cost-v1",
            collective_fixed_cost_arm="lower",
        )
    )

    def _make_fake_engine(*, pp=1, spec=None, structured=False, fake_client=False):
        from vllm.v1.engine.core_client import InprocClient

        clk = VirtualClock()
        rt = EngineStepRuntime(
            clk,
            composition=IndependentCompositionPolicy(allow_multi_sequence=True),
        )
        ex = object.__new__(SimExecutor)
        ex.config = SimExecutorConfig(mode="virtual")
        ex.replay = None
        ex.clock = clk
        ex.step_records = []
        ex.step_results = []
        ex.step_sink = sink_stub
        ex.compute_provider = sink_stub.config.provider
        ex.gpu = sink_stub.config.gpu
        ex.host_model = sink_stub.config.host_model
        ex.dims = dims
        ex.token_id = 512
        ex.world_size = 8
        ex._pending_output = None
        ex._runtime = SimpleNamespace(
            is_authority=True,
            clock=clk,
            step_records=ex.step_records,
            step_results=ex.step_results,
            step_sink=sink_stub,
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
                async_scheduling=False,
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
            async_scheduling=False,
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
            client = SimpleNamespace(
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
            step_sink=sink_stub,
        )
        return eng, rt

    eng_s, rt_s = _make_fake_engine(structured=True)
    with pytest.raises(NotImplementedError, match="VLLM-8"):
        NativeEngineCompletion(eng_s, rt_s)
    eng_sp, rt_sp = _make_fake_engine(spec=object())
    with pytest.raises(NotImplementedError, match="VLLM-8"):
        NativeEngineCompletion(eng_sp, rt_sp)
    eng_pp, rt_pp = _make_fake_engine(pp=2)
    with pytest.raises(NotImplementedError, match="VLLM-10"):
        NativeEngineCompletion(eng_pp, rt_pp)
    eng_fc, rt_fc = _make_fake_engine(fake_client=True)
    with pytest.raises(NotImplementedError, match="CORE-70"):
        NativeEngineCompletion(eng_fc, rt_fc)
    eng_ok, rt_ok = _make_fake_engine()
    monkeypatch.setattr(indep_mod, "PINNED_VLLM_VERSION", "0.0.0-wrong")
    with pytest.raises(NotImplementedError, match="CORE-70"):
        NativeEngineCompletion(eng_ok, rt_ok)
