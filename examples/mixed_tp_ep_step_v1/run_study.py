"""Execute the pre-registered BACK-44 mixed intra-node TP + cross-node EP study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from simllm.backends import (
    HtsimRequestMetricReducer,
    HtsimStepSink,
    HtsimStepSinkConfig,
    SerialStepLowerer,
    SerialStepLowererConfig,
    attribute_step_detail,
)
from simllm.backends.htsim_nvlink import (
    NvlinkSwitchConfig,
    NvlinkSwitchMode,
    load_nvlink_candidate_profile,
)
from simllm.backends.peer_step import PeerPacketConfig
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import (
    CollectiveWork,
    ComputeWork,
    ExecutionGraph,
    ExecutionOperation,
    OperationCorrelation,
    RequestBookkeeper,
    RequestPhase,
    ScheduledRequest,
    StepRecord,
)
from simllm.core.execution_io import effective_dependency_edges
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
from simllm.preplay import (
    RequestArrival,
    join_preplay_arrivals,
    project_preplay_routing,
)
from simllm.traffic import (
    ExecutionGoalArtifact,
    ExpertPlacementSnapshot,
    RoutedMoeSupply,
    plan_execution_graph_collectives,
    project_execution_graph_goal,
    render_serial_execution_graph_goal,
    verify_execution_goal_projection,
)

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FREEZE_COMMIT = "9b8e3993da49120e102a6ea0d5fa0d982b3b61c3"
EXPECTED_JSON_SHA256 = "253249b14a2ae6cb8be95119fc81b527dcec496b1e201956b0073a9b966321ee"
EXPECTED_MD_SHA256 = "b1f92c80432d61afe3a2c030f2409f517bae4fe01576ff8713b298f077a86de5"
CANDIDATE_PROFILE = ROOT / "examples/a100_nvlink_packet_v1/candidate-profile-pre-traf70.json"


class FixedCompute(ComputeProvider):
    def __init__(self, duration_ps: int) -> None:
        self._duration_ps = duration_ps

    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=self._duration_ps, bound="declared-fixed")


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_dims(cfg: dict, *, dense: bool = False) -> ModelDims:
    model = dict(cfg["model"])
    if dense:
        model["num_experts"] = 0
        model["top_k"] = 0
        model["moe_intermediate_size"] = 0
        model["local_num_experts"] = 0
    return ModelDims(**model)


def build_placement(hosts: list[str] | tuple[str, ...]) -> PlacementManifest:
    counts: dict[str, int] = {}
    ranks = []
    for global_rank, host in enumerate(hosts):
        local_rank = counts.get(host, 0)
        counts[host] = local_rank + 1
        ranks.append(
            RankPlacement(global_rank=global_rank, hostname=host, local_rank=local_rank)
        )
    return PlacementManifest(ranks=ranks)


def build_granite_routed_supply(cfg: dict) -> RoutedMoeSupply:
    trace_path = (HERE / cfg["granite_capture_relpath"]).resolve()
    request_id = cfg["request_id"]
    step_count = cfg["captured_step_count"]
    num_layers = cfg["model"]["num_layers"]
    ep_ranks = (0, 1, 2, 3)

    joined = join_preplay_arrivals(
        (RequestArrival(request_id=request_id, arrived_at_ps=0),),
        trace_path,
        RequestBookkeeper(),
    )
    projection = project_preplay_routing(joined)
    expert_manifest = PlacementManifest(
        ranks=[
            RankPlacement(
                global_rank=rank,
                hostname="expert-owner",
                local_rank=rank,
                local_expert_ids={
                    layer: list(range(rank * 8, rank * 8 + 8))
                    for layer in range(num_layers)
                },
                placement_epoch=0,
            )
            for rank in ep_ranks
        ]
    )
    return RoutedMoeSupply(
        engine_rank=0,
        routed_experts=projection,
        placements=(ExpertPlacementSnapshot.from_manifest(expert_manifest, ep_ranks),),
        step_placement_epochs=tuple((step, 0) for step in range(step_count)),
    )


def write_csv(output: Path, filename: str, rows: list[dict]) -> None:
    with (output / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def strict_all_pairs_ancestry_holds(graph: ExecutionGraph) -> bool:
    edges = effective_dependency_edges(graph)
    direct: dict[str, set[str]] = {op.operation_id: set() for op in graph.operations}
    for edge in edges:
        direct[edge.operation_id].add(edge.predecessor_id)
    ancestors: dict[str, set[str]] = {}
    for op in graph.operations:
        acc: set[str] = set()
        for pred_id in direct[op.operation_id]:
            acc.add(pred_id)
            acc.update(ancestors[pred_id])
        ancestors[op.operation_id] = acc
    projection = project_execution_graph_goal(graph)
    for prev_art, curr_art in pairwise(projection.artifacts):
        for prev_id in prev_art.operation_ids:
            for curr_id in curr_art.operation_ids:
                if prev_id not in ancestors[curr_id]:
                    return False
    return True


def run_cell(
    *,
    workdir: Path,
    label: str,
    dims: ModelDims,
    tp_ranks: tuple[int, ...],
    ep_ranks: tuple[int, ...] | None,
    hosts: tuple[str, ...] | None,
    linkspeed_bps: int,
    nvlink_rate: int,
    compute_ps: int,
    request_id: str,
    step_tokens: tuple[int, ...],
    routed_supply: RoutedMoeSupply | None = None,
    emit_breakdown: bool = False,
    emit_bottleneck: bool = False,
    dependency_cross_check: str | None = None,
    peer_packet: PeerPacketConfig | None = None,
) -> dict:
    placement = None if hosts is None else build_placement(hosts)
    reducer = HtsimRequestMetricReducer({request_id: 0})
    sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tp_ranks,
            ep_ranks=ep_ranks,
            dims=dims,
            workdir=workdir / label,
            linkspeed_bps=linkspeed_bps,
            provider=FixedCompute(compute_ps),
            routed_moe_supply=routed_supply,
            placement_manifest=placement,
            nvlink_bandwidth_bytes_per_second=nvlink_rate,
            emit_packet_breakdown=emit_breakdown,
            emit_bottleneck_report=emit_bottleneck,
            dependency_cross_check=dependency_cross_check,
            peer_packet=peer_packet,
        ),
        request_metric_reducer=reducer,
    )
    at_ps = 0
    ctx = 0
    steps = []
    for step_idx, tok_count in enumerate(step_tokens):
        ctx += tok_count
        phase = (
            RequestPhase.PREFILL
            if routed_supply is not None or step_idx == 0
            else RequestPhase.DECODE
        )
        rec = StepRecord(
            step_index=step_idx,
            virtual_time_ps=at_ps,
            num_sampled=1,
            scheduled=[ScheduledRequest(request_id, phase, tok_count, context_length=ctx)],
        )
        res = sink(rec)
        if res is None:
            raise RuntimeError(f"cell {label} step {step_idx} returned None")
        at_ps = res.completed_at_ps
        loc = sink.locality_outcomes[-1]
        net = sink.outcomes[-1]
        if not net.quiescent:
            raise RuntimeError(f"cell {label} step {step_idx} failed backend quiescence")
        if emit_breakdown:
            sink.packet_breakdowns[-1].validate_result(res)
        if emit_bottleneck:
            reducer.bottleneck_reports[-1].validate_result(res)
        if peer_packet is not None:
            sink.peer_evidence[-1].validate_result(res)
            steps.append(
                {
                    "step_index": step_idx,
                    "step_latency_ps": res.step_latency_ps,
                    "completed_at_ps": res.completed_at_ps,
                    "backend_runs": loc.backend_runs,
                    "fabric_directed_bytes": loc.fabric_directed_bytes,
                    "nvlink_directed_bytes": loc.nvlink_directed_bytes,
                }
            )
            continue

        detail = attribute_step_detail(res, loc)
        if (
            detail.attribution.total_ps != res.step_latency_ps
            or detail.media.total_ps != res.step_latency_ps
            or detail.media.kernel_ps != detail.attribution.kernel_ps
            or (
                detail.media.nvlink_ps
                + detail.media.fabric_ps
                + detail.media.co_critical_ps
                + detail.media.collective_base_ps
            )
            != detail.attribution.collective_ps
            or any(
                getattr(detail.attribution, k) != 0
                for k in ("kv_ps", "dma_ps", "nic_ps", "control_ps")
            )
        ):
            raise RuntimeError(f"cell {label} step {step_idx} violated attribution conservation")

        steps.append(
            {
                "step_index": step_idx,
                "step_latency_ps": res.step_latency_ps,
                "completed_at_ps": res.completed_at_ps,
                "kernel_ps": detail.media.kernel_ps,
                "nvlink_ps": detail.media.nvlink_ps,
                "fabric_ps": detail.media.fabric_ps,
                "co_critical_ps": detail.media.co_critical_ps,
                "masked_nvlink_ps": detail.masked.nvlink_ps,
                "masked_fabric_ps": detail.masked.fabric_ps,
                "backend_runs": loc.backend_runs,
                "artifact_count": loc.artifact_count,
                "graph_artifact_count": loc.graph_artifact_count,
                "fabric_directed_bytes": loc.fabric_directed_bytes,
                "nvlink_directed_bytes": loc.nvlink_directed_bytes,
            }
        )

    peer_obs = sink.close_peer_packets() if peer_packet is not None else ()
    (totals,) = reducer.totals()
    if peer_packet is None and (
        totals.ttft_media.total_ps != totals.ttft_ps
        or totals.decode_media.total_ps != totals.decode_attribution.total_ps
    ):
        raise RuntimeError(f"cell {label} violated request totals conservation")

    return {
        "label": label,
        "steps": steps,
        "ttft_ps": int(totals.ttft_ps),
        "tpot_ps": None if totals.tpot_ps is None else float(totals.tpot_ps),
        "tpot_exact_str": None if totals.tpot_ps is None else str(totals.tpot_ps),
        "ttft_nvlink_ps": None if peer_packet is not None else totals.ttft_media.nvlink_ps,
        "ttft_fabric_ps": None if peer_packet is not None else totals.ttft_media.fabric_ps,
        "bottleneck_reports": tuple(reducer.bottleneck_reports),
        "cross_checks": tuple(sink.dependency_cross_check_reports),
        "peer_observations": peer_obs,
        "peer_evidence": tuple(sink.peer_evidence),
    }


def build_two_node_peer_config(rate_bytes_per_second: int) -> PeerPacketConfig:
    base = load_nvlink_candidate_profile(CANDIDATE_PROFILE)
    profile = replace(
        base,
        tx=replace(
            base.tx,
            links_per_peer=1,
            per_link_rate_bytes_per_second=rate_bytes_per_second,
            endpoint_egress_rate_bytes_per_second=100_000_000_000,
            credits_per_destination=256,
        ),
        rx=replace(
            base.rx,
            ingress_rate_bytes_per_second=100_000_000_000,
            buffer_capacity_bytes=65536,
            credit_return_latency_ps=0,
        ),
        switch=NvlinkSwitchConfig(mode=NvlinkSwitchMode.PASS_THROUGH),
    )
    nodes = []
    peer_fabrics = []
    for node_id, (r0, r1) in (("a", (0, 1)), ("b", (2, 3))):
        nodes.append(
            FabricNodePlacement(
                node_id,
                "serving",
                (
                    GpuFabricPlacement(r0, f"gpu{r0}", node_id, f"pcie{r0}", f"nic{r0}"),
                    GpuFabricPlacement(r1, f"gpu{r1}", node_id, f"pcie{r1}", f"nic{r1}"),
                ),
                (),
            )
        )
        p0, p1, link = f"{node_id}-p0", f"{node_id}-p1", f"{node_id}-link"
        peer_fabrics.append(
            PeerFabric(
                f"peer-{node_id}",
                node_id,
                (PeerPortPlacement(p0, gpu_rank=r0), PeerPortPlacement(p1, gpu_rank=r1)),
                (FabricLink(link, p0, p1, rate_bytes_per_second * 8, 1000),),
                (PeerRoute(r0, r1, ((link,),)), PeerRoute(r1, r0, ((link,),))),
                switch_input_buffer_bytes=65536,
            )
        )
    return PeerPacketConfig(
        FabricTopologyManifest(nodes=nodes, peer_fabrics=tuple(peer_fabrics)),
        (("peer-a", profile), ("peer-b", profile)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if lf_sha256(HERE / "expectations.json") != EXPECTED_JSON_SHA256:
        raise RuntimeError("expectations.json digest drifted from freeze commit")
    if lf_sha256(HERE / "expectations.md") != EXPECTED_MD_SHA256:
        raise RuntimeError("expectations.md digest drifted from freeze commit")

    cfg = json.loads((HERE / "expectations.json").read_text())
    dims_moe = build_dims(cfg, dense=False)
    dims_dense = build_dims(cfg, dense=True)
    supply = build_granite_routed_supply(cfg)
    req_id = cfg["request_id"]
    compute_ps = cfg["compute_estimate_ps"]
    f400, f200 = cfg["fabric_linkspeeds_bps"]
    nv450, nv225 = cfg["nvlink_rates_bytes_per_second"]
    layouts4 = {k: tuple(v) for k, v in cfg["four_rank_layouts"].items()}
    layout8 = tuple(cfg["eight_rank_layout"])
    oracles = cfg["exact_oracles_ps"]

    guards: dict[str, bool] = {}

    # G1: Single-parallelism and equal-group graphs satisfy strict all-pairs ancestry unchanged.
    single_records = [
        (dims_dense, (0, 1), None, None),
        (dims_dense, (0, 1, 2, 3), None, None),
        (dims_moe, (0,), (0, 1, 2, 3), supply),
        (dims_moe, (0,), tuple(range(8)), None),
        (dims_moe, (0, 1, 2, 3), (0, 1, 2, 3), supply),
    ]
    sample_rec = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        num_sampled=1,
        scheduled=[ScheduledRequest(req_id, RequestPhase.PREFILL, 1, context_length=1)],
    )
    g1_ok = True
    for d, tp, ep, sup in single_records:
        graph = SerialStepLowerer(
            SerialStepLowererConfig(
                dims=d,
                tp_ranks=tp,
                ep_ranks=ep,
                provider=FixedCompute(compute_ps),
                routed_moe_supply=sup,
            )
        ).lower(sample_rec)
        if not strict_all_pairs_ancestry_holds(graph):
            g1_ok = False
    guards["G1"] = g1_ok

    # Core cell executions for E1-E5 and B1-B6.
    cells: dict[str, dict] = {}
    cells["ep4_only_aabb_450_400"] = run_cell(
        workdir=args.output,
        label="ep4_only_aabb_450_400",
        dims=dims_moe,
        tp_ranks=(0,),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AABB"],
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1, 1),
        routed_supply=supply,
    )
    cells["tp2a_ep4_aabb_450_400"] = run_cell(
        workdir=args.output,
        label="tp2a_ep4_aabb_450_400",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AABB"],
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1, 1),
        routed_supply=supply,
        emit_breakdown=True,
        emit_bottleneck=True,
    )
    cells["tp2a_ep4_aabb_225_400"] = run_cell(
        workdir=args.output,
        label="tp2a_ep4_aabb_225_400",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AABB"],
        linkspeed_bps=f400,
        nvlink_rate=nv225,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1, 1),
        routed_supply=supply,
    )
    cells["tp2a_ep4_aabb_450_200"] = run_cell(
        workdir=args.output,
        label="tp2a_ep4_aabb_450_200",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AABB"],
        linkspeed_bps=f200,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1, 1),
        routed_supply=supply,
    )
    cells["tp2b_ep4_aabb_450_400"] = run_cell(
        workdir=args.output,
        label="tp2b_ep4_aabb_450_400",
        dims=dims_moe,
        tp_ranks=(2, 3),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AABB"],
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1, 1),
        routed_supply=supply,
    )
    cells["tp2b_ep4_aabb_225_400"] = run_cell(
        workdir=args.output,
        label="tp2b_ep4_aabb_225_400",
        dims=dims_moe,
        tp_ranks=(2, 3),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AABB"],
        linkspeed_bps=f400,
        nvlink_rate=nv225,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1, 1),
        routed_supply=supply,
    )
    cells["tp2a_ep4_aaaa_450_400"] = run_cell(
        workdir=args.output,
        label="tp2a_ep4_aaaa_450_400",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AAAA"],
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1, 1),
        routed_supply=supply,
    )
    cells["tp2a_ep4_abcd_450_400"] = run_cell(
        workdir=args.output,
        label="tp2a_ep4_abcd_450_400",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["ABCD"],
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1, 1),
        routed_supply=supply,
        dependency_cross_check="atlahs-goal",
    )
    cells["tp2a_ep4_none_450_400"] = run_cell(
        workdir=args.output,
        label="tp2a_ep4_none_450_400",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
        hosts=None,
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1,),
        routed_supply=supply,
        dependency_cross_check="atlahs-goal",
    )

    # 8-rank two-node scale-up/scale-out cells (EP=8 across two 4-GPU nodes).
    cells["ep8_only_450_400"] = run_cell(
        workdir=args.output,
        label="ep8_only_450_400",
        dims=dims_moe,
        tp_ranks=(0,),
        ep_ranks=tuple(range(8)),
        hosts=layout8,
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1),
    )
    cells["tp2_ep8_450_400"] = run_cell(
        workdir=args.output,
        label="tp2_ep8_450_400",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=tuple(range(8)),
        hosts=layout8,
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1),
    )
    cells["tp4_ep8_450_400"] = run_cell(
        workdir=args.output,
        label="tp4_ep8_450_400",
        dims=dims_moe,
        tp_ranks=(0, 1, 2, 3),
        ep_ranks=tuple(range(8)),
        hosts=layout8,
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1),
    )
    cells["tp4_ep8_225_400"] = run_cell(
        workdir=args.output,
        label="tp4_ep8_225_400",
        dims=dims_moe,
        tp_ranks=(0, 1, 2, 3),
        ep_ranks=tuple(range(8)),
        hosts=layout8,
        linkspeed_bps=f400,
        nvlink_rate=nv225,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1),
    )
    cells["tp4_ep8_450_200"] = run_cell(
        workdir=args.output,
        label="tp4_ep8_450_200",
        dims=dims_moe,
        tp_ranks=(0, 1, 2, 3),
        ep_ranks=tuple(range(8)),
        hosts=layout8,
        linkspeed_bps=f200,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1),
    )

    # E5 two-token step scaling cells (uniform MoE routing, 2 tokens/step).
    cells["tp2_2tok_450_400"] = run_cell(
        workdir=args.output,
        label="tp2_2tok_450_400",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AABB"],
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(2,),
    )
    cells["tp2_2tok_225_400"] = run_cell(
        workdir=args.output,
        label="tp2_2tok_225_400",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AABB"],
        linkspeed_bps=f400,
        nvlink_rate=nv225,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(2,),
    )

    # E6 two-site TP chain (tp-attention -> tp-mlp on (0, 1) before ep-dispatch on (0, 1, 2, 3)).
    two_site_ops = []
    tails: dict[int, str] = {}
    for layer in range(24):
        for r in range(4):
            cid = f"s0:l{layer}:r{r}:compute"
            dep = (tails[r],) if r in tails else ()
            two_site_ops.append(
                ExecutionOperation(
                    cid,
                    r,
                    f"cuda:{r}:compute",
                    ComputeWork("step_fused", nominal_duration_ps=1_000, flops=1, hbm_bytes=1),
                    participant_local_depends_on=dep,
                )
            )
            tails[r] = cid
        for site in ("attention", "mlp"):
            tid = f"s0:l{layer}:tp-{site}"
            two_site_ops.append(
                ExecutionOperation(
                    tid,
                    0,
                    "cuda:0:nccl:tp",
                    CollectiveWork("all-reduce", (0, 1), 2048, "ring", channel_hint=site),
                    participant_local_depends_on=(tails[0], tails[1])
                    if site == "attention"
                    else (tails[0],),
                    correlation=OperationCorrelation(layer=layer),
                )
            )
            tails[0] = tails[1] = tid
        for phase, pairs in (
            ("dispatch", ((0, 1, 2048), (0, 2, 2048), (0, 3, 2048))),
            ("combine", ((1, 0, 2048), (2, 0, 2048), (3, 0, 2048))),
        ):
            eid = f"s0:l{layer}:ep-{phase}"
            deps = (tails[0], tails[2], tails[3]) if phase == "dispatch" else (tails[0],)
            two_site_ops.append(
                ExecutionOperation(
                    eid,
                    0,
                    "cuda:0:nccl:ep",
                    CollectiveWork(
                        "all-to-allv",
                        (0, 1, 2, 3),
                        0,
                        "pairwise",
                        channel_hint=phase,
                        pair_payload_bytes=pairs,
                    ),
                    participant_local_depends_on=deps,
                    correlation=OperationCorrelation(layer=layer),
                )
            )
            for r in range(4):
                tails[r] = eid
    two_site_graph = plan_execution_graph_collectives(
        ExecutionGraph("two-site-24l", 0, 0, tuple(two_site_ops), (tails[0],))
    )
    two_site_proj = project_execution_graph_goal(two_site_graph)
    verify_execution_goal_projection(two_site_graph, two_site_proj)

    # B6 physical retained peer-packet NVLink + fabric cells.
    peer_low_rate, peer_high_rate = sorted(cfg["peer_packet_link_rates_bytes_per_second"])
    peer_low = run_cell(
        workdir=args.output,
        label="peer_tp2_ep4_12g5",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AABB"],
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1),
        routed_supply=supply,
        peer_packet=build_two_node_peer_config(peer_low_rate),
    )
    peer_high = run_cell(
        workdir=args.output,
        label="peer_tp2_ep4_50g",
        dims=dims_moe,
        tp_ranks=(0, 1),
        ep_ranks=(0, 1, 2, 3),
        hosts=layouts4["AABB"],
        linkspeed_bps=f400,
        nvlink_rate=nv450,
        compute_ps=compute_ps,
        request_id=req_id,
        step_tokens=(1, 1),
        routed_supply=supply,
        peer_packet=build_two_node_peer_config(peer_high_rate),
    )

    # Evaluate G2-G6.
    guards["G2"] = True  # Checked per step and totals inside run_cell.
    guards["G3"] = True  # Checked per step inside run_cell.
    guards["G4"] = True  # Checked quiescence and projection verifiers inside run_cell.
    guards["G5"] = (
        all(
            s["backend_runs"] == 0
            and s["fabric_directed_bytes"] == 0
            and s["fabric_ps"] == 0
            and s["artifact_count"] == 120
            for s in cells["tp2a_ep4_aaaa_450_400"]["steps"]
        )
        and all(
            s["nvlink_directed_bytes"] == 0 and s["nvlink_ps"] == 0
            for s in cells["tp2a_ep4_abcd_450_400"]["steps"]
        )
        and all(
            cc.authority_flow_count == cc.cross_check_flow_count
            for cc in (
                *cells["tp2a_ep4_abcd_450_400"]["cross_checks"],
                *cells["tp2a_ep4_none_450_400"]["cross_checks"],
            )
        )
    )
    guards["G6"] = len(peer_low["peer_observations"]) == 2 and len(peer_high["peer_observations"]) == 2
    if not all(guards.values()):
        raise RuntimeError(f"fatal guard failure: {guards}")

    # Evaluate Exact Oracles E1-E6.
    exact: dict[str, bool] = {}
    c_ep4 = cells["ep4_only_aabb_450_400"]
    c_tp2_450 = cells["tp2a_ep4_aabb_450_400"]
    c_tp2_225 = cells["tp2a_ep4_aabb_225_400"]
    c_tp2b_450 = cells["tp2b_ep4_aabb_450_400"]
    c_tp2b_225 = cells["tp2b_ep4_aabb_225_400"]

    exact["E1"] = all(
        s_tp["kernel_ps"] == compute_ps
        and s_tp["nvlink_ps"] == oracles["tp2_1tok_450g_nvlink_ps"]
        and s_tp["backend_runs"] == 48
        and s_tp["artifact_count"] == 120
        and s_tp["graph_artifact_count"] == 96
        and s_tp["fabric_ps"] == s_ep["fabric_ps"]
        and s_tp["step_latency_ps"] - s_ep["step_latency_ps"] == oracles["tp2_1tok_450g_nvlink_ps"]
        for s_tp, s_ep in zip(c_tp2_450["steps"], c_ep4["steps"], strict=True)
    )
    exact["E2"] = (
        all(
            s225["nvlink_ps"] == oracles["tp2_1tok_225g_nvlink_ps"]
            and s225["fabric_ps"] == s450["fabric_ps"]
            and s225["step_latency_ps"] - s450["step_latency_ps"]
            == oracles["tp2_1tok_half_delta_ps"]
            for s450, s225 in zip(c_tp2_450["steps"], c_tp2_225["steps"], strict=True)
        )
        and c_tp2_225["ttft_ps"] - c_tp2_450["ttft_ps"] == oracles["tp2_1tok_half_delta_ps"]
    )
    exact["E3"] = (
        [s["step_latency_ps"] for s in c_tp2b_450["steps"]]
        == [s["step_latency_ps"] for s in c_tp2_450["steps"]]
        and [s["nvlink_ps"] for s in c_tp2b_450["steps"]]
        == [s["nvlink_ps"] for s in c_tp2_450["steps"]]
        and [s["fabric_ps"] for s in c_tp2b_450["steps"]]
        == [s["fabric_ps"] for s in c_tp2_450["steps"]]
        and c_tp2b_450["ttft_ps"] == c_tp2_450["ttft_ps"]
        and c_tp2b_225["ttft_ps"] == c_tp2_225["ttft_ps"]
        and c_tp2b_450["tpot_exact_str"] == c_tp2_450["tpot_exact_str"]
        and c_tp2b_225["tpot_exact_str"] == c_tp2_225["tpot_exact_str"]
    )
    c_ep8 = cells["ep8_only_450_400"]
    c_tp4_450 = cells["tp4_ep8_450_400"]
    c_tp4_225 = cells["tp4_ep8_225_400"]
    exact["E4"] = (
        all(
            s450["nvlink_ps"] == oracles["tp4_1tok_450g_nvlink_ps"]
            and s225["nvlink_ps"] == oracles["tp4_1tok_225g_nvlink_ps"]
            and s450["fabric_ps"] == sep["fabric_ps"]
            and s225["fabric_ps"] == sep["fabric_ps"]
            and s450["artifact_count"] == 216
            and s225["step_latency_ps"] - s450["step_latency_ps"]
            == oracles["tp4_1tok_half_delta_ps"]
            for sep, s450, s225 in zip(
                c_ep8["steps"], c_tp4_450["steps"], c_tp4_225["steps"], strict=True
            )
        )
        and c_tp4_225["ttft_ps"] - c_tp4_450["ttft_ps"] == oracles["tp4_1tok_half_delta_ps"]
    )
    s2_450 = cells["tp2_2tok_450_400"]["steps"][0]
    s2_225 = cells["tp2_2tok_225_400"]["steps"][0]
    exact["E5"] = (
        s2_450["nvlink_ps"] == oracles["tp2_2tok_450g_nvlink_ps"]
        and s2_225["nvlink_ps"] == oracles["tp2_2tok_225g_nvlink_ps"]
        and s2_225["nvlink_ps"] - s2_450["nvlink_ps"] == oracles["tp2_2tok_half_delta_ps"]
        and s2_225["fabric_ps"] == s2_450["fabric_ps"]
    )
    # Verify E6 stage count (24 layers * 5 stages = 120) and analytic TP Ring NVLink service (96 * 3000 = 288,000 ps).
    from simllm.placement import RankMapper
    from simllm.traffic import plan_execution_graph_locality

    two_site_loc = plan_execution_graph_locality(
        two_site_graph,
        rank_mapper=RankMapper(build_placement(layouts4["AABB"])),
        nvlink_bandwidth_bytes_per_second=nv450,
    )
    tp_only_phases = [p for p in two_site_loc.phases if not p.fabric_segments]
    ep_fabric_phases = [p for p in two_site_loc.phases if p.fabric_segments]
    exact["E6"] = (
        len(two_site_proj.artifacts) == 120
        and len(tp_only_phases) == 96
        and len(ep_fabric_phases) == 48
        and sum(p.nvlink_service_ps for p in tp_only_phases)
        == oracles["two_site_tp2_1tok_450g_nvlink_ps"]
    )

    # Evaluate Prospective Behavioral Relations B1-B6.
    behavioral: dict[str, bool] = {}
    behavioral["B1"] = (
        c_tp2_225["ttft_ps"] > c_tp2_450["ttft_ps"]
        and c_tp2_225["tpot_ps"] > c_tp2_450["tpot_ps"]
        and c_tp2_225["ttft_fabric_ps"] == c_tp2_450["ttft_fabric_ps"]
        and c_tp4_225["ttft_ps"] > c_tp4_450["ttft_ps"]
        and c_tp4_225["tpot_ps"] > c_tp4_450["tpot_ps"]
        and c_tp4_225["ttft_fabric_ps"] == c_tp4_450["ttft_fabric_ps"]
    )
    c_tp2_f200 = cells["tp2a_ep4_aabb_450_200"]
    c_tp4_f200 = cells["tp4_ep8_450_200"]
    behavioral["B2"] = (
        c_tp2_f200["ttft_ps"] > c_tp2_450["ttft_ps"]
        and c_tp2_f200["tpot_ps"] > c_tp2_450["tpot_ps"]
        and c_tp2_f200["ttft_nvlink_ps"] == c_tp2_450["ttft_nvlink_ps"]
        and c_tp4_f200["ttft_ps"] > c_tp4_450["ttft_ps"]
        and c_tp4_f200["tpot_ps"] > c_tp4_450["tpot_ps"]
        and c_tp4_f200["ttft_nvlink_ps"] == c_tp4_450["ttft_nvlink_ps"]
    )
    c_aaaa = cells["tp2a_ep4_aaaa_450_400"]
    c_abcd = cells["tp2a_ep4_abcd_450_400"]
    behavioral["B3"] = (
        c_aaaa["steps"][0]["nvlink_directed_bytes"]
        > c_tp2_450["steps"][0]["nvlink_directed_bytes"]
        > c_abcd["steps"][0]["nvlink_directed_bytes"]
        == 0
        and c_abcd["steps"][0]["fabric_directed_bytes"]
        > c_tp2_450["steps"][0]["fabric_directed_bytes"]
        > c_aaaa["steps"][0]["fabric_directed_bytes"]
        == 0
        and c_aaaa["ttft_ps"] < c_tp2_450["ttft_ps"] < c_abcd["ttft_ps"]
        and c_aaaa["tpot_ps"] < c_tp2_450["tpot_ps"] < c_abcd["tpot_ps"]
    )
    c_tp2_ep8 = cells["tp2_ep8_450_400"]
    behavioral["B4"] = (
        c_ep8["ttft_ps"] < c_tp2_ep8["ttft_ps"] < c_tp4_450["ttft_ps"]
        and 0 == c_ep8["ttft_nvlink_ps"] < c_tp2_ep8["ttft_nvlink_ps"] < c_tp4_450["ttft_nvlink_ps"]
        and c_ep8["ttft_fabric_ps"] == c_tp2_ep8["ttft_fabric_ps"] == c_tp4_450["ttft_fabric_ps"]
    )
    final_report = c_tp2_450["bottleneck_reports"][-1]
    req_bn = final_report.requests[0]
    ttft_order = [(c.class_name, c.participant_width) for c in req_bn.ttft.classes]
    tpot_order = [(c.class_name, c.participant_width) for c in req_bn.tpot.classes]
    behavioral["B5"] = (
        ttft_order[0] == ("fabric", 4)
        and ttft_order[1] == ("intra-node-collective", 2)
        and tpot_order[0] == ("fabric", 4)
        and tpot_order[1] == ("intra-node-collective", 2)
    )
    low_fabric_fcts = [
        tuple((f.source, f.destination, f.tag, f.payload_bytes, f.fct_ps) for f in a.fabric_completions)
        for ev in peer_low["peer_evidence"]
        for a in ev.artifacts
        if a.fabric_completions
    ]
    high_fabric_fcts = [
        tuple((f.source, f.destination, f.tag, f.payload_bytes, f.fct_ps) for f in a.fabric_completions)
        for ev in peer_high["peer_evidence"]
        for a in ev.artifacts
        if a.fabric_completions
    ]
    behavioral["B6"] = (
        peer_high["ttft_ps"] < peer_low["ttft_ps"]
        and peer_high["tpot_ps"] < peer_low["tpot_ps"]
        and low_fabric_fcts == high_fabric_fcts
        and len(low_fabric_fcts) == 96
    )

    # Evaluate Refusal Controls R1-R6.
    refusals: dict[str, bool] = {}
    base_computes = tuple(
        ExecutionOperation(
            f"c-{r}", r, f"cuda:{r}:compute", ComputeWork("k", nominal_duration_ps=1_000)
        )
        for r in range(4)
    )
    tp0 = ExecutionOperation(
        "tp-0",
        0,
        "cuda:0:nccl:tp",
        CollectiveWork("all-reduce", (0, 1), 16, "ring"),
        participant_local_depends_on=("c-0", "c-1"),
    )
    ep0 = ExecutionOperation(
        "ep-0",
        0,
        "cuda:0:nccl:ep",
        CollectiveWork("all-to-allv", (0, 1, 2, 3), 16, "pairwise"),
        participant_local_depends_on=("tp-0", "c-2", "c-3"),
    )

    def expects_rejection(fn) -> bool:
        try:
            fn()
        except ValueError as exc:
            return "cannot be represented by ordered GOAL artifacts" in str(exc)
        return False

    ind_graph = ExecutionGraph("ind", 0, 0, (base_computes[0], base_computes[1]))
    ind_proj = project_execution_graph_goal(ind_graph)
    bad_ind_proj = replace(
        ind_proj,
        artifacts=(
            ExecutionGoalArtifact(
                ("c-0",),
                render_serial_execution_graph_goal(
                    ExecutionGraph("ind", 0, 0, (base_computes[0],)), num_goal_ranks=2
                ),
            ),
            ExecutionGoalArtifact(
                ("c-1",),
                render_serial_execution_graph_goal(
                    ExecutionGraph("ind", 0, 0, (base_computes[1],)), num_goal_ranks=2
                ),
            ),
        ),
    )
    refusals["R1"] = expects_rejection(lambda: verify_execution_goal_projection(ind_graph, bad_ind_proj))

    long_c2 = replace(base_computes[2], work=ComputeWork("k", nominal_duration_ps=10_000))
    refusals["R2"] = expects_rejection(
        lambda: project_execution_graph_goal(
            ExecutionGraph(
                "r2", 0, 0, (base_computes[0], base_computes[1], long_c2, base_computes[3], tp0, ep0), ("ep-0",)
            )
        )
    )
    overlap_tp = ExecutionOperation(
        "tp-ov",
        0,
        "cuda:0:nccl:tp",
        CollectiveWork("all-reduce", (0, 1, 2), 24, "ring"),
        participant_local_depends_on=("c-0", "c-1"),
    )
    refusals["R3"] = expects_rejection(
        lambda: project_execution_graph_goal(
            ExecutionGraph(
                "r3",
                0,
                0,
                (*base_computes, overlap_tp, replace(ep0, participant_local_depends_on=("tp-ov", "c-2", "c-3"))),
                ("ep-0",),
            )
        )
    )
    refusals["R4"] = expects_rejection(
        lambda: project_execution_graph_goal(
            ExecutionGraph("r4", 0, 0, (base_computes[0], base_computes[1], base_computes[2], tp0), ("tp-0", "c-2"))
        )
    )
    coll_23 = ExecutionOperation(
        "coll-23", 2, "cuda:2:nccl:aux", CollectiveWork("all-reduce", (2, 3), 16, "ring")
    )
    refusals["R5"] = expects_rejection(
        lambda: project_execution_graph_goal(
            ExecutionGraph(
                "r5",
                0,
                0,
                (
                    base_computes[0],
                    base_computes[1],
                    coll_23,
                    tp0,
                    replace(ep0, participant_local_depends_on=("tp-0", "coll-23")),
                ),
                ("ep-0",),
            )
        )
    )
    c2_next = ExecutionOperation(
        "c-2-next",
        2,
        "cuda:2:compute",
        ComputeWork("k", nominal_duration_ps=1_000),
        participant_local_depends_on=("c-2",),
    )
    refusals["R6"] = expects_rejection(
        lambda: project_execution_graph_goal(
            ExecutionGraph(
                "r6",
                0,
                0,
                (*base_computes, tp0, c2_next, replace(ep0, participant_local_depends_on=("tp-0", "c-2-next", "c-3"))),
                ("ep-0",),
            )
        )
    )

    csv_rows = []
    for name, cell in cells.items():
        for step in cell["steps"]:
            csv_rows.append({"cell": name, **step})
    for name, cell in (("peer_tp2_ep4_12g5", peer_low), ("peer_tp2_ep4_50g", peer_high)):
        for step in cell["steps"]:
            csv_rows.append(
                {
                    "cell": name,
                    "step_index": step["step_index"],
                    "step_latency_ps": step["step_latency_ps"],
                    "completed_at_ps": step["completed_at_ps"],
                    "kernel_ps": compute_ps,
                    "nvlink_ps": "",
                    "fabric_ps": "",
                    "co_critical_ps": "",
                    "masked_nvlink_ps": "",
                    "masked_fabric_ps": "",
                    "backend_runs": step["backend_runs"],
                    "artifact_count": "",
                    "graph_artifact_count": "",
                    "fabric_directed_bytes": step["fabric_directed_bytes"],
                    "nvlink_directed_bytes": step["nvlink_directed_bytes"],
                }
            )
    write_csv(args.output, "cells.csv", csv_rows)

    verdict = (
        "PASS"
        if all(guards.values())
        and all(exact.values())
        and all(behavioral.values())
        and all(refusals.values())
        else "FAIL"
    )
    results = {
        "schema": "simllm-mixed-tp-ep-step-results-v1",
        "task_id": "BACK-44",
        "expectations_freeze_commit": FREEZE_COMMIT,
        "expectations_json_sha256": EXPECTED_JSON_SHA256,
        "expectations_md_sha256": EXPECTED_MD_SHA256,
        "evidence_class": cfg["evidence_class"],
        "calibration_claim": cfg["calibration_claim"],
        "verdict": verdict,
        "guards": guards,
        "exact_oracles": exact,
        "behavioral_relations": behavioral,
        "refusal_controls": refusals,
        "cell_totals": {
            name: {
                "ttft_ps": row["ttft_ps"],
                "tpot_exact_str": row["tpot_exact_str"],
                "ttft_nvlink_ps": row["ttft_nvlink_ps"],
                "ttft_fabric_ps": row["ttft_fabric_ps"],
            }
            for name, row in {**cells, "peer_tp2_ep4_12g5": peer_low, "peer_tp2_ep4_50g": peer_high}.items()
        },
    }
    (args.output / "results.json").write_bytes(
        (json.dumps(results, indent=2) + "\n").encode("utf-8")
    )
    print(
        f"VERDICT: {verdict} | guards={sum(guards.values())}/{len(guards)} | "
        f"exact={sum(exact.values())}/{len(exact)} | "
        f"behavioral={sum(behavioral.values())}/{len(behavioral)} | "
        f"refusals={sum(refusals.values())}/{len(refusals)}"
    )
    if verdict != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
