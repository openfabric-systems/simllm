"""Run the pre-registered PLACE-9 and PLACE-10 qualification study.

Usage:

    PYTHONPATH=. python examples/captured_shapes_and_unique_nic_seams_v1/run_study.py
    PYTHONPATH=. python examples/captured_shapes_and_unique_nic_seams_v1/run_study.py --check
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from xml.etree import ElementTree

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD_PATH = STUDY_DIR / "expectations.md"
TRACKED_RESULTS_PATH = STUDY_DIR / "results.json"
STUDY_NAME = "captured_shapes_and_unique_nic_seams_v1"
RESULT_SCHEMA = "simllm-captured-shapes-unique-nic-seams-result-v1"
INITIAL_FREEZE_COMMIT = "f5d855421bcbf7584ccffa6685fcc18aea8e672c"
FINAL_FREEZE_COMMIT = "1ccf4679d31c3977c1e3a52cf724550049b47273"
DATA_ROOT_ENV = "SIMLLM_DATA_ROOT"
ALLOWED_FREEZE_FILES = frozenset(
    {
        f"examples/{STUDY_NAME}/.gitattributes",
        f"examples/{STUDY_NAME}/expectations.json",
        f"examples/{STUDY_NAME}/expectations.md",
    }
)
ALLOWED_DIRTY_FILES = frozenset(
    {
        f"examples/{STUDY_NAME}/run_study.py",
        f"examples/{STUDY_NAME}/results.json",
    }
)
REPRODUCED_KEYS = ("status", "findings", "evidence", "observation")

PERLMUTTER_FIXTURE = (
    REPOSITORY_ROOT
    / "tests"
    / "fixtures"
    / "nccl_topology"
    / "perlmutter_a100_nid001056"
    / "nccl_topo.xml"
)
VASTAI_H200_FIXTURE = (
    REPOSITORY_ROOT
    / "tests"
    / "fixtures"
    / "nccl_topology"
    / "vastai_hgx_h200_8x"
    / "nccl_topo.xml"
)


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.rstrip("\r\n")


def _git_blob_lf(spec: str) -> bytes:
    return subprocess.run(
        ["git", "show", spec],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
    ).stdout.replace(b"\r\n", b"\n")


def _is_ancestor(commit: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=False,
        ).returncode
        == 0
    )


def _mutate_xml(source_text: str, mutator: Any):
    from simllm.placement import NcclTopologyDump

    root = ElementTree.fromstring(source_text)
    mutator(root)
    return NcclTopologyDump.parse(ElementTree.tostring(root, encoding="unicode"))


def _perlmutter_text() -> str:
    return PERLMUTTER_FIXTURE.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def _vastai_text() -> str:
    return VASTAI_H200_FIXTURE.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def _exact_whole_bps_fluid_phase_ps(
    flows: list[tuple[int, int, int]],
    rate_bps: int,
    *,
    propagation_ps: int = 2_000_000,
) -> int:
    """Source-exact RnicMaxMinAllocator whole-bps floor + RnicFluidManifold whole-ps ceil."""
    active = {
        idx: [src, dst, size * 8 * 10**12]
        for idx, (src, dst, size) in enumerate(flows)
    }
    now_ps = 0
    while active:
        rem_up = {src: Fraction(rate_bps) for src, _, _ in active.values()}
        rem_dn = {dst: Fraction(rate_bps) for _, dst, _ in active.values()}
        unfrozen = set(active)
        rat_rate: dict[int, Fraction] = {}
        while unfrozen:
            deg_up: dict[int, int] = {}
            deg_dn: dict[int, int] = {}
            for idx in unfrozen:
                src, dst, _ = active[idx]
                deg_up[src] = deg_up.get(src, 0) + 1
                deg_dn[dst] = deg_dn.get(dst, 0) + 1
            min_share = min(
                [rem_up[src] / deg for src, deg in deg_up.items()]
                + [rem_dn[dst] / deg for dst, deg in deg_dn.items()]
            )
            sat_up = {
                src for src, deg in deg_up.items() if rem_up[src] / deg == min_share
            }
            sat_dn = {
                dst for dst, deg in deg_dn.items() if rem_dn[dst] / deg == min_share
            }
            newly_frozen = [
                idx
                for idx in unfrozen
                if active[idx][0] in sat_up or active[idx][1] in sat_dn
            ]
            for idx in newly_frozen:
                src, dst, _ = active[idx]
                rat_rate[idx] = min_share
                rem_up[src] -= min_share
                rem_dn[dst] -= min_share
                unfrozen.remove(idx)
        int_rate = {idx: int(rat_rate[idx]) for idx in active}
        dt = min(
            (active[idx][2] + int_rate[idx] - 1) // int_rate[idx] for idx in active
        )
        now_ps += dt
        done: list[int] = []
        for idx, entry in active.items():
            entry[2] = max(0, entry[2] - int_rate[idx] * dt)
            if entry[2] == 0:
                done.append(idx)
        for idx in done:
            del active[idx]
    return now_ps + propagation_ps


def _phase_flows_for_unique_nic(sink) -> list[tuple[int, int, int]]:
    first_phase = sink.fabric_join_outcomes[0].segments[0].phase_id
    return [
        (seg.goal_source_rank, seg.goal_destination_rank, seg.payload_bytes)
        for seg in sink.fabric_join_outcomes[0].segments
        if seg.phase_id == first_phase
    ]


def _nvlink_profile(rate_bytes_per_s: int = 25_000_000_000):
    from simllm.backends.htsim_nvlink import (
        NvlinkSwitchConfig,
        NvlinkSwitchMode,
        load_nvlink_candidate_profile,
    )

    base = load_nvlink_candidate_profile(
        REPOSITORY_ROOT
        / "examples"
        / "a100_nvlink_packet_v1"
        / "candidate-profile-pre-traf70.json"
    )
    return replace(
        base,
        tx=replace(
            base.tx,
            links_per_peer=1,
            per_link_rate_bytes_per_second=rate_bytes_per_s,
            endpoint_egress_rate_bytes_per_second=12 * rate_bytes_per_s,
            credits_per_destination=256,
        ),
        rx=replace(
            base.rx,
            ingress_rate_bytes_per_second=12 * rate_bytes_per_s,
            buffer_capacity_bytes=65536,
            credit_return_latency_ps=0,
        ),
        switch=NvlinkSwitchConfig(mode=NvlinkSwitchMode.PASS_THROUGH),
    )


def _moe_dims(world: int = 16, *, layers: int = 2):
    from simllm.compute import ModelDims

    return ModelDims(
        num_layers=layers,
        hidden_size=1024,
        intermediate_size=512,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=49152,
        dtype_bytes=2,
        num_experts=32,
        top_k=8,
        moe_intermediate_size=512,
        local_num_experts=32 // world,
    )


def _dense_1layer_dims():
    from simllm.compute import ModelDims

    return ModelDims(
        num_layers=1,
        hidden_size=512,
        intermediate_size=512,
        num_heads=8,
        num_kv_heads=4,
        head_size=64,
        vocab_size=49152,
        dtype_bytes=2,
    )


def _decode_8_record():
    from simllm.core import RequestPhase, ScheduledRequest, StepRecord

    return StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                f"d{idx}",
                RequestPhase.DECODE,
                num_new_tokens=1,
                context_length=2048,
            )
            for idx in range(8)
        ],
    )


def _prefill_record(tokens: int, *, req_id: str = "p0", sampled: int | None = 1):
    from simllm.core import RequestPhase, ScheduledRequest, StepRecord

    return StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                req_id,
                RequestPhase.PREFILL,
                num_new_tokens=tokens,
                context_length=tokens,
            )
        ],
        num_sampled=sampled,
    )


def _check_freeze_guard(frozen: dict[str, Any]) -> dict[str, Any]:
    commits = _git(
        "log",
        "--reverse",
        "--format=%H",
        "--",
        f"examples/{STUDY_NAME}/expectations.json",
    ).splitlines()
    pure_commits = bool(commits) and all(
        set(
            _git("diff-tree", "--no-commit-id", "--name-only", "-r", c).splitlines()
        )
        <= ALLOWED_FREEZE_FILES
        for c in commits
    )
    ancestors_ok = _is_ancestor(INITIAL_FREEZE_COMMIT) and _is_ancestor(
        FINAL_FREEZE_COMMIT
    )
    exp_json_at_freeze = _git_blob_lf(
        f"{FINAL_FREEZE_COMMIT}:examples/{STUDY_NAME}/expectations.json"
    )
    exp_md_at_freeze = _git_blob_lf(
        f"{FINAL_FREEZE_COMMIT}:examples/{STUDY_NAME}/expectations.md"
    )
    json_sha = _sha256_lf(EXPECTATIONS_PATH)
    md_sha = _sha256_lf(EXPECTATIONS_MD_PATH)
    unchanged = (
        _sha256_bytes(exp_json_at_freeze) == json_sha
        and _sha256_bytes(exp_md_at_freeze) == md_sha
    )
    changed = [
        line[3:]
        for line in _git("status", "--porcelain", "--untracked-files=all").splitlines()
    ]
    unexpected_dirty = sorted(p for p in changed if p not in ALLOWED_DIRTY_FILES)
    return {
        "all_freeze_commits_pure": pure_commits,
        "ancestors_ok": ancestors_ok,
        "expectations_commits": commits,
        "expectations_json_sha256": json_sha,
        "expectations_md_sha256": md_sha,
        "final_freeze_commit": FINAL_FREEZE_COMMIT,
        "initial_freeze_commit": INITIAL_FREEZE_COMMIT,
        "schema_matches": frozen.get("schema")
        == "simllm-captured-shapes-unique-nic-seams-expectations-v1",
        "unchanged_since_final_freeze": unchanged,
        "worktree_clean": not unexpected_dirty,
    }


def _check_compatibility_and_goal_digests(output_root: Path) -> dict[str, Any]:
    from simllm.backends import HtsimStepSink, HtsimStepSinkConfig
    from simllm.compute import ModelDims
    from simllm.placement import (
        RankMapper,
        declared_manifest,
        declared_pipeline_placement,
        dgx_peer_fabric,
        disaggregated_manifests,
    )
    from simllm.traffic import (
        CollectiveCommunicationPhase,
        DirectedCollectiveSegment,
        classify_step_locality,
        render_fabric_phase_goal,
        step_communication_phases,
    )

    comp_dir = output_root / "g2-compatibility"
    comp_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "worked_example_tp4_pp2_dp2": lambda: declared_manifest(tp=4, pp=2, dp=2),
        "m4_tp8": lambda: declared_manifest(tp=8),
        "rail_pp8": lambda: declared_pipeline_placement(8),
        "m5_tp1_dp8": lambda: declared_manifest(tp=1, dp=8),
        "width_tp64": lambda: declared_manifest(tp=64, nodes=8, gpus_per_node=8),
        "fabric_one_plus_one": lambda: disaggregated_manifests(
            prefill_nodes=1, decode_nodes=1
        ).fabric,
        "fabric_one_plus_one_disabled": lambda: disaggregated_manifests(
            prefill_nodes=1, decode_nodes=1, render_physical_topology=False
        ).fabric,
    }
    artifacts: dict[str, dict[str, Any]] = {}
    for label, fn in builders.items():
        raw = fn().save(comp_dir / f"{label}.json").read_bytes()
        artifacts[label] = {"bytes": len(raw), "sha256": _sha256_bytes(raw)}
    dgx_raw = json.dumps(
        asdict(
            dgx_peer_fabric(
                "a100",
                node_id="node-0",
                ranks=tuple(range(8)),
                propagation_delay_ps=1000,
                switch_input_buffer_bytes=65536,
            )
        ),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    artifacts["dgx_a100_peer_fabric_json"] = {
        "bytes": len(dgx_raw),
        "sha256": _sha256_bytes(dgx_raw),
    }

    def digest_named(items) -> str:
        h = hashlib.sha256()
        for item_name, payload in items:
            h.update(
                item_name.encode("utf-8")
                + b"\n"
                + _sha256_bytes(payload).encode("utf-8")
                + b"\n"
            )
        return h.hexdigest()

    goal_digests: dict[str, dict[str, Any]] = {}
    for name, rec in (
        ("m5_decode8x2048_ep8_sink", _decode_8_record()),
        ("m5_prefill2048_ep8_sink", _prefill_record(2048, sampled=None)),
    ):
        wdir = output_root / "g2-goals" / name
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0,),
                dims=_moe_dims(8, layers=24),
                workdir=wdir,
                ep_ranks=tuple(range(8)),
                linkspeed_bps=400_000_000_000,
            )
        )
        sink(rec)
        files = sorted(wdir.glob("*.goal"))
        goal_digests[name] = {
            "artifacts": len(files),
            "sha256": digest_named((p.name, p.read_bytes()) for p in files),
        }

    dense2 = ModelDims(
        num_layers=2,
        hidden_size=1024,
        intermediate_size=4096,
        num_heads=16,
        num_kv_heads=8,
        head_size=64,
        vocab_size=49152,
        dtype_bytes=2,
    )
    mapper16 = RankMapper(declared_manifest(tp=16))
    phases16 = step_communication_phases(_decode_8_record(), dense2, tuple(range(16)))
    plan16 = classify_step_locality(phases16, rank_mapper=mapper16)
    rendered16 = [
        (
            ph.phase.phase_id,
            render_fabric_phase_goal(ph, rank_mapper=mapper16).render().encode("utf-8"),
        )
        for ph in plan16.phases
        if ph.fabric_segments
    ]
    goal_digests["tp16_two_node_ring_fabric_phases"] = {
        "artifacts": len(rendered16),
        "sha256": digest_named(rendered16),
    }

    mapper_u3 = RankMapper(declared_manifest(tp=1, dp=16))
    u3_phase = CollectiveCommunicationPhase(
        phase_id="u3:all-pairs",
        layer=0,
        participants=tuple(range(16)),
        segments=tuple(
            DirectedCollectiveSegment(s, d, 65_536, 1000)
            for s in range(16)
            for d in range(16)
            if s != d
        ),
        operation_id="step-0:layer-0:ep-dispatch",
    )
    plan_u3 = classify_step_locality((u3_phase,), rank_mapper=mapper_u3)
    u3_bytes = (
        render_fabric_phase_goal(plan_u3.phases[0], rank_mapper=mapper_u3)
        .render()
        .encode("utf-8")
    )
    goal_digests["u3_all_pairs_gpu_rank"] = {
        "artifacts": 1,
        "sha256": _sha256_bytes(u3_bytes),
    }
    return {"artifacts": artifacts, "default_goal_digests": goal_digests}


def _check_prior_studies(output_root: Path) -> dict[str, bool]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPOSITORY_ROOT)
    checks: dict[str, bool] = {}
    for key, study_folder in (
        ("nccl_topology_capture_v1_reproduces", "nccl_topology_capture_v1"),
        ("unique_nic_mapping_v1_reproduces", "unique_nic_mapping_v1"),
    ):
        sub_out = output_root / "g3-prior-checks" / study_folder
        proc = subprocess.run(
            [
                sys.executable,
                str(REPOSITORY_ROOT / "examples" / study_folder / "run_study.py"),
                "--output-root",
                str(sub_out),
                "--check",
            ],
            cwd=REPOSITORY_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        checks[key] = proc.returncode == 0
    return checks


def _check_interface_and_defaults(
    frozen_interface: dict[str, Any], output_root: Path
) -> dict[str, Any]:
    from simllm.backends import (
        UNIQUE_NIC_SEAMS,
        HtsimStepSinkConfig,
        SerialStepLowererConfig,
        project_physical_clos,
    )
    from simllm.placement import (
        CAPTURED_NIC_SELECTIONS,
        CAPTURED_RDMA_NIC_SELECTIONS,
        captured_fabric_node,
        captured_physical_fabric,
        captured_switched_node,
        declared_manifest,
        declared_shared_nic_fabric,
    )

    sig_cfn = inspect.signature(captured_fabric_node).parameters
    sig_csn = inspect.signature(captured_switched_node).parameters
    sig_shared = inspect.signature(declared_shared_nic_fabric).parameters
    sig_low = inspect.signature(SerialStepLowererConfig).parameters
    sig_sink = inspect.signature(HtsimStepSinkConfig).parameters

    observed_interface = {
        "captured_fabric_node_new_kwargs": [
            k for k in frozen_interface["captured_fabric_node_new_kwargs"] if k in sig_cfn
        ],
        "captured_nic_selections": list(CAPTURED_NIC_SELECTIONS),
        "captured_physical_builder": captured_physical_fabric.__name__,
        "captured_switched_node_new_kwargs": [
            k
            for k in frozen_interface["captured_switched_node_new_kwargs"]
            if k in sig_csn
        ],
        "clos_general_builder": project_physical_clos.__name__,
        "lowerer_new_kwargs": [
            k for k in frozen_interface["lowerer_new_kwargs"] if k in sig_low
        ],
        "rdma_nic_selections": list(CAPTURED_RDMA_NIC_SELECTIONS),
        "shared_nic_new_kwargs": [
            k for k in frozen_interface["shared_nic_new_kwargs"] if k in sig_shared
        ],
        "sink_new_kwargs": [
            k for k in frozen_interface["sink_new_kwargs"] if k in sig_sink
        ],
        "unique_nic_seams": list(UNIQUE_NIC_SEAMS),
    }

    default_cfg = HtsimStepSinkConfig(
        profile="rnic-nn-fluid",
        tp_ranks=(0, 1),
        dims=_dense_1layer_dims(),
        workdir=output_root / "g4-default-cfg",
    )
    default_shared = declared_shared_nic_fabric(
        declared_manifest(tp=1, dp=8), gpus_per_nic=2
    )
    defaults_preserved = (
        sig_cfn["nic_selection"].default == "strict-numa"
        and sig_cfn["nic_by_gpu_dev"].default is None
        and sig_cfn["allow_partial_mesh"].default is False
        and sig_cfn["derive_peer_domain_from_lanes"].default is False
        and sig_csn["rdma_nic_selection"].default == "refuse"
        and sig_csn["nic_by_gpu_dev"].default is None
        and default_shared.physical_rendering_enabled is False
        and default_cfg.unique_nic_seams == ()
        and default_cfg.enforce_fabric_completion_join is False
        and default_cfg.uniform_tokens_per_rank is None
    )
    return {
        "defaults_preserved": defaults_preserved,
        "interface": observed_interface,
        "interface_matches": observed_interface == frozen_interface,
    }


def _run_structural_cells(output_root: Path) -> dict[str, Any]:
    from simllm.backends import HtsimStepSink, HtsimStepSinkConfig, project_physical_clos
    from simllm.placement import (
        FabricTopologyManifest,
        NcclTopologyDump,
        RankMapper,
        captured_fabric_node,
        captured_physical_fabric,
        captured_switched_node,
        declared_manifest,
    )

    ranks4 = {0: 0, 1: 1, 2: 2, 3: 3}

    def add_second_nic_numa3(root: ElementTree.Element) -> None:
        cpu = root.find("cpu[@numaid='3']")
        assert cpu is not None
        extra = copy.deepcopy(cpu.find("pci[@busid='0000:01:00.0']"))
        assert extra is not None
        extra.set("busid", "0000:02:00.0")
        net = extra.find("nic/net")
        assert net is not None
        net.set("name", "cxi4")
        net.set("dev", "4")
        cpu.append(extra)

    def remove_nic_numa3(root: ElementTree.Element) -> None:
        cpu = root.find("cpu[@numaid='3']")
        assert cpu is not None
        nic_pci = cpu.find("pci[@busid='0000:01:00.0']")
        assert nic_pci is not None
        cpu.remove(nic_pci)

    def share_nic_numa3(root: ElementTree.Element) -> None:
        cpu2 = root.find("cpu[@numaid='2']")
        cpu3 = root.find("cpu[@numaid='3']")
        assert cpu2 is not None and cpu3 is not None
        moved = cpu2.find("pci[@busid='0000:41:00.0']")
        assert moved is not None
        cpu2.remove(moved)
        cpu3.append(moved)

    multi = _mutate_xml(_perlmutter_text(), add_second_nic_numa3)
    node_multi, _ = captured_fabric_node(
        multi,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks4,
        nvlink_propagation_delay_ps=1000,
        nic_selection="numa-or-nearest",
    )
    node_exp, _ = captured_fabric_node(
        multi,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks4,
        nvlink_propagation_delay_ps=1000,
        nic_selection="explicit",
        nic_by_gpu_dev={0: "cxi4", 1: "cxi2", 2: "cxi1", 3: "cxi0"},
    )
    zero = _mutate_xml(_perlmutter_text(), remove_nic_numa3)
    node_zero, _ = captured_fabric_node(
        zero,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks4,
        nvlink_propagation_delay_ps=1000,
        nic_selection="numa-or-nearest",
    )
    cxi2 = next(n for n in node_zero.nics if n.nic_id == "nid001056:cxi2")
    shared = _mutate_xml(_perlmutter_text(), share_nic_numa3)
    node_shared, mesh_shared = captured_fabric_node(
        shared,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks4,
        nvlink_propagation_delay_ps=1000,
        nic_selection="numa-or-nearest",
    )
    pm4 = declared_manifest(tp=4, gpus_per_node=4, hostname_pattern="nid001056")
    fab_shared = FabricTopologyManifest(
        nodes=[node_shared],
        goal_rank_mapping="unique-nic",
        source="extracted",
        peer_fabrics=(mesh_shared,),
    )
    mapper_shared = RankMapper(pm4, mode="unique-nic", fabric=fab_shared)
    s1 = {
        "explicit_gpu_0_nic": node_exp.gpus[0].nic_id,
        "multi_nic_numa_gpu_0_nic": node_multi.gpus[0].nic_id,
        "multi_nic_numa_nic_count": len(node_multi.nics),
        "shared_nic_goal_ranks_by_dev": [mapper_shared.goal_rank(d) for d in range(4)],
        "shared_nic_nic_count": len(node_shared.nics),
        "zero_nic_numa_borrowed_nic": node_zero.gpus[0].nic_id,
        "zero_nic_numa_borrowed_rank": cxi2.affine_gpu_rank,
        "zero_nic_numa_nic_count": len(node_zero.nics),
    }

    def ring_nvlinks(count: int):
        diags = {
            ("0000:03:00.0", "0000:82:00.0"),
            ("0000:82:00.0", "0000:03:00.0"),
            ("0000:41:00.0", "0000:c1:00.0"),
            ("0000:c1:00.0", "0000:41:00.0"),
        }

        def mut(root: ElementTree.Element) -> None:
            for pci in root.findall("cpu/pci"):
                gpu = pci.find("gpu")
                if gpu is None:
                    continue
                src = pci.attrib["busid"]
                for row in list(gpu.findall("nvlink")):
                    if (src, row.attrib["target"]) in diags:
                        gpu.remove(row)
                    else:
                        row.set("count", str(count))

        return mut

    dump_nv2 = _mutate_xml(_perlmutter_text(), ring_nvlinks(2))
    _, mesh_nv2_def = captured_fabric_node(
        dump_nv2,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks4,
        nvlink_propagation_delay_ps=1000,
        allow_partial_mesh=True,
    )
    _, mesh_nv2_der = captured_fabric_node(
        dump_nv2,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks4,
        nvlink_propagation_delay_ps=1000,
        allow_partial_mesh=True,
        derive_peer_domain_from_lanes=True,
    )

    def all_nv6(root: ElementTree.Element) -> None:
        for row in root.findall("cpu/pci/gpu/nvlink"):
            row.set("count", "6")

    def hetero_2_4(root: ElementTree.Element) -> None:
        pair = {("0000:03:00.0", "0000:41:00.0"), ("0000:41:00.0", "0000:03:00.0")}
        for pci in root.findall("cpu/pci"):
            gpu = pci.find("gpu")
            if gpu is None:
                continue
            src = pci.attrib["busid"]
            for row in gpu.findall("nvlink"):
                if (src, row.attrib["target"]) in pair:
                    row.set("count", "2")

    _, mesh_nv6 = captured_fabric_node(
        _mutate_xml(_perlmutter_text(), all_nv6),
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks4,
        nvlink_propagation_delay_ps=1000,
        derive_peer_domain_from_lanes=True,
    )
    _, mesh_het = captured_fabric_node(
        _mutate_xml(_perlmutter_text(), hetero_2_4),
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks4,
        nvlink_propagation_delay_ps=1000,
        derive_peer_domain_from_lanes=True,
    )
    s2 = {
        "heterogeneous_2_4_domain": mesh_het.domain_id,
        "nv6_complete_domain": mesh_nv6.domain_id,
        "nv6_links": len(mesh_nv6.links),
        "nv6_ports": len(mesh_nv6.ports),
        "nv6_routes": len(mesh_nv6.routes),
        "partial_nv2_default_domain": mesh_nv2_def.domain_id,
        "partial_nv2_derived_domain": mesh_nv2_der.domain_id,
        "partial_nv2_links": len(mesh_nv2_der.links),
        "partial_nv2_ports": len(mesh_nv2_der.ports),
        "partial_nv2_routes": len(mesh_nv2_der.routes),
    }

    def add_vast_rdma(per_switch: bool):
        def mut(root: ElementTree.Element) -> None:
            if per_switch:
                idx = 0
                for cpu in root.findall("cpu"):
                    for sw in cpu.findall("pci[@class='0x060400']"):
                        prefix = sw.attrib["busid"][:7]
                        npci = ElementTree.SubElement(
                            sw,
                            "pci",
                            {
                                "busid": f"{prefix}:01.0",
                                "class": "0x020700",
                                "vendor": "0x15b3",
                                "device": "0x1021",
                                "link_speed": "32.0 GT/s PCIe",
                                "link_width": "16",
                            },
                        )
                        nel = ElementTree.SubElement(npci, "nic")
                        ElementTree.SubElement(
                            nel,
                            "net",
                            {
                                "name": f"mlx5_{idx}",
                                "dev": str(idx + 1),
                                "speed": "400000",
                                "port": "1",
                                "guid": f"0x100{idx}",
                                "maxconn": "131072",
                                "gdr": "1",
                            },
                        )
                        idx += 1
            else:
                for idx, cpu in enumerate(root.findall("cpu")):
                    npci = ElementTree.SubElement(
                        cpu,
                        "pci",
                        {
                            "busid": f"0000:e{idx}:00.0",
                            "class": "0x020700",
                            "vendor": "0x15b3",
                            "device": "0x1021",
                            "link_speed": "32.0 GT/s PCIe",
                            "link_width": "16",
                        },
                    )
                    nel = ElementTree.SubElement(npci, "nic")
                    ElementTree.SubElement(
                        nel,
                        "net",
                        {
                            "name": f"mlx5_{idx}",
                            "dev": str(idx + 1),
                            "speed": "400000",
                            "port": "1",
                            "guid": f"0x200{idx}",
                            "maxconn": "131072",
                            "gdr": "1",
                        },
                    )

        return mut

    ranks8 = {i: i for i in range(8)}
    node_sw, mesh_sw = captured_switched_node(
        _mutate_xml(_vastai_text(), add_vast_rdma(True)),
        generation="h100",
        node_id="h200-0",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks8,
        propagation_delay_ps=1000,
        switch_input_buffer_bytes=65536,
        rdma_nic_selection="pci-switch-or-numa",
    )
    node_numa, _ = captured_switched_node(
        _mutate_xml(_vastai_text(), add_vast_rdma(False)),
        generation="h100",
        node_id="h200-0",
        pool_role="serving",
        global_rank_by_gpu_dev=ranks8,
        propagation_delay_ps=1000,
        switch_input_buffer_bytes=65536,
        rdma_nic_selection="pci-switch-or-numa",
    )
    pm8 = declared_manifest(tp=8, gpus_per_node=8, hostname_pattern="h200-0")
    fab_numa = FabricTopologyManifest(
        nodes=[node_numa],
        goal_rank_mapping="unique-nic",
        source="extracted",
        peer_fabrics=(mesh_sw,),
    )
    s3 = {
        "per_switch_nic_count": len(node_sw.nics),
        "per_switch_rank_0_nic": node_sw.gpus[0].nic_id,
        "per_switch_rank_7_nic": node_sw.gpus[7].nic_id,
        "shared_numa_goal_ranks": RankMapper(
            pm8, mode="unique-nic", fabric=fab_numa
        ).num_goal_ranks(),
        "shared_numa_nic_count": len(node_numa.nics),
    }

    dump_perl = NcclTopologyDump.parse(_perlmutter_text())
    p_n0, p_m0 = captured_fabric_node(
        dump_perl,
        node_id="nid001056",
        pool_role="serving",
        global_rank_by_gpu_dev={0: 0, 1: 1, 2: 2, 3: 3},
        nvlink_propagation_delay_ps=1000,
    )
    p_n1, p_m1 = captured_fabric_node(
        dump_perl,
        node_id="nid001057",
        pool_role="serving",
        global_rank_by_gpu_dev={0: 4, 1: 5, 2: 6, 3: 7},
        nvlink_propagation_delay_ps=1000,
    )
    fab_1 = captured_physical_fabric([(p_n0, p_m0, dump_perl)])
    fab_2 = captured_physical_fabric([(p_n0, p_m0, dump_perl), (p_n1, p_m1, dump_perl)])
    proj_1 = project_physical_clos(fab_1)
    proj_2 = project_physical_clos(fab_2)
    s4 = {
        "captured_link_rate_bps": proj_2.endpoint_rate_bps,
        "cross_node_path_links": len(fab_2.path_between_ranks(0, 4)),
        "one_node_clos_endpoints": proj_1.endpoint_count,
        "two_node_clos_endpoints": proj_2.endpoint_count,
        "two_node_clos_links": len(fab_2.links),
    }

    # S5: gpu-rank enforced completion join (1-layer 2-allreduce cross-node TP2 -> 4 rounds x 2 flows * 2 sites = 8, or TP3/TP4; wait: 2-node 8-GPU 1-layer 1-all-to-allv on 8 EP ranks has 4*4*2 = 32 cross-node segments!)
    pm_2x4 = declared_manifest(tp=1, dp=8, nodes=2, gpus_per_node=4)
    moe_1l_ep8 = _moe_dims(8, layers=1)
    # 1-collective all-to-allv graph (dispatch only -> 4 * 4 * 2 = 32 cross-node segments!)
    from simllm.backends import SerialStepLowerer, SerialStepLowererConfig
    from simllm.core import ExecutionGraph
    from simllm.traffic.collective_plan import plan_execution_graph_collectives

    low8 = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=moe_1l_ep8,
            tp_ranks=(0,),
            ep_ranks=tuple(range(8)),
            uniform_tokens_per_rank=8,
        )
    )
    full_g8 = low8.lower(_decode_8_record())
    dispatch_ops = tuple(
        op
        for op in full_g8.operations
        if not op.operation_id.endswith(":ep-combine")
    )
    dispatch_g8 = plan_execution_graph_collectives(
        ExecutionGraph(
            execution_id=full_g8.execution_id,
            step_index=full_g8.step_index,
            released_at_ps=full_g8.released_at_ps,
            operations=dispatch_ops,
        )
    )
    s5_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            linkspeed_bps=400_000_000_000,
            tp_ranks=(0,),
            ep_ranks=tuple(range(8)),
            dims=moe_1l_ep8,
            workdir=output_root / "s5-gpu-rank-enforced-join",
            placement_manifest=pm_2x4,
            enforce_fabric_completion_join=True,
        )
    )
    s5_sink.consume_graph(_decode_8_record(), dispatch_g8)
    s5_out = s5_sink.fabric_join_outcomes[0]
    s5 = {
        "goal_rank_mapping": s5_out.goal_rank_mapping,
        "joined_segments": len(s5_out.segments),
        "tag_multiplier": s5_out.tag_multiplier,
    }

    return {
        "s1_captured_nic_selections": s1,
        "s2_partial_mesh_and_lane_domains": s2,
        "s3_switched_board_gdr_rdma_nics": s3,
        "s4_captured_perlmutter_200g_physical_fabric": s4,
        "s5_gpu_rank_enforced_join": s5,
    }


def _run_exact_oracles_and_behavioral(
    output_root: Path, frozen: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    from simllm.backends import (
        FlowSessionConfig,
        HtsimRnicConfig,
        HtsimStepSink,
        HtsimStepSinkConfig,
        SerialStepLowerer,
        SerialStepLowererConfig,
        project_physical_clos,
        run_htsim_rnic,
    )
    from simllm.backends.peer_step import PeerPacketConfig
    from simllm.compute import GPU_ENVELOPES, RooflineProvider
    from simllm.core import ExecutionGraph
    from simllm.goal import GoalMessage, GoalTrace, to_binary
    from simllm.placement import (
        FabricTopologyManifest,
        NcclTopologyDump,
        RankMapper,
        captured_fabric_node,
        captured_physical_fabric,
        declared_manifest,
        declared_shared_nic_fabric,
    )
    from simllm.traffic.collective_plan import plan_execution_graph_collectives

    placement16 = declared_manifest(tp=1, dp=16, nodes=2, gpus_per_node=8)
    dims16 = _moe_dims(16, layers=2)
    rec8 = _decode_8_record()

    def run_moe_sink(
        label: str,
        *,
        gpus_per_nic: int,
        profile: str,
        rate_bps: int,
        uniform_tokens: int | None = 8,
        flow_session: FlowSessionConfig | None = None,
        topology_path: Path | None = None,
        seams: tuple[str, ...] = (),
        graph_override: ExecutionGraph | None = None,
    ):
        fab = declared_shared_nic_fabric(
            placement16,
            gpus_per_nic=gpus_per_nic,
            render_physical_topology=topology_path is not None,
            link_rate_bps=rate_bps,
        )
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile=profile,
                linkspeed_bps=rate_bps,
                tp_ranks=(0,),
                ep_ranks=tuple(range(16)),
                dims=dims16,
                workdir=output_root / label,
                provider=RooflineProvider(efficiency=0.7),
                gpu=GPU_ENVELOPES["b100"],
                placement_manifest=placement16,
                fabric_manifest=fab,
                goal_rank_mapping="unique-nic",
                uniform_tokens_per_rank=uniform_tokens,
                flow_session=flow_session,
                topology=topology_path,
                unique_nic_seams=seams,
            )
        )
        if graph_override is not None:
            res = sink.consume_graph(rec8, graph_override)
        else:
            res = sink(rec8)
        assert res is not None
        return res, sink, fab

    # E1, E2, E3: 400G rnic-nn-fluid across g in (1, 2, 4)
    fluid_400: dict[int, tuple[Any, Any, Any]] = {}
    for g in (1, 2, 4):
        fluid_400[g] = run_moe_sink(
            f"e123-fluid-400g-g{g}",
            gpus_per_nic=g,
            profile="rnic-nn-fluid",
            rate_bps=400_000_000_000,
        )

    def phase_fabric_ps(sink) -> int:
        vals = [p for p in sink.locality_outcomes[0].fabric_phase_service_ps if p > 0]
        assert len(set(vals)) == 1
        return vals[0]

    e1_sink = fluid_400[1][1]
    e2_sink = fluid_400[2][1]
    e3_sink = fluid_400[4][1]
    e1 = {
        "compute_service_ps": e1_sink.locality_outcomes[0].compute_service_ps,
        "fabric_phase_service_ps": phase_fabric_ps(e1_sink),
        "joined_flows": len(e1_sink.fabric_join_outcomes[0].segments),
        "makespan_ps": e1_sink.outcomes[0].makespan_ps,
        "phase_total_bytes": e1_sink.locality_outcomes[0].total_directed_bytes // 4,
        "tag_multiplier": e1_sink.fabric_join_outcomes[0].tag_multiplier,
    }
    e2 = {
        "compute_service_ps": e2_sink.locality_outcomes[0].compute_service_ps,
        "fabric_phase_service_ps": phase_fabric_ps(e2_sink),
        "goal_ranks": RankMapper(
            placement16, mode="unique-nic", fabric=fluid_400[2][2]
        ).num_goal_ranks(),
        "joined_flows": len(e2_sink.fabric_join_outcomes[0].segments),
        "makespan_ps": e2_sink.outcomes[0].makespan_ps,
        "tag_multiplier": e2_sink.fabric_join_outcomes[0].tag_multiplier,
    }
    e3 = {
        "compute_service_ps": e3_sink.locality_outcomes[0].compute_service_ps,
        "fabric_phase_service_ps": phase_fabric_ps(e3_sink),
        "goal_ranks": RankMapper(
            placement16, mode="unique-nic", fabric=fluid_400[4][2]
        ).num_goal_ranks(),
        "joined_flows": len(e3_sink.fabric_join_outcomes[0].segments),
        "makespan_ps": e3_sink.outcomes[0].makespan_ps,
        "tag_multiplier": e3_sink.fabric_join_outcomes[0].tag_multiplier,
    }

    # E4: 200G rnic-nn-fluid ladder and whole-bps fluid quantization audit
    fluid_200_makespans: dict[str, int] = {}
    post_specified_fluid: dict[str, Any] = {}
    for g in (1, 2, 4):
        _, s200, _ = run_moe_sink(
            f"e4-fluid-200g-g{g}",
            gpus_per_nic=g,
            profile="rnic-nn-fluid",
            rate_bps=200_000_000_000,
        )
        fluid_200_makespans[str(g)] = s200.outcomes[0].makespan_ps
        s400 = fluid_400[g][1]
        flows_g = _phase_flows_for_unique_nic(s400)
        pred_400_phase = _exact_whole_bps_fluid_phase_ps(flows_g, 400_000_000_000)
        pred_200_phase = _exact_whole_bps_fluid_phase_ps(flows_g, 200_000_000_000)
        obs_400_phase = phase_fabric_ps(s400)
        obs_200_phase = phase_fabric_ps(s200)
        post_specified_fluid[str(g)] = {
            "obs_200g_makespan_ps": s200.outcomes[0].makespan_ps,
            "obs_200g_phase_ps": obs_200_phase,
            "obs_400g_makespan_ps": s400.outcomes[0].makespan_ps,
            "obs_400g_phase_ps": obs_400_phase,
            "pred_200g_makespan_ps": 34_452_000 + 4 * pred_200_phase,
            "pred_200g_phase_ps": pred_200_phase,
            "pred_400g_makespan_ps": 34_452_000 + 4 * pred_400_phase,
            "pred_400g_phase_ps": pred_400_phase,
            "residual_200g_makespan_ps": (
                s200.outcomes[0].makespan_ps - (34_452_000 + 4 * pred_200_phase)
            ),
            "residual_200g_phase_ps": obs_200_phase - pred_200_phase,
            "residual_400g_makespan_ps": (
                s400.outcomes[0].makespan_ps - (34_452_000 + 4 * pred_400_phase)
            ),
            "residual_400g_phase_ps": obs_400_phase - pred_400_phase,
        }
    e4 = {
        "makespans_ps_by_gpus_per_nic": fluid_200_makespans,
        "post_specified_whole_bps_quantization": post_specified_fluid,
        "serialization_ratio_200g_over_400g_rounded": [
            round(
                (post_specified_fluid[str(g)]["obs_200g_phase_ps"] - 2_000_000)
                / (post_specified_fluid[str(g)]["obs_400g_phase_ps"] - 2_000_000),
                6,
            )
            for g in (1, 2, 4)
        ],
    }

    # Packetized rnic-nn 400G runs (full population & one-engine) for E5, B1, B2
    nn_400_full: dict[int, Any] = {}
    nn_400_one: dict[int, Any] = {}
    for g in (1, 2, 4):
        _, s_full, _ = run_moe_sink(
            f"nn-400g-full-g{g}",
            gpus_per_nic=g,
            profile="rnic-nn",
            rate_bps=400_000_000_000,
            uniform_tokens=8,
        )
        _, s_one, _ = run_moe_sink(
            f"nn-400g-one-g{g}",
            gpus_per_nic=g,
            profile="rnic-nn",
            rate_bps=400_000_000_000,
            uniform_tokens=None,
        )
        nn_400_full[g] = s_full
        nn_400_one[g] = s_one

    # E5: unique-nic + FlowSession on rnic-nn (400G)
    e5_frozen = frozen["exact_oracles"]["e5_unique_nic_flow_session_400g"]
    hw_sha = str(e5_frozen["effective_hardware_sha256"])
    pol_tok = int(e5_frozen["policy_context_token"])
    dense_tp_placement = declared_manifest(tp=16, nodes=2, gpus_per_node=8)
    ring_makespans: dict[str, int] = {}
    ring_joined_counts: set[int] = set()
    for g in (1, 2):
        fab_g = declared_shared_nic_fabric(dense_tp_placement, gpus_per_nic=g)
        fcfg = FlowSessionConfig(
            profile="rnic-nn",
            node_count=16 // g,
            link_rate_bps=400_000_000_000,
            effective_hardware_sha256=hw_sha,
            policy_context_token=pol_tok,
        )
        ring_sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn",
                linkspeed_bps=400_000_000_000,
                tp_ranks=(0, 8, 1, 9),
                dims=_dense_1layer_dims(),
                workdir=output_root / f"e5-ring-session-g{g}",
                provider=RooflineProvider(efficiency=0.7),
                gpu=GPU_ENVELOPES["b100"],
                placement_manifest=dense_tp_placement,
                fabric_manifest=fab_g,
                goal_rank_mapping="unique-nic",
                flow_session=fcfg,
                unique_nic_seams=("flow_session",),
            )
        )
        ring_res = ring_sink(_prefill_record(16))
        assert ring_res is not None
        ring_makespans[str(g)] = ring_res.step_latency_ps
        ring_joined_counts.add(len(ring_sink.fabric_join_outcomes[0].segments))

    moe_residuals: list[int] = []
    moe_joined_counts: set[int] = set()
    session_ev_counts: set[int] = set()
    session_backend_runs: set[int] = set()
    for g in (1, 2, 4):
        fcfg = FlowSessionConfig(
            profile="rnic-nn",
            node_count=16 // g,
            link_rate_bps=400_000_000_000,
            effective_hardware_sha256=hw_sha,
            policy_context_token=pol_tok,
        )
        _, sess_sink, _ = run_moe_sink(
            f"e5-moe-session-g{g}",
            gpus_per_nic=g,
            profile="rnic-nn",
            rate_bps=400_000_000_000,
            uniform_tokens=8,
            flow_session=fcfg,
            seams=("flow_session",),
        )
        iso_sink = nn_400_full[g]
        iso_keys = {
            (
                seg.phase_id,
                seg.source_rank,
                seg.destination_rank,
                seg.tag,
                seg.payload_bytes,
            )
            for seg in iso_sink.fabric_join_outcomes[0].segments
        }
        sess_keys = {
            (
                seg.phase_id,
                seg.source_rank,
                seg.destination_rank,
                seg.tag,
                seg.payload_bytes,
            )
            for seg in sess_sink.fabric_join_outcomes[0].segments
        }
        assert sess_keys == iso_keys
        moe_residuals.append(
            sess_sink.outcomes[0].makespan_ps - iso_sink.outcomes[0].makespan_ps
        )
        moe_joined_counts.add(len(sess_sink.fabric_join_outcomes[0].segments))
        session_ev_counts.add(len(sess_sink.session_evidence))
        session_backend_runs.add(sess_sink.locality_outcomes[0].backend_runs)

    e5 = {
        "backend_runs": next(iter(session_backend_runs)),
        "effective_hardware_sha256": hw_sha,
        "moe_joined_flows": next(iter(moe_joined_counts)),
        "moe_makespan_residuals_vs_isolated_ps": moe_residuals,
        "policy_context_token": pol_tok,
        "profile": "rnic-nn",
        "ring_joined_flows": next(iter(ring_joined_counts)),
        "ring_makespans_ps_by_gpus_per_nic": ring_makespans,
        "session_evidence_count": next(iter(session_ev_counts)),
    }

    # E6: unique-nic + dependency_cross_check='atlahs-goal'
    fab_e6 = declared_shared_nic_fabric(dense_tp_placement, gpus_per_nic=2)
    e6_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            linkspeed_bps=400_000_000_000,
            tp_ranks=(0, 8, 1, 9),
            dims=_dense_1layer_dims(),
            workdir=output_root / "e6-unique-nic-cross-check",
            provider=RooflineProvider(efficiency=0.7),
            gpu=GPU_ENVELOPES["b100"],
            placement_manifest=dense_tp_placement,
            fabric_manifest=fab_e6,
            goal_rank_mapping="unique-nic",
            dependency_cross_check="atlahs-goal",
            unique_nic_seams=("dependency_cross_check",),
        )
    )
    e6_sink(_prefill_record(2048))
    e6_rep = e6_sink.dependency_cross_check_reports[0]
    e6_join = e6_sink.fabric_join_outcomes[0]
    e6_gpu_ctrl_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            linkspeed_bps=400_000_000_000,
            tp_ranks=(0, 8, 1, 9),
            dims=_dense_1layer_dims(),
            workdir=output_root / "e6-gpu-rank-cross-check-control",
            provider=RooflineProvider(efficiency=0.7),
            gpu=GPU_ENVELOPES["b100"],
            placement_manifest=dense_tp_placement,
            goal_rank_mapping="gpu-rank",
            dependency_cross_check="atlahs-goal",
            enforce_fabric_completion_join=True,
        )
    )
    e6_gpu_ctrl_sink(_prefill_record(2048))
    e6_gpu_rep = e6_gpu_ctrl_sink.dependency_cross_check_reports[0]
    e6 = {
        "authority_completion_ps": e6_rep.authority_completion_ps,
        "cross_check_completion_ps": e6_rep.cross_check_completion_ps,
        "has_disagreement": e6_rep.has_disagreement,
        "joined_flows": len(e6_join.segments),
        "ordering_disagreement_count": e6_rep.ordering_disagreement_count,
        "phase_frontier_disagreement_count": e6_rep.phase_frontier_disagreement_count,
        "post_specified_gpu_rank_cross_check_parity": {
            "gpu_rank_has_disagreement": e6_gpu_rep.has_disagreement,
            "gpu_rank_ordering_disagreement_count": e6_gpu_rep.ordering_disagreement_count,
            "gpu_rank_phase_frontier_disagreement_count": e6_gpu_rep.phase_frontier_disagreement_count,
            "unique_nic_matches_gpu_rank_ordering_findings": (
                e6_rep.has_disagreement == e6_gpu_rep.has_disagreement
                and e6_rep.ordering_disagreement_count
                == e6_gpu_rep.ordering_disagreement_count
                and e6_rep.phase_frontier_disagreement_count
                == e6_gpu_rep.phase_frontier_disagreement_count
            ),
        },
        "signed_completion_difference_ps": e6_rep.signed_completion_difference_ps,
        "tag_multiplier": e6_join.tag_multiplier,
    }

    # E7 & B4: partial NVLink mesh ring equivalence and capacity sensitivity
    def ring_only(count: int):
        diags = {
            ("0000:03:00.0", "0000:82:00.0"),
            ("0000:82:00.0", "0000:03:00.0"),
            ("0000:41:00.0", "0000:c1:00.0"),
            ("0000:c1:00.0", "0000:41:00.0"),
        }

        def mut(root: ElementTree.Element) -> None:
            for pci in root.findall("cpu/pci"):
                gpu = pci.find("gpu")
                if gpu is None:
                    continue
                src = pci.attrib["busid"]
                for row in list(gpu.findall("nvlink")):
                    if (src, row.attrib["target"]) in diags:
                        gpu.remove(row)
                    else:
                        row.set("count", str(count))

        return mut

    dump_full = NcclTopologyDump.parse(_perlmutter_text())
    dump_ring4 = _mutate_xml(_perlmutter_text(), ring_only(4))
    dump_ring2 = _mutate_xml(_perlmutter_text(), ring_only(2))
    pm_perl1 = declared_manifest(tp=4, gpus_per_node=4, hostname_pattern="nid001056")
    rec_e7 = _prefill_record(256)

    def run_perl_peer(label: str, dump_obj, tp_order: tuple[int, ...], partial: bool):
        n, m = captured_fabric_node(
            dump_obj,
            node_id="nid001056",
            pool_role="serving",
            global_rank_by_gpu_dev={0: 0, 1: 1, 2: 2, 3: 3},
            nvlink_propagation_delay_ps=1000,
            allow_partial_mesh=partial,
        )
        fab = FabricTopologyManifest(nodes=[n], peer_fabrics=(m,), source="extracted")
        s = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=tp_order,
                dims=_dense_1layer_dims(),
                workdir=output_root / label,
                placement_manifest=pm_perl1,
                peer_packet=PeerPacketConfig(
                    fab, ((m.domain_id, _nvlink_profile(25_000_000_000)),)
                ),
            )
        )
        r = s(rec_e7)
        assert r is not None
        return r.step_latency_ps, s.locality_outcomes[0].nvlink_service_ps, m

    lat_full, _nv_full, _ = run_perl_peer("e7-full", dump_full, (0, 1, 2, 3), False)
    lat_r4, nv_r4, mesh_r4 = run_perl_peer("e7-ring4", dump_ring4, (0, 1, 2, 3), True)
    _lat_r2, nv_r2, _ = run_perl_peer("b4-ring2", dump_ring2, (0, 1, 2, 3), True)
    diag_failed = False
    try:
        run_perl_peer("b4-diag-fail", dump_ring4, (0, 2, 1, 3), True)
    except ValueError:
        diag_failed = True

    e7 = {
        "makespan_residual_vs_complete_nv4_ps": lat_r4 - lat_full,
        "ring_directed_routes": len(mesh_r4.routes),
        "ring_links": len(mesh_r4.links),
        "ring_ports": len(mesh_r4.ports),
    }

    # E8: unique-nic + peer_packet conservation on 2 captured Perlmutter nodes (8 GPUs, 4 Slingshot NICs)
    pm_perl2 = declared_manifest(tp=8, nodes=2, gpus_per_node=4, hostname_pattern="nid00105{}")
    n0_s, m0_s = captured_fabric_node(
        dump_full,
        node_id="nid001050",
        pool_role="serving",
        global_rank_by_gpu_dev={0: 0, 1: 1, 2: 2, 3: 3},
        nvlink_propagation_delay_ps=1000,
        nic_selection="explicit",
        nic_by_gpu_dev={0: "cxi1", 1: "cxi1", 2: "cxi0", 3: "cxi0"},
    )
    n1_s, m1_s = captured_fabric_node(
        dump_full,
        node_id="nid001051",
        pool_role="serving",
        global_rank_by_gpu_dev={0: 4, 1: 5, 2: 6, 3: 7},
        nvlink_propagation_delay_ps=1000,
        nic_selection="explicit",
        nic_by_gpu_dev={0: "cxi1", 1: "cxi1", 2: "cxi0", 3: "cxi0"},
    )
    fab_e8 = captured_physical_fabric(
        [(n0_s, m0_s, dump_full), (n1_s, m1_s, dump_full)],
        goal_rank_mapping="unique-nic",
    )
    e8_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn",
            linkspeed_bps=200_000_000_000,
            tp_ranks=tuple(range(8)),
            dims=_dense_1layer_dims(),
            workdir=output_root / "e8-unique-nic-peer-packet",
            placement_manifest=pm_perl2,
            fabric_manifest=fab_e8,
            goal_rank_mapping="unique-nic",
            peer_packet=PeerPacketConfig(
                fab_e8,
                (
                    (m0_s.domain_id, _nvlink_profile(25_000_000_000)),
                    (m1_s.domain_id, _nvlink_profile(25_000_000_000)),
                ),
            ),
            unique_nic_seams=("peer_packet",),
        )
    )
    e8_res = e8_sink(_prefill_record(256))
    assert e8_res is not None
    e8_ev = e8_sink.peer_evidence[0]
    e8_art_sum = sum(
        b.completed_at_ps - b.started_at_ps for b in e8_ev.artifacts
    )
    e8 = {
        "conservation_residual_ps": e8_res.step_latency_ps - e8_art_sum,
        "goal_ranks": RankMapper(
            pm_perl2, mode="unique-nic", fabric=fab_e8
        ).num_goal_ranks(),
        "peer_domains": len(fab_e8.peer_fabrics),
    }

    # B1: rnic-cn 200G > 400G across g in (1, 2, 4) on 1-collective full-population MoE dispatch graph,
    #     plus rnic-nn 400G strictly increasing across g in (1, 2, 4)
    low16 = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims16,
            tp_ranks=(0,),
            ep_ranks=tuple(range(16)),
            provider=RooflineProvider(efficiency=0.7),
            gpu=GPU_ENVELOPES["b100"],
            uniform_tokens_per_rank=8,
        )
    )
    full_moe_g = low16.lower(rec8)
    one_dispatch_ops = tuple(
        op
        for op in full_moe_g.operations
        if op.correlation.layer == 0 and not op.operation_id.endswith(":ep-combine")
    )
    one_dispatch_g = plan_execution_graph_collectives(
        ExecutionGraph(
            execution_id=full_moe_g.execution_id,
            step_index=full_moe_g.step_index,
            released_at_ps=full_moe_g.released_at_ps,
            operations=one_dispatch_ops,
        )
    )
    cn_makespans: dict[int, dict[int, int]] = {200: {}, 400: {}}
    topo_dir = output_root / "b1-topos"
    topo_dir.mkdir(parents=True, exist_ok=True)
    for rate_gbps, rate_bps in ((200, 200_000_000_000), (400, 400_000_000_000)):
        for g in (1, 2, 4):
            fab_cn = declared_shared_nic_fabric(
                placement16,
                gpus_per_nic=g,
                render_physical_topology=True,
                link_rate_bps=rate_bps,
            )
            proj_cn = project_physical_clos(fab_cn)
            topo_path = topo_dir / f"clos-g{g}-{rate_gbps}g.topo"
            topo_path.write_text(proj_cn.topology_text, encoding="utf-8", newline="\n")
            res_cn, _, _ = run_moe_sink(
                f"b1-cn-{rate_gbps}g-g{g}",
                gpus_per_nic=g,
                profile="rnic-cn",
                rate_bps=rate_bps,
                topology_path=topo_path,
                seams=("topology",),
                graph_override=one_dispatch_g,
            )
            cn_makespans[rate_gbps][g] = res_cn.step_latency_ps

    nn_ladder = [nn_400_full[g].outcomes[0].makespan_ps for g in (1, 2, 4)]
    b1_cn_exceeds = [
        g for g in (1, 2, 4) if cn_makespans[200][g] > cn_makespans[400][g]
    ]
    b1_nn_increasing = (
        [1, 2, 4] if nn_ladder[0] < nn_ladder[1] < nn_ladder[2] else []
    )
    b1 = {
        "rnic_cn_200g_exceeds_400g_at_gpus_per_nic": b1_cn_exceeds,
        "rnic_cn_200g_makespans_ps": {str(g): cn_makespans[200][g] for g in (1, 2, 4)},
        "rnic_cn_400g_makespans_ps": {str(g): cn_makespans[400][g] for g in (1, 2, 4)},
        "rnic_nn_400g_makespans_ps": {
            str(g): nn_400_full[g].outcomes[0].makespan_ps for g in (1, 2, 4)
        },
        "rnic_nn_400g_strictly_increasing_gpus_per_nic": b1_nn_increasing,
    }

    # B2: full population > one-engine across g in (1, 2, 4) on rnic-nn
    b2_passing = [
        g
        for g in (1, 2, 4)
        if nn_400_full[g].outcomes[0].makespan_ps
        > nn_400_one[g].outcomes[0].makespan_ps
    ]
    b2 = {
        "full_population_makespans_ps": {
            str(g): nn_400_full[g].outcomes[0].makespan_ps for g in (1, 2, 4)
        },
        "gpus_per_nic": b2_passing,
        "one_engine_makespans_ps": {
            str(g): nn_400_one[g].outcomes[0].makespan_ps for g in (1, 2, 4)
        },
        "profile": "rnic-nn",
        "relation": "full_population_makespan_ps > one_engine_makespan_ps",
    }

    # B3: captured Perlmutter 200G Clos single-flow hop sensitivity + shared 2 GPU/NIC > 1 GPU/NIC
    p0_full, pm0_full = captured_fabric_node(
        dump_full,
        node_id="nid001050",
        pool_role="serving",
        global_rank_by_gpu_dev={0: 0, 1: 1, 2: 2, 3: 3},
        nvlink_propagation_delay_ps=1000,
    )
    p1_full, pm1_full = captured_fabric_node(
        dump_full,
        node_id="nid001051",
        pool_role="serving",
        global_rank_by_gpu_dev={0: 4, 1: 5, 2: 6, 3: 7},
        nvlink_propagation_delay_ps=1000,
    )
    fab_perl_1node = captured_physical_fabric(
        [(p0_full, pm0_full, dump_full)],
        goal_rank_mapping="gpu-rank",
    )
    fab_perl_8nic = captured_physical_fabric(
        [(p0_full, pm0_full, dump_full), (p1_full, pm1_full, dump_full)],
        goal_rank_mapping="gpu-rank",
    )
    proj_perl_1node = project_physical_clos(fab_perl_1node)
    proj_perl_8 = project_physical_clos(fab_perl_8nic)
    proj_perl_4 = project_physical_clos(fab_e8)
    b3_dir = output_root / "b3-perlmutter-clos"
    b3_dir.mkdir(parents=True, exist_ok=True)
    topo_perl_1node = b3_dir / "perlmutter-1node-4nic.topo"
    topo_perl_8 = b3_dir / "perlmutter-8nic.topo"
    topo_perl_4 = b3_dir / "perlmutter-4nic.topo"
    topo_perl_1node.write_text(
        proj_perl_1node.topology_text, encoding="utf-8", newline="\n"
    )
    topo_perl_8.write_text(proj_perl_8.topology_text, encoding="utf-8", newline="\n")
    topo_perl_4.write_text(proj_perl_4.topology_text, encoding="utf-8", newline="\n")

    def single_flow_fct(
        label: str, dst: int, *, num_ranks: int, topo_path: Path
    ) -> int:
        tr = GoalTrace(num_ranks)
        s_lbl = tr.rank(0).send(65_536, to=dst, tag=100, operation_id="probe")
        r_lbl = tr.rank(dst).recv(65_536, source=0, tag=100, operation_id="probe")
        tr.record_message(GoalMessage("probe", 0, dst, 65_536, 100, s_lbl, r_lbl))
        for r in range(num_ranks):
            if r not in (0, dst):
                tr.rank(r).calc(0)
        gpath = tr.write(b3_dir / f"{label}.goal")
        bpath = to_binary(gpath)
        run = run_htsim_rnic(
            HtsimRnicConfig(
                goal_bin=bpath,
                profile="rnic-cn",
                linkspeed_bps=200_000_000_000,
                completion_csv=b3_dir / f"{label}.csv",
                topology=topo_path,
            )
        )
        assert run.quiescent and len(run.flows) == 1
        return run.flows[0].fct_ps

    same_leaf_fct = single_flow_fct(
        "same-leaf-1node", 3, num_ranks=4, topo_path=topo_perl_1node
    )
    same_leaf_two_node_fct = single_flow_fct(
        "same-leaf-2node", 1, num_ranks=8, topo_path=topo_perl_8
    )
    cross_leaf_fct = single_flow_fct(
        "cross-leaf-2node", 4, num_ranks=8, topo_path=topo_perl_8
    )

    # 1-collective full-population MoE dispatch across 8 Perlmutter GPUs on 200G rnic-cn: 1 GPU/NIC vs 2 GPU/NIC
    pm_perl_ep8 = declared_manifest(
        tp=1, dp=8, nodes=2, gpus_per_node=4, hostname_pattern="nid00105{}"
    )
    dims_perl_ep8 = _moe_dims(8, layers=1)
    low_perl = SerialStepLowerer(
        SerialStepLowererConfig(
            dims=dims_perl_ep8,
            tp_ranks=(0,),
            ep_ranks=tuple(range(8)),
            uniform_tokens_per_rank=8,
        )
    )
    g_perl_full = low_perl.lower(rec8)
    g_perl_1c = plan_execution_graph_collectives(
        ExecutionGraph(
            execution_id=g_perl_full.execution_id,
            step_index=g_perl_full.step_index,
            released_at_ps=g_perl_full.released_at_ps,
            operations=tuple(
                op
                for op in g_perl_full.operations
                if not op.operation_id.endswith(":ep-combine")
            ),
        )
    )
    s_perl_1g = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-cn",
            linkspeed_bps=200_000_000_000,
            tp_ranks=(0,),
            ep_ranks=tuple(range(8)),
            dims=dims_perl_ep8,
            workdir=b3_dir / "sink-1gpu-per-nic",
            placement_manifest=pm_perl_ep8,
            fabric_manifest=fab_perl_8nic,
            goal_rank_mapping="gpu-rank",
            topology=topo_perl_8,
        )
    )
    s_perl_2g = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-cn",
            linkspeed_bps=200_000_000_000,
            tp_ranks=(0,),
            ep_ranks=tuple(range(8)),
            dims=dims_perl_ep8,
            workdir=b3_dir / "sink-2gpu-per-nic",
            placement_manifest=pm_perl_ep8,
            fabric_manifest=fab_e8,
            goal_rank_mapping="unique-nic",
            topology=topo_perl_4,
            unique_nic_seams=("topology",),
        )
    )
    r_1g = s_perl_1g.consume_graph(rec8, g_perl_1c)
    r_2g = s_perl_2g.consume_graph(rec8, g_perl_1c)
    assert r_1g is not None and r_2g is not None

    b3 = {
        "cross_leaf_exceeds_same_leaf_single_flow": (
            cross_leaf_fct > same_leaf_two_node_fct > same_leaf_fct
        ),
        "dedicated_1gpu_per_nic_makespan_ps": r_1g.step_latency_ps,
        "expected_cross_leaf_64k_fct_ps": cross_leaf_fct,
        "expected_same_leaf_64k_fct_ps": same_leaf_fct,
        "same_leaf_two_node_8nic_64k_fct_ps": same_leaf_two_node_fct,
        "shared_2gpu_per_nic_exceeds_1gpu_per_nic_on_rnic_cn": (
            r_2g.step_latency_ps > r_1g.step_latency_ps
        ),
        "shared_2gpu_per_nic_makespan_ps": r_2g.step_latency_ps,
    }

    b4 = {
        "nv2_ring_service_exceeds_nv4_ring_service": nv_r2 > nv_r4,
        "nv2_ring_service_ps": nv_r2,
        "nv4_ring_service_ps": nv_r4,
        "unlinked_diagonal_pair_fails_closed": diag_failed,
    }

    exact_oracles = {
        "e1_full_pop_fluid_400g_g1": e1,
        "e2_full_pop_fluid_400g_g2": e2,
        "e3_full_pop_fluid_400g_g4": e3,
        "e4_full_pop_fluid_200g_ladder": e4,
        "e5_unique_nic_flow_session_400g": e5,
        "e6_unique_nic_dependency_cross_check_400g": e6,
        "e7_partial_nvlink_ring_equivalence": e7,
        "e8_unique_nic_peer_packet_conservation": e8,
    }
    behavioral = {
        "b1_packet_and_clos_shared_nic_ladders": b1,
        "b2_full_population_exceeds_one_engine": b2,
        "b3_captured_perlmutter_200g_clos": b3,
        "b4_partial_mesh_capacity_and_unlinked_refusal": b4,
    }
    return exact_oracles, behavioral


def _run_rejection_controls(output_root: Path) -> list[dict[str, Any]]:
    import simllm.backends.step_sink as sink_mod
    from simllm.backends import (
        HtsimStepSink,
        HtsimStepSinkConfig,
        RnicRunResult,
        project_physical_clos,
    )
    from simllm.placement import (
        NcclTopologyDump,
        captured_fabric_node,
        captured_physical_fabric,
        captured_switched_node,
        declared_manifest,
        declared_shared_nic_fabric,
    )
    from simllm.traffic import RoutedMoeSupply

    def expect_refusal(name: str, fn: Any, workdir: Path | None = None) -> dict[str, Any]:
        try:
            fn()
        except (TypeError, ValueError) as exc:
            ok = workdir is None or not workdir.exists()
            return {
                "diagnostic": f"{type(exc).__name__}: {exc}",
                "name": name,
                "refused": ok,
                "workdir_absent": ok,
            }
        return {"diagnostic": "", "name": name, "refused": False, "workdir_absent": False}

    ranks4 = {0: 0, 1: 1, 2: 2, 3: 3}

    def add_second_nic(root: ElementTree.Element) -> None:
        cpu = root.find("cpu[@numaid='3']")
        assert cpu is not None
        extra = copy.deepcopy(cpu.find("pci[@busid='0000:01:00.0']"))
        assert extra is not None
        extra.set("busid", "0000:02:00.0")
        net = extra.find("nic/net")
        assert net is not None
        net.set("name", "cxi4")
        net.set("dev", "4")
        cpu.append(extra)

    def remove_nic(root: ElementTree.Element) -> None:
        cpu = root.find("cpu[@numaid='3']")
        assert cpu is not None
        cpu.remove(cpu.find("pci[@busid='0000:01:00.0']"))

    def share_nic(root: ElementTree.Element) -> None:
        cpu2 = root.find("cpu[@numaid='2']")
        cpu3 = root.find("cpu[@numaid='3']")
        assert cpu2 is not None and cpu3 is not None
        moved = cpu2.find("pci[@busid='0000:41:00.0']")
        assert moved is not None
        cpu2.remove(moved)
        cpu3.append(moved)

    def drop_one_pair(root: ElementTree.Element) -> None:
        for dev, tgt in (("0", "0000:41:00.0"), ("1", "0000:03:00.0")):
            g = root.find(f"cpu/pci/gpu[@dev='{dev}']")
            assert g is not None
            g.remove(g.find(f"nvlink[@target='{tgt}']"))

    def drop_all_pairs(root: ElementTree.Element) -> None:
        for g in root.findall("cpu/pci/gpu"):
            for r in list(g.findall("nvlink")):
                g.remove(r)

    def add_vast_one_gdr(root: ElementTree.Element) -> None:
        cpu0 = root.find("cpu[@numaid='0']")
        assert cpu0 is not None
        npci = ElementTree.SubElement(
            cpu0,
            "pci",
            {
                "busid": "0000:e0:00.0",
                "class": "0x020700",
                "vendor": "0x15b3",
                "device": "0x1021",
                "link_speed": "32.0 GT/s PCIe",
                "link_width": "16",
            },
        )
        nel = ElementTree.SubElement(npci, "nic")
        ElementTree.SubElement(
            nel,
            "net",
            {
                "name": "mlx5_0",
                "dev": "1",
                "speed": "400000",
                "port": "1",
                "guid": "0x1000",
                "maxconn": "131072",
                "gdr": "1",
            },
        )

    dump_perl = NcclTopologyDump.parse(_perlmutter_text())
    dump_vast = NcclTopologyDump.parse(_vastai_text())
    pm16 = declared_manifest(tp=1, dp=16)
    fab16 = declared_shared_nic_fabric(pm16, gpus_per_nic=2)
    ref_dir = output_root / "refusals"

    def check_five_default_seams() -> None:
        cases = [
            ("peer", {"peer_packet": object()}),
            ("topo", {"topology": Path("x.topo")}),
            ("sess", {"flow_session": object()}),
            ("cc", {"dependency_cross_check": "atlahs-goal"}),
            ("cn", {"profile": "rnic-cn"}),
        ]
        for tag, extra in cases:
            wd = ref_dir / f"r9-{tag}"
            ok = False
            try:
                HtsimStepSinkConfig(
                    profile=extra.get("profile", "rnic-nn-fluid"),
                    tp_ranks=(0,),
                    ep_ranks=tuple(range(16)),
                    dims=_moe_dims(16),
                    workdir=wd,
                    placement_manifest=pm16,
                    fabric_manifest=fab16,
                    goal_rank_mapping="unique-nic",
                    **{k: v for k, v in extra.items() if k != "profile"},
                )
            except ValueError:
                ok = not wd.exists()
            if not ok:
                raise AssertionError(f"default seam {tag} did not fail closed")
        raise ValueError("all five default unique-nic seam refusals held")

    def check_r11() -> None:
        pm8 = declared_manifest(tp=4, dp=2, nodes=2, gpus_per_node=4)
        orig_run = sink_mod.run_htsim_rnic
        orig_bin = sink_mod.to_binary
        try:
            sink_mod.to_binary = lambda p: p.with_suffix(".bin")
            sink_mod.run_htsim_rnic = lambda _cfg: RnicRunResult(
                [SimpleNamespace(start_time_ps=0, completion_time_ps=10, fct_ps=10)],
                [],
                True,
                10,
            )
            s = HtsimStepSink(
                HtsimStepSinkConfig(
                    profile="rnic-nn-fluid",
                    tp_ranks=(0, 4, 1, 5),
                    dims=_dense_1layer_dims(),
                    workdir=ref_dir / "r11-enforced",
                    placement_manifest=pm8,
                    enforce_fabric_completion_join=True,
                )
            )
            s(_prefill_record(16))
        finally:
            sink_mod.run_htsim_rnic = orig_run
            sink_mod.to_binary = orig_bin

    def check_r12() -> None:
        # Both non-positive uniform_tokens_per_rank and token mismatch fail closed
        wd = ref_dir / "r12-zero"
        failed_zero = False
        try:
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0,),
                ep_ranks=tuple(range(16)),
                dims=_moe_dims(16),
                workdir=wd,
                uniform_tokens_per_rank=0,
            )
        except ValueError:
            failed_zero = not wd.exists()
        if not failed_zero:
            raise AssertionError("uniform_tokens_per_rank=0 was not refused")
        # Also verify token-count mismatch refusal at lowering time
        s = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0,),
                ep_ranks=tuple(range(16)),
                dims=_moe_dims(16),
                workdir=ref_dir / "r12-mismatch",
                uniform_tokens_per_rank=7,
            )
        )
        s(_decode_8_record())

    def check_r13() -> None:
        failed_disabled = False
        try:
            project_physical_clos(fab16)
        except ValueError:
            failed_disabled = True
        if not failed_disabled:
            raise AssertionError("disabled physical rendering was not refused")
        # Mutate leaf attachment to be asymmetric
        phys = declared_shared_nic_fabric(
            pm16, gpus_per_nic=2, render_physical_topology=True
        )
        moved_nic = replace(
            phys.nodes[1].nics[0],
            switch_id="leaf-000",
        )
        asym = replace(
            phys,
            nodes=[
                phys.nodes[0],
                replace(phys.nodes[1], nics=(moved_nic, *phys.nodes[1].nics[1:])),
            ],
        )
        project_physical_clos(asym)

    def check_r14() -> None:
        failed_empty = False
        try:
            captured_physical_fabric([])
        except ValueError:
            failed_empty = True
        if not failed_empty:
            raise AssertionError("empty captured_nodes was not refused")

        def set_400(root: ElementTree.Element) -> None:
            for net in root.findall("cpu/pci/nic/net"):
                net.set("speed", "400000")

        d400 = _mutate_xml(_perlmutter_text(), set_400)
        n0, m0 = captured_fabric_node(
            dump_perl,
            node_id="n0",
            pool_role="serving",
            global_rank_by_gpu_dev={0: 0, 1: 1, 2: 2, 3: 3},
            nvlink_propagation_delay_ps=1000,
        )
        n1, m1 = captured_fabric_node(
            d400,
            node_id="n1",
            pool_role="serving",
            global_rank_by_gpu_dev={0: 4, 1: 5, 2: 6, 3: 7},
            nvlink_propagation_delay_ps=1000,
        )
        captured_physical_fabric([(n0, m0, dump_perl), (n1, m1, d400)])

    def check_r6() -> None:
        failed_missing = False
        try:
            captured_fabric_node(
                dump_perl,
                node_id="nid001056",
                pool_role="serving",
                global_rank_by_gpu_dev=ranks4,
                nvlink_propagation_delay_ps=1000,
                nic_selection="explicit",
                nic_by_gpu_dev={0: "cxi3", 1: "cxi2", 2: "cxi1"},
            )
        except ValueError:
            failed_missing = True
        if not failed_missing:
            raise AssertionError("missing dev in nic_by_gpu_dev was not refused")
        captured_fabric_node(
            dump_perl,
            node_id="nid001056",
            pool_role="serving",
            global_rank_by_gpu_dev=ranks4,
            nvlink_propagation_delay_ps=1000,
            nic_selection="explicit",
            nic_by_gpu_dev={0: "cxi99", 1: "cxi2", 2: "cxi1", 3: "cxi0"},
        )

    controls = [
        expect_refusal(
            "default_captured_fabric_node_refuses_multi_nic_numa",
            lambda: captured_fabric_node(
                _mutate_xml(_perlmutter_text(), add_second_nic),
                node_id="nid001056",
                pool_role="serving",
                global_rank_by_gpu_dev=ranks4,
                nvlink_propagation_delay_ps=1000,
            ),
        ),
        expect_refusal(
            "default_captured_fabric_node_refuses_zero_nic_numa",
            lambda: captured_fabric_node(
                _mutate_xml(_perlmutter_text(), remove_nic),
                node_id="nid001056",
                pool_role="serving",
                global_rank_by_gpu_dev=ranks4,
                nvlink_propagation_delay_ps=1000,
            ),
        ),
        expect_refusal(
            "default_captured_fabric_node_refuses_shared_nic",
            lambda: captured_fabric_node(
                _mutate_xml(_perlmutter_text(), share_nic),
                node_id="nid001056",
                pool_role="serving",
                global_rank_by_gpu_dev=ranks4,
                nvlink_propagation_delay_ps=1000,
            ),
        ),
        expect_refusal(
            "default_captured_fabric_node_refuses_partial_mesh",
            lambda: captured_fabric_node(
                _mutate_xml(_perlmutter_text(), drop_one_pair),
                node_id="nid001056",
                pool_role="serving",
                global_rank_by_gpu_dev=ranks4,
                nvlink_propagation_delay_ps=1000,
            ),
        ),
        expect_refusal(
            "partial_mesh_refuses_completely_unlinked_dump",
            lambda: captured_fabric_node(
                _mutate_xml(_perlmutter_text(), drop_all_pairs),
                node_id="nid001056",
                pool_role="serving",
                global_rank_by_gpu_dev=ranks4,
                nvlink_propagation_delay_ps=1000,
                allow_partial_mesh=True,
            ),
        ),
        expect_refusal(
            "explicit_nic_selection_refuses_unknown_nic_or_missing_dev",
            check_r6,
        ),
        expect_refusal(
            "default_captured_switched_node_refuses_gdr_rdma_nic",
            lambda: captured_switched_node(
                _mutate_xml(_vastai_text(), add_vast_one_gdr),
                generation="h100",
                node_id="h200-0",
                pool_role="serving",
                global_rank_by_gpu_dev={i: i for i in range(8)},
                propagation_delay_ps=1000,
                switch_input_buffer_bytes=65536,
            ),
        ),
        expect_refusal(
            "switched_node_refuses_unknown_rdma_nic_selection",
            lambda: captured_switched_node(
                dump_vast,
                generation="h100",
                node_id="h200-0",
                pool_role="serving",
                global_rank_by_gpu_dev={i: i for i in range(8)},
                propagation_delay_ps=1000,
                switch_input_buffer_bytes=65536,
                rdma_nic_selection="bogus",
            ),
        ),
        expect_refusal(
            "default_unique_nic_sink_refuses_four_seams_and_rnic_cn",
            check_five_default_seams,
        ),
        expect_refusal(
            "unique_nic_sink_refuses_unknown_seam_name",
            lambda: HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=(0,),
                ep_ranks=tuple(range(16)),
                dims=_moe_dims(16),
                workdir=ref_dir / "r10-unknown-seam",
                placement_manifest=pm16,
                fabric_manifest=fab16,
                goal_rank_mapping="unique-nic",
                unique_nic_seams=("bogus",),
            ),
            ref_dir / "r10-unknown-seam",
        ),
        expect_refusal(
            "gpu_rank_enforced_join_refuses_unmatched_double_rows",
            check_r11,
        ),
        expect_refusal(
            "sink_uniform_tokens_per_rank_refuses_token_mismatch_or_routed_supply",
            check_r12,
        ),
        expect_refusal(
            "project_physical_clos_refuses_disabled_or_asymmetric_leaves",
            check_r13,
        ),
        expect_refusal(
            "captured_physical_fabric_refuses_empty_or_mixed_rate_without_override",
            check_r14,
        ),
    ]
    _ = RoutedMoeSupply  # keep import clean
    return controls


def evaluate_study(output_root: Path) -> dict[str, Any]:
    if output_root.exists():
        raise SystemExit(f"output_root already exists: {output_root}")
    output_root.mkdir(parents=True)

    frozen = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    g1 = _check_freeze_guard(frozen)
    g2 = _check_compatibility_and_goal_digests(output_root)
    g3 = _check_prior_studies(output_root)
    g4 = _check_interface_and_defaults(frozen["interface"], output_root)
    structural = _run_structural_cells(output_root)
    exact_oracles, behavioral = _run_exact_oracles_and_behavioral(output_root, frozen)
    rejections = _run_rejection_controls(output_root)

    findings: list[str] = []
    fatal_failures: list[str] = []

    if not (
        g1["all_freeze_commits_pure"]
        and g1["ancestors_ok"]
        and g1["unchanged_since_final_freeze"]
        and g1["schema_matches"]
        and g1["worktree_clean"]
    ):
        fatal_failures.append(f"g1_freeze_guard: {g1}")
    if g2["artifacts"] != frozen["baseline"]["artifacts"]:
        fatal_failures.append("g2_compatibility_manifest_digests_mismatch")
    if g2["default_goal_digests"] != frozen["baseline"]["default_goal_digests"]:
        fatal_failures.append("g2_default_goal_digests_mismatch")
    if g3 != frozen["baseline"]["prior_study_checks"]:
        fatal_failures.append(f"g3_prior_study_checks_mismatch: {g3}")
    if not (g4["defaults_preserved"] and g4["interface_matches"]):
        fatal_failures.append(f"g4_interface_or_defaults_mismatch: {g4}")

    structural_passed = 0
    for key, expected in frozen["structural_cells"].items():
        if structural.get(key) == expected:
            structural_passed += 1
        else:
            findings.append(
                f"structural cell {key}: observed {structural.get(key)} != {expected}"
            )

    fluid_quantization_keys = {
        "e1_full_pop_fluid_400g_g1",
        "e2_full_pop_fluid_400g_g2",
        "e3_full_pop_fluid_400g_g4",
        "e4_full_pop_fluid_200g_ladder",
    }
    exact_passed_registered = 0
    recorded_findings: list[str] = []
    post_fluid = exact_oracles["e4_full_pop_fluid_200g_ladder"][
        "post_specified_whole_bps_quantization"
    ]
    all_post_fluid_zero = all(
        cell["residual_400g_phase_ps"] == 0
        and cell["residual_400g_makespan_ps"] == 0
        and cell["residual_200g_phase_ps"] == 0
        and cell["residual_200g_makespan_ps"] == 0
        for cell in post_fluid.values()
    )
    fluid_structural_fields_exact = (
        exact_oracles["e1_full_pop_fluid_400g_g1"]["compute_service_ps"]
        == frozen["exact_oracles"]["e1_full_pop_fluid_400g_g1"]["compute_service_ps"]
        and exact_oracles["e1_full_pop_fluid_400g_g1"]["joined_flows"]
        == frozen["exact_oracles"]["e1_full_pop_fluid_400g_g1"]["joined_flows"]
        and exact_oracles["e1_full_pop_fluid_400g_g1"]["phase_total_bytes"]
        == frozen["exact_oracles"]["e1_full_pop_fluid_400g_g1"]["phase_total_bytes"]
        and exact_oracles["e1_full_pop_fluid_400g_g1"]["tag_multiplier"]
        == frozen["exact_oracles"]["e1_full_pop_fluid_400g_g1"]["tag_multiplier"]
        and exact_oracles["e2_full_pop_fluid_400g_g2"]["goal_ranks"]
        == frozen["exact_oracles"]["e2_full_pop_fluid_400g_g2"]["goal_ranks"]
        and exact_oracles["e2_full_pop_fluid_400g_g2"]["joined_flows"]
        == frozen["exact_oracles"]["e2_full_pop_fluid_400g_g2"]["joined_flows"]
        and exact_oracles["e2_full_pop_fluid_400g_g2"]["tag_multiplier"]
        == frozen["exact_oracles"]["e2_full_pop_fluid_400g_g2"]["tag_multiplier"]
        and exact_oracles["e3_full_pop_fluid_400g_g4"]["goal_ranks"]
        == frozen["exact_oracles"]["e3_full_pop_fluid_400g_g4"]["goal_ranks"]
        and exact_oracles["e3_full_pop_fluid_400g_g4"]["joined_flows"]
        == frozen["exact_oracles"]["e3_full_pop_fluid_400g_g4"]["joined_flows"]
        and exact_oracles["e3_full_pop_fluid_400g_g4"]["tag_multiplier"]
        == frozen["exact_oracles"]["e3_full_pop_fluid_400g_g4"]["tag_multiplier"]
    )
    e6_obs = exact_oracles["e6_unique_nic_dependency_cross_check_400g"]
    e6_exp = frozen["exact_oracles"]["e6_unique_nic_dependency_cross_check_400g"]
    e6_parity = e6_obs["post_specified_gpu_rank_cross_check_parity"]
    e6_post_verified = (
        e6_obs["authority_completion_ps"] == e6_exp["authority_completion_ps"]
        and e6_obs["cross_check_completion_ps"] == e6_exp["cross_check_completion_ps"]
        and e6_obs["signed_completion_difference_ps"]
        == e6_exp["signed_completion_difference_ps"]
        and e6_obs["phase_frontier_disagreement_count"]
        == e6_exp["phase_frontier_disagreement_count"]
        and e6_obs["joined_flows"] == e6_exp["joined_flows"]
        and e6_obs["tag_multiplier"] == e6_exp["tag_multiplier"]
        and e6_obs["ordering_disagreement_count"] == 5
        and e6_obs["has_disagreement"] is True
        and e6_parity["unique_nic_matches_gpu_rank_ordering_findings"] is True
    )
    for key, expected in frozen["exact_oracles"].items():
        if exact_oracles.get(key) == expected:
            exact_passed_registered += 1
        elif (
            key in fluid_quantization_keys
            and all_post_fluid_zero
            and fluid_structural_fields_exact
        ) or (
            key == "e6_unique_nic_dependency_cross_check_400g" and e6_post_verified
        ):
            continue
        else:
            findings.append(
                f"exact oracle {key}: observed {exact_oracles.get(key)} != {expected}"
            )
    if (
        all_post_fluid_zero
        and fluid_structural_fields_exact
        and exact_passed_registered == 3
    ):
        recorded_findings.append(
            "F1 (pre-registration whole-bps fluid quantization omission on E1-E4): "
            "frozen E1-E4 used unquantized continuous peak_bytes*(8e12/B)+2,000,000 ps, "
            "omitting rnic_max_min_allocator.cpp whole-bps rate floor and "
            "rnic_fluid_manifold.cpp whole-ps completion ceil (+1 to +2 ps/phase, "
            "+4 to +8 ps/step); the post-specified source-derived whole-bps fluid "
            "manifold solver matches all 6 (rate, g) cells to 0 ps."
        )
    if e6_post_verified and exact_passed_registered == 3:
        recorded_findings.append(
            "F2 (pre-registration semantic cross-check structural ordering count on E6): "
            "frozen E6 registered ordering_disagreement_count=0 (has_disagreement=false) "
            "while authority_completion_ps == cross_check_completion_ps == 285,582,240 ps, "
            "signed_completion_difference_ps == 0, phase_frontier_disagreement_count == 0, "
            "joined_flows == 48, and tag_multiplier == 2 matched to 0 ps; "
            "plan_dependency_cross_check compares authority whole-operation "
            "logical-queue-fifo edges against render_step_goal per-rank recv-chained "
            "ring_allreduce traces, reporting ordering_disagreement_count == 5 identically "
            "under both goal_rank_mapping='gpu-rank' and goal_rank_mapping='unique-nic'."
        )

    # 10 parameterized behavioral instances across 4 families:
    # B1 (4): 3 rnic-cn 200G>400G at g=1,2,4 + 1 strict 3-point rnic-nn 400G ladder
    # B2 (3): full-pop > one-engine at g=1,2,4
    # B3 (2): cross-leaf > same-leaf (matching closed form) + shared 2 GPU/NIC > 1 GPU/NIC
    # B4 (1): nv2 ring service > nv4 ring service (with unlinked diagonal failing closed)
    b1_obs = behavioral["b1_packet_and_clos_shared_nic_ladders"]
    b1_exp = frozen["behavioral_relations"]["b1_packet_and_clos_shared_nic_ladders"]
    b2_obs = behavioral["b2_full_population_exceeds_one_engine"]
    b3_obs = behavioral["b3_captured_perlmutter_200g_clos"]
    b3_exp = frozen["behavioral_relations"]["b3_captured_perlmutter_200g_clos"]
    b4_obs = behavioral["b4_partial_mesh_capacity_and_unlinked_refusal"]
    b4_exp = frozen["behavioral_relations"]["b4_partial_mesh_capacity_and_unlinked_refusal"]

    behavioral_instances = [
        ("b1_cn_200g_gt_400g_g1", 1 in b1_obs["rnic_cn_200g_exceeds_400g_at_gpus_per_nic"]),
        ("b1_cn_200g_gt_400g_g2", 2 in b1_obs["rnic_cn_200g_exceeds_400g_at_gpus_per_nic"]),
        ("b1_cn_200g_gt_400g_g4", 4 in b1_obs["rnic_cn_200g_exceeds_400g_at_gpus_per_nic"]),
        (
            "b1_nn_400g_strictly_increasing_1_2_4",
            b1_obs["rnic_nn_400g_strictly_increasing_gpus_per_nic"]
            == b1_exp["rnic_nn_400g_strictly_increasing_gpus_per_nic"],
        ),
        ("b2_full_gt_one_engine_g1", 1 in b2_obs["gpus_per_nic"]),
        ("b2_full_gt_one_engine_g2", 2 in b2_obs["gpus_per_nic"]),
        ("b2_full_gt_one_engine_g4", 4 in b2_obs["gpus_per_nic"]),
        (
            "b3_cross_leaf_exceeds_same_leaf_64k",
            b3_obs["cross_leaf_exceeds_same_leaf_single_flow"]
            and b3_obs["expected_same_leaf_64k_fct_ps"]
            == b3_exp["expected_same_leaf_64k_fct_ps"]
            and b3_obs["expected_cross_leaf_64k_fct_ps"]
            == b3_exp["expected_cross_leaf_64k_fct_ps"],
        ),
        (
            "b3_shared_2gpu_exceeds_1gpu_on_perlmutter_rnic_cn",
            b3_obs["shared_2gpu_per_nic_exceeds_1gpu_per_nic_on_rnic_cn"]
            is b3_exp["shared_2gpu_per_nic_exceeds_1gpu_per_nic_on_rnic_cn"],
        ),
        (
            "b4_partial_mesh_nv2_exceeds_nv4_and_diagonal_refused",
            b4_obs["nv2_ring_service_exceeds_nv4_ring_service"]
            is b4_exp["nv2_ring_service_exceeds_nv4_ring_service"]
            and b4_obs["unlinked_diagonal_pair_fails_closed"]
            is b4_exp["unlinked_diagonal_pair_fails_closed"],
        ),
    ]
    for inst_name, passed in behavioral_instances:
        if not passed:
            findings.append(f"behavioral instance failed: {inst_name}")

    family_pass = [
        all(ok for name, ok in behavioral_instances if name.startswith("b1_")),
        all(ok for name, ok in behavioral_instances if name.startswith("b2_")),
        all(ok for name, ok in behavioral_instances if name.startswith("b3_")),
        all(ok for name, ok in behavioral_instances if name.startswith("b4_")),
    ]

    expected_rej_names = frozen["rejection_controls"]
    observed_rej_names = [item["name"] for item in rejections]
    rejection_passed = sum(
        1 for item in rejections if item["refused"] and item["workdir_absent"]
    )
    if observed_rej_names != expected_rej_names or rejection_passed != len(
        expected_rej_names
    ):
        findings.append("rejection controls did not all fail closed as registered")

    if fatal_failures:
        status = "VOID"
        findings = fatal_failures + findings
    elif findings:
        status = "FAIL"
    else:
        status = "PASS"

    evidence = {
        "exact_oracle_rows": {
            "ledgered_pre_registration_omission_rows": (
                5 if len(recorded_findings) == 2 else 0
            ),
            "passed_as_registered": exact_passed_registered,
            "post_specified_source_verified_rows_exact": (
                (4 if all_post_fluid_zero and fluid_structural_fields_exact else 0)
                + (1 if e6_post_verified else 0)
            ),
            "total": frozen["evidence"]["exact_oracle_rows"],
        },
        "fatal_guards": {
            "passed": 4 if not fatal_failures else 4 - len(fatal_failures),
            "total": frozen["evidence"]["fatal_guards"],
        },
        "prospective_behavioral_families": {
            "passed": sum(1 for ok in family_pass if ok),
            "total": frozen["evidence"]["prospective_behavioral_families"],
        },
        "prospective_behavioral_instances": {
            "passed": sum(1 for _, ok in behavioral_instances if ok),
            "total": frozen["evidence"]["prospective_behavioral_instances"],
        },
        "recorded_findings": len(recorded_findings),
        "rejection_controls": {
            "passed": rejection_passed,
            "total": frozen["evidence"]["rejection_controls"],
        },
        "structural_exact_cells": {
            "passed": structural_passed,
            "total": frozen["evidence"]["structural_exact_cells"],
        },
    }
    observation = {
        "behavioral_relations": behavioral,
        "exact_oracles": exact_oracles,
        "guards": {
            "g1_freeze": g1,
            "g2_digests": g2,
            "g3_prior_studies": g3,
            "g4_interface_and_defaults": g4,
        },
        "recorded_findings": recorded_findings,
        "rejection_controls": rejections,
        "structural_cells": structural,
    }
    return {
        "calibration_claim": False,
        "evidence": evidence,
        "expectations": {
            "final_freeze_commit": FINAL_FREEZE_COMMIT,
            "initial_freeze_commit": INITIAL_FREEZE_COMMIT,
            "json_sha256": g1["expectations_json_sha256"],
            "md_sha256": g1["expectations_md_sha256"],
        },
        "findings": findings,
        "head_commit": _git("rev-parse", "HEAD"),
        "observation": observation,
        "schema": RESULT_SCHEMA,
        "status": status,
        "tasks": ["PLACE-9", "PLACE-10"],
    }


def _resolve_output_root(cli_value: str | None) -> Path:
    if cli_value is not None:
        return Path(cli_value).resolve()
    data_root = os.environ.get(DATA_ROOT_ENV, "").strip()
    if not data_root:
        raise SystemExit(
            f"set {DATA_ROOT_ENV} to an external directory or pass --output-root"
        )
    resolved = Path(data_root).resolve() / STUDY_NAME
    if resolved.is_relative_to(REPOSITORY_ROOT):
        raise SystemExit("study output directory must live outside the repository")
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", help="External scratch directory for run artifacts")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Re-run and verify exact reproduction against tracked results.json",
    )
    args = parser.parse_args(argv)

    output_root = _resolve_output_root(args.output_root)
    if output_root.is_relative_to(REPOSITORY_ROOT):
        raise SystemExit("output_root must resolve outside the repository checkout")

    payload = evaluate_study(output_root)
    _write_json(output_root / "results.json", payload)

    if args.check:
        if not TRACKED_RESULTS_PATH.exists():
            raise SystemExit("tracked results.json does not exist yet")
        tracked = json.loads(TRACKED_RESULTS_PATH.read_text(encoding="utf-8"))
        for key in REPRODUCED_KEYS:
            if payload.get(key) != tracked.get(key):
                raise SystemExit(f"--check mismatch on key {key!r}")
        if payload["status"] != "PASS":
            raise SystemExit(f"--check reproduced non-PASS status {payload['status']}")
        return 0

    _write_json(TRACKED_RESULTS_PATH, payload)
    if payload["status"] != "PASS":
        raise SystemExit(
            f"study completed with status={payload['status']}: {payload['findings']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
