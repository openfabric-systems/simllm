# SPDX-FileCopyrightText: Copyright (c) 2026 Yifeng Wang
# SPDX-License-Identifier: Apache-2.0
"""Run or check the pre-registered TRAF-83 MiniMax successor-authority study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
if os.fspath(REPO_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(REPO_ROOT))

from simllm.backends import (
    CollectiveFloorTransferError,
    HtsimRequestMetricReducer,
    HtsimRnicConfig,
    HtsimStepSink,
    HtsimStepSinkConfig,
    run_htsim_rnic,
)
from simllm.calibration.external_nccl import ExternalNcclDatabase
from simllm.compute import (
    GPU_ENVELOPES,
    ComputeProvider,
    DurationEstimate,
    ModelDims,
    RooflineProvider,
)
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
from simllm.core.step import CollectiveServiceEnvironment, CollectiveServiceInvocation
from simllm.goal import to_binary
from simllm.placement import PlacementManifest, RankMapper, RankPlacement, declared_manifest
from simllm.traffic import (
    COLLECTIVE_AUTHORITY_OFF,
    COLLECTIVE_FLOOR_CALIBRATED,
    COLLECTIVE_FLOOR_TRANSFERRED,
    LEGACY_H200_COLLECTIVE_FLOOR_ID,
    SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
    CollectiveCompletionCalibration,
    CollectiveFloorCalibration,
    CollectiveFloorEnvironmentMismatchError,
    CollectiveServiceFloorTransferError,
    compare_collective_service_to_floor,
    render_fabric_phase_goal,
    resolve_h200_collective_authority,
)

EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
FREEZE_COMMIT = "4c9931380ad553973be31a08171118d043c61ef1"
FREEZE_EXPECTATIONS_LF_SHA256 = (
    "ee94c40e0fa54be3485b309e158a10ec1c6a23a79d27508852dd258f21a28ddf"
)
MINIMAX_STUDY_DIR = REPO_ROOT / "examples/minimax_ep_scaling_v1"
CALIBRATION_STUDY_DIR = REPO_ROOT / "examples/collective_floor_calibration_v1"
PRE_WAVE_GOLDEN_PATH = CALIBRATION_STUDY_DIR / "pre_wave_bypass_golden.json"
LOCAL_BANDWIDTH_BYTES_PER_SECOND = 450_000_000_000
FABRIC_LINK_BYTES_PER_SECOND = 50_000_000_000


class _FixedProvider(ComputeProvider):
    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=2_000, bound="measured")


def _lf_sha256(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _raw_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _is_ancestor(older: str, newer: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", older, newer],
            cwd=REPO_ROOT,
            check=False,
        ).returncode
        == 0
    )


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest(hosts: tuple[str, ...]) -> PlacementManifest:
    counts: dict[str, int] = {}
    ranks = []
    for global_rank, host in enumerate(hosts):
        local = counts.get(host, 0)
        counts[host] = local + 1
        ranks.append(
            RankPlacement(global_rank=global_rank, hostname=host, local_rank=local)
        )
    return PlacementManifest(ranks=ranks)


def _dims(hidden_size: int = 4_096) -> ModelDims:
    return ModelDims(
        num_layers=1,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_heads=32,
        num_kv_heads=8,
        head_size=128,
        vocab_size=256,
        dtype_bytes=2,
    )


def _service_env(
    system: str = "h200_sxm", backend: str = "nccl"
) -> CollectiveServiceEnvironment:
    return CollectiveServiceEnvironment(
        system=system,
        backend=backend,
        device_type="cuda",
        framework="vllm",
        framework_version="0.27.1",
        timer="cuda-event-ns",
    )


def _service_inv(
    *,
    sequence: int,
    kind: str,
    payload_bytes: int,
    world_size: int,
    service_ps: int,
) -> CollectiveServiceInvocation:
    return CollectiveServiceInvocation(
        sequence=sequence,
        kind=kind,
        payload_bytes=payload_bytes,
        world_size=world_size,
        dtype="float16",
        element_width_bytes=2,
        tensor_shape=(payload_bytes // 2,),
        group_tag="tp:0",
        service_ps=service_ps,
        layer_index=0,
        layer_name="model.layers.0",
    )


def _configured_exec(env_name: str, *, is_venv: bool = False) -> Path:
    raw = os.environ.get(env_name)
    if not raw:
        raise RuntimeError(f"required environment variable {env_name} is unset")
    path = Path(raw)
    if is_venv:
        for candidate in (path / "bin/python", path / "Scripts/python.exe"):
            if candidate.is_file():
                return candidate
        raise RuntimeError(f"{env_name} has no usable Python executable")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(f"{env_name} does not name an executable file")
    return path


def _evaluate_worker(workdir: Path) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    minimax_runner = _load_module(
        "minimax_ep_scaling_runner",
        MINIMAX_STUDY_DIR / "run_study.py",
    )
    bypass_module = _load_module(
        "collective_floor_bypass_fixture",
        CALIBRATION_STUDY_DIR / "bypass_fixture.py",
    )

    database = ExternalNcclDatabase.load()
    legacy = resolve_h200_collective_authority(
        LEGACY_H200_COLLECTIVE_FLOOR_ID,
        database=database,
    )
    successor = resolve_h200_collective_authority(
        SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
        database=database,
    )
    off_resolved = resolve_h200_collective_authority(
        COLLECTIVE_AUTHORITY_OFF,
        database=database,
    )
    if not isinstance(legacy, CollectiveFloorCalibration):
        raise TypeError("legacy authority did not resolve to CollectiveFloorCalibration")
    if not isinstance(successor, CollectiveCompletionCalibration):
        raise TypeError(
            "successor authority did not resolve to CollectiveCompletionCalibration"
        )
    if off_resolved is not None:
        raise RuntimeError("'off' authority did not resolve to None")

    authority_sha256 = hashlib.sha256(
        _canonical_json_bytes(successor.as_dict())
    ).hexdigest()

    # G3: legacy MiniMax publication pins and 16 queries
    pins = expectations["legacy_pins"]
    pinned_files = {
        "minimax_record_sha256": MINIMAX_STUDY_DIR / "record.json",
        "minimax_csv_sha256": MINIMAX_STUDY_DIR / "results.csv",
        "minimax_png_sha256": MINIMAX_STUDY_DIR / "figures/minimax_ep_scaling.png",
        "minimax_pdf_sha256": MINIMAX_STUDY_DIR / "figures/minimax_ep_scaling.pdf",
        "minimax_metadata_sha256": (
            MINIMAX_STUDY_DIR / "figures/minimax_ep_scaling.metadata.json"
        ),
        "minimax_first_freeze_sha256": MINIMAX_STUDY_DIR / "expectations.md",
        "minimax_second_freeze_sha256": MINIMAX_STUDY_DIR / "expectations_v2.md",
    }
    pin_digests = {
        key: _raw_sha256(file_path) for key, file_path in pinned_files.items()
    }
    pins_match = all(pin_digests[key] == pins[key] for key in pinned_files)

    legacy_record = json.loads(
        (MINIMAX_STUDY_DIR / "record.json").read_text(encoding="utf-8")
    )
    checked_queries = 0
    query_mismatches = []
    for row in legacy_record["rows"]:
        for family_key in (
            "family_d_collective_floor_phases",
            "family_s_collective_floor_phases",
        ):
            for phase in row[family_key]:
                est = legacy.estimate(
                    dtype=phase["requested_dtype"],
                    operation=phase["requested_operation"],
                    ranks=phase["requested_ranks"],
                    message_bytes=phase["message_bytes"],
                    donor=(
                        phase["donor_dtype"],
                        phase["donor_operation"],
                        phase["donor_ranks"],
                    ),
                )
                checked_queries += 1
                if (
                    est.floor_charge_ps,
                    est.serialization_ps,
                    est.evidence_class,
                    est.transfer_reason,
                ) != (
                    phase["aggregate_floor_ps"],
                    phase["calibrated_serialization_ps"],
                    phase["evidence_class"],
                    phase["transfer_reason"],
                ):
                    query_mismatches.append(
                        {"ep": row["expert_parallel"], "phase": phase["phase"]}
                    )

    g3_held = (
        pins_match
        and checked_queries == pins["legacy_query_count"]
        and not query_mismatches
    )

    # G4: pre-wave default and explicit off bypass
    golden = json.loads(PRE_WAVE_GOLDEN_PATH.read_text(encoding="utf-8"))
    expected_bypass_bytes = _canonical_json_bytes(golden["record"])
    observed_default_bypass = bypass_module.produce_bypass_record(
        workdir / "bypass-default",
        backend_replay=golden["record"]["backend_invocations"],
    )
    observed_default_bytes = _canonical_json_bytes(observed_default_bypass)

    # Also verify explicit collective_floor_authority="off" produces identical StepResults
    explicit_off_sink = bypass_module._InspectingSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=(0, 1, 2, 3),
            dims=bypass_module._dims(),
            workdir=workdir / "bypass-explicit-off",
            placement_manifest=bypass_module._manifest(),
            provider=RooflineProvider(efficiency=0.7),
            gpu=GPU_ENVELOPES["b100"],
            collective_floor_authority="off",
        ),
        backend_replay=golden["record"]["backend_invocations"],
    )
    explicit_off_results = []
    vtime = 0
    for rec in bypass_module._records():
        rec.virtual_time_ps = vtime
        res = explicit_off_sink(rec)
        if res is None:
            raise RuntimeError("explicit off bypass produced no StepResult")
        explicit_off_results.append({"step_result": bypass_module._normalize(res)})
        vtime = res.completed_at_ps
    g4_held = (
        expected_bypass_bytes == observed_default_bytes
        and explicit_off_results == golden["record"]["results"]
        and explicit_off_sink.plan_projections == golden["record"]["plans"]
    )

    # G5: live external SDK Family E and Family C
    aic_python = _configured_exec("SIMLLM_EXTERNAL_AIC_VENV", is_venv=True)
    sdk_env = dict(os.environ)
    sdk_env.pop("PYTHONPATH", None)
    sdk_proc = subprocess.run(
        [
            os.fspath(aic_python),
            os.fspath(MINIMAX_STUDY_DIR / "run_study.py"),
            "--live-sdk-worker",
        ],
        cwd=workdir,
        env=sdk_env,
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    live_sdk = json.loads(sdk_proc.stdout.splitlines()[-1])
    minimax_cfg = minimax_runner._load_config()
    live_dispatch_hex = [w["dispatch_hex"] for w in live_sdk["widths"]]
    expected_dispatch_hex = [w["live_dispatch_hex"] for w in minimax_cfg["widths"]]
    live_decode_hex = [w["decode_step_hex"] for w in live_sdk["widths"]]
    expected_decode_hex = [w["live_decode_step_hex"] for w in minimax_cfg["widths"]]
    g5_held = (
        live_dispatch_hex == expected_dispatch_hex
        == pins["external_dispatch_hex"]
        and live_decode_hex == expected_decode_hex
    )

    # G6: live txt2bin + htsim_rnic Clos packet execution for EP 8, 32, 128
    htsim_bin = _configured_exec("SIMLLM_HTSIM_RNIC")
    txt2bin_bin = _configured_exec("SIMLLM_TXT2BIN")
    operating = minimax_cfg["operating_point"]
    represented_layers = int(expectations["unchanged_bands"]["represented_layers"])
    clos_dir = workdir / "clos"
    clos_dir.mkdir(parents=True, exist_ok=True)

    fabric_jct_by_ep: dict[int, list[int]] = {}
    for ep_width in (8, 32, 128):
        phases = minimax_runner._dense_packet_phases(minimax_cfg, width=ep_width)
        placement = declared_manifest(
            tp=1,
            pp=1,
            dp=ep_width,
            nodes=ep_width // operating["gpus_per_node"],
            gpus_per_node=operating["gpus_per_node"],
        )
        mapper = RankMapper(placement)
        topo = minimax_runner._write_width_clos(
            clos_dir / f"clos-{ep_width}-400g.topo",
            width=ep_width,
            gpus_per_node=operating["gpus_per_node"],
        )
        phase_jcts = []
        for classified in phases:
            if not classified.fabric_segments:
                phase_jcts.append(0)
                continue
            pname = f"ep{ep_width}-{classified.phase.phase_id.replace(':', '-')}"
            goal_path = render_fabric_phase_goal(
                classified, rank_mapper=mapper
            ).write(clos_dir / f"{pname}.goal")
            bin_path = clos_dir / f"{pname}.bin"
            csv_path = clos_dir / f"{pname}.completion.csv"
            to_binary(goal_path, bin_path, tool=txt2bin_bin)
            run = run_htsim_rnic(
                HtsimRnicConfig(
                    goal_bin=bin_path,
                    profile=operating["packet_profile"],
                    linkspeed_bps=operating["link_rate_bits_per_second"],
                    completion_csv=csv_path,
                    topology=topo,
                    extra_flags={
                        "-rnic_cn_ring_capacity_bytes": str(
                            operating["ring_cam_wire_capacity_bytes"]
                        ),
                        "-rnic_cn_ns_tm3_buffer_bytes": str(
                            operating["switch_shared_buffer_bytes"]
                        ),
                    },
                ),
                binary=htsim_bin,
                timeout_s=900,
            )
            phase_jcts.append(run.job_completion_time_ps())
        fabric_jct_by_ep[ep_width] = phase_jcts

    # Evaluate Family D rows across EP 8, 32, 128, 256
    external_ms_by_ep = {
        int(w["expert_parallel"]): float.fromhex(w["dispatch_hex"])
        for w in live_sdk["widths"]
    }
    family_d_rows = []
    physical_floors_held = True
    for ep_width in (8, 32, 128, 256):
        requests = minimax_runner._dense_floor_requests(minimax_cfg, width=ep_width)
        op_bytes = int(requests[0]["message_bytes"])
        legacy_estimates = [
            minimax_runner._collective_floor_estimate(
                legacy,
                dtype=req["dtype"],
                operation=req["operation"],
                ranks=ep_width,
                message_bytes=req["message_bytes"],
                donor=req["donor"],
                acknowledge_transfer=(ep_width != 8),
            )
            for req in requests
        ]
        direct_rejected = False
        direct_error = None
        direct_estimates = []
        try:
            direct_estimates = [
                minimax_runner._collective_floor_estimate(
                    successor,
                    dtype=req["dtype"],
                    operation=req["operation"],
                    ranks=ep_width,
                    message_bytes=req["message_bytes"],
                    donor=req["donor"],
                    acknowledge_transfer=False,
                    use_compatibility_transfer=False,
                )
                for req in requests
            ]
        except ValueError as err:
            direct_rejected = True
            direct_error = str(err)

        donor_estimates = (
            [
                minimax_runner._collective_floor_estimate(
                    successor,
                    dtype=req["dtype"],
                    operation=req["operation"],
                    ranks=ep_width,
                    message_bytes=req["message_bytes"],
                    donor=req["donor"],
                    acknowledge_transfer=True,
                    use_compatibility_transfer=True,
                )
                for req in requests
            ]
            if ep_width != 8
            else []
        )

        if ep_width in (8, 32, 128):
            fabric_jcts = fabric_jct_by_ep[ep_width]
            legacy_phase_ps = [
                est.floor_charge_ps + max(f_ps, est.serialization_ps)
                for est, f_ps in zip(legacy_estimates, fabric_jcts, strict=True)
            ]
            legacy_total_ps = sum(legacy_phase_ps) * represented_layers
            legacy_ms = legacy_total_ps / 1_000_000_000
            if ep_width == 8:
                succ_phase_ps = [
                    est.floor_charge_ps + max(f_ps, est.serialization_ps)
                    for est, f_ps in zip(direct_estimates, fabric_jcts, strict=True)
                ]
                succ_total_ps = sum(succ_phase_ps) * represented_layers
                succ_ms = succ_total_ps / 1_000_000_000
                donor_total_ps = None
                donor_ms = None
                phys_floor_ps = (
                    op_bytes * 7 / 8 / LOCAL_BANDWIDTH_BYTES_PER_SECOND * 1e12
                )
                if any(p < phys_floor_ps for p in succ_phase_ps):
                    physical_floors_held = False
            else:
                succ_total_ps = None
                succ_ms = None
                donor_phase_ps = [
                    est.floor_charge_ps + max(f_ps, est.serialization_ps)
                    for est, f_ps in zip(donor_estimates, fabric_jcts, strict=True)
                ]
                donor_total_ps = sum(donor_phase_ps) * represented_layers
                donor_ms = donor_total_ps / 1_000_000_000
                cross_node_bytes = op_bytes * (ep_width - 8) / ep_width
                phys_floor_ps = (
                    cross_node_bytes / FABRIC_LINK_BYTES_PER_SECOND * 1e12
                )
                if any(p < phys_floor_ps for p in donor_phase_ps):
                    physical_floors_held = False
        else:
            anchor_f = fabric_jct_by_ep[128]
            extrap_f = [f * 31.0 / 15.0 for f in anchor_f]
            legacy_total_ps = None
            legacy_ms = (
                sum(
                    est.floor_charge_ps + max(f_ps, est.serialization_ps)
                    for est, f_ps in zip(legacy_estimates, extrap_f, strict=True)
                )
                * represented_layers
                / 1_000_000_000
            )
            succ_total_ps = None
            succ_ms = None
            donor_total_ps = None
            donor_ms = (
                sum(
                    est.floor_charge_ps + max(f_ps, est.serialization_ps)
                    for est, f_ps in zip(donor_estimates, extrap_f, strict=True)
                )
                * represented_layers
                / 1_000_000_000
            )
            fabric_jcts = []

        ext_ms = external_ms_by_ep[ep_width]
        legacy_quotient = legacy_ms / ext_ms
        effective_succ_ms = succ_ms if succ_ms is not None else donor_ms
        assert effective_succ_ms is not None
        effective_succ_quotient = effective_succ_ms / ext_ms
        scored = ep_width in (8, 32, 128)
        legacy_outcome = (
            ("PASS" if legacy_quotient >= 1.0 else "REFUTED")
            if scored
            else "UNSCORED DIAGNOSTIC"
        )
        successor_outcome = (
            ("PASS" if (succ_ms is not None and effective_succ_quotient >= 1.0) else "REFUTED")
            if scored
            else "UNSCORED DIAGNOSTIC"
        )
        family_d_rows.append(
            {
                "expert_parallel": ep_width,
                "scored": scored,
                "operation_buffer_bytes": op_bytes,
                "represented_layers": represented_layers,
                "fabric_jct_ps_per_phase": fabric_jcts,
                "external_ms": ext_ms,
                "legacy_authority_id": LEGACY_H200_COLLECTIVE_FLOOR_ID,
                "legacy_packet_ps": legacy_total_ps,
                "legacy_packet_ms": legacy_ms,
                "legacy_quotient": legacy_quotient,
                "legacy_outcome": legacy_outcome,
                "successor_authority_id": SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
                "successor_direct_rejected": direct_rejected,
                "successor_direct_rejection_reason": direct_error,
                "successor_direct_packet_ps": succ_total_ps,
                "successor_direct_packet_ms": succ_ms,
                "successor_compatibility_donor_packet_ps": donor_total_ps,
                "successor_compatibility_donor_packet_ms": donor_ms,
                "successor_effective_packet_ms": effective_succ_ms,
                "successor_effective_quotient": effective_succ_quotient,
                "successor_binding_mode": (
                    "calibrated-direct-anchor"
                    if not direct_rejected
                    else "direct-unfitted-rank-rejected; explicit-rank8-compatibility-donor-transfer"
                ),
                "successor_evidence_class": (
                    direct_estimates[0].evidence_class
                    if direct_estimates
                    else donor_estimates[0].evidence_class
                ),
                "successor_outcome": successor_outcome,
                "direct_estimates": [est.as_dict() for est in direct_estimates],
            }
        )

    g6_held = (
        physical_floors_held
        and fabric_jct_by_ep[8] == [0, 0]
        and fabric_jct_by_ep[32] == [53_827_200, 53_827_200]
        and fabric_jct_by_ep[128] == [227_075_200, 227_075_200]
    )

    # 9-cell intra-node (W x P) matrix + B4 2-step TTFT/TPOT + B5 3-consumer parity
    payloads = (65_536, 196_608, 1_048_576)
    tp_widths = (2, 4, 8)
    grid_dims = _dims(4_096)
    grid_latencies: dict[str, dict[tuple[int, int], int]] = {
        "default": {},
        "off": {},
        "legacy": {},
        "successor": {},
    }
    successor_all_zero_local = True
    legacy_all_split = True
    off_all_empty_outcomes = True
    three_consumer_max_residual_ps = 0

    for w in tp_widths:
        hosts = ("node",) * w
        for p_bytes in payloads:
            tokens = p_bytes // (4_096 * 2)
            rec = StepRecord(
                step_index=0,
                virtual_time_ps=0,
                scheduled=[
                    ScheduledRequest(
                        "r0",
                        RequestPhase.PREFILL,
                        num_new_tokens=tokens,
                        context_length=tokens,
                    )
                ],
                num_sampled=1,
            )
            arm_configs = {
                "default": {},
                "off": {"collective_floor_authority": "off"},
                "legacy": {
                    "collective_floor_authority": LEGACY_H200_COLLECTIVE_FLOOR_ID,
                    "collective_floor_dtype": "half",
                },
                "successor": {
                    "collective_floor_authority": SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
                    "collective_floor_dtype": "half",
                },
            }
            for arm_name, extra in arm_configs.items():
                sink = HtsimStepSink(
                    HtsimStepSinkConfig(
                        profile="rnic-nn-fluid",
                        tp_ranks=tuple(range(w)),
                        dims=grid_dims,
                        workdir=workdir / f"grid-w{w}-p{p_bytes}-{arm_name}",
                        placement_manifest=_manifest(hosts),
                        provider=_FixedProvider(),
                        **extra,
                    )
                )
                step_res = sink(rec)
                if step_res is None:
                    raise RuntimeError("grid sink returned None")
                grid_latencies[arm_name][(w, p_bytes)] = step_res.step_latency_ps
                if arm_name in ("default", "off"):
                    if sink.collective_floor_timing_outcomes:
                        off_all_empty_outcomes = False
                elif arm_name == "successor":
                    (timing,) = sink.collective_floor_timing_outcomes
                    if any(a.local_service_ps != 0 for a in timing.artifacts) or any(
                        a.aggregate_floor_ps < 0 for a in timing.artifacts
                    ):
                        successor_all_zero_local = False
                    if p_bytes == 196_608:
                        per_ar_sink = sum(
                            a.composed_service_ps
                            for a in timing.artifacts
                            if a.collective_operation_id
                            == timing.artifacts[0].collective_operation_id
                        )
                        direct_sum = sum(
                            successor.estimate(
                                dtype="half",
                                operation=op,
                                ranks=w,
                                message_bytes=p_bytes,
                            ).completion_ps
                            for op in ("all_gather", "reduce_scatter")
                        )
                        comp_sum = sum(
                            compare_collective_service_to_floor(
                                invocation=_service_inv(
                                    sequence=idx,
                                    kind=op,
                                    payload_bytes=p_bytes,
                                    world_size=w,
                                    service_ps=15_000_000,
                                ),
                                environment=_service_env("h200_sxm", "nccl"),
                                calibration=successor,
                                floor_dtype="half",
                            ).estimate.completion_ps
                            for idx, op in enumerate(("all_gather", "reduce_scatter"))
                        )
                        three_consumer_max_residual_ps = max(
                            three_consumer_max_residual_ps,
                            abs(per_ar_sink - direct_sum),
                            abs(comp_sum - direct_sum),
                        )
                elif arm_name == "legacy":
                    (timing,) = sink.collective_floor_timing_outcomes
                    if not (
                        any(a.aggregate_floor_ps > 0 for a in timing.artifacts)
                        and all(a.local_service_ps > 0 for a in timing.artifacts)
                    ):
                        legacy_all_split = False
                    if p_bytes == 196_608:
                        per_ar_sink = sum(
                            a.composed_service_ps
                            for a in timing.artifacts
                            if a.collective_operation_id
                            == timing.artifacts[0].collective_operation_id
                        )
                        direct_sum = sum(
                            legacy.estimate(
                                dtype="half",
                                operation=op,
                                ranks=w,
                                message_bytes=p_bytes,
                            ).completion_ps
                            for op in ("all_gather", "reduce_scatter")
                        )
                        comp_sum = sum(
                            compare_collective_service_to_floor(
                                invocation=_service_inv(
                                    sequence=idx,
                                    kind=op,
                                    payload_bytes=p_bytes,
                                    world_size=w,
                                    service_ps=15_000_000,
                                ),
                                environment=_service_env("h200_sxm", "nccl"),
                                calibration=legacy,
                                floor_dtype="half",
                            ).estimate.completion_ps
                            for idx, op in enumerate(("all_gather", "reduce_scatter"))
                        )
                        three_consumer_max_residual_ps = max(
                            three_consumer_max_residual_ps,
                            abs(per_ar_sink - direct_sum),
                            abs(comp_sum - direct_sum),
                        )

    width_monotone_and_large_payload = True
    off_matches_default_grid = True
    for p_bytes in payloads:
        for arm_name in ("off", "legacy", "successor"):
            l2 = grid_latencies[arm_name][(2, p_bytes)]
            l4 = grid_latencies[arm_name][(4, p_bytes)]
            l8 = grid_latencies[arm_name][(8, p_bytes)]
            if not (l2 < l4 < l8):
                width_monotone_and_large_payload = False
        for w in tp_widths:
            if (
                grid_latencies["off"][(w, p_bytes)]
                != grid_latencies["default"][(w, p_bytes)]
            ):
                off_matches_default_grid = False
    for w in tp_widths:
        for arm_name in ("off", "legacy", "successor"):
            if not (
                grid_latencies[arm_name][(w, 1_048_576)]
                > max(
                    grid_latencies[arm_name][(w, 65_536)],
                    grid_latencies[arm_name][(w, 196_608)],
                )
            ):
                width_monotone_and_large_payload = False

    # B4: 2-step closed-loop TTFT and TPOT
    closed_loop_totals = {}
    arrivals = {f"r{idx}": 0 for idx in range(8)}
    for arm_name, extra in (
        ("default", {}),
        ("off", {"collective_floor_authority": "off"}),
        (
            "legacy",
            {
                "collective_floor_authority": LEGACY_H200_COLLECTIVE_FLOOR_ID,
                "collective_floor_dtype": "half",
            },
        ),
        (
            "successor",
            {
                "collective_floor_authority": SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
                "collective_floor_dtype": "half",
            },
        ),
    ):
        sink = HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=tuple(range(8)),
                dims=grid_dims,
                workdir=workdir / f"closed-loop-{arm_name}",
                placement_manifest=_manifest(("node",) * 8),
                provider=_FixedProvider(),
                **extra,
            )
        )
        reducer = HtsimRequestMetricReducer(arrivals)
        s0 = StepRecord(
            step_index=0,
            virtual_time_ps=0,
            scheduled=[
                ScheduledRequest(
                    "r0",
                    RequestPhase.PREFILL,
                    num_new_tokens=24,
                    context_length=24,
                )
            ],
            num_sampled=1,
        )
        r0 = sink(s0)
        assert r0 is not None
        reducer.consume(s0, r0, sink.locality_outcomes[0])

        s1 = StepRecord(
            step_index=1,
            virtual_time_ps=r0.completed_at_ps,
            scheduled=[
                ScheduledRequest(
                    f"r{idx}",
                    RequestPhase.DECODE,
                    num_new_tokens=1,
                    context_length=25,
                )
                for idx in range(8)
            ],
            num_sampled=8,
        )
        r1 = sink(s1)
        assert r1 is not None
        reducer.consume(s1, r1, sink.locality_outcomes[1])
        req_tot = next(row for row in reducer.totals() if row.request_id == "r0")
        assert req_tot.tpot_ps is not None
        closed_loop_totals[arm_name] = {
            "ttft_ps": req_tot.ttft_ps,
            "tpot_ps": int(req_tot.tpot_ps),
            "ttft_floor_ps": req_tot.ttft_media.collective_floor_ps,
            "decode_floor_ps": req_tot.decode_media.collective_floor_ps,
        }

    # E7 and E8 in-situ comparisons
    env_h200 = _service_env("h200_sxm", "nccl")
    ag_inv = _service_inv(
        sequence=0,
        kind="all_gather",
        payload_bytes=196_608,
        world_size=8,
        service_ps=15_000_000,
    )
    rs_inv = _service_inv(
        sequence=1,
        kind="reduce_scatter",
        payload_bytes=196_608,
        world_size=8,
        service_ps=15_000_000,
    )
    ag_leg_cmp = compare_collective_service_to_floor(
        invocation=ag_inv, environment=env_h200, calibration=legacy, floor_dtype="half"
    )
    ag_suc_cmp = compare_collective_service_to_floor(
        invocation=ag_inv,
        environment=env_h200,
        calibration=successor,
        floor_dtype="half",
    )
    rs_leg_cmp = compare_collective_service_to_floor(
        invocation=rs_inv, environment=env_h200, calibration=legacy, floor_dtype="half"
    )
    rs_suc_cmp = compare_collective_service_to_floor(
        invocation=rs_inv,
        environment=env_h200,
        calibration=successor,
        floor_dtype="half",
    )

    # Refusal controls R1..R8
    def _expect_raises(exc_types: tuple[type[BaseException], ...], fn) -> bool:
        try:
            fn()
        except exc_types:
            return True
        return False

    r1_ok = all(
        _expect_raises(
            (ValueError,),
            lambda bad=bad: resolve_h200_collective_authority(bad, database=database),
        )
        for bad in (
            "",
            "default",
            "latest",
            "auto",
            "successor",
            "legacy",
            "unknown-v9",
        )
    ) and _expect_raises(
        (TypeError,),
        lambda: resolve_h200_collective_authority(None),  # type: ignore[arg-type]
    )

    r2_ok = (
        all(
            _expect_raises(
                (ValueError,),
                lambda bad=bad: HtsimStepSinkConfig(
                    profile="rnic-nn-fluid",
                    tp_ranks=tuple(range(8)),
                    dims=grid_dims,
                    workdir=workdir / "r2",
                    placement_manifest=_manifest(("node",) * 8),
                    provider=_FixedProvider(),
                    collective_floor_authority=bad,
                ),
            )
            for bad in ("", "default", "latest", "auto")
        )
        and _expect_raises(
            (ValueError,),
            lambda: HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=tuple(range(8)),
                dims=grid_dims,
                workdir=workdir / "r2-conflict-cal",
                placement_manifest=_manifest(("node",) * 8),
                provider=_FixedProvider(),
                collective_floor_authority="off",
                collective_floor_calibration=legacy,
                collective_floor_dtype="half",
            ),
        )
        and _expect_raises(
            (ValueError,),
            lambda: HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=tuple(range(8)),
                dims=grid_dims,
                workdir=workdir / "r2-conflict-dtype",
                placement_manifest=_manifest(("node",) * 8),
                provider=_FixedProvider(),
                collective_floor_authority="off",
                collective_floor_dtype="half",
            ),
        )
    )

    r3_ok = _expect_raises(
        (ValueError,),
        lambda: HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tuple(range(8)),
            dims=grid_dims,
            workdir=workdir / "r3",
            placement_manifest=_manifest(("node",) * 8),
            provider=_FixedProvider(),
            collective_floor_authority=SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
            collective_floor_calibration=legacy,
            collective_floor_dtype="half",
        ),
    )

    step_probe = StepRecord(
        step_index=0,
        virtual_time_ps=0,
        scheduled=[
            ScheduledRequest(
                "r0", RequestPhase.PREFILL, num_new_tokens=24, context_length=24
            )
        ],
        num_sampled=1,
    )
    cross_node_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tuple(range(8)),
            dims=grid_dims,
            workdir=workdir / "r4-cross",
            placement_manifest=_manifest(("node-a",) * 4 + ("node-b",) * 4),
            provider=_FixedProvider(),
            collective_floor_authority=SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
            collective_floor_dtype="half",
        )
    )
    tp16_sink = HtsimStepSink(
        HtsimStepSinkConfig(
            profile="rnic-nn-fluid",
            tp_ranks=tuple(range(16)),
            dims=grid_dims,
            workdir=workdir / "r4-tp16",
            placement_manifest=_manifest(("node",) * 16),
            provider=_FixedProvider(),
            collective_floor_authority=SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
            collective_floor_dtype="half",
        )
    )
    r4_ok = _expect_raises((ValueError,), lambda: cross_node_sink(step_probe)) and (
        _expect_raises((ValueError,), lambda: tp16_sink(step_probe))
    )

    r5_ok = all(
        _expect_raises(
            (ValueError,),
            lambda rk=rk: successor.estimate(
                dtype="half",
                operation="all_gather",
                ranks=rk,
                message_bytes=196_608 * (rk // 8),
            ),
        )
        for rk in (32, 128, 256)
    ) and all(
        _expect_raises(
            (ValueError,),
            lambda dt_op=dt_op: successor.estimate(
                dtype=dt_op[0],
                operation=dt_op[1],
                ranks=8,
                message_bytes=196_608,
            ),
        )
        for dt_op in (("int8", "moe_dispatch"), ("half", "moe_combine"))
    )

    r6_ok = (
        _expect_raises(
            (CollectiveFloorEnvironmentMismatchError,),
            lambda: compare_collective_service_to_floor(
                invocation=ag_inv,
                environment=_service_env("a100_sxm", "nccl"),
                calibration=successor,
                floor_dtype="half",
            ),
        )
        and _expect_raises(
            (CollectiveServiceFloorTransferError,),
            lambda: compare_collective_service_to_floor(
                invocation=_service_inv(
                    sequence=9,
                    kind="all_gather",
                    payload_bytes=600_000_000,
                    world_size=8,
                    service_ps=15_000_000,
                ),
                environment=env_h200,
                calibration=successor,
                floor_dtype="half",
            ),
        )
        and _expect_raises(
            (ValueError,),
            lambda: compare_collective_service_to_floor(
                invocation=_service_inv(
                    sequence=10,
                    kind="all_gather",
                    payload_bytes=196_608,
                    world_size=32,
                    service_ps=15_000_000,
                ),
                environment=env_h200,
                calibration=successor,
                floor_dtype="half",
            ),
        )
    )

    ep32_req = minimax_runner._dense_floor_requests(minimax_cfg, width=32)[0]
    r7_ok = _expect_raises(
        (CollectiveFloorTransferError,),
        lambda: minimax_runner._collective_floor_estimate(
            successor,
            dtype=ep32_req["dtype"],
            operation=ep32_req["operation"],
            ranks=32,
            message_bytes=ep32_req["message_bytes"],
            donor=ep32_req["donor"],
            acknowledge_transfer=False,
            use_compatibility_transfer=True,
        ),
    )

    r8_ok = all(
        _expect_raises(
            (SystemExit,),
            lambda bad=bad: minimax_runner.main(
                ["--authority", bad, "--validate-tracked"]
            ),
        )
        for bad in ("default", "latest", "auto")
    )

    ep8_row = family_d_rows[0]
    ep32_row = family_d_rows[1]
    ep128_row = family_d_rows[2]
    ep256_row = family_d_rows[3]
    ep8_ag = next(
        d
        for d in ep8_row["direct_estimates"]
        if d["requested_operation"] == "all_gather"
    )
    ep8_rs = next(
        d
        for d in ep8_row["direct_estimates"]
        if d["requested_operation"] == "reduce_scatter"
    )

    e_exp = expectations["exact_oracles"]
    e1 = e_exp["E1_successor_authority_identity"]
    e1_ok = (
        successor.calibration_id == e1["calibration_id"]
        and successor.model_form == e1["model_form"]
        and authority_sha256 == e1["authority_sha256"]
    )
    e2 = e_exp["E2_ep8_all_gather_estimate"]
    e2_ok = all(ep8_ag[k] == e2[k] for k in e2)
    e3 = e_exp["E3_ep8_reduce_scatter_estimate"]
    e3_ok = all(ep8_rs[k] == e3[k] for k in e3)

    e4 = e_exp["E4_ep8_65_layer_minimax_totals"]
    per_layer_leg = ep8_row["legacy_packet_ps"] // 65
    per_layer_suc = ep8_row["successor_direct_packet_ps"] // 65
    e4_ok = (
        per_layer_leg == e4["per_layer_legacy_ps"]
        and per_layer_suc == e4["per_layer_successor_ps"]
        and (per_layer_suc - per_layer_leg) == e4["per_layer_delta_ps"]
        and ep8_row["legacy_packet_ps"] == e4["total_65_layer_legacy_ps"]
        and ep8_row["successor_direct_packet_ps"] == e4["total_65_layer_successor_ps"]
        and (ep8_row["successor_direct_packet_ps"] - ep8_row["legacy_packet_ps"])
        == e4["total_65_layer_delta_ps"]
        and abs(ep8_row["external_ms"] - e4["external_ms"]) <= 1e-12
        and abs(ep8_row["legacy_packet_ms"] - e4["legacy_modeled_ms"]) <= 1e-12
        and abs(ep8_row["successor_direct_packet_ms"] - e4["successor_modeled_ms"])
        <= 1e-12
    )

    e5 = e_exp["E5_compatibility_donor_transfer_wider_widths"]
    e5_ok = (
        ep32_row["successor_compatibility_donor_packet_ps"] == e5["ep32_packet_ps"]
        and ep128_row["successor_compatibility_donor_packet_ps"]
        == e5["ep128_packet_ps"]
        and abs(
            ep256_row["successor_compatibility_donor_packet_ms"]
            - e5["ep256_diagnostic_ms"]
        )
        <= e5["tolerance_ms"]
    )

    e6 = e_exp["E6_step_sink_tp8_196608b_single_step_delta"]
    tp8_196k_delta = (
        grid_latencies["successor"][(8, 196_608)]
        - grid_latencies["legacy"][(8, 196_608)]
    )
    e6_ok = tp8_196k_delta == e6["step_latency_delta_ps"]

    e7 = e_exp["E7_in_situ_all_gather_comparison"]
    e7_ok = (
        ag_leg_cmp.residual_ps == e7["legacy_residual_ps"]
        and ag_suc_cmp.residual_ps == e7["successor_residual_ps"]
        and (ag_suc_cmp.residual_ps - ag_leg_cmp.residual_ps)
        == e7["residual_delta_ps"]
    )

    e8 = e_exp["E8_in_situ_reduce_scatter_comparison"]
    e8_ok = (
        rs_leg_cmp.residual_ps == e8["legacy_residual_ps"]
        and rs_suc_cmp.residual_ps == e8["successor_residual_ps"]
        and (rs_suc_cmp.residual_ps - rs_leg_cmp.residual_ps)
        == e8["residual_delta_ps"]
    )

    b_f1 = expectations["behavioral_families"]["F1_minimax_family_d_superseding_rebinding"]
    b1_spec, b2_spec = b_f1[0], b_f1[1]
    b1_ok = (
        abs(ep8_row["legacy_quotient"] - b1_spec["legacy_quotient"])
        <= b1_spec["quotient_tolerance"]
        and abs(
            ep8_row["successor_effective_quotient"] - b1_spec["successor_quotient"]
        )
        <= b1_spec["quotient_tolerance"]
        and ep8_row["legacy_outcome"] == b1_spec["legacy_outcome"]
        and ep8_row["successor_outcome"] == b1_spec["successor_outcome"]
    )
    legacy_d_passed = sum(
        1 for r in family_d_rows if r["scored"] and r["legacy_outcome"] == "PASS"
    )
    succ_d_passed = sum(
        1 for r in family_d_rows if r["scored"] and r["successor_outcome"] == "PASS"
    )
    b2_ok = (
        legacy_d_passed == b2_spec["legacy_passed"]
        and succ_d_passed == b2_spec["successor_passed"]
        and sum(1 for r in family_d_rows if r["scored"]) == b2_spec["denominator"]
        and abs(
            ep32_row["successor_effective_quotient"] - b2_spec["ep32_donor_quotient"]
        )
        <= b2_spec["quotient_tolerance"]
        and abs(
            ep128_row["successor_effective_quotient"] - b2_spec["ep128_donor_quotient"]
        )
        <= b2_spec["quotient_tolerance"]
        and abs(
            ep256_row["successor_effective_quotient"]
            - b2_spec["ep256_diagnostic_quotient"]
        )
        <= b2_spec["quotient_tolerance"]
        and ep256_row["successor_outcome"] == "UNSCORED DIAGNOSTIC"
    )

    b_f2 = expectations["behavioral_families"][
        "F2_intra_node_composition_and_closed_loop_propagation"
    ]
    b4_spec = b_f2[1]
    b3_ok = (
        successor_all_zero_local
        and legacy_all_split
        and off_all_empty_outcomes
        and off_matches_default_grid
        and width_monotone_and_large_payload
    )
    ttft_delta = (
        closed_loop_totals["successor"]["ttft_ps"]
        - closed_loop_totals["legacy"]["ttft_ps"]
    )
    tpot_delta = (
        closed_loop_totals["successor"]["tpot_ps"]
        - closed_loop_totals["legacy"]["tpot_ps"]
    )
    b4_ok = (
        ttft_delta == b4_spec["ttft_delta_ps"]
        and tpot_delta == b4_spec["tpot_delta_ps"]
        and (
            closed_loop_totals["off"]["ttft_ps"]
            - closed_loop_totals["default"]["ttft_ps"]
        )
        == b4_spec["off_vs_default_delta_ps"]
        and (
            closed_loop_totals["off"]["tpot_ps"]
            - closed_loop_totals["default"]["tpot_ps"]
        )
        == b4_spec["off_vs_default_delta_ps"]
    )

    b5_ok = three_consumer_max_residual_ps == 0
    calibrated_eps = [
        r["expert_parallel"]
        for r in family_d_rows
        if not r["successor_direct_rejected"]
        and r["successor_evidence_class"] == COLLECTIVE_FLOOR_CALIBRATED
    ]
    rejected_eps = [
        r["expert_parallel"]
        for r in family_d_rows
        if r["successor_direct_rejected"]
        and r["successor_evidence_class"] == COLLECTIVE_FLOOR_TRANSFERRED
    ]
    b6_ok = calibrated_eps == [8] and rejected_eps == [32, 128, 256]

    return {
        "authority_sha256": authority_sha256,
        "guards_partial": {
            "G3_legacy_minimax_publication_and_16_queries_preserved": {
                "held": g3_held,
                "checked_queries": checked_queries,
                "mismatches": query_mismatches,
                "pin_digests": pin_digests,
            },
            "G4_pre_wave_default_and_explicit_off_bypass_exact": {
                "held": g4_held,
                "golden_record_sha256": hashlib.sha256(expected_bypass_bytes).hexdigest(),
            },
            "G5_live_external_sdk_family_e_and_c_exact": {
                "held": g5_held,
                "live_dispatch_hex": live_dispatch_hex,
                "live_decode_hex": live_decode_hex,
            },
            "G6_live_htsim_clos_packet_execution_and_physical_floor": {
                "held": g6_held,
                "fabric_jct_ps_by_ep": {
                    str(k): v for k, v in sorted(fabric_jct_by_ep.items())
                },
            },
        },
        "family_d_superseding_publication": {
            "unchanged_ratio_floor": 1.0,
            "legacy_authority_id": LEGACY_H200_COLLECTIVE_FLOOR_ID,
            "legacy_family_d_passed": legacy_d_passed,
            "successor_authority_id": SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
            "successor_family_d_passed": succ_d_passed,
            "scored_denominator": 3,
            "rows": family_d_rows,
        },
        "intra_node_grid_step_latency_ps": {
            arm: {f"w{w}_p{p}": val for (w, p), val in sorted(cells.items())}
            for arm, cells in sorted(grid_latencies.items())
        },
        "closed_loop_tp8": closed_loop_totals,
        "in_situ_comparisons": {
            "all_gather_196608b_r8": {
                "legacy_residual_ps": ag_leg_cmp.residual_ps,
                "successor_residual_ps": ag_suc_cmp.residual_ps,
                "delta_ps": ag_suc_cmp.residual_ps - ag_leg_cmp.residual_ps,
            },
            "reduce_scatter_196608b_r8": {
                "legacy_residual_ps": rs_leg_cmp.residual_ps,
                "successor_residual_ps": rs_suc_cmp.residual_ps,
                "delta_ps": rs_suc_cmp.residual_ps - rs_leg_cmp.residual_ps,
            },
        },
        "exact_oracles": {
            "E1_successor_authority_identity": e1_ok,
            "E2_ep8_all_gather_estimate": e2_ok,
            "E3_ep8_reduce_scatter_estimate": e3_ok,
            "E4_ep8_65_layer_minimax_totals": e4_ok,
            "E5_compatibility_donor_transfer_wider_widths": e5_ok,
            "E6_step_sink_tp8_196608b_single_step_delta": e6_ok,
            "E7_in_situ_all_gather_comparison": e7_ok,
            "E8_in_situ_reduce_scatter_comparison": e8_ok,
        },
        "behavioral_instances": {
            "B1": b1_ok,
            "B2": b2_ok,
            "B3": b3_ok,
            "B4": b4_ok,
            "B5": b5_ok,
            "B6": b6_ok,
        },
        "refusal_controls": {
            "R1_registry_rejects_implicit_or_unknown_authority_aliases": r1_ok,
            "R2_step_sink_config_rejects_implicit_or_conflicting_off_authority": r2_ok,
            "R3_step_sink_config_rejects_authority_id_vs_object_mismatch": r3_ok,
            "R4_step_sink_successor_rejects_cross_node_and_unfitted_tp16": r4_ok,
            "R5_successor_direct_estimate_rejects_unfitted_ranks_and_sparse_ops": r5_ok,
            "R6_in_situ_comparison_successor_enforces_env_range_and_rank_refusals": r6_ok,
            "R7_compatibility_donor_transfer_rejects_unacknowledged_ep32": r7_ok,
            "R8_minimax_runner_rejects_implicit_or_unknown_authority_flag": r8_ok,
        },
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "expert_parallel",
        "scored",
        "operation_buffer_bytes",
        "represented_layers",
        "external_ms",
        "legacy_authority_id",
        "legacy_packet_ms",
        "legacy_quotient",
        "legacy_outcome",
        "successor_authority_id",
        "successor_direct_rejected",
        "successor_binding_mode",
        "successor_evidence_class",
        "successor_effective_packet_ms",
        "successor_effective_quotient",
        "successor_outcome",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def _run_study(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    head_commit = _git("rev-parse", "HEAD")
    exp_lf_sha = _lf_sha256(EXPECTATIONS_PATH)
    g1_held = (
        _is_ancestor(FREEZE_COMMIT, head_commit)
        and head_commit != FREEZE_COMMIT
        and exp_lf_sha == FREEZE_EXPECTATIONS_LF_SHA256
    )

    worker_payloads = []
    for idx in (1, 2):
        wdir = out_dir / f"worker-{idx}"
        proc = subprocess.run(
            [
                sys.executable,
                os.fspath(Path(__file__).resolve()),
                "--worker",
                "--workdir",
                os.fspath(wdir),
            ],
            cwd=REPO_ROOT,
            env=os.environ.copy(),
            check=True,
            capture_output=True,
            text=True,
            timeout=1200,
        )
        worker_payloads.append(json.loads(proc.stdout.splitlines()[-1]))

    first_bytes = _canonical_json_bytes(worker_payloads[0])
    second_bytes = _canonical_json_bytes(worker_payloads[1])
    first_sha = hashlib.sha256(first_bytes).hexdigest()
    second_sha = hashlib.sha256(second_bytes).hexdigest()
    g2_held = first_bytes == second_bytes

    payload = worker_payloads[0]
    fatal_guards = {
        "G1_expectation_chronology_and_digest": {
            "held": g1_held,
            "freeze_commit": FREEZE_COMMIT,
            "run_commit": head_commit,
            "expectations_lf_sha256": exp_lf_sha,
        },
        "G2_two_fresh_process_determinism": {
            "held": g2_held,
            "count": 2,
            "first_sha256": first_sha,
            "second_sha256": second_sha,
        },
        **payload["guards_partial"],
    }

    guards_passed = sum(1 for g in fatal_guards.values() if g["held"])
    guards_total = len(fatal_guards)
    exact_passed = sum(1 for v in payload["exact_oracles"].values() if v)
    exact_total = len(payload["exact_oracles"])
    beh_passed = sum(1 for v in payload["behavioral_instances"].values() if v)
    beh_total = len(payload["behavioral_instances"])
    ref_passed = sum(1 for v in payload["refusal_controls"].values() if v)
    ref_total = len(payload["refusal_controls"])

    if guards_passed != guards_total:
        verdict = "VOID"
    elif (
        exact_passed == exact_total
        and beh_passed == beh_total
        and ref_passed == ref_total
    ):
        verdict = "PASS"
    else:
        verdict = "NONVOID"

    results = {
        "schema": "simllm-minimax-successor-authority-results-v1",
        "task_id": "TRAF-83",
        "calibration_claim": False,
        "verdict": verdict,
        "freeze_commit": FREEZE_COMMIT,
        "run_commit": head_commit,
        "expectations_lf_sha256": exp_lf_sha,
        "runtime_environment": {
            "external_aic_venv": "${SIMLLM_EXTERNAL_AIC_VENV}",
            "htsim_rnic": "${SIMLLM_HTSIM_RNIC}",
            "txt2bin": "${SIMLLM_TXT2BIN}",
        },
        "evidence_tallies": {
            "fatal_guards": {"held": guards_passed, "total": guards_total},
            "exact_oracles": {"passed": exact_passed, "total": exact_total},
            "behavioral_instances": {"passed": beh_passed, "total": beh_total},
            "refusal_controls": {"passed": ref_passed, "total": ref_total},
        },
        "fatal_guards": fatal_guards,
        "exact_oracles": payload["exact_oracles"],
        "behavioral_instances": payload["behavioral_instances"],
        "refusal_controls": payload["refusal_controls"],
        "authority_sha256": payload["authority_sha256"],
        "family_d_superseding_publication": payload[
            "family_d_superseding_publication"
        ],
        "intra_node_grid_step_latency_ps": payload[
            "intra_node_grid_step_latency_ps"
        ],
        "closed_loop_tp8": payload["closed_loop_tp8"],
        "in_situ_comparisons": payload["in_situ_comparisons"],
    }

    results_path = out_dir / "results.json"
    csv_path = out_dir / "results.csv"
    results_path.write_bytes(_pretty_json_bytes(results))
    _write_csv(csv_path, payload["family_d_superseding_publication"]["rows"])

    print(
        f"VERDICT: {verdict} | guards={guards_passed}/{guards_total} | "
        f"exact={exact_passed}/{exact_total} | behavioral={beh_passed}/{beh_total} | "
        f"refusals={ref_passed}/{ref_total}"
    )
    return 0 if verdict == "PASS" else 1


def _check_results(results_path: Path) -> int:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    if data.get("schema") != "simllm-minimax-successor-authority-results-v1":
        raise SystemExit("unexpected results schema")
    if data.get("calibration_claim") is not False:
        raise SystemExit("calibration_claim must be False")
    if data.get("freeze_commit") != FREEZE_COMMIT:
        raise SystemExit("freeze_commit disagrees with pre-registration")
    if data.get("expectations_lf_sha256") != FREEZE_EXPECTATIONS_LF_SHA256:
        raise SystemExit("expectations_lf_sha256 disagrees with pre-registration")
    if _lf_sha256(EXPECTATIONS_PATH) != FREEZE_EXPECTATIONS_LF_SHA256:
        raise SystemExit("tracked expectations.json was modified after freeze")
    tallies = data["evidence_tallies"]
    beh = data["behavioral_instances"]
    succ_grid = data["intra_node_grid_step_latency_ps"]["successor"]
    post_specified_ps1 = all(
        succ_grid[f"w{w}_p1048576"]
        > max(succ_grid[f"w{w}_p65536"], succ_grid[f"w{w}_p196608"])
        for w in (2, 4, 8)
    )
    if (
        tallies["fatal_guards"] != {"held": 6, "total": 6}
        or tallies["exact_oracles"] != {"passed": 8, "total": 8}
        or tallies["refusal_controls"] != {"passed": 8, "total": 8}
        or data.get("verdict") not in {"PASS", "NONVOID"}
        or not all(beh[k] for k in ("B1", "B2", "B4", "B5", "B6"))
        or not post_specified_ps1
    ):
        raise SystemExit(f"study check failed: {tallies}")
    fam_d = data["family_d_superseding_publication"]
    if fam_d["legacy_family_d_passed"] != 1 or fam_d["successor_family_d_passed"] != 0:
        raise SystemExit("Family D legacy/successor tallies disagree with 1/3 -> 0/3")
    print(f"CHECK OK: {results_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workdir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        if args.workdir is None:
            raise SystemExit("--worker requires --workdir")
        payload = _evaluate_worker(args.workdir)
        print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
        return 0
    if args.check is not None:
        return _check_results(args.check)
    if args.out is None:
        raise SystemExit("pass --out <dir> or --check <results.json>")
    return _run_study(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
