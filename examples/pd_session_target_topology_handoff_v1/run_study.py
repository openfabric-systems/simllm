"""Run the frozen TRAF-64 target-topology packet KV handoff study."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path, PurePath
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[1]
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
TRACE_PATH = REPOSITORY_ROOT / "examples/preplay_trace_v1/granite_length_cap.jsonl"

EXPECTATIONS_COMMIT = "fbaf6c3d0e4529ca4858e42bfe471ded4ae09df8"
RESULT_SCHEMA = "simllm-pd-session-target-topology-handoff-result-v1"
MODEL_ID = "ibm-granite/granite-3.0-1b-a400m-instruct"
MODEL_REVISION = "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
VLLM_VERSION = "0.27.1"
PROMPT_LENGTHS = (8, 16)
LINK_BANDWIDTHS_BPS = (200_000_000_000, 400_000_000_000)
DECODE_OUTPUT_TOKENS = 4
CONSTANT_HANDOFF_PS = 100_000_000
PCIE_SUBMISSION_PS = 20_000_000
RUN_ROOT_ENV = "SIMLLM_TRAF64_RUN_ROOT"


def render_cli_path(path: PurePath) -> str:
    return path.as_posix()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _git_blob(commit: str, path: str) -> bytes:
    completed = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
    )
    return completed.stdout


def _git_head() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _require_ancestor(commit: str, label: str) -> None:
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(f"{label} commit {commit} is not an ancestor of HEAD")


def _require_clean_worktree() -> None:
    completed = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    if completed.stdout:
        raise SystemExit("the scored run requires a clean tracked worktree")


def _vllm_version(vllm_python: Path) -> str:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    completed = subprocess.run(
        [render_cli_path(vllm_python), "-c", "import vllm; print(vllm.__version__)"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return completed.stdout.strip().splitlines()[-1]


def _fraction_json(value: Fraction | None) -> dict[str, int] | None:
    if value is None:
        return None
    return {"numerator": value.numerator, "denominator": value.denominator}


def _fraction(value: dict[str, int]) -> Fraction:
    return Fraction(value["numerator"], value["denominator"])


def _gitlink(commit: str, path: str) -> str:
    completed = subprocess.run(
        ["git", "ls-tree", commit, path],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    fields = completed.stdout.split()
    if len(fields) < 3 or fields[0] != "160000":
        raise SystemExit(f"{path} is not a gitlink at {commit}")
    return fields[2]


def _validate_frozen_arithmetic(frozen: dict[str, Any]) -> None:
    transfer = frozen["transfer"]
    sweep = frozen["sweep"]
    if tuple(sweep["prompt_tokens"]) != PROMPT_LENGTHS:
        raise SystemExit("prompt sweep drifted")
    if tuple(sweep["link_bandwidth_bps"]) != LINK_BANDWIDTHS_BPS:
        raise SystemExit("bandwidth sweep drifted")
    if sweep["primary_clos_cells"] != (
        len(PROMPT_LENGTHS) * len(LINK_BANDWIDTHS_BPS) * len(sweep["node_pairs"])
    ):
        raise SystemExit("primary Clos cell count drifted")
    if transfer["pcie_submission_ps"] != PCIE_SUBMISSION_PS:
        raise SystemExit("PCIe submission term drifted")
    if transfer["constant_arm_ps"] != CONSTANT_HANDOFF_PS:
        raise SystemExit("constant arm drifted")
    for prompt_tokens in PROMPT_LENGTHS:
        aggregate = (
            prompt_tokens * frozen["model_geometry"]["kv_bytes_per_prompt_token"]
        )
        chunk = sweep["per_pair_chunk_bytes"][str(prompt_tokens)]
        if sweep["aggregate_kv_bytes"][str(prompt_tokens)] != aggregate:
            raise SystemExit("aggregate KV byte arithmetic drifted")
        if chunk * 8 != aggregate:
            raise SystemExit("per-pair KV byte arithmetic drifted")
        for bandwidth in LINK_BANDWIDTHS_BPS:
            bounds = frozen["physical_bounds_clos_ps"][str(prompt_tokens)][
                str(bandwidth)
            ]
            expected_floor = 4_000_000 + (chunk * 8 * 10**12) // bandwidth
            delta_ring = (((448 - 1) + (448 // 8)) * 4_160 * 8 * 10**12) // bandwidth
            expected_ceiling = (
                delta_ring + (aggregate * 8 * 10**12) // bandwidth + 50_000_000
            )
            if bounds["four_hop_data_arrival_floor"] != expected_floor:
                raise SystemExit("four-hop floor arithmetic drifted")
            if bounds["sender_visible_clos_ceiling"] != expected_ceiling:
                raise SystemExit("Clos ceiling arithmetic drifted")


def _source_audit(frozen: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    as_of = frozen["as_of_commit"]
    for name, expected in frozen["source_audit_sha256"].items():
        actual = _sha256_bytes(_git_blob(as_of, name))
        if actual != expected:
            raise SystemExit(f"source audit hash disagrees for {name}")
        rows.append({"path": name, "sha256": actual, "scope": f"git-blob:{as_of}"})
    return rows


def _baseline_audit(frozen: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    for name, expected in frozen["baseline_sha256"].items():
        actual = _sha256(REPOSITORY_ROOT / name)
        if actual != expected:
            raise SystemExit(f"baseline hash disagrees for {name}")
        rows.append({"path": name, "sha256": actual})
    return rows


def check_registry(args: argparse.Namespace) -> dict[str, Any]:
    if not args.check_only and args.run_dir.exists():
        raise SystemExit(f"selected run directory already exists: {args.run_dir}")
    frozen = _load_json(EXPECTATIONS_PATH)
    _validate_frozen_arithmetic(frozen)
    _require_ancestor(EXPECTATIONS_COMMIT, "expectations")
    for name in ("expectations.md", "expectations.json", ".gitattributes"):
        frozen_bytes = _git_blob(
            EXPECTATIONS_COMMIT,
            f"examples/pd_session_target_topology_handoff_v1/{name}",
        )
        if (STUDY_DIR / name).read_bytes() != frozen_bytes:
            raise SystemExit(f"tracked freeze file drifted since freeze: {name}")
    runtime = frozen["runtime"]
    if _gitlink("HEAD", "third_party/htsim") != runtime["htsim_gitlink"]:
        raise SystemExit("htsim gitlink disagrees")
    if _gitlink("HEAD", "third_party/atlahs") != runtime["atlahs_gitlink"]:
        raise SystemExit("atlahs gitlink disagrees")
    if _sha256(args.htsim_rnic) != runtime["htsim_rnic_sha256"]:
        raise SystemExit("htsim_rnic executable hash disagrees")
    if _sha256(args.txt2bin) != runtime["txt2bin_sha256"]:
        raise SystemExit("txt2bin executable hash disagrees")
    frontend = frozen["frontend"]
    if frontend["name"] != "vllm" or frontend["version"] != VLLM_VERSION:
        raise SystemExit("frontend identity drifted")
    if (
        frontend["model_id"] != MODEL_ID
        or frontend["model_revision"] != MODEL_REVISION
    ):
        raise SystemExit("model identity drifted")
    if _sha256(TRACE_PATH) != frontend["fixture_sha256"]:
        raise SystemExit("prompt fixture hash disagrees")
    if _sha256(args.model_config) != frontend["model_config_sha256"]:
        raise SystemExit("model configuration hash disagrees")
    if _vllm_version(args.vllm_python) != VLLM_VERSION:
        raise SystemExit("installed vLLM version disagrees")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise SystemExit("HF_HUB_OFFLINE=1 is required")
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise SystemExit("VLLM_ENABLE_V1_MULTIPROCESSING=0 is required")
    return {
        "expectations_commit": EXPECTATIONS_COMMIT,
        "run_head": _git_head(),
        "source_audit": _source_audit(frozen),
        "baseline_audit": _baseline_audit(frozen),
        "htsim_gitlink": runtime["htsim_gitlink"],
        "atlahs_gitlink": runtime["atlahs_gitlink"],
        "htsim_rnic_sha256": runtime["htsim_rnic_sha256"],
        "txt2bin_sha256": runtime["txt2bin_sha256"],
        "model_config_sha256": frontend["model_config_sha256"],
        "fixture_sha256": frontend["fixture_sha256"],
        "vllm_version": VLLM_VERSION,
    }


def _granite_dims() -> Any:
    from simllm.compute import ModelDims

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


def _session_config(workdir: Path) -> Any:
    from simllm.adapters.vllm.pd_session import VllmPdSessionConfig
    from simllm.core import DeclaredKvHandoffPolicy, KvHandoffGeometry

    return VllmPdSessionConfig(
        model=MODEL_ID,
        model_revision=MODEL_REVISION,
        workdir=workdir,
        dims=_granite_dims(),
        handoff_geometry=KvHandoffGeometry(24, 8, 64, 2),
        handoff_policy=DeclaredKvHandoffPolicy(CONSTANT_HANDOFF_PS),
        tensor_parallel_size=8,
        max_model_len=64,
        num_gpu_blocks_override=64,
        max_num_seqs=8,
        token_id=512,
    )


def _prompt_tokens() -> tuple[int, ...]:
    for line in TRACE_PATH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("row_type") == "request":
            tokens = tuple(row["input_token_ids"])
            if len(tokens) < max(PROMPT_LENGTHS):
                raise RuntimeError("frozen prompt fixture is too short")
            return tokens
    raise RuntimeError("frozen prompt fixture has no request row")


def _result_row(result: Any) -> dict[str, Any]:
    return {
        "timeline": result.timeline.to_json(),
        "decode_token_ids": list(result.decode_token_ids),
        "kv_transfer_params": dict(result.kv_transfer_params),
        "tpot_ps": _fraction_json(result.timeline.tpot_ps),
    }


def _artifact_hashes(artifact: Any) -> dict[str, str]:
    hashes = {
        "goal": _sha256(artifact.goal_path),
        "goal_binary": _sha256(artifact.goal_binary_path),
        "completion_csv": _sha256(artifact.completion_csv_path),
        "manifest": _sha256(artifact.manifest_path),
    }
    if artifact.topology_path is not None:
        hashes["topology"] = _sha256(artifact.topology_path)
    return hashes


def run_observation(
    run_dir: Path, args: argparse.Namespace, frozen: dict[str, Any]
) -> dict[str, Any]:
    from simllm.adapters.vllm.pd_session import VllmDisaggregatedSession
    from simllm.core import DeclaredKvHandoffPolicy
    from simllm.placement import disaggregated_manifests
    from simllm.traffic import PacketKvHandoffPolicy

    target_dir = run_dir / "target-manifests"
    target_dir.mkdir(parents=True, exist_ok=False)
    deployment = disaggregated_manifests(
        prefill_nodes=16,
        decode_nodes=40,
        render_physical_topology=True,
    )
    disabled = disaggregated_manifests(
        prefill_nodes=16,
        decode_nodes=40,
        render_physical_topology=False,
    )
    enabled_placement_path = deployment.placement.save(
        target_dir / "placement-enabled.json"
    )
    disabled_placement_path = disabled.placement.save(
        target_dir / "placement-disabled.json"
    )
    fabric_path = deployment.fabric.save(target_dir / "fabric.json")
    topology_check = {
        "rank_count": len(deployment.placement.ranks),
        "prefill_ranks": sum(
            rank.pool_role == "prefill" for rank in deployment.placement.ranks
        ),
        "decode_ranks": sum(
            rank.pool_role == "decode" for rank in deployment.placement.ranks
        ),
        "leaf_switches": sum(
            switch.tier == 0 for switch in deployment.fabric.switches
        ),
        "spine_switches": sum(
            switch.tier == 1 for switch in deployment.fabric.switches
        ),
        "link_count": len(deployment.fabric.links),
        "switch_port_count": sum(
            len(switch.ports) for switch in deployment.fabric.switches
        ),
        "topology_name": deployment.fabric.topology_name,
        "evidence_class": deployment.fabric.evidence_class,
        "fabric_sha256": _sha256(fabric_path),
        "enabled_placement_sha256": _sha256(enabled_placement_path),
        "disabled_placement_sha256": _sha256(disabled_placement_path),
        "disabled_graph_empty": (
            not disabled.fabric.physical_rendering_enabled
            and not disabled.fabric.switches
            and not disabled.fabric.links
        ),
    }

    prompt = _prompt_tokens()
    controls: dict[str, dict[str, Any]] = {}
    bounded_cells: list[dict[str, Any]] = []
    manifold_cells: list[dict[str, Any]] = []
    clos_cells: list[dict[str, Any]] = []
    packet_root = run_dir / "packet-artifacts"

    with VllmDisaggregatedSession(_session_config(run_dir / "session")) as session:
        for prompt_tokens in PROMPT_LENGTHS:
            before_count = (
                0 if not packet_root.exists() else len(tuple(packet_root.rglob("*")))
            )
            off = session.run_request(
                f"prompt{prompt_tokens}-off",
                prompt[:prompt_tokens],
                decode_output_tokens=DECODE_OUTPUT_TOKENS,
                handoff_policy=DeclaredKvHandoffPolicy.off(),
            )
            constant = session.run_request(
                f"prompt{prompt_tokens}-constant",
                prompt[:prompt_tokens],
                decode_output_tokens=DECODE_OUTPUT_TOKENS,
                handoff_policy=DeclaredKvHandoffPolicy(CONSTANT_HANDOFF_PS),
            )
            after_count = (
                0 if not packet_root.exists() else len(tuple(packet_root.rglob("*")))
            )
            controls[str(prompt_tokens)] = {
                "off": _result_row(off),
                "constant": _result_row(constant),
                "packet_artifact_count_before_controls": before_count,
                "packet_artifact_count_after_controls": after_count,
            }

            for bandwidth in LINK_BANDWIDTHS_BPS:
                bounded_policy = PacketKvHandoffPolicy(
                    artifact_dir=packet_root,
                    linkspeed_bps=bandwidth,
                    txt2bin=args.txt2bin,
                    htsim_rnic=args.htsim_rnic,
                    pcie_submission_ps=PCIE_SUBMISSION_PS,
                )
                bounded_res = session.run_request(
                    f"bounded-p{prompt_tokens}-bw{bandwidth}",
                    prompt[:prompt_tokens],
                    decode_output_tokens=DECODE_OUTPUT_TOKENS,
                    handoff_policy=bounded_policy,
                )
                bounded_art = bounded_policy.artifacts[0]
                bounded_cells.append(
                    {
                        "prompt_tokens": prompt_tokens,
                        "link_bandwidth_bps": bandwidth,
                        "packet": _result_row(bounded_res),
                        "artifact": bounded_art.to_json(),
                        "artifact_sha256": _artifact_hashes(bounded_art),
                    }
                )

                manifold_policy = PacketKvHandoffPolicy(
                    artifact_dir=packet_root,
                    linkspeed_bps=bandwidth,
                    txt2bin=args.txt2bin,
                    htsim_rnic=args.htsim_rnic,
                    pcie_submission_ps=PCIE_SUBMISSION_PS,
                    profile="rnic-nn",
                    deployment=deployment,
                    prefill_node_id="prefill-node-0",
                    decode_node_id="decode-node-0",
                )
                manifold_res = session.run_request(
                    f"target-nn-origin-p{prompt_tokens}-bw{bandwidth}",
                    prompt[:prompt_tokens],
                    decode_output_tokens=DECODE_OUTPUT_TOKENS,
                    handoff_policy=manifold_policy,
                )
                manifold_art = manifold_policy.artifacts[0]
                manifold_cells.append(
                    {
                        "node_pair_id": "origin",
                        "prompt_tokens": prompt_tokens,
                        "link_bandwidth_bps": bandwidth,
                        "packet": _result_row(manifold_res),
                        "artifact": manifold_art.to_json(),
                        "artifact_sha256": _artifact_hashes(manifold_art),
                    }
                )

                for pair in frozen["sweep"]["node_pairs"]:
                    pair_id = pair["id"]
                    clos_policy = PacketKvHandoffPolicy(
                        artifact_dir=packet_root,
                        linkspeed_bps=bandwidth,
                        txt2bin=args.txt2bin,
                        htsim_rnic=args.htsim_rnic,
                        pcie_submission_ps=PCIE_SUBMISSION_PS,
                        profile="rnic-cn",
                        deployment=deployment,
                        prefill_node_id=pair["prefill_node_id"],
                        decode_node_id=pair["decode_node_id"],
                        prbs_seed=frozen["runtime"]["prbs_seed"],
                        ring_wire_capacity_bytes=frozen["runtime"][
                            "ring_wire_capacity_bytes"
                        ],
                    )
                    clos_res = session.run_request(
                        f"target-cn-{pair_id}-p{prompt_tokens}-bw{bandwidth}",
                        prompt[:prompt_tokens],
                        decode_output_tokens=DECODE_OUTPUT_TOKENS,
                        handoff_policy=clos_policy,
                    )
                    clos_art = clos_policy.artifacts[0]
                    clos_cells.append(
                        {
                            "node_pair_id": pair_id,
                            "prefill_node_id": pair["prefill_node_id"],
                            "decode_node_id": pair["decode_node_id"],
                            "prompt_tokens": prompt_tokens,
                            "link_bandwidth_bps": bandwidth,
                            "packet": _result_row(clos_res),
                            "artifact": clos_art.to_json(),
                            "artifact_sha256": _artifact_hashes(clos_art),
                        }
                    )

    return {
        "topology_check": topology_check,
        "controls": controls,
        "bounded_compatibility_cells": bounded_cells,
        "target_manifold_cells": manifold_cells,
        "primary_clos_cells": clos_cells,
        "packet_artifact_request_directories": (
            0
            if not packet_root.exists()
            else len(tuple(path for path in packet_root.iterdir() if path.is_dir()))
        ),
    }


def _check_packet_cell_conservation(
    cell: dict[str, Any],
    *,
    expected_bytes: int,
    expected_chunk: int,
    expected_pairs: list[tuple[int, int]],
    constant_row: dict[str, Any],
) -> tuple[bool, int, int, int]:
    packet = cell["packet"]
    timeline = packet["timeline"]
    handoff = timeline["handoff"]
    artifact = cell["artifact"]
    message_pairs = [
        (m["source_rank"], m["destination_rank"]) for m in artifact["messages"]
    ]
    flow_pairs = [(f["source"], f["destination"]) for f in artifact["flows"]]
    last_arrival = max(f["completion_time_ps"] for f in artifact["flows"])
    packet_duration = handoff["completed_at_ps"] - handoff["submitted_at_ps"]
    packet_service = handoff["finished_at_ps"] - handoff["started_at_ps"]
    metric_residual = (
        timeline["ttft_ps"]
        - constant_row["timeline"]["ttft_ps"]
        - (packet_duration - CONSTANT_HANDOFF_PS)
    )
    held = (
        handoff["kv_bytes"] == expected_bytes
        and artifact["aggregate_kv_bytes"] == expected_bytes
        and artifact["chunk_bytes"] == [expected_chunk] * 8
        and sum(artifact["chunk_bytes"]) == expected_bytes
        and message_pairs == expected_pairs
        and flow_pairs == expected_pairs
        and sum(m["payload_bytes"] for m in artifact["messages"]) == expected_bytes
        and sum(f["payload_bytes"] for f in artifact["flows"]) == expected_bytes
        and handoff["eligible_at_ps"] - handoff["submitted_at_ps"]
        == PCIE_SUBMISSION_PS
        and handoff["started_at_ps"] == handoff["eligible_at_ps"]
        and handoff["completed_at_ps"] == handoff["finished_at_ps"]
        and handoff["finished_at_ps"] - handoff["submitted_at_ps"] == last_arrival
        and artifact["last_required_arrival_ps"] == last_arrival
        and artifact["quiescent"] is True
        and metric_residual == 0
        and _fraction(packet["tpot_ps"]) == _fraction(constant_row["tpot_ps"])
        and packet["decode_token_ids"] == constant_row["decode_token_ids"]
    )
    return held, packet_service, packet_duration, metric_residual


def analyze_observation(
    observation: dict[str, Any],
    frozen: dict[str, Any],
) -> dict[str, Any]:
    fatal_findings: list[dict[str, Any]] = []
    topo = observation["topology_check"]
    exp_topo = frozen["target_topology"]
    if (
        topo["rank_count"] != exp_topo["rank_count"]
        or topo["prefill_ranks"] != exp_topo["prefill_ranks"]
        or topo["decode_ranks"] != exp_topo["decode_ranks"]
        or topo["leaf_switches"] != exp_topo["leaf_switches"]
        or topo["spine_switches"] != exp_topo["spine_switches"]
        or topo["link_count"] != exp_topo["link_count"]
        or topo["switch_port_count"] != exp_topo["switch_port_count"]
        or topo["topology_name"] != exp_topo["topology_name"]
        or topo["evidence_class"] != exp_topo["evidence_class"]
        or topo["fabric_sha256"] != exp_topo["declared_400g_fabric_sha256"]
        or topo["enabled_placement_sha256"] != exp_topo["declared_placement_sha256"]
        or topo["disabled_placement_sha256"]
        != exp_topo["declared_placement_sha256"]
        or topo["disabled_graph_empty"] is not True
    ):
        fatal_findings.append(
            {"guard": "target_topology_rank_switch_link_or_digest_disagreement"}
        )

    if observation["packet_artifact_request_directories"] != 16:
        fatal_findings.append({"guard": "packet_artifact_directory_cardinality"})

    controls = observation["controls"]
    expected_controls = frozen["constant_arm_timing_control"]
    control_oracle_rows = []
    for prompt_tokens in PROMPT_LENGTHS:
        control = controls[str(prompt_tokens)]
        constant = control["constant"]
        off = control["off"]
        expected = expected_controls[str(prompt_tokens)]
        if (
            control["packet_artifact_count_before_controls"]
            != control["packet_artifact_count_after_controls"]
        ):
            fatal_findings.append(
                {
                    "guard": "constant_or_off_arm_emits_backend_artifact",
                    "prompt_tokens": prompt_tokens,
                }
            )
        constant_ok = (
            constant["timeline"]["ttft_ps"] == expected["ttft_ps"]
            and _fraction(constant["tpot_ps"]) == expected["tpot_ps"]
            and constant["timeline"]["decomposition"]["handoff_ps"]
            == CONSTANT_HANDOFF_PS
        )
        off_ok = (
            off["timeline"]["ttft_ps"] == expected["off_ttft_ps"]
            and _fraction(off["tpot_ps"]) == expected["tpot_ps"]
            and off["timeline"]["decomposition"]["handoff_ps"] == 0
        )
        control_oracle_rows.extend(
            [
                {
                    "arm": "off",
                    "prompt_tokens": prompt_tokens,
                    "ttft_ps": off["timeline"]["ttft_ps"],
                    "tpot_ps": off["tpot_ps"],
                    "held": off_ok,
                },
                {
                    "arm": "declared-constant",
                    "prompt_tokens": prompt_tokens,
                    "ttft_ps": constant["timeline"]["ttft_ps"],
                    "tpot_ps": constant["tpot_ps"],
                    "held": constant_ok,
                },
            ]
        )
        if not (constant_ok and off_ok):
            fatal_findings.append(
                {
                    "guard": "constant_or_off_control_oracle",
                    "prompt_tokens": prompt_tokens,
                }
            )

    bounded_oracle_rows = []
    expected_bounded_keys = {
        "schema",
        "request_id",
        "aggregate_kv_bytes",
        "chunk_bytes",
        "messages",
        "flows",
        "artifacts",
        "goal_completion_time_ps",
        "first_packet_start_ps",
        "last_required_arrival_ps",
        "packet_service_ps",
        "quiescent",
    }
    for cell in observation["bounded_compatibility_cells"]:
        p_tok = cell["prompt_tokens"]
        bw = cell["link_bandwidth_bps"]
        expected_bytes = frozen["sweep"]["aggregate_kv_bytes"][str(p_tok)]
        expected_chunk = frozen["sweep"]["per_pair_chunk_bytes"][str(p_tok)]
        expected_pairs = [(i, i + 8) for i in range(8)]
        base_ok, service_ps, duration_ps, residual = _check_packet_cell_conservation(
            cell,
            expected_bytes=expected_bytes,
            expected_chunk=expected_chunk,
            expected_pairs=expected_pairs,
            constant_row=controls[str(p_tok)]["constant"],
        )
        oracle = frozen["bounded_traf62_oracles_ps"][str(p_tok)][str(bw)]
        schema_ok = set(cell["artifact"].keys()) == expected_bounded_keys and set(
            cell["artifact"]["artifacts"].keys()
        ) == {"goal", "goal_binary", "completion_csv", "manifest"}
        held = (
            base_ok
            and schema_ok
            and service_ps == oracle["packet_service_ps"]
            and cell["packet"]["timeline"]["ttft_ps"] == oracle["ttft_ps"]
            and _fraction(cell["packet"]["tpot_ps"]) == oracle["tpot_ps"]
        )
        bounded_oracle_rows.append(
            {
                "prompt_tokens": p_tok,
                "link_bandwidth_bps": bw,
                "packet_service_ps": service_ps,
                "packet_duration_ps": duration_ps,
                "ttft_ps": cell["packet"]["timeline"]["ttft_ps"],
                "tpot_ps": cell["packet"]["tpot_ps"],
                "metric_residual_ps": residual,
                "held": held,
            }
        )
        if not held:
            fatal_findings.append(
                {
                    "guard": "bounded_compatibility_schema_or_timestamp_drift",
                    "prompt_tokens": p_tok,
                    "link_bandwidth_bps": bw,
                }
            )

    pair_spec_by_id = {row["id"]: row for row in frozen["sweep"]["node_pairs"]}

    manifold_oracle_rows = []
    for cell in observation["target_manifold_cells"]:
        p_tok = cell["prompt_tokens"]
        bw = cell["link_bandwidth_bps"]
        pair_spec = pair_spec_by_id[cell["node_pair_id"]]
        expected_bytes = frozen["sweep"]["aggregate_kv_bytes"][str(p_tok)]
        expected_chunk = frozen["sweep"]["per_pair_chunk_bytes"][str(p_tok)]
        expected_pairs = list(
            zip(
                pair_spec["expected_prefill_ranks"],
                pair_spec["expected_decode_ranks"],
                strict=True,
            )
        )
        base_ok, service_ps, duration_ps, residual = _check_packet_cell_conservation(
            cell,
            expected_bytes=expected_bytes,
            expected_chunk=expected_chunk,
            expected_pairs=expected_pairs,
            constant_row=controls[str(p_tok)]["constant"],
        )
        paths = cell["artifact"].get("resolved_paths", [])
        paths_ok = len(paths) == 8 and all(
            p["link_count"] == 4
            and p["propagation_delay_ps"] == 4_000_000
            and p["source_switch_id"] == pair_spec["expected_source_leaf"]
            and p["destination_switch_id"] == pair_spec["expected_destination_leaf"]
            for p in paths
        )
        oracle = frozen["target_4hop_manifold_oracles_ps"][str(p_tok)][str(bw)]
        bounded_oracle = frozen["bounded_traf62_oracles_ps"][str(p_tok)][str(bw)]
        held = (
            base_ok
            and paths_ok
            and service_ps == oracle["packet_service_ps"]
            and service_ps - bounded_oracle["packet_service_ps"] == 2_000_000
            and cell["packet"]["timeline"]["ttft_ps"] == oracle["ttft_ps"]
            and _fraction(cell["packet"]["tpot_ps"]) == oracle["tpot_ps"]
        )
        manifold_oracle_rows.append(
            {
                "node_pair_id": cell["node_pair_id"],
                "prompt_tokens": p_tok,
                "link_bandwidth_bps": bw,
                "packet_service_ps": service_ps,
                "packet_duration_ps": duration_ps,
                "ttft_ps": cell["packet"]["timeline"]["ttft_ps"],
                "tpot_ps": cell["packet"]["tpot_ps"],
                "four_hop_shift_over_bounded_ps": (
                    service_ps - bounded_oracle["packet_service_ps"]
                ),
                "metric_residual_ps": residual,
                "held": held,
            }
        )
        if not held:
            fatal_findings.append(
                {
                    "guard": "target_4hop_manifold_oracle_failure",
                    "prompt_tokens": p_tok,
                    "link_bandwidth_bps": bw,
                }
            )

    clos_oracle_rows = []
    if len(observation["primary_clos_cells"]) != 8:
        fatal_findings.append({"guard": "primary_clos_cell_cardinality"})
    for cell in observation["primary_clos_cells"]:
        pair_id = cell["node_pair_id"]
        pair_spec = pair_spec_by_id[pair_id]
        p_tok = cell["prompt_tokens"]
        bw = cell["link_bandwidth_bps"]
        expected_bytes = frozen["sweep"]["aggregate_kv_bytes"][str(p_tok)]
        expected_chunk = frozen["sweep"]["per_pair_chunk_bytes"][str(p_tok)]
        expected_pairs = list(
            zip(
                pair_spec["expected_prefill_ranks"],
                pair_spec["expected_decode_ranks"],
                strict=True,
            )
        )
        constant_row = controls[str(p_tok)]["constant"]
        base_ok, service_ps, duration_ps, residual = _check_packet_cell_conservation(
            cell,
            expected_bytes=expected_bytes,
            expected_chunk=expected_chunk,
            expected_pairs=expected_pairs,
            constant_row=constant_row,
        )
        artifact = cell["artifact"]
        target_meta = artifact.get("target_topology", {})
        paths = artifact.get("resolved_paths", [])
        paths_ok = (
            len(paths) == 8
            and target_meta.get("rank_count") == 448
            and target_meta.get("leaf_switches") == 56
            and target_meta.get("spine_switches") == 8
            and target_meta.get("link_count") == 896
            and target_meta.get("profile") == "rnic-cn"
            and artifact["artifacts"].get("topology") == "target-clos.topo"
            and all(
                p["link_count"] == 4
                and p["propagation_delay_ps"] == 4_000_000
                and p["source_switch_id"] == pair_spec["expected_source_leaf"]
                and p["destination_switch_id"]
                == pair_spec["expected_destination_leaf"]
                for p in paths
            )
        )
        bounds = frozen["physical_bounds_clos_ps"][str(p_tok)][str(bw)]
        bounds_ok = (
            bounds["four_hop_data_arrival_floor"]
            <= service_ps
            <= bounds["sender_visible_clos_ceiling"]
        )
        held = base_ok and paths_ok and bounds_ok
        clos_oracle_rows.append(
            {
                "node_pair_id": pair_id,
                "prefill_node_id": pair_spec["prefill_node_id"],
                "decode_node_id": pair_spec["decode_node_id"],
                "prompt_tokens": p_tok,
                "link_bandwidth_bps": bw,
                "aggregate_kv_bytes": expected_bytes,
                "chunks": len(artifact["chunk_bytes"]),
                "flows": len(artifact["flows"]),
                "resolved_path_links": 4,
                "packet_service_ps": service_ps,
                "packet_duration_ps": duration_ps,
                "ttft_ps": cell["packet"]["timeline"]["ttft_ps"],
                "constant_ttft_ps": constant_row["timeline"]["ttft_ps"],
                "signed_ttft_difference_ps": (
                    cell["packet"]["timeline"]["ttft_ps"]
                    - constant_row["timeline"]["ttft_ps"]
                ),
                "signed_handoff_difference_ps": duration_ps - CONSTANT_HANDOFF_PS,
                "metric_residual_ps": residual,
                "tpot_ps": cell["packet"]["tpot_ps"],
                "floor_ps": bounds["four_hop_data_arrival_floor"],
                "ceiling_ps": bounds["sender_visible_clos_ceiling"],
                "held": held,
            }
        )
        if not paths_ok:
            fatal_findings.append(
                {
                    "guard": "resolved_four_link_goal_path_disagreement",
                    "node_pair_id": pair_id,
                    "prompt_tokens": p_tok,
                    "link_bandwidth_bps": bw,
                }
            )
        if not bounds_ok:
            fatal_findings.append(
                {
                    "guard": "packet_service_outside_frozen_physical_bounds",
                    "node_pair_id": pair_id,
                    "prompt_tokens": p_tok,
                    "link_bandwidth_bps": bw,
                    "observed_ps": service_ps,
                }
            )
        if not base_ok:
            fatal_findings.append(
                {
                    "guard": "ttft_signed_difference_or_tpot_identity_failure",
                    "node_pair_id": pair_id,
                    "prompt_tokens": p_tok,
                    "link_bandwidth_bps": bw,
                }
            )

    clos_by_key = {
        (row["node_pair_id"], row["prompt_tokens"], row["link_bandwidth_bps"]): row
        for row in clos_oracle_rows
    }
    manifold_by_key = {
        (row["prompt_tokens"], row["link_bandwidth_bps"]): row
        for row in manifold_oracle_rows
    }

    behavioral = []
    for pair in frozen["sweep"]["node_pairs"]:
        pair_id = pair["id"]
        for p_tok in PROMPT_LENGTHS:
            slow = clos_by_key[(pair_id, p_tok, LINK_BANDWIDTHS_BPS[0])]
            fast = clos_by_key[(pair_id, p_tok, LINK_BANDWIDTHS_BPS[1])]
            service_delta = slow["packet_service_ps"] - fast["packet_service_ps"]
            ttft_delta = slow["ttft_ps"] - fast["ttft_ps"]
            behavioral.append(
                {
                    "family": "bandwidth-reduction-increases-clos-service",
                    "node_pair_id": pair_id,
                    "prompt_tokens": p_tok,
                    "service_delta_ps": service_delta,
                    "ttft_delta_ps": ttft_delta,
                    "held": service_delta > 0 and ttft_delta == service_delta,
                }
            )
    for pair in frozen["sweep"]["node_pairs"]:
        pair_id = pair["id"]
        for bw in LINK_BANDWIDTHS_BPS:
            short = clos_by_key[(pair_id, 8, bw)]
            long = clos_by_key[(pair_id, 16, bw)]
            service_delta = long["packet_service_ps"] - short["packet_service_ps"]
            behavioral.append(
                {
                    "family": "context-doubling-increases-clos-service",
                    "node_pair_id": pair_id,
                    "link_bandwidth_bps": bw,
                    "service_delta_ps": service_delta,
                    "held": service_delta > 0,
                }
            )
    for p_tok in PROMPT_LENGTHS:
        for bw in LINK_BANDWIDTHS_BPS:
            clos_origin = clos_by_key[("origin", p_tok, bw)]
            manifold_row = manifold_by_key[(p_tok, bw)]
            excess = (
                clos_origin["packet_service_ps"]
                - manifold_row["packet_service_ps"]
            )
            behavioral.append(
                {
                    "family": "physical-clos-exceeds-ideal-4hop-manifold",
                    "node_pair_id": "origin",
                    "prompt_tokens": p_tok,
                    "link_bandwidth_bps": bw,
                    "clos_minus_manifold_service_ps": excess,
                    "held": excess > 0,
                }
            )

    behavioral_held = sum(row["held"] for row in behavioral)
    status = (
        "VOID"
        if fatal_findings
        else "PASS"
        if behavioral_held == len(behavioral)
        else "REFUTED"
    )
    return {
        "status": status,
        "fatal_guards": {
            "status": "HELD" if not fatal_findings else "VIOLATED",
            "findings": fatal_findings,
        },
        "exact_oracle_rows": {
            "target_clos": clos_oracle_rows,
            "target_4hop_manifold": manifold_oracle_rows,
            "bounded_traf62_compatibility": bounded_oracle_rows,
            "constant_and_off_controls": control_oracle_rows,
        },
        "behavioral_relations": behavioral,
        "behavioral_held": behavioral_held,
        "behavioral_total": len(behavioral),
    }


def _validate_run_dir(run_dir: Path) -> None:
    configured = os.environ.get(RUN_ROOT_ENV)
    if not configured:
        raise SystemExit(f"{RUN_ROOT_ENV} must name the external run root")
    root = Path(configured).resolve()
    try:
        run_dir.resolve().relative_to(root)
    except ValueError as exc:
        raise SystemExit(f"run directory must remain under {RUN_ROOT_ENV}") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--model-config", required=True, type=Path)
    parser.add_argument("--vllm-python", required=True, type=Path)
    parser.add_argument("--htsim-rnic", required=True, type=Path)
    parser.add_argument("--txt2bin", required=True, type=Path)
    parser.add_argument("--portable-summary", type=Path, default=None)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    provenance = check_registry(args)
    if args.check_only:
        print(
            "check-only validated eight target Clos cells, four target manifold "
            "cells, four bounded compatibility cells, four constant/off controls, "
            "source, runtime, backend, converter and all historical baseline "
            "digests; no artifacts produced"
        )
        return
    _require_clean_worktree()
    _validate_run_dir(args.run_dir)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    frozen = _load_json(EXPECTATIONS_PATH)
    observation = run_observation(args.run_dir, args, frozen)
    analysis = analyze_observation(observation, frozen)
    result = {
        "schema": RESULT_SCHEMA,
        "provenance": provenance,
        "observation": observation,
        "analysis": analysis,
    }
    raw_result_path = args.run_dir / "result.json"
    _write_json(raw_result_path, result)
    if args.portable_summary is not None:
        portable = {
            "schema": RESULT_SCHEMA,
            "provenance": provenance,
            "topology_check": observation["topology_check"],
            "analysis": analysis,
            "raw_result_sha256": _sha256(raw_result_path),
        }
        _write_json(args.portable_summary, portable)
    print(json.dumps(analysis, indent=2, sort_keys=True))
    if analysis["status"] != "PASS":
        raise SystemExit(f"study status is {analysis['status']}")


if __name__ == "__main__":
    main()
