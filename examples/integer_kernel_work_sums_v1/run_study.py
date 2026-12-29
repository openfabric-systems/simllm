"""Run the frozen COMP-8 integer-domain fused-versus-family kernel work sums study."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"

FREEZE_COMMIT = "6bf59a83b8eb927e4511b7c1f36d46322ac05fd7"
EXPECTATIONS_SHA256 = "b27845d16a5467205659bcc80af561747fb45a17832d941f8c76987d5102269e"
RESULT_SCHEMA = "simllm-integer-kernel-work-sums-result-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _git_head(path: Path = REPOSITORY_ROOT) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _require_ancestor(commit: str) -> None:
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(f"freeze commit {commit} is not an ancestor of HEAD")


def _require_clean_worktree() -> None:
    completed = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    if completed.stdout.strip():
        raise SystemExit("the scored run requires a clean tracked worktree")


def _fraction_json(value: Fraction) -> dict[str, int]:
    return {"numerator": value.numerator, "denominator": value.denominator}


def _stdlib_closed_form_work(cell: dict[str, Any]) -> tuple[int, Fraction]:
    """Recompute exact total FLOPs and exact bytes_moved using stdlib integers/Fractions only."""

    d = cell["dims"]
    h = cell.get("hybrid")
    num_layers = int(d["num_layers"])
    hidden = int(d["hidden_size"])
    inter = int(d["intermediate_size"])
    n_heads = int(d["num_heads"])
    n_kv = int(d["num_kv_heads"])
    head_sz = int(d["head_size"])
    vocab = int(d["vocab_size"])
    dtype_b = int(d["dtype_bytes"])
    weight_elem_b = float(d.get("weight_dtype_bytes", dtype_b))
    kv_elem_b = Fraction(float(d.get("kv_dtype_bytes", dtype_b)))
    num_experts = int(d.get("num_experts", 0))
    top_k = int(d.get("top_k", 0))
    moe_inter = d.get("moe_intermediate_size")
    local_experts = int(d.get("local_num_experts", 0))

    new_tokens = 0
    kv_tokens = 0
    attn_pairs = 0
    for req in cell["requests"]:
        n = int(req["num_new_tokens"])
        ctx = int(req["context_length"])
        prior = max(ctx - n, 0)
        new_tokens += n
        kv_tokens += ctx
        attn_pairs += n * prior + (n * n) // 2

    q_dim = n_heads * head_sz
    kv_dim = n_kv * head_sz
    if num_experts > 0:
        eff_inter = int(moe_inter if moe_inter is not None else inter)
        resident_exp = local_experts if local_experts > 0 else num_experts
        base_mlp_active = 3 * hidden * eff_inter * top_k * num_layers
        base_mlp_resident = 3 * hidden * eff_inter * resident_exp * num_layers
    else:
        base_mlp_active = 3 * hidden * inter * num_layers
        base_mlp_resident = base_mlp_active

    num_sampled = int(cell["num_sampled"])
    lm_head_bytes = int(hidden * vocab * weight_elem_b)
    head_flops = 2 * num_sampled * hidden * vocab

    if h is None:
        attn_params = (hidden * (q_dim + 2 * kv_dim) + q_dim * hidden) * num_layers
        weight_bytes = int((attn_params + base_mlp_resident) * weight_elem_b)
        proj_flops = 2 * new_tokens * (attn_params + base_mlp_active)
        score_flops = 4 * attn_pairs * num_layers * n_heads * head_sz
        kv_bytes = 2 * kv_tokens * num_layers * n_kv * head_sz * kv_elem_b
        return proj_flops + score_flops + head_flops, Fraction(weight_bytes + lm_head_bytes) + kv_bytes

    lin_layers = int(h["linear_attention_layers"])
    full_layers = num_layers - lin_layers
    gate = bool(h["attention_output_gate"])
    shared_inter = int(h["shared_expert_intermediate_size"])
    q_out = 2 * q_dim if gate else q_dim
    attn_params = (hidden * (q_out + 2 * kv_dim) + q_dim * hidden) * full_layers

    lk_heads = int(h["linear_key_heads"])
    lv_heads = int(h["linear_value_heads"])
    lk_dim = int(h["linear_key_dim"])
    lv_dim = int(h["linear_value_dim"])
    conv_w = int(h["linear_conv_width"])
    state_dtype_b = float(h["linear_state_dtype_bytes"])

    qkv_chan = 2 * lk_heads * lk_dim + lv_heads * lv_dim
    val_w = lv_heads * lv_dim
    lin_per_layer = hidden * (qkv_chan + val_w) + hidden * 2 * lv_heads + qkv_chan * conv_w + val_w * hidden
    lin_params = lin_per_layer * lin_layers
    rec_flops_per_tok = (8 * lv_heads * lk_dim * lv_dim + 2 * qkv_chan * conv_w) * lin_layers
    rec_state_per_req = int(
        (lv_heads * lk_dim * lv_dim * state_dtype_b + qkv_chan * max(conv_w - 1, 0) * dtype_b)
        * lin_layers
    )
    lin_state_bytes = 2 * len(cell["requests"]) * rec_state_per_req

    mlp_active = base_mlp_active + 3 * hidden * shared_inter * num_layers
    mlp_resident = base_mlp_resident + 3 * hidden * shared_inter * num_layers
    weight_bytes = int((attn_params + lin_params + mlp_resident) * weight_elem_b)

    proj_flops = 2 * new_tokens * (attn_params + lin_params + mlp_active)
    rec_flops = new_tokens * rec_flops_per_tok
    score_flops = 4 * attn_pairs * full_layers * n_heads * head_sz
    kv_bytes = 2 * kv_tokens * full_layers * n_kv * head_sz * kv_elem_b
    return (
        proj_flops + rec_flops + score_flops + head_flops,
        Fraction(weight_bytes + lm_head_bytes + lin_state_bytes) + kv_bytes,
    )


def _build_cell_objects(cell: dict[str, Any]) -> tuple[Any, Any, int]:
    from simllm.compute import ModelDims
    from simllm.compute.hybrid import HybridModelDims
    from simllm.core import RequestPhase, ScheduledRequest, StepRecord

    dims = ModelDims(**cell["dims"])
    model: Any = HybridModelDims(dims=dims, **cell["hybrid"]) if "hybrid" in cell else dims
    scheduled = tuple(
        ScheduledRequest(
            request_id=str(req["request_id"]),
            phase=(
                RequestPhase.PREFILL
                if req["phase"] == "prefill"
                else RequestPhase.DECODE
            ),
            num_new_tokens=int(req["num_new_tokens"]),
            context_length=int(req["context_length"]),
        )
        for req in cell["requests"]
    )
    record = StepRecord(step_index=0, virtual_time_ps=0, scheduled=scheduled)
    return model, record, int(cell["num_sampled"])


def _evaluate_once(frozen: dict[str, Any]) -> dict[str, Any]:
    from simllm.compute import (
        GPU_ENVELOPES,
        ModelDims,
        RooflineProvider,
        assert_exact_family_work_sum,
        step_kernel,
        step_kernels,
        verify_exact_family_work_sum,
    )
    from simllm.compute.hybrid import HybridModelDims, hybrid_step_kernel

    cell_rows: dict[str, dict[str, Any]] = {}
    exact_rows: list[dict[str, Any]] = []

    # E1: 6 rows across S1..S6
    for cell in frozen["cells"]:
        cid = cell["cell_id"]
        model, record, num_sampled = _build_cell_objects(cell)
        audit = verify_exact_family_work_sum(model, record, num_sampled)
        indep_flops, indep_bytes = _stdlib_closed_form_work(cell)
        ok = (
            audit.flops_residual == 0
            and audit.bytes_residual == Fraction(0)
            and audit.fused.flops == indep_flops
            and audit.fused.bytes_moved == indep_bytes
        )
        cell_rows[cid] = {
            "bytes_moved": _fraction_json(audit.fused.bytes_moved),
            "bytes_residual": _fraction_json(audit.bytes_residual),
            "exact_flops": audit.fused.flops,
            "exceeds_float53_flops": audit.exceeds_float53_flops,
            "family_flops": {item.name: item.flops for item in audit.families},
            "float_family_sum_minus_fused": audit.float_family_sum_minus_fused,
            "float_ulp_flops": audit.float_ulp_flops,
            "flops_residual": audit.flops_residual,
            "stdlib_oracle_matched": ok,
        }
        exact_rows.append(
            {
                "cell_id": cid,
                "exact_flops": audit.fused.flops,
                "family": "E1",
                "passed": ok,
                "row_id": f"E1_{cid}_exact_int_and_fraction_conservation",
            }
        )

    # E2: 4 rows of HybridModelDims(dims=D) wrapper bit-identity above 2^53
    from simllm.core import RequestPhase, ScheduledRequest, StepRecord

    s1_dims = ModelDims(**frozen["cells"][0]["dims"])
    s1_wrapped = HybridModelDims(dims=s1_dims)
    for n_tok in frozen["wrapper_witness_new_tokens"]:
        rec = StepRecord(
            0,
            0,
            (
                ScheduledRequest(
                    "p0",
                    RequestPhase.PREFILL,
                    num_new_tokens=int(n_tok),
                    context_length=131072,
                ),
                ScheduledRequest(
                    "d0",
                    RequestPhase.DECODE,
                    num_new_tokens=1,
                    context_length=4097,
                ),
            ),
        )
        plain_k = step_kernel(s1_dims, rec, num_sampled=3)
        hyb_k = hybrid_step_kernel(s1_wrapped, rec, num_sampled=3)
        plain_audit = verify_exact_family_work_sum(s1_dims, rec, num_sampled=3)
        hyb_audit = verify_exact_family_work_sum(s1_wrapped, rec, num_sampled=3)
        exact_rows.append(
            {
                "exact_flops": plain_audit.fused.flops,
                "family": "E2",
                "float_flops": plain_k.flops,
                "num_new_tokens": int(n_tok),
                "passed": (
                    plain_k.flops == hyb_k.flops
                    and plain_k.bytes_moved == hyb_k.bytes_moved
                    and plain_audit.fused == hyb_audit.fused
                    and plain_audit.families == hyb_audit.families
                ),
                "row_id": f"E2_plain_vs_hybrid_wrapper_n{n_tok}",
            }
        )

    # E3: 3 rows characterizing S1 double rounding and ULP masking
    s1_cell = frozen["cells"][0]
    s1_obs = cell_rows[s1_cell["cell_id"]]
    s1_exact = int(s1_obs["exact_flops"])
    exact_rows.append(
        {
            "family": "E3",
            "observed_exact_flops": s1_exact,
            "passed": s1_exact == int(s1_cell["expected_exact_flops"]),
            "row_id": "E3_S1_exact_integer_flops_literal",
        }
    )
    exact_rows.append(
        {
            "family": "E3",
            "observed_float_family_sum_minus_fused": s1_obs["float_family_sum_minus_fused"],
            "passed": (
                s1_obs["float_family_sum_minus_fused"]
                == int(s1_cell["expected_float_family_sum_minus_fused"])
                and s1_obs["flops_residual"] == 0
            ),
            "row_id": "E3_S1_float_double_rounding_vs_zero_integer_residual",
        }
    )
    exact_rows.append(
        {
            "family": "E3",
            "passed": (
                float(s1_exact + 1) == float(s1_exact)
                and float(s1_exact - 1) == float(s1_exact)
                and float(s1_exact + 2) == float(s1_exact + 4)
                and (s1_exact + 1) != s1_exact
                and (s1_exact - 1) != s1_exact
            ),
            "row_id": "E3_S1_float_masks_pm1_and_ties_plus2_while_int_distinguishes",
        }
    )

    # E4: 3 rows of RooflineProvider picosecond agreement across b100, h200, a100 on S1 & S2
    provider = RooflineProvider(0.7)
    for gpu_key in ("b100", "h200", "a100"):
        gpu = GPU_ENVELOPES[gpu_key]
        all_eq = True
        durations: dict[str, int] = {}
        for cell in frozen["cells"][:2]:
            d_obj, rec_obj, samp = _build_cell_objects(cell)
            est_plain = provider.estimate(step_kernel(d_obj, rec_obj, samp), gpu)
            est_hyb = provider.estimate(
                hybrid_step_kernel(HybridModelDims(dims=d_obj), rec_obj, samp), gpu
            )
            if est_plain != est_hyb:
                all_eq = False
            durations[cell["cell_id"]] = est_plain.duration_ps
        exact_rows.append(
            {
                "durations_ps": durations,
                "family": "E4",
                "gpu": gpu_key,
                "passed": all_eq,
                "row_id": f"E4_roofline_plain_vs_hybrid_wrapper_{gpu_key}",
            }
        )

    # Corruption and refusal controls R1 (5) + R2 (3) = 8 controls
    control_rows: list[dict[str, Any]] = []
    s5_model, s5_rec, s5_samp = _build_cell_objects(frozen["cells"][4])
    s5_audit = verify_exact_family_work_sum(s5_model, s5_rec, s5_samp)
    for idx, fam in enumerate(s5_audit.families):
        if fam.name == "kv_read":
            continue
        mutated = list(s5_audit.families)
        mutated[idx] = replace(fam, flops=fam.flops + 1)
        caught = False
        diag = ""
        try:
            assert_exact_family_work_sum(s5_audit.fused, mutated)
        except ValueError as exc:
            diag = str(exc)
            caught = "residual +1" in diag
        control_rows.append(
            {
                "control_id": f"R1_plus1_flop_caught_on_{fam.name}",
                "diagnostic": diag,
                "float_masked_on_fused": float(s5_audit.fused.flops + 1)
                == float(s5_audit.fused.flops),
                "passed": caught,
            }
        )

    # R2.1: +1/8 byte corruption on kv_read
    kv_idx = next(
        i for i, fam in enumerate(s5_audit.families) if fam.name == "kv_read"
    )
    kv_fam = s5_audit.families[kv_idx]
    mutated_bytes = list(s5_audit.families)
    mutated_bytes[kv_idx] = replace(
        kv_fam, bytes_moved=kv_fam.bytes_moved + Fraction(1, 8)
    )
    caught_b = False
    diag_b = ""
    try:
        assert_exact_family_work_sum(s5_audit.fused, mutated_bytes)
    except ValueError as exc:
        diag_b = str(exc)
        caught_b = "family exact byte sum" in diag_b
    control_rows.append(
        {
            "control_id": "R2_fractional_byte_corruption_caught_on_kv_read",
            "diagnostic": diag_b,
            "passed": caught_b,
        }
    )

    # R2.2: negative and bool num_sampled refused
    neg_ok = False
    bool_ok = False
    try:
        verify_exact_family_work_sum(s1_dims, s5_rec, -1)
    except ValueError:
        neg_ok = True
    try:
        verify_exact_family_work_sum(s1_dims, s5_rec, True)  # type: ignore[arg-type]
    except TypeError:
        bool_ok = True
    control_rows.append(
        {
            "control_id": "R2_negative_and_bool_num_sampled_refused",
            "passed": neg_ok and bool_ok,
        }
    )

    # R2.3: invalid dims type refused
    bad_dims_ok = False
    try:
        verify_exact_family_work_sum("invalid", s5_rec, 1)  # type: ignore[arg-type]
    except TypeError:
        bad_dims_ok = True
    control_rows.append(
        {
            "control_id": "R2_invalid_dims_object_refused",
            "passed": bad_dims_ok,
        }
    )

    # Sub-2^53 float compatibility check for G3
    s6_model, s6_rec, s6_samp = _build_cell_objects(frozen["cells"][5])
    s6_audit = verify_exact_family_work_sum(s6_model, s6_rec, s6_samp)
    s6_fused = step_kernel(s6_model, s6_rec, s6_samp)
    s6_fams = step_kernels(s6_model, s6_rec, s6_samp)
    g3_ok = (
        not s6_audit.exceeds_float53_flops
        and float(s6_audit.fused.flops) == s6_fused.flops
        and float(s6_audit.fused.bytes_moved) == s6_fused.bytes_moved
        and all(
            float(ef.flops) == kf.flops
            and float(ef.bytes_moved) == kf.bytes_moved
            for ef, kf in zip(s6_audit.families, s6_fams, strict=True)
        )
    )

    return {
        "cells": cell_rows,
        "controls": control_rows,
        "exact_rows": exact_rows,
        "g3_sub_2_53_float_compat": g3_ok,
    }


def check_registry(
    args: argparse.Namespace,
    *,
    require_clean: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if _sha256(EXPECTATIONS_PATH) != EXPECTATIONS_SHA256:
        raise SystemExit("frozen expectations.json bytes drifted")
    frozen = _load_json(EXPECTATIONS_PATH)
    if frozen.get("schema") != "simllm-integer-kernel-work-sums-expectations-v1":
        raise SystemExit("expectations schema drifted")
    if frozen.get("status") != "EXPECTATIONS_ONLY":
        raise SystemExit("expectations status drifted")
    _require_ancestor(FREEZE_COMMIT)
    if require_clean:
        _require_clean_worktree()

    if not args.run_dir.is_absolute():
        raise SystemExit(f"run_dir must be absolute: {args.run_dir}")
    if args.run_dir.exists():
        raise SystemExit(f"run_dir already exists: {args.run_dir}")
    if args.run_dir.resolve().is_relative_to(REPOSITORY_ROOT):
        raise SystemExit("run_dir must be outside the repository")

    locked_hashes: dict[str, str] = {}
    for rel_path, expected_sha in frozen["locked_files"].items():
        target = REPOSITORY_ROOT / rel_path
        if not target.is_file():
            raise SystemExit(f"locked file missing: {rel_path}")
        actual_sha = _sha256(target)
        if actual_sha != expected_sha:
            raise SystemExit(f"locked file {rel_path} drifted: {actual_sha} != {expected_sha}")
        locked_hashes[rel_path] = actual_sha

    provenance = {
        "expectations_sha256": EXPECTATIONS_SHA256,
        "freeze_commit": FREEZE_COMMIT,
        "head_commit": _git_head(REPOSITORY_ROOT),
        "locked_files": locked_hashes,
        "python_version": ".".join(map(str, sys.version_info[:3])),
    }
    return frozen, provenance


def run_study(args: argparse.Namespace) -> int:
    frozen, provenance = check_registry(args, require_clean=not args.allow_dirty)
    if args.check_only:
        print(
            json.dumps(
                {
                    "check_only": True,
                    "expectations_sha256": EXPECTATIONS_SHA256,
                    "freeze_commit": FREEZE_COMMIT,
                    "task_id": frozen["task_id"],
                },
                sort_keys=True,
            )
        )
        return 0

    args.run_dir.mkdir(parents=True, exist_ok=False)
    eval_a = _evaluate_once(frozen)
    eval_b = _evaluate_once(frozen)
    digest_a = hashlib.sha256(
        json.dumps(eval_a, sort_keys=True).encode("utf-8")
    ).hexdigest()
    digest_b = hashlib.sha256(
        json.dumps(eval_b, sort_keys=True).encode("utf-8")
    ).hexdigest()

    limit = int(frozen["float53_limit"])
    g1_ok = True
    g2_ok = all(
        eval_a["cells"][c["cell_id"]]["exact_flops"] > limit
        and eval_a["cells"][c["cell_id"]]["exceeds_float53_flops"]
        for c in frozen["cells"]
        if c["super_2_53"]
    )
    g3_ok = bool(eval_a["g3_sub_2_53_float_compat"])
    g4_ok = digest_a == digest_b

    fatal_guards = [
        {"guard_id": "G1_provenance_and_transformer_hash_lock", "passed": g1_ok},
        {"guard_id": "G2_super_2_53_regime_coverage", "passed": g2_ok},
        {"guard_id": "G3_sub_2_53_exact_float_compatibility", "passed": g3_ok},
        {"guard_id": "G4_repeat_determinism", "passed": g4_ok},
    ]
    exact_rows = eval_a["exact_rows"]
    control_rows = eval_a["controls"]

    denoms = frozen["denominators"]
    if (
        len(fatal_guards) != denoms["fatal_guards"]
        or len(exact_rows) != denoms["exact_oracle_rows"]
        or len(control_rows) != denoms["refusal_and_corruption_controls"]
    ):
        raise AssertionError("evaluated evidence counts drifted from frozen denominators")

    fatal_ok = all(g["passed"] for g in fatal_guards)
    exact_passed = sum(1 for r in exact_rows if r["passed"])
    ctrl_passed = sum(1 for r in control_rows if r["passed"])
    if not fatal_ok:
        verdict = "VOID"
    elif exact_passed == len(exact_rows) and ctrl_passed == len(control_rows):
        verdict = "PASS"
    else:
        verdict = "FAIL"

    summary = {
        "cells": eval_a["cells"],
        "determinism_digest_sha256": digest_a,
        "exact_oracle": {
            "evaluated": len(exact_rows),
            "passed": exact_passed,
            "rows": exact_rows,
        },
        "fatal_guards": {
            "evaluated": len(fatal_guards),
            "passed": sum(1 for g in fatal_guards if g["passed"]),
            "rows": fatal_guards,
        },
        "provenance": provenance,
        "refusal_and_corruption_controls": {
            "evaluated": len(control_rows),
            "passed": ctrl_passed,
            "rows": control_rows,
        },
        "schema": RESULT_SCHEMA,
        "task_id": "COMP-8",
        "verdict": verdict,
    }
    _write_json(args.run_dir / "results.json", summary)
    print(
        json.dumps(
            {
                "controls": f"{ctrl_passed}/{len(control_rows)}",
                "exact_oracle": f"{exact_passed}/{len(exact_rows)}",
                "fatal_guards": f"{sum(1 for g in fatal_guards if g['passed'])}/{len(fatal_guards)}",
                "results_sha256": _sha256(args.run_dir / "results.json"),
                "verdict": verdict,
            },
            sort_keys=True,
        )
    )
    return 0 if verdict == "PASS" else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run_study(args))


if __name__ == "__main__":
    main()
