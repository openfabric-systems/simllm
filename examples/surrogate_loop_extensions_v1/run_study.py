"""Run the pre-registered DEPLOY-14, DEPLOY-15, DEPLOY-16, and DEPLOY-17 qualification study.

Usage:

    PYTHONPATH=. python examples/surrogate_loop_extensions_v1/run_study.py --output-root "$SIMLLM_DATA_ROOT/surrogate_loop_extensions_v1"
    PYTHONPATH=. python examples/surrogate_loop_extensions_v1/run_study.py --output-root "$SIMLLM_DATA_ROOT/surrogate_loop_extensions_v1_check" --check
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

STUDY_NAME = "surrogate_loop_extensions_v1"
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
EXPECTATIONS_MD_PATH = STUDY_DIR / "expectations.md"
TRACKED_RESULTS_PATH = STUDY_DIR / "results.json"
RESULT_SCHEMA = "simllm-surrogate-loop-extensions-result-v1"
INITIAL_FREEZE_COMMIT = "695f5af112d285422b2328912dabff1ccb9cdaf4"
FINAL_FREEZE_COMMIT = "0903429b29b5db8099fd9ac63b702b075c12e880"
BASELINE_COMMIT = "85b3af6e8b04a8b10b0345009b61ae3c2de7a23d"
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


def _load_conformance_runner():
    path = REPOSITORY_ROOT / "examples" / "surrogate_conformance_v1" / "run_study.py"
    name = "_surrogate_conformance_runner_ext_v1"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stamp():
    from simllm.deploy import (
        EstimateStamp,
        EvidenceClass,
        NamedTermEstimate,
        TermEstimate,
        surrogate_loop_stamp,
    )

    return surrogate_loop_stamp(
        EstimateStamp(
            candidate_key="d" * 64,
            terms=(
                NamedTermEstimate(
                    "surrogate-step",
                    TermEstimate(1, EvidenceClass.DECLARED, "study unit step"),
                ),
            ),
        )
    )


def _pool(blocks: int = 16, pool_id: str = "surrogate:ext:kv"):
    from simllm.core import KvPoolSpec

    return KvPoolSpec(
        pool_id=pool_id,
        block_bytes=16 * 128,
        block_tokens=16,
        capacity_blocks=blocks,
    )


def _pricer(latency_ps: int):
    from simllm.core import StepRecord, StepResult

    def price(record: StepRecord) -> StepResult:
        return StepResult(
            step_index=record.step_index,
            step_latency_ps=latency_ps,
            completed_at_ps=record.virtual_time_ps + latency_ps,
        )

    return price


def _loop_config(
    *,
    budget: int = 64,
    max_num_seqs: int = 2,
    chunked: bool = True,
    threshold: int = 0,
    max_model_len: int = 256,
    policy_str: str = "fcfs",
    blocks: int = 16,
    reserve_str: str = "none",
    watermark: float = 0.0,
    prefix_caching: bool = True,
    priority_extension: Any = None,
    cache_identity: Any = None,
    wall_timed_admission: Any = None,
):
    from simllm.deploy import (
        SurrogateLoopConfig,
        SurrogateQueuePolicy,
        SurrogateReserveMode,
    )

    return SurrogateLoopConfig(
        resolved_max_num_scheduled_tokens=budget,
        max_num_seqs=max_num_seqs,
        enable_chunked_prefill=chunked,
        long_prefill_token_threshold=threshold,
        max_model_len=max_model_len,
        queue_policy=SurrogateQueuePolicy(policy_str),
        scheduler_block_size=16,
        num_kv_blocks=blocks,
        reserve_mode=SurrogateReserveMode(reserve_str),
        watermark=watermark,
        enable_prefix_caching=prefix_caching,
        priority_extension=priority_extension,
        cache_identity=cache_identity,
        wall_timed_admission=wall_timed_admission,
    )


class _PacketHandoffStub:
    """Deterministic packet-authority handoff policy implementing KvHandoffPolicy."""

    def __init__(self, submission_ps: int, service_ps: int) -> None:
        self.submission_ps = submission_ps
        self.service_ps = service_ps

    def apply(self, clock, *, request_id: str, kv_bytes: int):
        ev = self.schedule(
            submitted_at_ps=clock.now_ps,
            request_id=request_id,
            kv_bytes=kv_bytes,
        )
        clock.advance_to(ev.completed_at_ps)
        return ev

    def schedule(self, *, submitted_at_ps: int, request_id: str, kv_bytes: int):
        from simllm.core import PACKET_KV_HANDOFF_AUTHORITY, KvHandoffEvent

        elig = submitted_at_ps + self.submission_ps
        done = elig + self.service_ps
        return KvHandoffEvent(
            request_id=request_id,
            kv_bytes=kv_bytes,
            submitted_at_ps=submitted_at_ps,
            eligible_at_ps=elig,
            started_at_ps=elig,
            finished_at_ps=done,
            completed_at_ps=done,
            pricing_arm="packet",
            authority=PACKET_KV_HANDOFF_AUTHORITY,
        )


def _check_g1_freeze(frozen: dict[str, Any]) -> dict[str, Any]:
    commits = _git(
        "log",
        "--reverse",
        "--format=%H",
        "--",
        f"examples/{STUDY_NAME}/expectations.json",
        f"examples/{STUDY_NAME}/expectations.md",
    ).splitlines()
    pure_commits = bool(commits) and all(
        set(
            _git("diff-tree", "--no-commit-id", "--name-only", "-r", c).splitlines()
        )
        <= ALLOWED_FREEZE_FILES
        for c in commits
    )
    ancestors_ok = (
        _is_ancestor(INITIAL_FREEZE_COMMIT)
        and _is_ancestor(FINAL_FREEZE_COMMIT)
        and _is_ancestor(BASELINE_COMMIT)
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
        == "simllm-surrogate-loop-extensions-expectations-v1",
        "unchanged_since_freeze": unchanged,
        "worktree_clean": not unexpected_dirty,
    }


def _check_g2_conformance_and_baseline(frozen: dict[str, Any]) -> dict[str, Any]:
    from simllm.deploy import SurrogateServingLoop, native_loop_accel_available

    baseline_files_ok = True
    for rel_path, expected_sha in frozen["baseline"]["files"].items():
        blob = _git_blob_lf(f"{BASELINE_COMMIT}:{rel_path}")
        if _sha256_bytes(blob) != expected_sha:
            baseline_files_ok = False

    default_cfg = _loop_config()
    causal_len = len(default_cfg.causal_tuple)

    rs = _load_conformance_runner()
    cfg = rs.load_config()
    published = json.loads(
        (
            REPOSITORY_ROOT / "examples" / "surrogate_conformance_v1" / "record.json"
        ).read_text(encoding="utf-8")
    )
    manifest = {
        row["path"]: row["sha256"] for row in published["evidence_manifest"]
    }
    matched_digests = 0
    c_vs_py_ok = True
    for cell in rs.frozen_cells(cfg):
        if cell.execution_mode != "one-decision":
            loop_cfg = rs._surrogate_config(cell, cfg)
            reqs = rs._surrogate_requests(cell, cfg)
            pool = rs._pool_spec(cell, cfg, "conformance:kv")
            stamp = rs._pricing_stamp()
            pricer = rs._fixed_pricer(int(cfg["fixed_engine"]["pricing_step_ps"]))
            res_py = SurrogateServingLoop(
                loop_cfg, reqs, pool, stamp, kv_dtype=str(cfg["fixed_engine"]["kv_dtype"])
            ).run(step_sink=pricer, _use_native_accel=False)
            if native_loop_accel_available():
                res_c = SurrogateServingLoop(
                    loop_cfg, reqs, pool, stamp, kv_dtype=str(cfg["fixed_engine"]["kv_dtype"])
                ).run(step_sink=pricer, _use_native_accel=True)
                if res_c != res_py:
                    c_vs_py_ok = False
        if cell.family in ("F1", "F2", "F3", "F5"):
            s_res = rs.run_surrogate_cell(cell, cfg)
            steps_b = b"".join(
                rs._canonical_bytes(rs.step_record_to_json(x)) for x in s_res.records
            )
            kv_b = b"".join(
                rs._canonical_bytes(rs._kv_work_json(op)) for op in s_res.kv_operations
            )
            sum_b = rs._canonical_bytes(rs.surrogate_summary(s_res))
            if (
                _sha256_bytes(steps_b)
                == manifest[f"cells/{cell.cell_id}/surrogate/steps.jsonl"]
            ):
                matched_digests += 1
            if (
                _sha256_bytes(kv_b)
                == manifest[f"cells/{cell.cell_id}/surrogate/kv_operations.jsonl"]
            ):
                matched_digests += 1
            if (
                _sha256_bytes(sum_b)
                == manifest[f"cells/{cell.cell_id}/surrogate/summary.json"]
            ):
                matched_digests += 1

    return {
        "baseline_files_match": baseline_files_ok,
        "c_vs_python_parity": c_vs_py_ok,
        "conformance_published_digests_matched": matched_digests,
        "default_causal_tuple_length": causal_len,
    }


def _check_g3_and_g4_off_paths_and_zero_subprocesses(
    runner_fn: Any,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    from simllm.deploy import SurrogateRequest, SurrogateServingLoop

    # G3: native FCFS and PRIORITY victim + waiting order preservation
    reqs_preempt = (
        SurrogateRequest("a", 0, tuple(range(16)), 4, priority=9),
        SurrogateRequest("b", 1, tuple(range(100, 116)), 4, priority=1),
    )
    fcfs_res = SurrogateServingLoop(
        _loop_config(budget=32, max_num_seqs=2, policy_str="fcfs", blocks=4),
        reqs_preempt,
        _pool(4),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000), _use_native_accel=False)
    prio_res = SurrogateServingLoop(
        _loop_config(budget=32, max_num_seqs=2, policy_str="priority", blocks=4),
        reqs_preempt,
        _pool(4),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000), _use_native_accel=False)
    fcfs_victim = next(
        rec.preempted_request_ids[0]
        for rec in fcfs_res.records
        if rec.preempted_request_ids
    )
    prio_victim = next(
        rec.preempted_request_ids[0]
        for rec in prio_res.records
        if rec.preempted_request_ids
    )
    g3 = {
        "fcfs_preemption_victim": fcfs_victim,
        "native_policies_preserved": fcfs_victim == "b" and prio_victim == "a",
        "priority_preemption_victim": prio_victim,
    }

    # G4: zero subprocess spawns during scored surrogate evaluation + off-path identity
    spawn_count = 0
    orig_popen = subprocess.Popen

    def guarded_popen(*args: Any, **kwargs: Any):
        nonlocal spawn_count
        spawn_count += 1
        return orig_popen(*args, **kwargs)

    subprocess.Popen = guarded_popen  # type: ignore[misc]
    try:
        eval_bundle = runner_fn()
    finally:
        subprocess.Popen = orig_popen  # type: ignore[misc]

    g4 = {
        "off_paths_default_none": (
            _loop_config().priority_extension is None
            and _loop_config().cache_identity is None
            and _loop_config().wall_timed_admission is None
        ),
        "subprocess_spawns_during_scored_runs": spawn_count,
    }
    return g3, g4, eval_bundle


def _run_exact_behavioral_and_rejections() -> tuple[
    dict[str, Any], dict[str, Any], list[dict[str, Any]]
]:
    from simllm.core import (
        DeclaredKvHandoffPolicy,
        KvCacheAction,
        KvCacheWork,
        KvHandoffGeometry,
    )
    from simllm.deploy import (
        EstimateStamp,
        EvidenceClass,
        NamedTermEstimate,
        SurrogateCacheIdentityConfig,
        SurrogatePdSession,
        SurrogatePdSessionConfig,
        SurrogatePriorityExtension,
        SurrogatePriorityExtensionKind,
        SurrogateRequest,
        SurrogateServingLoop,
        SurrogateWallTimedAdmissionConfig,
        TermEstimate,
        compare_kv_lifecycle_under_block_bijection,
        verify_wall_timed_conformance,
    )

    geom = KvHandoffGeometry(
        num_layers=24, num_kv_heads=8, head_size=64, element_bytes=2
    )
    p_cfg_1 = _loop_config(budget=64, max_num_seqs=1, blocks=16)
    d_cfg_1 = _loop_config(budget=64, max_num_seqs=1, blocks=16)

    # E1: DEPLOY-14 1P1D across off, declared-constant (500 us), packet (250 us + 1000 us)
    req_e1 = (SurrogateRequest("r0", 0, tuple(range(16)), 3),)

    def run_pd_single(policy_obj) -> dict[str, Any]:
        sess = SurrogatePdSession(
            SurrogatePdSessionConfig(
                prefill_config=p_cfg_1,
                decode_config=d_cfg_1,
                prefill_kv_pool=_pool(16, "pd:p"),
                decode_kv_pool=_pool(16, "pd:d"),
                handoff_geometry=geom,
                handoff_policy=policy_obj,
                stamp=_stamp(),
                prefill_engines=1,
                decode_engines=1,
            ),
            req_e1,
        )
        out = sess.run(
            prefill_step_sink=_pricer(2_000_000),
            decode_step_sink=_pricer(1_000_000),
        )
        tl = out.request_results[0].timeline
        assert tl.tpot_ps is not None and tl.tpot_ps.denominator == 1
        row: dict[str, Any] = {
            "decode_token_completed_at_ps": list(tl.decode_token_completed_at_ps),
            "decomposition_residual_ps": tl.ttft_ps - tl.decomposition_total_ps,
            "kv_bytes": tl.handoff.kv_bytes,
            "tpot_ps": int(tl.tpot_ps),
            "ttft_ps": tl.ttft_ps,
        }
        if tl.handoff.pricing_arm == "packet":
            row["handoff_service_ps"] = tl.handoff.service_ps  # type: ignore[union-attr]
            row["handoff_submission_ps"] = tl.handoff.submission_ps  # type: ignore[union-attr]
        return row

    e1 = {
        "declared_constant_500us": run_pd_single(
            DeclaredKvHandoffPolicy(duration_ps=500_000)
        ),
        "off": run_pd_single(DeclaredKvHandoffPolicy.off()),
        "packet_1250us": run_pd_single(_PacketHandoffStub(250_000, 1_000_000)),
    }

    # E2: DEPLOY-14 1P1D vs 1P2D vs 2P2D on 4 requests
    reqs_e2 = tuple(
        SurrogateRequest(f"r{i}", 0, tuple(range(i * 100, i * 100 + 16)), 3)
        for i in range(4)
    )
    e2_makespans: dict[str, int] = {}
    e2_waits: dict[str, int] = {}
    for label, p_cnt, d_cnt in (("1P1D", 1, 1), ("1P2D", 1, 2), ("2P2D", 2, 2)):
        sess = SurrogatePdSession(
            SurrogatePdSessionConfig(
                prefill_config=p_cfg_1,
                decode_config=d_cfg_1,
                prefill_kv_pool=_pool(16, "pd:p"),
                decode_kv_pool=_pool(16, "pd:d"),
                handoff_geometry=geom,
                handoff_policy=DeclaredKvHandoffPolicy(duration_ps=500_000),
                stamp=_stamp(),
                prefill_engines=p_cnt,
                decode_engines=d_cnt,
            ),
            reqs_e2,
        )
        res = sess.run(
            prefill_step_sink=_pricer(2_000_000),
            decode_step_sink=_pricer(1_000_000),
        )
        e2_makespans[label] = max(
            rr.timeline.decode_token_completed_at_ps[-1]
            for rr in res.request_results
        )
        e2_waits[label] = sum(
            rr.timeline.decode_admission_wait_ps for rr in res.request_results
        )
    e2 = {
        "decode_wait_sum_ps": e2_waits,
        "makespan_ps": e2_makespans,
    }

    # E3: DEPLOY-15 shortest-remaining-prompt + mandatory capacity check before reorder
    reqs_srp = (
        SurrogateRequest("r_long", 0, tuple(range(48)), 1),
        SurrogateRequest("r_mid", 0, tuple(range(100, 132)), 1),
        SurrogateRequest("r_short", 0, tuple(range(200, 216)), 1),
    )
    res_fcfs_e3 = SurrogateServingLoop(
        _loop_config(budget=64, max_num_seqs=1, blocks=8),
        reqs_srp,
        _pool(8),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    srp_ext = SurrogatePriorityExtension(
        SurrogatePriorityExtensionKind.SHORTEST_REMAINING_PROMPT
    )
    res_srp_e3 = SurrogateServingLoop(
        _loop_config(
            budget=64, max_num_seqs=1, blocks=8, priority_extension=srp_ext
        ),
        reqs_srp,
        _pool(8),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))

    reqs_cap = (
        SurrogateRequest("r_anchor", 0, tuple(range(15)), 2, priority=0),
        SurrogateRequest(
            "r_over", 1_000_000, tuple(range(100, 148)), 1, priority=-10
        ),
        SurrogateRequest(
            "r_fit", 1_000_000, tuple(range(300, 332)), 1, priority=0
        ),
    )
    res_cap = SurrogateServingLoop(
        _loop_config(
            budget=64,
            max_num_seqs=2,
            blocks=4,
            reserve_str="full-isl",
            priority_extension=srp_ext,
        ),
        reqs_cap,
        _pool(4),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    cap_by_id = {r.request_id: r.completed_at_ps for r in res_cap.request_results}
    e3 = {
        "capacity_gated_completion_ps": {
            k: cap_by_id[k] for k in sorted(cap_by_id)
        },
        "fcfs_order": [r.request_id for r in res_fcfs_e3.request_results],
        "fcfs_r_short_completed_at_ps": next(
            r.completed_at_ps
            for r in res_fcfs_e3.request_results
            if r.request_id == "r_short"
        ),
        "srp_order": [r.request_id for r in res_srp_e3.request_results],
        "srp_r_short_completed_at_ps": next(
            r.completed_at_ps
            for r in res_srp_e3.request_results
            if r.request_id == "r_short"
        ),
    }

    # E4: DEPLOY-15 aging-priority crossover vs native PRIORITY
    reqs_aging = (
        SurrogateRequest("r_anchor", 0, tuple(range(16)), 3, priority=0),
        SurrogateRequest("r_starved", 0, tuple(range(100, 116)), 1, priority=2),
        SurrogateRequest(
            "r_fresh", 3_000_000, tuple(range(200, 216)), 1, priority=0
        ),
    )
    res_nat_prio = SurrogateServingLoop(
        _loop_config(budget=64, max_num_seqs=1, policy_str="priority", blocks=8),
        reqs_aging,
        _pool(8),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    res_aging = SurrogateServingLoop(
        _loop_config(
            budget=64,
            max_num_seqs=1,
            policy_str="priority",
            blocks=8,
            priority_extension=SurrogatePriorityExtension(
                SurrogatePriorityExtensionKind.AGING_PRIORITY,
                aging_quantum_ps=1_000_000,
            ),
        ),
        reqs_aging,
        _pool(8),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    nat_map = {r.request_id: r.completed_at_ps for r in res_nat_prio.request_results}
    age_map = {r.request_id: r.completed_at_ps for r in res_aging.request_results}
    e4 = {
        "aging_r_fresh_completed_at_ps": age_map["r_fresh"],
        "aging_r_starved_completed_at_ps": age_map["r_starved"],
        "native_priority_r_fresh_completed_at_ps": nat_map["r_fresh"],
        "native_priority_r_starved_completed_at_ps": nat_map["r_starved"],
    }

    # E5: DEPLOY-16 tenant cache_salt isolation
    shared_prompt = tuple(range(200, 232))

    def run_salted_three(salts: tuple[str, str, str]):
        reqs = tuple(
            SurrogateRequest(
                f"s{i}",
                i * 2_000_000,
                shared_prompt,
                1,
                cache_salt=salts[i],
            )
            for i in range(3)
        )
        res = SurrogateServingLoop(
            _loop_config(
                budget=64,
                max_num_seqs=1,
                blocks=8,
                cache_identity=SurrogateCacheIdentityConfig(
                    python_version="3.12",
                    pickle_protocol=5,
                ),
            ),
            reqs,
            _pool(8),
            _stamp(),
        ).run(step_sink=_pricer(1_000_000))
        nonempty = [rec for rec in res.records if rec.scheduled]
        cached = [rec.scheduled[0].num_cached_tokens for rec in nonempty]
        new_toks = [rec.scheduled[0].num_new_tokens for rec in nonempty]
        binds = sum(
            1
            for _, w in res.kv_operations
            if w.action is KvCacheAction.BIND_PREFIX
        )
        return cached, new_toks, binds

    same_c, same_n, same_b = run_salted_three(
        ("tenant-alpha", "tenant-alpha", "tenant-alpha")
    )
    dist_c, dist_n, dist_b = run_salted_three(
        ("tenant-alpha", "tenant-beta", "tenant-gamma")
    )
    mix_c, _mix_n, mix_b = run_salted_three(
        ("tenant-alpha", "tenant-beta", "tenant-alpha")
    )
    e5 = {
        "distinct_salts_bind_prefix_count": dist_b,
        "distinct_salts_cached_tokens": dist_c,
        "distinct_salts_new_tokens": dist_n,
        "mixed_salts_bind_prefix_count": mix_b,
        "mixed_salts_cached_tokens": mix_c,
        "same_salt_bind_prefix_count": same_b,
        "same_salt_cached_tokens": same_c,
        "same_salt_new_tokens": same_n,
    }

    # E6: DEPLOY-16 interpreter pinning and 1-to-1 block bijection across protocols/impls
    reqs_e6 = (
        SurrogateRequest("q0", 0, tuple(range(32)), 1),
        SurrogateRequest("q1", 2_000_000, tuple(range(32)), 1),
        SurrogateRequest("q2", 4_000_000, tuple(range(100, 132)), 1),
        SurrogateRequest("q3", 6_000_000, tuple(range(200, 232)), 1),
        SurrogateRequest("q4", 8_000_000, tuple(range(100, 132)), 1),
        SurrogateRequest("q5", 10_000_000, tuple(range(300, 332)), 1),
    )
    identities_e6 = (
        SurrogateCacheIdentityConfig(
            cache_salt="pin-check",
            python_version="3.10",
            pickle_protocol=4,
            hash_implementation="cpython-pickle-sha256",
        ),
        SurrogateCacheIdentityConfig(
            cache_salt="pin-check",
            python_version="3.12",
            pickle_protocol=5,
            hash_implementation="cpython-pickle-sha256",
        ),
        SurrogateCacheIdentityConfig(
            cache_salt="pin-check",
            python_version="3.12",
            pickle_protocol=5,
            hash_implementation="canonical-le64-sha256",
        ),
    )
    runs_e6 = [
        SurrogateServingLoop(
            _loop_config(
                budget=64,
                max_num_seqs=1,
                blocks=5,
                cache_identity=ident,
            ),
            reqs_e6,
            _pool(5),
            _stamp(),
        ).run(step_sink=_pricer(1_000_000))
        for ident in identities_e6
    ]
    bij_4_5 = compare_kv_lifecycle_under_block_bijection(
        runs_e6[0].kv_operations, runs_e6[1].kv_operations, require_bijection=True
    )
    bij_4_can = compare_kv_lifecycle_under_block_bijection(
        runs_e6[0].kv_operations, runs_e6[2].kv_operations, require_bijection=True
    )
    rec_diffs = sum(
        1
        for other in runs_e6[1:]
        if other.records != runs_e6[0].records
        or other.request_results != runs_e6[0].request_results
    )
    e6 = {
        "bijection_proto4_vs_canonical_holds": bij_4_can.bijection_holds,
        "bijection_proto4_vs_proto5_holds": bij_4_5.bijection_holds,
        "causal_tuple_length_with_cache_identity": len(runs_e6[0].causal_tuple),
        "distinct_causal_tuples": len({r.causal_tuple for r in runs_e6}),
        "mapped_usable_block_count": bij_4_can.mapped_block_count,
        "record_stream_diff_count": rec_diffs,
    }

    # E7 & E8: DEPLOY-17 wall-timed virtual-time isolation and +1 adjacent-step conformance
    reqs_w = (
        SurrogateRequest("r0", 0, tuple(range(16)), 4),
        SurrogateRequest("r1", 0, tuple(range(50, 66)), 2),
        SurrogateRequest("r2", 1_000_000, tuple(range(100, 116)), 2),
        SurrogateRequest("r3", 2_000_000, tuple(range(150, 166)), 2),
    )
    ref_w = SurrogateServingLoop(
        _loop_config(budget=64, max_num_seqs=4, blocks=16),
        reqs_w,
        _pool(16),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))

    def make_seq_clock(readings: list[int]):
        it = iter(readings)
        last = readings[-1]

        def clock() -> int:
            nonlocal last
            last = next(it, last)
            return last

        return clock

    # Intra-step jitter (+350..+999 ns inside [k*1000, (k+1)*1000) windows)
    jitter_readings = [10_000, 11_350, 12_720, 13_999, 14_500, 15_500, 16_500]
    wall_jitter_res = SurrogateServingLoop(
        _loop_config(
            budget=64,
            max_num_seqs=4,
            blocks=16,
            wall_timed_admission=SurrogateWallTimedAdmissionConfig(
                step_wall_quantum_ns=1_000,
                wall_clock_ns=make_seq_clock(jitter_readings),
                aggregate_batch_size_band=(1, 4),
            ),
        ),
        reqs_w,
        _pool(16),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    rep_jitter = verify_wall_timed_conformance(
        wall_jitter_res, ref_w, aggregate_batch_size_band=(1, 4), require_conformance=True
    )

    offset_readings = [
        50_000_000 + k * 1_000 for k in range(10)
    ]
    wall_offset_res = SurrogateServingLoop(
        _loop_config(
            budget=64,
            max_num_seqs=4,
            blocks=16,
            wall_timed_admission=SurrogateWallTimedAdmissionConfig(
                step_wall_quantum_ns=1_000,
                wall_clock_ns=make_seq_clock(offset_readings),
                aggregate_batch_size_band=(1, 4),
            ),
        ),
        reqs_w,
        _pool(16),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))

    ref_rr = {r.request_id: r for r in ref_w.request_results}
    jit_rr = {r.request_id: r for r in wall_jitter_res.request_results}
    ttft_res = max(
        abs(
            (jit_rr[k].first_released_at_ps - jit_rr[k].arrived_at_ps)
            - (ref_rr[k].first_released_at_ps - ref_rr[k].arrived_at_ps)
        )
        for k in ref_rr
    )
    tpot_res = max(
        abs(jit_rr[k].completed_at_ps - ref_rr[k].completed_at_ps) for k in ref_rr
    )
    vtime_res = max(
        abs(a.virtual_time_ps - b.virtual_time_ps)
        for a, b in zip(wall_jitter_res.records, ref_w.records, strict=True)
    )
    vtime_off_res = max(
        abs(a.virtual_time_ps - b.virtual_time_ps)
        for a, b in zip(wall_offset_res.records, ref_w.records, strict=True)
    )
    e7 = {
        "intra_step_jitter_max_step_shift": rep_jitter.max_abs_step_shift,
        "intra_step_jitter_tpot_residual_ps": tpot_res,
        "intra_step_jitter_ttft_residual_ps": ttft_res,
        "intra_step_jitter_virtual_time_residual_ps": vtime_res,
        "wall_origin_offset_virtual_time_residual_ps": vtime_off_res,
    }

    # E8: Step 1 polls slightly early at +980 ns (< 1,000 ns target for r2), so r2 shifts +1 step to Step 2
    adj_readings = [0, 980, 2_050, 3_050, 4_050, 5_050, 6_050]
    wall_adj_res = SurrogateServingLoop(
        _loop_config(
            budget=64,
            max_num_seqs=4,
            blocks=16,
            wall_timed_admission=SurrogateWallTimedAdmissionConfig(
                step_wall_quantum_ns=1_000,
                wall_clock_ns=make_seq_clock(adj_readings),
                aggregate_batch_size_band=(1, 4),
            ),
        ),
        reqs_w,
        _pool(16),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    rep_adj = verify_wall_timed_conformance(
        wall_adj_res, ref_w, aggregate_batch_size_band=(1, 4), require_conformance=True
    )
    shift_dict = dict(rep_adj.step_shifts_by_request)
    e8 = {
        "band_holds": rep_adj.band_holds,
        "conforms": rep_adj.conforms,
        "max_abs_step_shift": rep_adj.max_abs_step_shift,
        "shifted_request_id": "r2",
        "shifted_step_delta": shift_dict["r2"],
        "step_conservation_residual_ps": rep_adj.step_conservation_residual_ps,
    }

    # -----------------------------------------------------------------------
    # Prospective behavioral relations (B1..B4, 10 instances)
    # -----------------------------------------------------------------------
    # B1: multi-pool decode ladder (1P1D, 1P2D, 1P4D), prefill 2P2D < 1P2D, handoff ladder
    reqs_b1 = tuple(
        SurrogateRequest(f"b{i}", 0, tuple(range(i * 32, i * 32 + 16)), 4)
        for i in range(8)
    )
    dec_ladder_ms: dict[str, int] = {}
    for lbl, dc in (("1P1D", 1), ("1P2D", 2), ("1P4D", 4)):
        res_b = SurrogatePdSession(
            SurrogatePdSessionConfig(
                prefill_config=_loop_config(budget=64, max_num_seqs=2, blocks=16),
                decode_config=_loop_config(budget=64, max_num_seqs=1, blocks=16),
                prefill_kv_pool=_pool(16, "b1:p"),
                decode_kv_pool=_pool(16, "b1:d"),
                handoff_geometry=geom,
                handoff_policy=DeclaredKvHandoffPolicy(duration_ps=500_000),
                stamp=_stamp(),
                prefill_engines=1,
                decode_engines=dc,
            ),
            reqs_b1,
        ).run(
            prefill_step_sink=_pricer(1_000_000),
            decode_step_sink=_pricer(1_500_000),
        )
        dec_ladder_ms[lbl] = max(
            r.timeline.decode_token_completed_at_ps[-1] for r in res_b.request_results
        )

    def mean_ttft_for_pool(pc: int, dc: int) -> Fraction:
        res_p = SurrogatePdSession(
            SurrogatePdSessionConfig(
                prefill_config=_loop_config(budget=64, max_num_seqs=1, blocks=16),
                decode_config=_loop_config(budget=64, max_num_seqs=4, blocks=32),
                prefill_kv_pool=_pool(16, "b1p:p"),
                decode_kv_pool=_pool(32, "b1p:d"),
                handoff_geometry=geom,
                handoff_policy=DeclaredKvHandoffPolicy(duration_ps=500_000),
                stamp=_stamp(),
                prefill_engines=pc,
                decode_engines=dc,
            ),
            reqs_b1,
        ).run(
            prefill_step_sink=_pricer(3_000_000),
            decode_step_sink=_pricer(500_000),
        )
        return Fraction(
            sum(r.timeline.ttft_ps for r in res_p.request_results),
            len(res_p.request_results),
        )

    ttft_1p2d = mean_ttft_for_pool(1, 2)
    ttft_2p2d = mean_ttft_for_pool(2, 2)

    handoff_ttfts: list[int] = []
    handoff_tpots: list[Fraction] = []
    for h_ps in (0, 500_000, 2_000_000):
        pol = (
            DeclaredKvHandoffPolicy.off()
            if h_ps == 0
            else DeclaredKvHandoffPolicy(duration_ps=h_ps)
        )
        res_h = SurrogatePdSession(
            SurrogatePdSessionConfig(
                prefill_config=p_cfg_1,
                decode_config=d_cfg_1,
                prefill_kv_pool=_pool(16, "b1h:p"),
                decode_kv_pool=_pool(16, "b1h:d"),
                handoff_geometry=geom,
                handoff_policy=pol,
                stamp=_stamp(),
            ),
            req_e1,
        ).run(
            prefill_step_sink=_pricer(2_000_000),
            decode_step_sink=_pricer(1_000_000),
        )
        tl_h = res_h.request_results[0].timeline
        assert tl_h.tpot_ps is not None
        handoff_ttfts.append(tl_h.ttft_ps)
        handoff_tpots.append(tl_h.tpot_ps)

    b1 = {
        "decode_pool_ladder_makespan_strictly_decreasing": (
            ["1P1D", "1P2D", "1P4D"]
            if dec_ladder_ms["1P1D"] > dec_ladder_ms["1P2D"] > dec_ladder_ms["1P4D"]
            else []
        ),
        "decode_pool_makespans_ps": dec_ladder_ms,
        "handoff_ladder_tpot_invariant_and_ttft_increasing": (
            [0, 500_000, 2_000_000]
            if handoff_ttfts[0] < handoff_ttfts[1] < handoff_ttfts[2]
            and len(set(handoff_tpots)) == 1
            else []
        ),
        "mean_ttft_1p2d_ps": float(ttft_1p2d),
        "mean_ttft_2p2d_ps": float(ttft_2p2d),
        "prefill_pool_2p2d_beats_1p2d_mean_ttft": ttft_2p2d < ttft_1p2d,
    }

    # B2: SRP < FCFS mean completion, aging quantum ladder, EDF > FCFS deadline attainment
    bimodal = (
        SurrogateRequest("l0", 0, tuple(range(64)), 1),
        SurrogateRequest("l1", 0, tuple(range(100, 164)), 1),
        SurrogateRequest("s0", 0, tuple(range(200, 216)), 1),
        SurrogateRequest("s1", 0, tuple(range(300, 316)), 1),
    )
    fcfs_bi = SurrogateServingLoop(
        _loop_config(budget=16, max_num_seqs=1, blocks=16),
        bimodal,
        _pool(16),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    srp_bi = SurrogateServingLoop(
        _loop_config(
            budget=16, max_num_seqs=1, blocks=16, priority_extension=srp_ext
        ),
        bimodal,
        _pool(16),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    mean_fcfs_bi = sum(r.completed_at_ps for r in fcfs_bi.request_results)
    mean_srp_bi = sum(r.completed_at_ps for r in srp_bi.request_results)

    aging_stream = (
        SurrogateRequest("a0", 0, tuple(range(16)), 2, priority=0),
        SurrogateRequest("low", 0, tuple(range(50, 66)), 1, priority=4),
        SurrogateRequest("hi1", 2_000_000, tuple(range(100, 116)), 2, priority=0),
        SurrogateRequest("hi2", 4_000_000, tuple(range(150, 166)), 2, priority=0),
        SurrogateRequest("hi3", 6_000_000, tuple(range(200, 216)), 2, priority=0),
        SurrogateRequest("hi4", 8_000_000, tuple(range(250, 266)), 2, priority=0),
        SurrogateRequest("hi5", 10_000_000, tuple(range(300, 316)), 2, priority=0),
    )
    low_waits: dict[int, int] = {}
    for q_ps in (500_000, 2_000_000, 10_000_000):
        r_ag = SurrogateServingLoop(
            _loop_config(
                budget=64,
                max_num_seqs=1,
                policy_str="priority",
                blocks=12,
                priority_extension=SurrogatePriorityExtension(
                    SurrogatePriorityExtensionKind.AGING_PRIORITY,
                    aging_quantum_ps=q_ps,
                ),
            ),
            aging_stream,
            _pool(12),
            _stamp(),
        ).run(step_sink=_pricer(1_000_000))
        low_waits[q_ps] = next(
            r.first_released_at_ps
            for r in r_ag.request_results
            if r.request_id == "low"
        )

    edf_reqs_fcfs = (
        SurrogateRequest("slack0", 0, tuple(range(16)), 2),
        SurrogateRequest("slack1", 0, tuple(range(50, 66)), 2),
        SurrogateRequest("tight0", 0, tuple(range(100, 116)), 1),
        SurrogateRequest("tight1", 0, tuple(range(150, 166)), 1),
    )
    deadlines = {
        "slack0": 10_000_000,
        "slack1": 10_000_000,
        "tight0": 2_500_000,
        "tight1": 2_500_000,
    }
    edf_reqs = tuple(
        SurrogateRequest(
            r.request_id,
            r.arrived_at_ps,
            r.prompt_token_ids,
            r.max_output_tokens,
            deadline_ps=deadlines[r.request_id],
        )
        for r in edf_reqs_fcfs
    )
    res_fcfs_dl = SurrogateServingLoop(
        _loop_config(budget=64, max_num_seqs=1, blocks=12),
        edf_reqs_fcfs,
        _pool(12),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    res_edf_dl = SurrogateServingLoop(
        _loop_config(
            budget=64,
            max_num_seqs=1,
            blocks=12,
            priority_extension=SurrogatePriorityExtension(
                SurrogatePriorityExtensionKind.EARLIEST_DEADLINE_FIRST,
                default_relative_deadline_ps=10_000_000,
            ),
        ),
        edf_reqs,
        _pool(12),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    att_fcfs = sum(
        1
        for r in res_fcfs_dl.request_results
        if r.completed_at_ps <= deadlines[r.request_id]
    )
    att_edf = sum(
        1
        for r in res_edf_dl.request_results
        if r.completed_at_ps <= deadlines[r.request_id]
    )
    b2 = {
        "aging_low_wait_by_quantum_ps": {str(k): v for k, v in low_waits.items()},
        "aging_quantum_ladder_starved_wait_strictly_increasing": (
            [500_000, 2_000_000, 10_000_000]
            if low_waits[500_000] < low_waits[2_000_000] < low_waits[10_000_000]
            else []
        ),
        "edf_attained": att_edf,
        "edf_exceeds_fcfs_deadline_attainment": att_edf > att_fcfs,
        "fcfs_attained": att_fcfs,
        "srp_strictly_below_fcfs_mean_completion": mean_srp_bi < mean_fcfs_bi,
    }

    # B3: tenant salt cardinality K in {1, 2, 4} hit-rate and eviction ladder
    cached_by_k: dict[int, int] = {}
    evicts_by_k: dict[int, int] = {}
    for k_tenants in (1, 2, 4):
        reqs_k = tuple(
            SurrogateRequest(
                f"t{idx}",
                idx * 2_000_000,
                shared_prompt,
                1,
                cache_salt=f"tenant-{idx % k_tenants}",
            )
            for idx in range(12)
        )
        res_k = SurrogateServingLoop(
            _loop_config(
                budget=64,
                max_num_seqs=1,
                blocks=4,
                cache_identity=SurrogateCacheIdentityConfig(
                    python_version="3.12",
                    pickle_protocol=5,
                ),
            ),
            reqs_k,
            _pool(4),
            _stamp(),
        ).run(step_sink=_pricer(1_000_000))
        cached_by_k[k_tenants] = sum(
            row.num_cached_tokens
            for rec in res_k.records
            for row in rec.scheduled
        )
        evicts_by_k[k_tenants] = sum(
            1 for _, w in res_k.kv_operations if w.action is KvCacheAction.EVICT
        )
    b3 = {
        "cached_tokens_by_tenant_count": {str(k): v for k, v in cached_by_k.items()},
        "cached_tokens_strictly_decreasing_with_tenant_count": (
            [1, 2, 4]
            if cached_by_k[1] > cached_by_k[2] > cached_by_k[4]
            else []
        ),
        "evictions_by_tenant_count": {str(k): v for k, v in evicts_by_k.items()},
        "four_tenants_exceed_one_tenant_evictions": evicts_by_k[4] > evicts_by_k[1],
    }

    # B4: wall-timed arrival spacing {500, 1000, 2000} ns mean batch ladder + conformance accept/reject
    mean_batches: dict[int, Fraction] = {}
    for spacing_ns in (500, 1_000, 2_000):
        reqs_sp = tuple(
            SurrogateRequest(
                f"w{idx}",
                idx * spacing_ns * 1_000,
                tuple(range(idx * 20, idx * 20 + 8)),
                2,
                wall_arrival_offset_ns=idx * spacing_ns,
            )
            for idx in range(8)
        )
        step_polls = [step * 1_000 for step in range(25)]
        res_sp = SurrogateServingLoop(
            _loop_config(
                budget=64,
                max_num_seqs=8,
                blocks=24,
                wall_timed_admission=SurrogateWallTimedAdmissionConfig(
                    step_wall_quantum_ns=1_000,
                    wall_clock_ns=make_seq_clock(step_polls),
                ),
            ),
            reqs_sp,
            _pool(24),
            _stamp(),
        ).run(step_sink=_pricer(1_000_000))
        nonempty_sp = [rec for rec in res_sp.records if rec.scheduled]
        mean_batches[spacing_ns] = Fraction(
            sum(len(rec.scheduled) for rec in nonempty_sp), len(nonempty_sp)
        )

    # +2 step shift must fail conformance
    two_step_readings = [0, 500, 800, 3_500, 4_500, 5_500, 6_500, 7_500]
    res_two_shift = SurrogateServingLoop(
        _loop_config(
            budget=64,
            max_num_seqs=4,
            blocks=16,
            wall_timed_admission=SurrogateWallTimedAdmissionConfig(
                step_wall_quantum_ns=1_000,
                wall_clock_ns=make_seq_clock(two_step_readings),
            ),
        ),
        reqs_w,
        _pool(16),
        _stamp(),
    ).run(step_sink=_pricer(1_000_000))
    rep_two_shift = verify_wall_timed_conformance(
        res_two_shift, ref_w, aggregate_batch_size_band=(1, 4)
    )
    rep_out_band = verify_wall_timed_conformance(
        wall_adj_res, ref_w, aggregate_batch_size_band=(Fraction(39, 10), 4)
    )
    b4 = {
        "conformance_accepts_adjacent_and_rejects_two_step_or_out_of_band": (
            rep_adj.conforms
            and not rep_two_shift.conforms
            and not rep_out_band.conforms
        ),
        "mean_batch_by_spacing_ns": {
            str(k): float(v) for k, v in mean_batches.items()
        },
        "mean_batch_strictly_decreasing_with_wall_spacing_ns": (
            [500, 1_000, 2_000]
            if mean_batches[500] > mean_batches[1_000] > mean_batches[2_000]
            else []
        ),
    }

    # -----------------------------------------------------------------------
    # 12 Fail-closed pre-artifact rejection controls (R1..R12)
    # -----------------------------------------------------------------------
    def expect_refusal(name: str, fn: Any) -> dict[str, Any]:
        try:
            fn()
        except (TypeError, ValueError) as exc:
            return {"diagnostic": f"{type(exc).__name__}: {exc}", "name": name, "refused": True}
        return {"diagnostic": "", "name": name, "refused": False}

    class _BadEarlyHandoff:
        def apply(self, clock, *, request_id: str, kv_bytes: int):
            return self.schedule(
                submitted_at_ps=clock.now_ps, request_id=request_id, kv_bytes=kv_bytes
            )

        def schedule(self, *, submitted_at_ps: int, request_id: str, kv_bytes: int):
            # Tampered submitted_at_ps != prefill completion
            return DeclaredKvHandoffPolicy(duration_ps=100).schedule(
                submitted_at_ps=max(0, submitted_at_ps - 10),
                request_id=request_id,
                kv_bytes=kv_bytes,
            )

    def check_r1() -> None:
        ok0 = False
        try:
            SurrogatePdSessionConfig(
                prefill_config=p_cfg_1,
                decode_config=d_cfg_1,
                prefill_kv_pool=_pool(16),
                decode_kv_pool=_pool(16),
                handoff_geometry=geom,
                handoff_policy=DeclaredKvHandoffPolicy.off(),
                stamp=_stamp(),
                prefill_engines=0,
            )
        except ValueError:
            ok0 = True
        assert ok0
        SurrogatePdSessionConfig(
            prefill_config=p_cfg_1,
            decode_config=d_cfg_1,
            prefill_kv_pool=_pool(16),
            decode_kv_pool=_pool(16),
            handoff_geometry=geom,
            handoff_policy=DeclaredKvHandoffPolicy.off(),
            stamp=_stamp(),
            decode_engines=0,
        )

    def check_r2() -> None:
        bad_stamp = EstimateStamp(
            candidate_key="a" * 64,
            terms=(
                NamedTermEstimate(
                    "x", TermEstimate(1, EvidenceClass.DECLARED, "est")
                ),
            ),
        )
        ok_stamp = False
        try:
            SurrogatePdSessionConfig(
                prefill_config=p_cfg_1,
                decode_config=d_cfg_1,
                prefill_kv_pool=_pool(16),
                decode_kv_pool=_pool(16),
                handoff_geometry=geom,
                handoff_policy=DeclaredKvHandoffPolicy.off(),
                stamp=bad_stamp,
            )
        except ValueError:
            ok_stamp = True
        assert ok_stamp
        SurrogatePdSessionConfig(
            prefill_config=p_cfg_1,
            decode_config=d_cfg_1,
            prefill_kv_pool=_pool(16),
            decode_kv_pool=_pool(16),
            handoff_geometry=geom,
            handoff_policy=object(),  # type: ignore[arg-type]
            stamp=_stamp(),
        )

    def check_r3() -> None:
        sess = SurrogatePdSession(
            SurrogatePdSessionConfig(
                prefill_config=p_cfg_1,
                decode_config=d_cfg_1,
                prefill_kv_pool=_pool(16),
                decode_kv_pool=_pool(16),
                handoff_geometry=geom,
                handoff_policy=_BadEarlyHandoff(),
                stamp=_stamp(),
            ),
            req_e1,
        )
        sess.run(
            prefill_step_sink=_pricer(2_000_000),
            decode_step_sink=_pricer(1_000_000),
        )

    def check_r4() -> None:
        ok_kind = False
        try:
            SurrogatePriorityExtension("bogus")  # type: ignore[arg-type]
        except ValueError:
            ok_kind = True
        assert ok_kind
        SurrogatePriorityExtension(
            SurrogatePriorityExtensionKind.AGING_PRIORITY, aging_quantum_ps=0
        )

    def check_r6() -> None:
        checks = [
            lambda: SurrogateCacheIdentityConfig(cache_salt="   "),
            lambda: SurrogateCacheIdentityConfig(pickle_protocol=99),
            lambda: SurrogateCacheIdentityConfig(python_version="py3"),
            lambda: SurrogateCacheIdentityConfig(hash_implementation="md5"),
        ]
        for fn in checks[:-1]:
            hit = False
            try:
                fn()
            except ValueError:
                hit = True
            assert hit
        checks[-1]()

    def check_r8() -> None:
        op_a = KvCacheWork(
            action=KvCacheAction.ALLOCATE,
            pool_id="p",
            request_id="r0",
            block_ids=("1", "2"),
            token_start=0,
            token_end=32,
        )
        op_b = KvCacheWork(
            action=KvCacheAction.ALLOCATE,
            pool_id="p",
            request_id="r0",
            block_ids=("9", "9"),
            token_start=0,
            token_end=32,
        )
        compare_kv_lifecycle_under_block_bijection(
            (op_a,), (op_b,), require_bijection=True
        )

    def check_r9() -> None:
        checks = [
            lambda: SurrogateWallTimedAdmissionConfig(step_wall_quantum_ns=0),
            lambda: SurrogateWallTimedAdmissionConfig(
                step_wall_quantum_ns=1_000, max_adjacent_step_shift=2
            ),
            lambda: SurrogateWallTimedAdmissionConfig(
                step_wall_quantum_ns=1_000, aggregate_batch_size_band=(3, 2)
            ),
        ]
        for fn in checks[:-1]:
            hit = False
            try:
                fn()
            except ValueError:
                hit = True
            assert hit
        checks[-1]()

    rejections = [
        expect_refusal(
            "pd_session_refuses_zero_prefill_or_decode_engines",
            check_r1,
        ),
        expect_refusal(
            "pd_session_refuses_non_estimate_loop_stamp_or_invalid_handoff",
            check_r2,
        ),
        expect_refusal(
            "pd_session_refuses_decode_eligibility_before_handoff_completion",
            check_r3,
        ),
        expect_refusal(
            "priority_extension_refuses_unknown_kind_or_nonpositive_quantum",
            check_r4,
        ),
        expect_refusal(
            "loop_refuses_request_deadline_without_edf_extension",
            lambda: SurrogateServingLoop(
                _loop_config(),
                (SurrogateRequest("r0", 0, (1, 2), 1, deadline_ps=1_000),),
                _pool(16),
                _stamp(),
            ),
        ),
        expect_refusal(
            "cache_identity_refuses_blank_salt_bad_protocol_version_or_impl",
            check_r6,
        ),
        expect_refusal(
            "loop_refuses_request_cache_salt_when_cache_identity_disabled",
            lambda: SurrogateServingLoop(
                _loop_config(),
                (SurrogateRequest("r0", 0, (1, 2), 1, cache_salt="tenant-a"),),
                _pool(16),
                _stamp(),
            ),
        ),
        expect_refusal(
            "block_bijection_refuses_many_to_one_or_action_mismatch",
            check_r8,
        ),
        expect_refusal(
            "wall_timed_config_refuses_bad_quantum_shift_above_one_or_bad_band",
            check_r9,
        ),
        expect_refusal(
            "wall_timed_loop_refuses_non_monotonic_backward_wall_clock",
            lambda: SurrogateServingLoop(
                _loop_config(
                    wall_timed_admission=SurrogateWallTimedAdmissionConfig(
                        step_wall_quantum_ns=1_000,
                        wall_clock_ns=make_seq_clock([5_000, 4_999]),
                    )
                ),
                reqs_w,
                _pool(16),
                _stamp(),
            ).run(step_sink=_pricer(1_000_000)),
        ),
        expect_refusal(
            "wall_timed_conformance_refuses_two_step_boundary_shift",
            lambda: verify_wall_timed_conformance(
                res_two_shift,
                ref_w,
                aggregate_batch_size_band=(1, 4),
                require_conformance=True,
            ),
        ),
        expect_refusal(
            "wall_timed_conformance_refuses_out_of_band_aggregate_batch_size",
            lambda: verify_wall_timed_conformance(
                wall_adj_res,
                ref_w,
                aggregate_batch_size_band=(Fraction(39, 10), 4),
                require_conformance=True,
            ),
        ),
    ]

    exact_oracles = {
        "e1_pd_session_three_handoff_arms": e1,
        "e2_pd_session_pool_topology_makespans": e2,
        "e3_srp_and_mandatory_capacity_gate": e3,
        "e4_aging_priority_crossover": e4,
        "e5_tenant_cache_salt_isolation": e5,
        "e6_interpreter_pinning_and_block_bijection": e6,
        "e7_wall_timed_virtual_isolation": e7,
        "e8_wall_timed_adjacent_boundary_conformance": e8,
    }
    behavioral = {
        "b1_multi_pool_scaling_and_handoff": b1,
        "b2_priority_extensions_and_deadlines": b2,
        "b3_cache_salt_cardinality_and_eviction": b3,
        "b4_wall_timed_spacing_and_conformance": b4,
    }
    return exact_oracles, behavioral, rejections


def evaluate_study(output_root: Path) -> dict[str, Any]:
    if output_root.exists():
        raise SystemExit(f"output_root already exists: {output_root}")
    output_root.mkdir(parents=True)

    frozen = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    g1 = _check_g1_freeze(frozen)
    g2 = _check_g2_conformance_and_baseline(frozen)
    g3, g4, (exact_oracles, behavioral, rejections) = (
        _check_g3_and_g4_off_paths_and_zero_subprocesses(
            _run_exact_behavioral_and_rejections
        )
    )

    fatal_failures: list[str] = []
    findings: list[str] = []

    if not (
        g1["all_freeze_commits_pure"]
        and g1["ancestors_ok"]
        and g1["unchanged_since_freeze"]
        and g1["schema_matches"]
        and g1["worktree_clean"]
    ):
        fatal_failures.append(f"g1_freeze_guard: {g1}")
    if not (
        g2["baseline_files_match"]
        and g2["c_vs_python_parity"]
        and g2["conformance_published_digests_matched"]
        == frozen["baseline"]["conformance_published_digest_count"]
        and g2["default_causal_tuple_length"]
        == frozen["baseline"]["default_causal_tuple_length"]
    ):
        fatal_failures.append(f"g2_baseline_or_conformance_mismatch: {g2}")
    if not g3["native_policies_preserved"]:
        fatal_failures.append(f"g3_native_policy_guard_failed: {g3}")
    if not (
        g4["off_paths_default_none"]
        and g4["subprocess_spawns_during_scored_runs"] == 0
    ):
        fatal_failures.append(f"g4_off_path_or_subprocess_guard_failed: {g4}")

    exact_passed = 0
    for key, expected in frozen["exact_oracles"].items():
        if exact_oracles.get(key) == expected:
            exact_passed += 1
        else:
            findings.append(
                f"exact oracle {key}: observed {exact_oracles.get(key)} != {expected}"
            )

    b1_obs = behavioral["b1_multi_pool_scaling_and_handoff"]
    b1_exp = frozen["behavioral_relations"]["b1_multi_pool_scaling_and_handoff"]
    b2_obs = behavioral["b2_priority_extensions_and_deadlines"]
    b2_exp = frozen["behavioral_relations"]["b2_priority_extensions_and_deadlines"]
    b3_obs = behavioral["b3_cache_salt_cardinality_and_eviction"]
    b3_exp = frozen["behavioral_relations"]["b3_cache_salt_cardinality_and_eviction"]
    b4_obs = behavioral["b4_wall_timed_spacing_and_conformance"]
    b4_exp = frozen["behavioral_relations"]["b4_wall_timed_spacing_and_conformance"]

    behavioral_instances = [
        (
            "b1_decode_pool_1p1d_gt_1p2d_gt_1p4d",
            b1_obs["decode_pool_ladder_makespan_strictly_decreasing"]
            == b1_exp["decode_pool_ladder_makespan_strictly_decreasing"],
        ),
        (
            "b1_prefill_pool_2p2d_lt_1p2d_mean_ttft",
            b1_obs["prefill_pool_2p2d_beats_1p2d_mean_ttft"]
            is b1_exp["prefill_pool_2p2d_beats_1p2d_mean_ttft"],
        ),
        (
            "b1_handoff_ladder_ttft_monotone_tpot_invariant",
            b1_obs["handoff_ladder_tpot_invariant_and_ttft_increasing"]
            == b1_exp["handoff_ladder_tpot_invariant_and_ttft_increasing"],
        ),
        (
            "b2_srp_lt_fcfs_mean_completion",
            b2_obs["srp_strictly_below_fcfs_mean_completion"]
            is b2_exp["srp_strictly_below_fcfs_mean_completion"],
        ),
        (
            "b2_aging_quantum_500k_lt_2m_lt_10m_wait",
            b2_obs["aging_quantum_ladder_starved_wait_strictly_increasing"]
            == b2_exp["aging_quantum_ladder_starved_wait_strictly_increasing"],
        ),
        (
            "b2_edf_gt_fcfs_deadline_attainment",
            b2_obs["edf_exceeds_fcfs_deadline_attainment"]
            is b2_exp["edf_exceeds_fcfs_deadline_attainment"],
        ),
        (
            "b3_cached_tokens_k1_gt_k2_gt_k4",
            b3_obs["cached_tokens_strictly_decreasing_with_tenant_count"]
            == b3_exp["cached_tokens_strictly_decreasing_with_tenant_count"],
        ),
        (
            "b3_evictions_k4_gt_k1",
            b3_obs["four_tenants_exceed_one_tenant_evictions"]
            is b3_exp["four_tenants_exceed_one_tenant_evictions"],
        ),
        (
            "b4_wall_spacing_500_gt_1000_gt_2000_mean_batch",
            b4_obs["mean_batch_strictly_decreasing_with_wall_spacing_ns"]
            == b4_exp["mean_batch_strictly_decreasing_with_wall_spacing_ns"],
        ),
        (
            "b4_wall_conformance_accepts_adjacent_rejects_two_step_or_band",
            b4_obs["conformance_accepts_adjacent_and_rejects_two_step_or_out_of_band"]
            is b4_exp["conformance_accepts_adjacent_and_rejects_two_step_or_out_of_band"],
        ),
    ]
    for inst_name, ok in behavioral_instances:
        if not ok:
            findings.append(f"behavioral instance failed: {inst_name}")

    family_pass = [
        all(ok for name, ok in behavioral_instances if name.startswith("b1_")),
        all(ok for name, ok in behavioral_instances if name.startswith("b2_")),
        all(ok for name, ok in behavioral_instances if name.startswith("b3_")),
        all(ok for name, ok in behavioral_instances if name.startswith("b4_")),
    ]

    expected_rej_names = frozen["rejection_controls"]
    observed_rej_names = [item["name"] for item in rejections]
    rejection_passed = sum(1 for item in rejections if item["refused"])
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
            "passed": exact_passed,
            "total": frozen["evidence"]["exact_oracle_rows"],
        },
        "fatal_guards": {
            "passed": 4 - len(fatal_failures),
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
        "rejection_controls": {
            "passed": rejection_passed,
            "total": frozen["evidence"]["rejection_controls"],
        },
    }
    observation = {
        "behavioral_relations": behavioral,
        "exact_oracles": exact_oracles,
        "guards": {
            "g1_freeze": g1,
            "g2_conformance_and_baseline": g2,
            "g3_native_policies": g3,
            "g4_off_paths_and_subprocesses": g4,
        },
        "rejection_controls": rejections,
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
        "tasks": ["DEPLOY-14", "DEPLOY-15", "DEPLOY-16", "DEPLOY-17"],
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
    parser.add_argument(
        "--output-root", help="External scratch directory for run artifacts"
    )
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
