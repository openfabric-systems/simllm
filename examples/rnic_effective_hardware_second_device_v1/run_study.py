"""Run the pre-registered BACK-50 second-device effective-hardware snapshot study."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import MappingProxyType
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path(__file__).resolve().parent
EXPECTATIONS_PATH = STUDY_DIR / "expectations.json"
RNIC_SOURCE_DIR = REPOSITORY_ROOT / "simllm" / "backends" / "rnic"

EXPECTATIONS_FREEZE_COMMIT = "c96570548f0c6520ab3550a9e9f2068df5a7e720"
EXPECTATIONS_SHA256 = (
    "198de521d8b3fd76f569817b441647d3f187e0f0fc220ccec5392656202dd7e4"
)

UINT32_PLUS_1 = 1 << 32
UINT64_PLUS_1 = 1 << 64


def _sha256_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("ascii")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_head(repo: Path) -> str:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo)
        .decode("utf-8")
        .strip()
    )


def _git_clean(repo: Path) -> bool:
    out = (
        subprocess.check_output(
            ["git", "status", "--porcelain", "--ignore-submodules=dirty"],
            cwd=repo,
        )
        .decode("utf-8")
        .strip()
    )
    return out == ""


def _git_is_ancestor(repo: Path, anc: str, desc: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", anc, desc],
            cwd=repo,
            check=False,
        ).returncode
        == 0
    )


def _build_native(build_dir: Path) -> tuple[Path, bool]:
    subprocess.run(
        [
            "cmake",
            "-S",
            str(RNIC_SOURCE_DIR),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSIMLLM_RNIC_BUILD_TESTS=ON",
            "-DSIMLLM_RNIC_BUILD_TOOLS=ON",
            "-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--config", "Release", "-j", "8"],
        check=True,
    )
    ctest_ok = (
        subprocess.run(
            [
                "ctest",
                "--test-dir",
                str(build_dir),
                "-C",
                "Release",
                "--output-on-failure",
            ],
            check=False,
        ).returncode
        == 0
    )
    candidates = [
        build_dir / "simllm_rnic_session_record_test",
        build_dir / "simllm_rnic_session_record_test.exe",
        build_dir / "Release" / "simllm_rnic_session_record_test.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand, ctest_ok
    raise RuntimeError("failed to locate compiled simllm_rnic_session_record_test")


def _probe_native(
    binary: Path, scratch_dir: Path, name: str, effective: Any, digest: str
) -> tuple[int, str]:
    payload_path = scratch_dir / f"{name}.json"
    payload_path.write_bytes(_canonical_bytes(effective))
    res = subprocess.run(
        [
            str(binary),
            "--validate-effective-hardware",
            str(payload_path),
            digest,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0:
        return 1, res.stdout.strip()
    if res.returncode == 1:
        return 0, res.stderr.strip()
    raise RuntimeError(
        f"native probe crashed with status {res.returncode}: {res.stderr}"
    )


def _probe_python(effective: Any, digest: str) -> tuple[int, str]:
    from simllm.backends.rnic_records import (
        RNIC_SESSION_CONFIG_SCHEMA,
        RnicHardwareMode,
        RnicWqeAuthority,
        rnic_session_config_from_json,
    )

    envelope = {
        "authority": RnicWqeAuthority.NATIVE.value,
        "effective_hardware": copy.deepcopy(effective),
        "hardware_config_sha256": digest,
        "hardware_mode": RnicHardwareMode.STRUCTURAL.value,
        "schema": RNIC_SESSION_CONFIG_SCHEMA,
        "session_id": "effective-hardware-probe",
        "transport_policy": "rnic-nn",
    }
    try:
        rnic_session_config_from_json(envelope)
        return 1, "accepted"
    except (TypeError, ValueError) as exc:
        return 0, str(exc)


def _verify_recursively_frozen(value: Any) -> bool:
    if isinstance(value, MappingProxyType):
        try:
            value["__mut__"] = 1  # type: ignore[index]
            return False
        except TypeError:
            pass
        return all(_verify_recursively_frozen(v) for v in value.values())
    if isinstance(value, tuple):
        return all(_verify_recursively_frozen(v) for v in value)
    return not isinstance(value, (dict, list))


def _to_plain(value: Any) -> Any:
    if isinstance(value, MappingProxyType):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_to_plain(v) for v in value]
    return value


def _build_mutations(valid_fixtures: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any], str | None]]:
    base = copy.deepcopy(
        valid_fixtures["v3_gpu_direct_granted"]["effective_hardware"]
    )
    two_gpu = copy.deepcopy(
        valid_fixtures["v3_bidirectional_grants_two_gpus"]["effective_hardware"]
    )
    v1_gpu = copy.deepcopy(
        valid_fixtures["v1_attributed_shared_gpu_owned_mem"]["effective_hardware"]
    )

    items: list[tuple[str, dict[str, Any], str | None]] = []

    def add(mid: str, src: dict[str, Any], fn: Any, custom_sha: str | None = None) -> None:
        mut = copy.deepcopy(src)
        fn(mut)
        items.append((mid, mut, custom_sha))

    add(
        "M01_host_endpoint_id_zero_present",
        base,
        lambda m: m["dma"]["fabric"].__setitem__("host_endpoint_id", 0),
    )
    add(
        "M02_host_endpoint_id_non_integer_or_overflow",
        base,
        lambda m: m["dma"]["fabric"].__setitem__("host_endpoint_id", UINT64_PLUS_1),
    )
    add(
        "M03_rnic_fabric_endpoint_id_zero_present",
        base,
        lambda m: m["dma"].__setitem__("fabric_endpoint_id", 0),
    )
    add(
        "M04_rnic_fabric_endpoint_id_without_host_endpoint_id",
        valid_fixtures["v1_attributed_rnic_only"]["effective_hardware"],
        lambda m: m["dma"]["fabric"].pop("host_endpoint_id"),
    )
    add(
        "M05_rnic_fabric_endpoint_id_collides_with_host_endpoint_id",
        valid_fixtures["v1_attributed_rnic_only"]["effective_hardware"],
        lambda m: m["dma"].__setitem__("fabric_endpoint_id", 4000),
    )
    add(
        "M06_attributed_rnic_owns_gpu_memory_allocation",
        base,
        lambda m: m["host_memory"]["allocations"][-1].update(
            {"endpoint": "gpu_memory", "path_id": 3}
        ),
    )
    add(
        "M07_rnic_peer_read_grants_empty_array_present",
        base,
        lambda m: m["host_memory"].__setitem__("peer_read_grants", []),
    )
    add(
        "M08_rnic_peer_read_grants_contains_zero",
        base,
        lambda m: m["host_memory"].__setitem__("peer_read_grants", [0]),
    )
    add(
        "M09_rnic_peer_read_grants_self_grant",
        base,
        lambda m: m["host_memory"].__setitem__("peer_read_grants", [920]),
    )
    add(
        "M10_rnic_peer_read_grants_unsorted_or_duplicate",
        two_gpu,
        lambda m: m["host_memory"].__setitem__("peer_read_grants", [931, 930]),
    )
    add(
        "M11_dma_gpu_devices_empty_array_present",
        base,
        lambda m: m["dma"].__setitem__("gpu_devices", []),
    )
    add(
        "M12_dma_gpu_devices_on_owned_fabric_scope",
        base,
        lambda m: m["dma"].__setitem__("fabric_scope", "owned"),
    )
    add(
        "M13_dma_gpu_devices_without_host_endpoint_id",
        base,
        lambda m: (
            m["dma"].pop("fabric_endpoint_id"),
            m["dma"]["fabric"].pop("host_endpoint_id"),
        ),
    )
    add(
        "M14_gpu_device_object_extra_or_missing_field",
        base,
        lambda m: m["dma"]["gpu_devices"][0].__setitem__("unexpected", True),
    )
    add(
        "M15_gpu_device_gpu_id_zero",
        base,
        lambda m: m["dma"]["gpu_devices"][0].__setitem__("gpu_id", 0),
    )
    add(
        "M16_gpu_device_requester_id_zero_or_above_uint32",
        base,
        lambda m: m["dma"]["gpu_devices"][0].__setitem__(
            "requester_id", UINT32_PLUS_1
        ),
    )
    add(
        "M17_gpu_device_endpoint_id_collides_with_host_or_rnic",
        base,
        lambda m: m["dma"]["gpu_devices"][0].__setitem__("endpoint_id", 4001),
    )
    add(
        "M18_gpu_devices_unsorted_or_duplicate_endpoint_id",
        two_gpu,
        lambda m: m["dma"]["gpu_devices"].reverse(),
    )
    add(
        "M19_gpu_device_ordering_domain_zero_or_collides_with_rnic_or_peer_gpu",
        base,
        lambda m: m["dma"]["gpu_devices"][0].__setitem__(
            "ordering_domain",
            m["dma"]["work_queue"]["pcie_submission_ordering_domain"],
        ),
    )
    add(
        "M20_gpu_memory_disabled_with_active_fields",
        base,
        lambda m: m["dma"]["gpu_devices"][0]["memory"].__setitem__(
            "enabled", False
        ),
    )
    add(
        "M21_gpu_memory_invalid_scope_or_shared_without_rnic_host_memory",
        v1_gpu,
        lambda m: m["dma"]["gpu_devices"][0]["memory"].__setitem__(
            "memory_scope", "shared"
        ),
    )
    add(
        "M22_gpu_memory_shared_registry_mismatch_with_rnic",
        base,
        lambda m: m["dma"]["gpu_devices"][0]["memory"]["registry"].__setitem__(
            "mpt_entry_bytes", 128
        ),
    )
    add(
        "M23_gpu_memory_shared_device_owner_id_collides_with_rnic_or_peer_gpu",
        base,
        lambda m: (
            m["dma"]["gpu_devices"][0]["memory"].__setitem__(
                "device_owner_id", 920
            ),
            m["dma"]["gpu_devices"][0]["memory"].__setitem__(
                "peer_read_grants", [940]
            ),
            m["dma"]["gpu_devices"][0]["memory"]["allocations"][0].__setitem__(
                "device_owner_id", 920
            ),
        ),
    )
    add(
        "M24_gpu_memory_shared_allocation_id_collides_with_rnic_or_peer_gpu",
        base,
        lambda m: m["dma"]["gpu_devices"][0]["memory"]["allocations"][
            0
        ].__setitem__("allocation_id", 26),
    )
    add(
        "M25_gpu_memory_allocations_empty_or_non_data_region_queue_object",
        base,
        lambda m: m["dma"]["gpu_devices"][0]["memory"]["allocations"][0].update(
            {"object_kind": "sq_ring", "owner_kind": "send_queue"}
        ),
    )
    add(
        "M26_gpu_memory_allocation_foreign_device_owner_or_owner_id_mismatch_mkey",
        base,
        lambda m: m["dma"]["gpu_devices"][0]["memory"]["allocations"][
            0
        ].__setitem__("owner_id", 999),
    )
    add(
        "M27_gpu_memory_allocation_incompatible_or_disabled_path",
        base,
        lambda m: m["dma"]["gpu_devices"][0]["memory"]["allocations"][
            0
        ].__setitem__("path_id", 2),
    )
    add(
        "M28_gpu_memory_peer_read_grants_empty_zero_self_or_unsorted",
        base,
        lambda m: m["dma"]["gpu_devices"][0]["memory"].__setitem__(
            "peer_read_grants", [930]
        ),
    )
    add(
        "M29_gpu_memory_allocation_unaligned_or_duplicate_physical_pages",
        base,
        lambda m: m["dma"]["gpu_devices"][0]["memory"]["allocations"][0][
            "pages"
        ]["physical_page_addresses"].__setitem__(0, 123),
    )
    stale_sha = valid_fixtures["v3_gpu_direct_ungranted"][
        "hardware_config_sha256"
    ]
    add(
        "M30_stale_hardware_config_sha256_after_peer_grant_mutation",
        base,
        lambda _m: None,
        custom_sha=stale_sha,
    )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if not args.output_dir.is_absolute():
        raise SystemExit("--output-dir must be an absolute path")
    if REPOSITORY_ROOT in args.output_dir.resolve().parents or (
        args.output_dir.resolve() == REPOSITORY_ROOT
    ):
        raise SystemExit("--output-dir must be outside the repository")
    if args.output_dir.exists():
        raise SystemExit(f"--output-dir already exists: {args.output_dir}")

    sys.path.insert(0, str(REPOSITORY_ROOT))
    from examples.rnic_records_v3.run_study import (
        MUTATIONS as V3_MUTATIONS,
    )
    from examples.rnic_records_v3.run_study import (
        _effective_v2,
        _effective_v3,
        _mutated_effective,
    )
    from simllm.backends.rnic_records import rnic_session_config_from_json

    clean_before = _git_clean(REPOSITORY_ROOT)
    run_commit = _git_head(REPOSITORY_ROOT)
    exp_sha = _sha256_lf(EXPECTATIONS_PATH)
    freeze_anc = _git_is_ancestor(
        REPOSITORY_ROOT, EXPECTATIONS_FREEZE_COMMIT, run_commit
    )
    expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    frozen_digests = expectations["frozen_unattributed_digests"]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    build_dir = args.output_dir / "native_build"
    probe_bin, ctest_ok = _build_native(build_dir)

    gpu_ep_env = dict(os.environ)
    gpu_ep_env["SIMLLM_WAVE17_RUN_ROOT"] = str(args.output_dir.resolve())
    gpu_ep_check = (
        subprocess.run(
            [
                sys.executable,
                str(
                    REPOSITORY_ROOT
                    / "examples"
                    / "rnic_gpu_endpoint_v1"
                    / "run_study.py"
                ),
                "--out",
                str(args.output_dir / "gpu_endpoint_check"),
                "--check",
            ],
            cwd=REPOSITORY_ROOT,
            env=gpu_ep_env,
            check=False,
        ).returncode
        == 0
    )

    native_raw = subprocess.check_output(
        [str(probe_bin), "--second-device-study-json"], text=True
    )
    native_data = json.loads(native_raw)
    (args.output_dir / "native_second_device_study.json").write_text(
        json.dumps(native_data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    unattr = native_data["unattributed"]
    observed_unattr = {
        "v1_structural_effective_sha256": unattr["v1_structural"][
            "hardware_config_sha256"
        ],
        "v1_structural_config_sha256": _sha256_bytes(
            _canonical_bytes(unattr["v1_structural"])
        ),
        "bypass_config_sha256": _sha256_bytes(_canonical_bytes(unattr["bypass"])),
        "v2_effective_sha256": unattr["v2"]["hardware_config_sha256"],
        "v3_host_effective_sha256": unattr["v3_host"]["hardware_config_sha256"],
        "v3_proxy_effective_sha256": unattr["v3_proxy"]["hardware_config_sha256"],
        "v3_gpu_effective_sha256": unattr["v3_gpu"]["hardware_config_sha256"],
        "rnic_gpu_endpoint_results_csv_sha256": _sha256_lf(
            REPOSITORY_ROOT / "examples" / "rnic_gpu_endpoint_v1" / "results.csv"
        ),
        "rnic_session_records_results_json_sha256": _sha256_lf(
            REPOSITORY_ROOT
            / "examples"
            / "rnic_session_records_v1"
            / "results.json"
        ),
    }

    # Check existing 100-row rnic_records_v3 rejection corpus.
    v3_bases = {
        "v2": _effective_v2(),
        "v3_host": _effective_v3("host_cpu_driver"),
        "v3_proxy": _effective_v3("cpu_proxy"),
        "v3_gpu": _effective_v3("gpu_initiated"),
    }
    v3_corpus_diffs = 0
    v3_corpus_accepts = 0
    with tempfile.TemporaryDirectory(dir=args.output_dir) as scratch_str:
        scratch = Path(scratch_str)
        for mutation_id, base_name, _desc, _lines in V3_MUTATIONS:
            mut_payload, mut_sha = _mutated_effective(
                mutation_id, base_name, v3_bases
            )
            a_nat, _ = _probe_native(
                probe_bin, scratch, mutation_id, mut_payload, mut_sha
            )
            a_py, _ = _probe_python(mut_payload, mut_sha)
            if a_nat != 0 or a_py != 0:
                v3_corpus_accepts += 1
            if a_nat != a_py:
                v3_corpus_diffs += 1

        # Valid fixtures round-trip & freeze check.
        valid_fixtures = native_data["valid_fixtures"]
        valid_round_trips: dict[str, dict[str, Any]] = {}
        for fname, rec in sorted(valid_fixtures.items()):
            eff = rec["effective_hardware"]
            sha = rec["hardware_config_sha256"]
            a_nat, _ = _probe_native(probe_bin, scratch, fname, eff, sha)
            parsed = rnic_session_config_from_json(rec)
            frozen_ok = _verify_recursively_frozen(parsed.effective_hardware)
            plain_back = _to_plain(parsed.effective_hardware)
            exact_equal = plain_back == eff and parsed.hardware_config_sha256 == sha
            valid_round_trips[fname] = {
                "exact_equal": exact_equal,
                "native_accepted": a_nat == 1,
                "python_frozen": frozen_ok,
                "sha256": sha,
            }

        # Record raw observations for M01..M30 BEFORE scoring.
        raw_mutations: list[dict[str, Any]] = []
        for mid, payload, custom_sha in _build_mutations(valid_fixtures):
            sha = (
                custom_sha
                if custom_sha is not None
                else _sha256_bytes(_canonical_bytes(payload))
            )
            a_nat, nat_msg = _probe_native(probe_bin, scratch, mid, payload, sha)
            a_py, py_msg = _probe_python(payload, sha)
            raw_mutations.append(
                {
                    "a_native": a_nat,
                    "a_python": a_py,
                    "id": mid,
                    "native_diagnostic": nat_msg,
                    "passed": a_nat == 0 and a_py == 0,
                    "python_diagnostic": py_msg,
                }
            )

    (args.output_dir / "raw_mutation_observations.json").write_text(
        json.dumps(raw_mutations, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    clean_after = _git_clean(REPOSITORY_ROOT)

    # Fatal guards G1..G6
    g1_ok = exp_sha == EXPECTATIONS_SHA256 and freeze_anc
    g2_ok = all(
        observed_unattr[k] == frozen_digests[k] for k in observed_unattr
    )
    g3_ok = (
        len(V3_MUTATIONS)
        == frozen_digests["rnic_records_v3_rejection_corpus_count"]
        and v3_corpus_accepts == 0
        and v3_corpus_diffs == 0
    )
    g4_ok = len(valid_round_trips) == 8 and all(
        row["native_accepted"] and row["python_frozen"] and row["exact_equal"]
        for row in valid_round_trips.values()
    )
    g5_ok = ctest_ok and gpu_ep_check
    g6_ok = clean_before and clean_after

    fatal_guards = [
        {
            "id": "G1",
            "name": "G1_expectations_sha256_and_ancestor_verified",
            "passed": g1_ok,
        },
        {
            "id": "G2",
            "name": "G2_unattributed_v1_v2_v3_and_bypass_digests_byte_identical",
            "passed": g2_ok,
        },
        {
            "id": "G3",
            "name": "G3_existing_100_row_rnic_records_v3_rejection_corpus_preserved",
            "passed": g3_ok,
        },
        {
            "id": "G4",
            "name": "G4_valid_attributed_and_shared_gpu_fixtures_accepted_and_recursively_frozen_in_both_readers",
            "passed": g4_ok,
        },
        {
            "id": "G5",
            "name": "G5_native_ctest_and_rnic_gpu_endpoint_check_pass",
            "passed": g5_ok,
        },
        {
            "id": "G6",
            "name": "G6_clean_worktree_and_no_writes_outside_output_dir",
            "passed": g6_ok,
        },
    ]

    # Behavioral instances B1..B7
    base_gd_sha = valid_fixtures["v3_gpu_direct_granted"][
        "hardware_config_sha256"
    ]
    sens = native_data["sensitivity"]
    b1_ok = sens["host_endpoint_id"]["hardware_config_sha256"] != base_gd_sha
    b2_ok = (
        sens["rnic_fabric_endpoint_id"]["hardware_config_sha256"] != base_gd_sha
        and sens["rnic_fabric_endpoint_omitted"]["hardware_config_sha256"]
        != base_gd_sha
        and sens["rnic_fabric_endpoint_id"]["hardware_config_sha256"]
        != sens["rnic_fabric_endpoint_omitted"]["hardware_config_sha256"]
    )
    b3_ok = sens["gpu_endpoint_id"]["hardware_config_sha256"] != base_gd_sha

    hb_ungranted_sha = valid_fixtures["v3_host_bounce_ungranted"][
        "hardware_config_sha256"
    ]
    hb_granted_sha = valid_fixtures["v3_host_bounce_granted"][
        "hardware_config_sha256"
    ]
    gd_ungranted_sha = valid_fixtures["v3_gpu_direct_ungranted"][
        "hardware_config_sha256"
    ]
    b4_ok = (
        hb_ungranted_sha != hb_granted_sha
        and gd_ungranted_sha != base_gd_sha
        and hb_granted_sha != base_gd_sha
    )
    b5_ok = (
        sens["gpu_grant_extra"]["hardware_config_sha256"] != base_gd_sha
        and sens["gpu_grant_extra"]["hardware_config_sha256"]
        == sens["gpu_grant_permuted"]["hardware_config_sha256"]
        and sens["rnic_grant_added"]["hardware_config_sha256"] != base_gd_sha
        and sens["rnic_grant_extra"]["hardware_config_sha256"]
        != sens["rnic_grant_added"]["hardware_config_sha256"]
        and sens["rnic_grant_extra"]["hardware_config_sha256"]
        == sens["rnic_grant_permuted"]["hardware_config_sha256"]
    )

    gpu_axes = (
        "gpu_id",
        "gpu_requester_id",
        "gpu_endpoint_id",
        "gpu_ordering_domain",
        "gpu_device_owner_id",
        "gpu_mkey",
        "gpu_memory_scope_owned",
    )
    axis_shas = {k: sens[k]["hardware_config_sha256"] for k in gpu_axes}
    b6_ok = (
        all(sha != base_gd_sha for sha in axis_shas.values())
        and len(set(axis_shas.values())) == len(gpu_axes)
        and valid_fixtures["v1_attributed_shared_gpu_nomem"][
            "hardware_config_sha256"
        ]
        != valid_fixtures["v1_attributed_shared_gpu_owned_mem"][
            "hardware_config_sha256"
        ]
    )

    life = native_data["lifecycle"]
    f8_fwd = valid_fixtures["v3_bidirectional_grants_two_gpus"]
    f8_rev = native_data["two_gpus_reverse_attach"]
    b7_ok = (
        f8_fwd["hardware_config_sha256"] == f8_rev["hardware_config_sha256"]
        and f8_fwd["effective_hardware"] == f8_rev["effective_hardware"]
        and [
            g["endpoint_id"]
            for g in f8_fwd["effective_hardware"]["dma"]["gpu_devices"]
        ]
        == [4002, 4003]
        and life["before_gpu_sha256"] != life["during_gpu_sha256"]
        and life["before_gpu_sha256"] == life["after_gpu_sha256"]
    )

    behavioral_results = [
        {
            "family": "BF1_endpoint_identity_hash_discrimination",
            "id": "B1",
            "observed": {
                "base_sha256": base_gd_sha,
                "mutated_host_endpoint_sha256": sens["host_endpoint_id"][
                    "hardware_config_sha256"
                ],
            },
            "passed": b1_ok,
        },
        {
            "family": "BF1_endpoint_identity_hash_discrimination",
            "id": "B2",
            "observed": {
                "base_sha256": base_gd_sha,
                "mutated_rnic_endpoint_sha256": sens["rnic_fabric_endpoint_id"][
                    "hardware_config_sha256"
                ],
                "omitted_rnic_endpoint_sha256": sens[
                    "rnic_fabric_endpoint_omitted"
                ]["hardware_config_sha256"],
            },
            "passed": b2_ok,
        },
        {
            "family": "BF1_endpoint_identity_hash_discrimination",
            "id": "B3",
            "observed": {
                "base_sha256": base_gd_sha,
                "mutated_gpu_endpoint_sha256": sens["gpu_endpoint_id"][
                    "hardware_config_sha256"
                ],
            },
            "passed": b3_ok,
        },
        {
            "family": "BF2_peer_grant_legality_hash_discrimination_and_canonical_order",
            "id": "B4",
            "observed": {
                "gpu_direct_granted_sha256": base_gd_sha,
                "gpu_direct_ungranted_sha256": gd_ungranted_sha,
                "host_bounce_granted_sha256": hb_granted_sha,
                "host_bounce_ungranted_sha256": hb_ungranted_sha,
            },
            "passed": b4_ok,
        },
        {
            "family": "BF2_peer_grant_legality_hash_discrimination_and_canonical_order",
            "id": "B5",
            "observed": {
                "gpu_grant_extra_sha256": sens["gpu_grant_extra"][
                    "hardware_config_sha256"
                ],
                "gpu_grant_permuted_sha256": sens["gpu_grant_permuted"][
                    "hardware_config_sha256"
                ],
                "rnic_grant_extra_sha256": sens["rnic_grant_extra"][
                    "hardware_config_sha256"
                ],
                "rnic_grant_permuted_sha256": sens["rnic_grant_permuted"][
                    "hardware_config_sha256"
                ],
            },
            "passed": b5_ok,
        },
        {
            "family": "BF3_shared_fabric_gpu_composition_and_lifecycle_sensitivity",
            "id": "B6",
            "observed": axis_shas,
            "passed": b6_ok,
        },
        {
            "family": "BF3_shared_fabric_gpu_composition_and_lifecycle_sensitivity",
            "id": "B7",
            "observed": {
                "lifecycle": life,
                "two_gpus_forward_sha256": f8_fwd["hardware_config_sha256"],
                "two_gpus_reverse_sha256": f8_rev["hardware_config_sha256"],
            },
            "passed": b7_ok,
        },
    ]

    # Exact oracles E1..E4
    gd_gpu = valid_fixtures["v3_gpu_direct_granted"]["effective_hardware"]["dma"][
        "gpu_devices"
    ][0]
    gd_ungr_gpu = valid_fixtures["v3_gpu_direct_ungranted"]["effective_hardware"][
        "dma"
    ]["gpu_devices"][0]
    hb_gpu = valid_fixtures["v3_host_bounce_granted"]["effective_hardware"]["dma"][
        "gpu_devices"
    ][0]
    e4_ok = (
        gd_gpu["endpoint_id"] == 4002
        and gd_gpu["gpu_id"] == 1
        and gd_gpu["requester_id"] == 9101
        and gd_gpu["ordering_domain"] == 31
        and gd_gpu["memory"]["memory_scope"] == "shared"
        and gd_gpu["memory"]["peer_read_grants"] == [920]
        and "peer_read_grants" not in gd_ungr_gpu["memory"]
        and gd_gpu["memory"]["allocations"][0]["endpoint"] == "gpu_memory"
        and hb_gpu["memory"]["allocations"][0]["endpoint"]
        == "host_pinned_memory"
    )
    exact_oracles = [
        {"id": "E1", "observed": observed_unattr, "passed": g2_ok},
        {
            "id": "E2",
            "observed": {
                "corpus_size": len(V3_MUTATIONS),
                "unexpected_accepts": v3_corpus_accepts,
                "parity_diffs": v3_corpus_diffs,
            },
            "passed": g3_ok,
        },
        {"id": "E3", "observed": valid_round_trips, "passed": g4_ok},
        {
            "id": "E4",
            "observed": {
                "gpu_direct_endpoint": gd_gpu["memory"]["allocations"][0][
                    "endpoint"
                ],
                "gpu_direct_grants": gd_gpu["memory"]["peer_read_grants"],
                "host_bounce_endpoint": hb_gpu["memory"]["allocations"][0][
                    "endpoint"
                ],
                "ungranted_omits_key": "peer_read_grants"
                not in gd_ungr_gpu["memory"],
            },
            "passed": e4_ok,
        },
    ]

    all_guards = all(g["passed"] for g in fatal_guards)
    all_behav = all(b["passed"] for b in behavioral_results)
    all_exact = all(e["passed"] for e in exact_oracles)
    all_mut = len(raw_mutations) == 30 and all(m["passed"] for m in raw_mutations)
    void = not all_guards
    verdict = (
        "VOID"
        if void
        else ("PASS" if (all_behav and all_exact and all_mut) else "FAIL")
    )

    evidence_classes = {
        "exact_oracles": {
            "passed": sum(1 for e in exact_oracles if e["passed"]),
            "total": len(exact_oracles),
        },
        "fatal_guards": {
            "passed": sum(1 for g in fatal_guards if g["passed"]),
            "total": len(fatal_guards),
        },
        "prospective_behavioral_instances": {
            "passed": sum(1 for b in behavioral_results if b["passed"]),
            "total": len(behavioral_results),
        },
        "prospective_rejection_mutations": {
            "passed": sum(1 for m in raw_mutations if m["passed"]),
            "total": len(raw_mutations),
        },
    }

    results_payload = {
        "behavioral_results": behavioral_results,
        "calibration_claim": False,
        "chronology": {
            "expectations_freeze_commit": EXPECTATIONS_FREEZE_COMMIT,
            "expectations_sha256": EXPECTATIONS_SHA256,
            "freeze_is_ancestor": freeze_anc,
            "run_commit": run_commit,
        },
        "evidence_classes": evidence_classes,
        "exact_oracles": exact_oracles,
        "fatal_guards": fatal_guards,
        "prospective_rejection_mutations": raw_mutations,
        "schema": "simllm-study-results-v1",
        "study_id": "rnic_effective_hardware_second_device_v1",
        "tasks": ["BACK-50"],
        "verdict": verdict,
        "void": void,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(results_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evidence_classes, indent=2, sort_keys=True))
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
