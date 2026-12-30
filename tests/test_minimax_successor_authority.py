"""Unit tests for TRAF-83 explicit H200 collective-authority selection and MiniMax rebinding."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from simllm.backends import (
    CollectiveFloorTransferError,
    HtsimRequestMetricReducer,
    HtsimStepSink,
    HtsimStepSinkConfig,
)
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
from simllm.core.step import CollectiveServiceEnvironment, CollectiveServiceInvocation
from simllm.placement import PlacementManifest, RankPlacement
from simllm.traffic import (
    COLLECTIVE_AUTHORITY_OFF,
    COLLECTIVE_COMPLETION_GEOMETRIC_TRANSITION,
    COLLECTIVE_FLOOR_CALIBRATED,
    COLLECTIVE_FLOOR_TRANSFERRED,
    H200_COLLECTIVE_AUTHORITY_CHOICES,
    LEGACY_H200_COLLECTIVE_FLOOR_ID,
    SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
    CollectiveCompletionCalibration,
    CollectiveFloorCalibration,
    CollectiveFloorEnvironmentMismatchError,
    CollectiveServiceFloorTransferError,
    compare_collective_service_to_floor,
    resolve_h200_collective_authority,
)

ROOT = Path(__file__).resolve().parents[1]


class _FixedProvider(ComputeProvider):
    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=2_000, bound="measured")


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


def _load_minimax_runner():
    spec = importlib.util.spec_from_file_location(
        "simllm_minimax_ep_scaling_runner_traf83",
        ROOT / "examples/minimax_ep_scaling_v1/run_study.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_h200_collective_authority_is_explicit_and_hash_locked() -> None:
    assert H200_COLLECTIVE_AUTHORITY_CHOICES == (
        "off",
        "h200-nccl-2.26.2-aggregate-floor-v1",
        "h200-nccl-2.26.2-aggregate-anchor-v4",
    )
    assert resolve_h200_collective_authority(COLLECTIVE_AUTHORITY_OFF) is None

    legacy = resolve_h200_collective_authority(LEGACY_H200_COLLECTIVE_FLOOR_ID)
    successor = resolve_h200_collective_authority(SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID)
    assert isinstance(legacy, CollectiveFloorCalibration)
    assert isinstance(successor, CollectiveCompletionCalibration)
    assert legacy.calibration_id == LEGACY_H200_COLLECTIVE_FLOOR_ID
    assert successor.calibration_id == SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID
    assert successor.model_form == COLLECTIVE_COMPLETION_GEOMETRIC_TRANSITION

    canonical = json.dumps(
        successor.as_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    assert (
        hashlib.sha256(canonical).hexdigest()
        == "04b694b18c9ccd02963617d71bbdddbed4b0873eab5cc64354126ea3cdb85f09"
    )

    with pytest.raises(TypeError, match="explicit authority string"):
        resolve_h200_collective_authority(None)  # type: ignore[arg-type]

    for bad in ("", " off ", "default", "latest", "auto", "legacy", "successor", "unknown-v9"):
        with pytest.raises(ValueError):
            resolve_h200_collective_authority(bad)


def _service_env(system: str = "h200_sxm", backend: str = "nccl") -> CollectiveServiceEnvironment:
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


def test_in_situ_comparison_accepts_explicit_legacy_and_successor_authorities() -> None:
    legacy = resolve_h200_collective_authority(LEGACY_H200_COLLECTIVE_FLOOR_ID)
    successor = resolve_h200_collective_authority(SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID)
    assert isinstance(legacy, CollectiveFloorCalibration)
    assert isinstance(successor, CollectiveCompletionCalibration)
    env = _service_env("h200_sxm", "nccl")

    ag_invocation = _service_inv(
        sequence=0,
        kind="all_gather",
        payload_bytes=196_608,
        world_size=8,
        service_ps=15_000_000,
    )
    ag_legacy = compare_collective_service_to_floor(
        invocation=ag_invocation,
        environment=env,
        calibration=legacy,
        floor_dtype="half",
    )
    ag_successor = compare_collective_service_to_floor(
        invocation=ag_invocation,
        environment=env,
        calibration=successor,
        floor_dtype="half",
    )
    assert ag_legacy.residual_ps == 1_025_967
    assert ag_successor.residual_ps == 191_666
    assert ag_successor.residual_ps - ag_legacy.residual_ps == -834_301

    rs_invocation = _service_inv(
        sequence=1,
        kind="reduce_scatter",
        payload_bytes=196_608,
        world_size=8,
        service_ps=15_000_000,
    )
    rs_legacy = compare_collective_service_to_floor(
        invocation=rs_invocation,
        environment=env,
        calibration=legacy,
        floor_dtype="half",
    )
    rs_successor = compare_collective_service_to_floor(
        invocation=rs_invocation,
        environment=env,
        calibration=successor,
        floor_dtype="half",
    )
    assert rs_legacy.residual_ps == -3_823_327
    assert rs_successor.residual_ps == 1_813_333
    assert rs_successor.residual_ps - rs_legacy.residual_ps == 5_636_660

    with pytest.raises(CollectiveFloorEnvironmentMismatchError):
        compare_collective_service_to_floor(
            invocation=ag_invocation,
            environment=_service_env("a100_sxm", "nccl"),
            calibration=successor,
            floor_dtype="half",
        )
    with pytest.raises(CollectiveServiceFloorTransferError):
        compare_collective_service_to_floor(
            invocation=_service_inv(
                sequence=2,
                kind="all_gather",
                payload_bytes=600_000_000,
                world_size=8,
                service_ps=15_000_000,
            ),
            environment=env,
            calibration=successor,
            floor_dtype="half",
        )
    with pytest.raises(ValueError, match="not fitted"):
        compare_collective_service_to_floor(
            invocation=_service_inv(
                sequence=3,
                kind="all_gather",
                payload_bytes=196_608,
                world_size=32,
                service_ps=15_000_000,
            ),
            environment=env,
            calibration=successor,
            floor_dtype="half",
        )


def test_step_sink_explicit_authority_propagates_deltas_and_preserves_off(
    tmp_path: Path,
) -> None:
    hosts = ("node",) * 8
    dims = _dims(4_096)

    def build_sink(label: str, **kwargs) -> HtsimStepSink:
        return HtsimStepSink(
            HtsimStepSinkConfig(
                profile="rnic-nn-fluid",
                tp_ranks=tuple(range(8)),
                dims=dims,
                workdir=tmp_path / label,
                placement_manifest=_manifest(hosts),
                provider=_FixedProvider(),
                **kwargs,
            )
        )

    sinks = {
        "default": build_sink("default"),
        "off": build_sink("off", collective_floor_authority="off"),
        "legacy": build_sink(
            "legacy",
            collective_floor_authority=LEGACY_H200_COLLECTIVE_FLOOR_ID,
            collective_floor_dtype="half",
        ),
        "successor": build_sink(
            "successor",
            collective_floor_authority=SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
            collective_floor_dtype="half",
        ),
    }

    arrivals = {f"r{index}": 0 for index in range(8)}
    totals = {}
    for arm, sink in sinks.items():
        reducer = HtsimRequestMetricReducer(arrivals)
        step0 = StepRecord(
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
        res0 = sink(step0)
        assert res0 is not None
        reducer.consume(step0, res0, sink.locality_outcomes[0])

        step1 = StepRecord(
            step_index=1,
            virtual_time_ps=res0.completed_at_ps,
            scheduled=[
                ScheduledRequest(
                    f"r{index}",
                    RequestPhase.DECODE,
                    num_new_tokens=1,
                    context_length=25,
                )
                for index in range(8)
            ],
            num_sampled=8,
        )
        res1 = sink(step1)
        assert res1 is not None
        reducer.consume(step1, res1, sink.locality_outcomes[1])
        totals[arm] = next(row for row in reducer.totals() if row.request_id == "r0")

    assert totals["off"].ttft_ps == totals["default"].ttft_ps
    assert totals["off"].tpot_ps == totals["default"].tpot_ps
    assert totals["successor"].ttft_ps - totals["legacy"].ttft_ps == -9_604_718
    assert totals["successor"].tpot_ps is not None and totals["legacy"].tpot_ps is not None
    assert int(totals["successor"].tpot_ps - totals["legacy"].tpot_ps) == -12_701_518

    legacy_obj = resolve_h200_collective_authority(LEGACY_H200_COLLECTIVE_FLOOR_ID)
    with pytest.raises(ValueError, match="conflicts with an active"):
        build_sink(
            "bad-off",
            collective_floor_authority="off",
            collective_floor_calibration=legacy_obj,
            collective_floor_dtype="half",
        )
    with pytest.raises(ValueError, match="disagrees with"):
        build_sink(
            "bad-mismatch",
            collective_floor_authority=SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
            collective_floor_calibration=legacy_obj,
            collective_floor_dtype="half",
        )
    for alias in ("default", "latest", "auto", ""):
        with pytest.raises(ValueError):
            build_sink(f"alias-{alias or 'blank'}", collective_floor_authority=alias)


def test_minimax_runner_explicit_authority_reverses_ep8_and_rejects_unfitted_ranks() -> None:
    from simllm.calibration.external_nccl import ExternalNcclDatabase

    runner = _load_minimax_runner()
    config = runner._load_config()
    db = ExternalNcclDatabase.load()

    legacy = runner._load_collective_floor_calibration(
        config,
        db,
        authority_id=LEGACY_H200_COLLECTIVE_FLOOR_ID,
    )
    successor = runner._load_collective_floor_calibration(
        config,
        db,
        authority_id=SUCCESSOR_H200_COLLECTIVE_COMPLETION_ID,
    )

    ep8_requests = runner._dense_floor_requests(config, width=8)
    legacy_ep8_ps = (
        sum(
            runner._collective_floor_estimate(
                legacy,
                dtype=req["dtype"],
                operation=req["operation"],
                ranks=8,
                message_bytes=req["message_bytes"],
                donor=req["donor"],
                acknowledge_transfer=False,
            ).completion_ps
            for req in ep8_requests
        )
        * 65
    )
    successor_ep8 = [
        runner._collective_floor_estimate(
            successor,
            dtype=req["dtype"],
            operation=req["operation"],
            ranks=8,
            message_bytes=req["message_bytes"],
            donor=req["donor"],
            acknowledge_transfer=False,
        )
        for req in ep8_requests
    ]
    successor_ep8_ps = sum(est.completion_ps for est in successor_ep8) * 65
    assert legacy_ep8_ps == 2_131_828_400
    assert successor_ep8_ps == 1_819_675_065
    assert all(est.evidence_class == COLLECTIVE_FLOOR_CALIBRATED for est in successor_ep8)
    assert (legacy_ep8_ps / 1e9) / 1.92205 == pytest.approx(1.1091430503889075, abs=1e-12)
    assert (successor_ep8_ps / 1e9) / 1.92205 == pytest.approx(0.9467365911396686, abs=1e-12)

    for wider in (32, 128, 256):
        req = runner._dense_floor_requests(config, width=wider)[0]
        with pytest.raises(ValueError, match="not fitted"):
            runner._collective_floor_estimate(
                successor,
                dtype=req["dtype"],
                operation=req["operation"],
                ranks=wider,
                message_bytes=req["message_bytes"],
                donor=req["donor"],
                acknowledge_transfer=True,
                use_compatibility_transfer=False,
            )
        with pytest.raises(CollectiveFloorTransferError):
            runner._collective_floor_estimate(
                successor,
                dtype=req["dtype"],
                operation=req["operation"],
                ranks=wider,
                message_bytes=req["message_bytes"],
                donor=req["donor"],
                acknowledge_transfer=False,
                use_compatibility_transfer=True,
            )
        transferred = runner._collective_floor_estimate(
            successor,
            dtype=req["dtype"],
            operation=req["operation"],
            ranks=wider,
            message_bytes=req["message_bytes"],
            donor=req["donor"],
            acknowledge_transfer=True,
            use_compatibility_transfer=True,
        )
        assert transferred.evidence_class == COLLECTIVE_FLOOR_TRANSFERRED

    for bad_cli in ("default", "latest", "auto", "off", "unknown"):
        with pytest.raises(SystemExit):
            runner.main(["--authority", bad_cli, "--validate-tracked"])
