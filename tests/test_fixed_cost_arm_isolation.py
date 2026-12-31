"""Fixed-cost arms that change the fixed cost alone (TRAF-38, TRAF-49, TRAF-99)."""

from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

import simllm.backends.step_sink as step_sink_module
from simllm.backends import (
    CollectiveArtifactTiming,
    HtsimPersistentStepSink,
    HtsimStepSink,
    HtsimStepSinkConfig,
    StepCollectiveTimingOutcome,
)
from simllm.compute import ComputeProvider, DurationEstimate, ModelDims
from simllm.core import RequestPhase, ScheduledRequest, StepRecord
from simllm.placement import declared_manifest
from simllm.traffic import (
    A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE,
    B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE,
    B200_NCCL_2_27_LOCAL_PROFILE,
    COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
    CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    MEASURED_CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE,
    CollectiveFixedCostEnvelope,
    resolve_collective_fixed_cost_envelope,
)
from simllm.traffic.collective_protocol import NcclRingProtocolModel

LOCAL = B200_NCCL_2_27_LOCAL_PROFILE
PROVISIONAL = B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE
SOCKET = A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE
INTRA = INTRA_NODE_COLLECTIVE_FIXED_COST_ENVELOPE
CROSS = CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE
MEASURED = MEASURED_CROSS_NODE_COLLECTIVE_FIXED_COST_ENVELOPE
#: what the stubbed network answers for every GOAL artifact
NETWORK_PS = 2_500_000
DECLARED = {"collective_endpoint_rate": "declared"}
PER_ROUND = {"collective_propagation_per_round": True}
DEDUPLICATED = {"deduplicate_backend_propagation": True}

DENSE = ModelDims(
    num_layers=1,
    hidden_size=1_024,
    intermediate_size=2_048,
    num_heads=8,
    num_kv_heads=8,
    head_size=128,
    vocab_size=256,
    dtype_bytes=2,
)
EXPERTS = replace(DENSE, num_experts=8, top_k=2, moe_intermediate_size=512, local_num_experts=2)


class FixedProvider(ComputeProvider):
    def estimate(self, kernel, gpu):
        return DurationEstimate(duration_ps=2_000_000, bound="measured")


def arm(envelope, name):
    return {"collective_fixed_cost_envelope": envelope, "collective_fixed_cost_arm": name}


def config(tmp_path, tp=4, dp=1, gpus_per_node=None, **options):
    """A step of ``tp`` ranks in ``dp`` engines; without nodes, every rank is remote."""

    if gpus_per_node is not None:
        options["placement_manifest"] = declared_manifest(
            tp=tp, dp=dp, gpus_per_node=gpus_per_node
        )
    if dp > 1:
        options |= {"ep_ranks": tuple(range(tp * dp)), "dims": EXPERTS}
    return HtsimStepSinkConfig(
        **{
            "dims": DENSE,
            "tp_ranks": tuple(range(tp)),
            "provider": FixedProvider(),
            "workdir": tmp_path,
            "profile": "rnic-nn-fluid",
            **options,
        }
    )


def step(tokens=8):
    request = ScheduledRequest("r", RequestPhase.PREFILL, tokens, context_length=tokens)
    return StepRecord(0, 0, [request], num_sampled=1)


@pytest.fixture
def network(monkeypatch):
    """A network that takes ``NETWORK_PS`` for every artifact, and lists its calls."""

    calls = []

    def run(run_config):
        calls.append(run_config)
        return SimpleNamespace(
            job_completion_time_ps=lambda: NETWORK_PS, flows=(), quiescent=True
        )

    monkeypatch.setattr(step_sink_module, "to_binary", lambda path: path)
    monkeypatch.setattr(step_sink_module, "run_htsim_rnic", run)
    return calls


def run(tmp_path, name, tokens=8, **options):
    sink = HtsimStepSink(config(tmp_path / name, **options))
    result = sink(step(tokens))
    timing = sink.collective_timing_outcomes[0] if sink.collective_timing_outcomes else None
    return result.step_latency_ps, sink.locality_outcomes[0], timing


# The propagation of every round (TRAF-99)


@pytest.mark.parametrize(
    ("profile", "width", "surcharge_ps", "total_ps"),
    [
        (LOCAL, 2, 7_487_792, 11_487_792),
        (LOCAL, 4, 6_042_207, 18_042_207),
        (LOCAL, 8, 7_487_789, 35_487_789),
        (PROVISIONAL, 2, 9_487_792, 13_487_792),
        (PROVISIONAL, 4, 12_042_207, 24_042_207),
        (PROVISIONAL, 8, 21_487_789, 49_487_789),
        (SOCKET, 2, 36_140_799, 40_140_799),
    ],
)
def test_a_deduplicated_ring_costs_what_its_profile_says(profile, width, surcharge_ps, total_ps):
    rounds = 2 * (width - 1)
    path = {"crosses_fabric": True, "fabric_rounds": rounds}
    deducted = profile.with_propagation_deduplication()

    assert deducted.effective_surcharge_ps(width, **path) == surcharge_ps
    assert deducted.deducted_propagation_ps(width, **path) == (
        profile.base_latency_ps(width) - surcharge_ps
    )
    assert deducted.realized_fixed_cost_ps(width, **path) == total_ps
    assert surcharge_ps + rounds * 2_000_000 == total_ps
    # without the deduction, only the booked propagation grows
    assert profile.effective_surcharge_ps(width, **path) == profile.base_latency_ps(width)
    assert profile.realized_fixed_cost_ps(width, **path) == (
        profile.base_latency_ps(width) + rounds * 2_000_000
    )


def test_a_ring_over_the_fabric_meets_the_provisional_estimate_and_its_low_edge():
    for width in (2, 4, 8):
        rounds = 2 * (width - 1)
        low_ps, _ = PROVISIONAL.base_latency_band_ps(width)
        for profile, expected_ps in (
            (LOCAL, low_ps),
            (PROVISIONAL, PROVISIONAL.base_latency_ps(width)),
        ):
            deducted = profile.with_propagation_deduplication()
            assert deducted.realized_fixed_cost_ps(width, fabric_rounds=rounds) == expected_ps


def test_one_round_is_the_default_and_a_local_collective_has_none():
    for profile in (LOCAL, PROVISIONAL, LOCAL.with_propagation_deduplication()):
        for method in (
            profile.deducted_propagation_ps,
            profile.effective_surcharge_ps,
            profile.realized_fixed_cost_ps,
        ):
            assert method(8) == method(8, crosses_fabric=True, fabric_rounds=1)
            assert method(8, crosses_fabric=False) == method(
                8, crosses_fabric=False, fabric_rounds=0
            )
    assert CROSS.realized_bracket_ps(8) == (32_128_029, 51_487_789)
    assert CROSS.realized_bracket_ps(8, fabric_rounds=14) == (58_128_029, 77_487_789)


@pytest.mark.parametrize("rounds", [0, -1, 1.0, True])
def test_rounds_on_the_fabric_are_a_positive_count(rounds):
    with pytest.raises(ValueError, match="fabric_rounds"):
        PROVISIONAL.realized_fixed_cost_ps(8, crosses_fabric=True, fabric_rounds=rounds)


# Arms with different widths (TRAF-49)


def test_the_measured_envelope_covers_what_both_arms_anchor():
    assert resolve_collective_fixed_cost_envelope(MEASURED.envelope_id) is MEASURED
    assert MEASURED.lower_profile is PROVISIONAL and MEASURED.upper_profile is SOCKET
    assert MEASURED.supported_participant_counts == (2,)
    assert MEASURED.source_payload_bounds == (8, 262_144)
    assert not MEASURED.shares_endpoint_rate
    assert MEASURED.bracket_ps(2) == (13_487_792, 40_140_799)
    assert MEASURED.realized_bracket_ps(2) == (15_487_792, 42_140_799)
    assert MEASURED.realized_bracket_ps(2, fabric_rounds=2) == (17_487_792, 44_140_799)
    assert MEASURED.realized_bracket_ps(2, crosses_fabric=False) == MEASURED.bracket_ps(2)
    deducted = MEASURED.with_propagation_deduplication()
    assert deducted.coverage == "intersection"
    assert deducted.realized_bracket_ps(2, fabric_rounds=2) == MEASURED.bracket_ps(2)


def test_the_shipped_envelopes_keep_their_brackets():
    assert [INTRA.bracket_ps(w) for w in (2, 4, 8)] == [
        (0, 10_722_112),
        (0, 15_745_167),
        (0, 30_128_029),
    ]
    assert [CROSS.bracket_ps(w) for w in (2, 4, 8)] == [
        (10_722_112, 13_487_792),
        (15_745_167, 24_042_207),
        (30_128_029, 49_487_789),
    ]
    for envelope in (INTRA, CROSS):
        assert envelope.coverage == "identical" and envelope.shares_endpoint_rate
        assert envelope.source_payload_bounds == (8, 262_144)
        for width in (2, 4, 8):
            assert envelope.realized_bracket_ps(width) == tuple(
                edge + 2_000_000 for edge in envelope.bracket_ps(width)
            )


@pytest.mark.parametrize(
    ("width", "lacking"), [(4, "upper"), (8, "upper"), (3, "lower"), (16, "lower")]
)
def test_a_width_that_an_arm_does_not_anchor_has_no_bracket(width, lacking):
    for ask in (MEASURED.bracket_ps, MEASURED.realized_bracket_ps, MEASURED.require_anchored):
        with pytest.raises(ValueError, match=f"{lacking} arm has no anchor.*count {width}"):
            ask(width)


def test_a_payload_that_an_arm_does_not_anchor_has_no_bracket():
    MEASURED.require_anchored(2, 8)
    MEASURED.require_anchored(2, 262_144)
    with pytest.raises(ValueError, match="lower arm has no anchor: endpoint_bytes 262146"):
        MEASURED.require_anchored(2, 262_146)


def envelope_of(lower, upper, **options):
    return CollectiveFixedCostEnvelope(
        **{
            "envelope_id": "test",
            "claim": "a test",
            "lower_profile": lower,
            "upper_profile": upper,
            "coverage": "intersection",
            **options,
        }
    )


def narrowed(profile, widths, **changes):
    """The same profile with some of its widths."""

    provenance = profile.provenance
    return replace(
        profile,
        profile_id="narrowed",
        participant_latency_ps=tuple(e for e in profile.participant_latency_ps if e[0] in widths),
        source_transport_ps=tuple(e for e in profile.source_transport_ps if e[0] in widths),
        provenance=replace(
            provenance,
            participant_latency_band_ps=tuple(
                e for e in provenance.participant_latency_band_ps if e[0] in widths
            ),
        ),
        **changes,
    )


def test_the_default_coverage_still_refuses_arms_that_differ_in_anything():
    assert envelope_of(LOCAL, PROVISIONAL, coverage="identical").coverage == "identical"
    for upper, message in (
        (SOCKET, "must share bandwidth_bytes_per_second"),
        (narrowed(PROVISIONAL, (2, 4)), "must support the same participant counts"),
        (replace(PROVISIONAL, source_payload_bytes_max=131_072), "source payload interval"),
    ):
        with pytest.raises(ValueError, match=message):
            envelope_of(LOCAL, upper, coverage="identical")
        assert envelope_of(LOCAL, upper).supported_participant_counts


@pytest.mark.parametrize(
    ("lower", "upper", "message"),
    [
        (narrowed(LOCAL, (4, 8)), SOCKET, "share no participant count"),
        (
            LOCAL,
            replace(PROVISIONAL, source_payload_bytes_min=300_000, source_payload_bytes_max=400_000),
            "share no source payload",
        ),
        (SOCKET, PROVISIONAL, "does not bracket participant count 2"),
        (LOCAL, narrowed(LOCAL, (2,)), "does not bracket participant count 2"),
        (LOCAL, replace(PROVISIONAL, propagation_reference_ps=1), "share propagation_reference"),
        (LOCAL, PROVISIONAL.with_propagation_deduplication(), "share deduplicate_backend"),
    ],
)
def test_an_intersection_still_has_to_be_a_bracket(lower, upper, message):
    with pytest.raises(ValueError, match=message):
        envelope_of(lower, upper)


def test_an_unknown_coverage_is_refused():
    with pytest.raises(ValueError, match="coverage must be one of"):
        envelope_of(LOCAL, PROVISIONAL, coverage="union")


def reversing_envelope():
    """A cheap arm without transport below one that a ring's second round deducts."""

    software_ps = tuple((width, 8_000_000) for width in (2, 4, 8))
    lower = replace(
        COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
        profile_id="software-only",
        participant_latency_ps=software_ps,
        provenance=replace(
            COLLECTIVE_FIXED_COST_FLOOR_PROFILE.provenance,
            participant_latency_band_ps=tuple((w, ps, ps) for w, ps in software_ps),
        ),
    )
    return envelope_of(lower, LOCAL)


def test_a_deduction_that_reverses_the_arms_leaves_no_bracket():
    reversing = reversing_envelope()
    assert reversing.realized_bracket_ps(2, fabric_rounds=2) == (12_000_000, 14_722_112)
    deducted = reversing.with_propagation_deduplication()
    assert deducted.realized_bracket_ps(2) == (10_000_000, 10_722_112)
    with pytest.raises(ValueError, match="does not bracket participant count 2 over 2 rounds"):
        deducted.realized_bracket_ps(2, fabric_rounds=2)


@pytest.mark.parametrize(
    ("envelope", "width", "last_rounds"),
    [(INTRA, 8, None), (CROSS, 2, 2), (CROSS, 4, 8), (CROSS, 8, 20), (MEASURED, 2, 16)],
)
def test_the_shipped_arms_keep_their_order_over_more_rounds_than_a_ring_has(
    envelope, width, last_rounds
):
    deducted = envelope.with_propagation_deduplication()
    for rounds in range(1, 60):
        if last_rounds is None or rounds <= last_rounds:
            low_ps, high_ps = deducted.realized_bracket_ps(width, fabric_rounds=rounds)
            assert low_ps < high_ps
        else:
            with pytest.raises(ValueError, match=f"count {width} over {rounds} rounds"):
                deducted.realized_bracket_ps(width, fabric_rounds=rounds)
    assert last_rounds is None or last_rounds >= 2 * (width - 1)


# The selections of the step sink


@pytest.mark.parametrize("options", [DECLARED, PER_ROUND, DECLARED | PER_ROUND])
@pytest.mark.parametrize("without", [{}, {"collective_latency_profile": "legacy"}])
def test_a_selection_needs_a_fixed_cost_to_qualify(tmp_path, options, without):
    with pytest.raises(ValueError, match="qualify a fixed cost"):
        config(tmp_path, **options, **without)


def test_unknown_selections_are_refused(tmp_path):
    with pytest.raises(ValueError, match="collective_endpoint_rate must be one of"):
        config(tmp_path, **arm(INTRA, "upper"), collective_endpoint_rate="arm")
    with pytest.raises(TypeError, match="collective_propagation_per_round must be a bool"):
        config(tmp_path, **arm(INTRA, "upper"), collective_propagation_per_round=1)


def test_the_coupled_selection_refuses_what_it_refused_before(tmp_path):
    override = {"nvlink_bandwidth_bytes_per_second": 900_000_000_000}
    for selection in (arm(INTRA, "lower"), {"collective_latency_profile": LOCAL}):
        with pytest.raises(ValueError, match="owns its bandwidth; do not also override"):
            config(tmp_path, **selection, **override)
        with pytest.raises(ValueError, match="currently requires profile='rnic-nn-fluid'"):
            config(tmp_path, **selection, profile="rnic-nn")
        for accepted in (override, {"profile": "rnic-nn"}):
            assert config(tmp_path, **selection, **accepted, **DECLARED).workdir == tmp_path


def test_a_fixed_cost_needs_a_network_with_one_latency_a_round(tmp_path):
    for selection in (arm(CROSS, "upper"), {"collective_latency_profile": LOCAL}):
        with pytest.raises(ValueError, match="on top of a null network"):
            config(tmp_path, **selection, profile="rnic-cn", **DECLARED)
    assert config(tmp_path, **arm(CROSS, "off"), profile="rnic-cn", **DECLARED)


def test_a_protocol_model_keeps_its_own_service(tmp_path):
    model = object.__new__(NcclRingProtocolModel)
    profile = replace(LOCAL, profile_id="with-protocol")
    object.__setattr__(profile, "protocol_models", ((4, model),))
    with pytest.raises(ValueError, match="owns the service of its bytes"):
        config(tmp_path, collective_latency_profile=profile, **DECLARED)


def test_arms_with_different_rates_need_the_declared_one(tmp_path):
    for name in ("lower", "upper"):
        with pytest.raises(ValueError, match="fitted with different endpoint rates"):
            config(tmp_path, tp=2, **arm(MEASURED, name))
        assert config(tmp_path, tp=2, **arm(MEASURED, name), **DECLARED)
    assert config(tmp_path, tp=2, **arm(MEASURED, "off"))


@pytest.mark.parametrize("name", ["lower", "upper"])
def test_arms_that_change_places_over_a_ring_are_refused_before_it_runs(tmp_path, network, name):
    reversing = arm(reversing_envelope(), name) | DEDUPLICATED | {"tp": 2}
    run(tmp_path, "once", **reversing)
    assert len(network) == 2
    sink = HtsimStepSink(
        config(
            tmp_path / "each",
            **reversing,
            **PER_ROUND,
            collective_registration="nccl-channel-registration-v1",
        )
    )
    with pytest.raises(ValueError, match="does not bracket participant count 2 over 2 rounds"):
        sink(step())
    assert len(network) == 2 and not list((tmp_path / "each").iterdir())
    assert not sink.outcomes and not sink._registration_ledger.events


@pytest.mark.parametrize(
    ("placed", "coupled_adds_ps"),
    [
        # two all-reduces of 14 rounds inside the node: 5 ns a round at 450 GB/s, 30 fitted
        ({"tp": 8, "gpus_per_node": 8}, 2 * 14 * 25_000),
        # every round has a part on the network, which takes longer
        ({"tp": 8, "gpus_per_node": 4}, 0),
        ({"tp": 8, "gpus_per_node": 1}, 0),
        # one all-reduce of 6 rounds inside the engine: 10 ns a round, 59 fitted
        ({"tp": 4, "dp": 2, "gpus_per_node": 4}, 6 * 49_000),
    ],
)
@pytest.mark.parametrize("envelope", [INTRA, CROSS])
def test_the_declared_rate_leaves_only_the_fixed_cost(
    tmp_path, network, placed, coupled_adds_ps, envelope
):
    off_ps, off, timing = run(tmp_path, "off", **placed, **arm(envelope, "off"), **DECLARED)
    assert timing is None
    for name in ("lower", "upper"):
        latency_ps, locality, timing = run(
            tmp_path, name, **placed, **arm(envelope, name), **DECLARED
        )
        charged_ps = sum(entry.collective_base_latency_ps for entry in timing.executed_collectives)
        assert latency_ps - off_ps == charged_ps
        assert charged_ps == sum(
            envelope.arm_profile(name).base_latency_ps(entry.participant_count)
            for entry in timing.executed_collectives
        )
        assert replace(
            locality,
            base_phase_latency_ps=off.base_phase_latency_ps,
            composed_phase_service_ps=off.composed_phase_service_ps,
        ) == off
        assert timing.endpoint_rate == "declared"
        assert timing.bandwidth_bytes_per_second == 450_000_000_000
        assert timing.to_locality_record()["endpoint_rate"] == "declared"

        coupled_ps, locality, timing = run(
            tmp_path, f"{name}-coupled", **placed, **arm(envelope, name)
        )
        assert coupled_ps - latency_ps == coupled_adds_ps
        assert timing.endpoint_rate == "profile"
        assert (
            timing.bandwidth_bytes_per_second
            == locality.nvlink_bandwidth_bytes_per_second
            == LOCAL.bandwidth_bytes_per_second
        )


def test_the_declared_rate_can_be_overridden_and_serves_a_bare_profile(tmp_path, network):
    placed = {"tp": 8, "gpus_per_node": 8, "nvlink_bandwidth_bytes_per_second": 2_000_000_000_000}
    off_ps, off, _ = run(tmp_path, "off", **placed)
    latency_ps, locality, timing = run(
        tmp_path, "bare", **placed, collective_latency_profile=LOCAL, **DECLARED
    )
    assert latency_ps == off_ps + 2 * 30_128_029
    assert locality.local_phase_service_ps == off.local_phase_service_ps
    assert timing.bandwidth_bytes_per_second == 2_000_000_000_000


@pytest.mark.parametrize(
    ("placed", "rounds"),
    [
        ({"tp": 8, "gpus_per_node": 8}, [0, 0]),
        # split into one artifact a round, and one artifact for the whole ring
        ({"tp": 8, "gpus_per_node": 4}, [14, 14]),
        ({"tp": 8, "gpus_per_node": 1}, [14, 14]),
        ({"tp": 4}, [6, 6]),
        # the all-reduce stays inside its engine, the two all-to-alls have one round
        ({"tp": 4, "dp": 2, "gpus_per_node": 4}, [0, 1, 1]),
    ],
)
@pytest.mark.parametrize("deduction", [{}, DEDUPLICATED])
def test_the_ledger_books_the_propagation_of_every_round(
    tmp_path, network, placed, rounds, deduction
):
    selected = placed | arm(CROSS, "upper") | deduction
    once_ps, _, once = run(tmp_path, "once", **selected)
    latency_ps, _, timing = run(tmp_path, "each", **selected, **PER_ROUND)

    assert once.fabric_rounds is None
    assert "fabric_rounds" not in once.to_locality_record()
    assert list(timing.fabric_rounds.values()) == rounds
    assert timing.to_locality_record()["fabric_rounds"] == timing.fabric_rounds
    assert asdict(timing).keys() == asdict(once).keys()

    saved_ps = 0
    for entry, before, count in zip(
        timing.executed_collectives, once.executed_collectives, rounds, strict=True
    ):
        width = entry.participant_count
        intercept_ps = PROVISIONAL.base_latency_ps(width)
        deducted_ps, deducted_before_ps = (
            min(PROVISIONAL.source_transport_latency_ps(width), charges * 2_000_000)
            if deduction
            else 0
            for charges in (count, min(count, 1))
        )
        assert entry.collective_base_latency_ps == intercept_ps - deducted_ps
        assert before.collective_base_latency_ps == intercept_ps - deducted_before_ps
        assert entry.realized_propagation_ps == count * 2_000_000
        assert before.realized_propagation_ps == min(count, 1) * 2_000_000
        low_ps, high_ps = entry.realized_bracket_ps
        assert low_ps < high_ps == entry.realized_fixed_cost_ps
        saved_ps += deducted_ps - deducted_before_ps
    assert once_ps - latency_ps == saved_ps


def test_a_persistent_sink_reports_the_same_step(tmp_path, network):
    selected = {
        "tp": 8,
        "gpus_per_node": 4,
        **arm(CROSS, "upper"),
        **DECLARED,
        **PER_ROUND,
        **DEDUPLICATED,
    }
    latency_ps, _, timing = run(tmp_path, "diagnostic", **selected)
    with HtsimPersistentStepSink(
        config(tmp_path / "persistent", **selected), max_workers=2
    ) as sink:
        sink.prepare([step()])
        assert sink(step()).step_latency_ps == latency_ps
        assert sink.collective_timing_outcomes[0].to_locality_record() == (
            timing.to_locality_record()
        )


@pytest.mark.parametrize(
    ("tp", "tokens", "name", "message"),
    [
        (4, 8, "lower", "upper arm has no anchor.*participant count 4"),
        (4, 8, "upper", "upper arm has no anchor.*participant count 4"),
        (2, 129, "lower", "lower arm has no anchor.*endpoint_bytes"),
        (2, 129, "upper", "lower arm has no anchor.*endpoint_bytes"),
    ],
)
def test_the_sink_refuses_a_step_that_one_arm_does_not_anchor(
    tmp_path, network, tp, tokens, name, message
):
    sink = HtsimStepSink(config(tmp_path, tp=tp, **arm(MEASURED, name), **DECLARED))
    with pytest.raises(ValueError, match=message):
        sink(step(tokens))
    assert not network and not list(tmp_path.iterdir()) and not sink.outcomes


def test_both_arms_of_the_measured_envelope_run_the_largest_shared_step(tmp_path, network):
    off_ps, _, _ = run(tmp_path, "off", tp=2, tokens=128)
    for name, charged_ps in (("lower", 13_487_792), ("upper", 40_140_799)):
        latency_ps, _, timing = run(
            tmp_path, name, tp=2, tokens=128, **arm(MEASURED, name), **DECLARED
        )
        assert latency_ps == off_ps + 2 * charged_ps
        assert timing.arm == name and timing.envelope_id == MEASURED.envelope_id


# The outcome checks its own booking


def outcome(rounds=None, *, network_ps=28_000_000, booked_ps=None, **options):
    artifact = CollectiveArtifactTiming(
        artifact_id="ring",
        operation_ids=("ring",),
        collective_operation_id="ring",
        participant_count=8,
        critical_endpoint_bytes=1,
        local_service_ps=0,
        fabric_transport_ps=network_ps,
        collective_base_latency_ps=21_487_789 if booked_ps is None else booked_ps,
        composed_service_ps=network_ps + (21_487_789 if booked_ps is None else booked_ps),
    )
    deducted = PROVISIONAL.with_propagation_deduplication()
    return StepCollectiveTimingOutcome(
        step_index=0,
        profile_id=deducted.profile_id,
        bandwidth_bytes_per_second=1,
        participant_latency_ps=deducted.participant_latency_ps,
        propagation_reference_ps=deducted.propagation_reference_ps,
        artifacts=(artifact,),
        deduplicated_transport_ps=deducted.source_transport_ps,
        rounds_by_collective=rounds,
        **options,
    )


def test_the_outcome_checks_the_rounds_and_the_deduction():
    assert outcome({"ring": 14}).fabric_rounds == {"ring": 14}
    assert outcome(booked_ps=47_487_789).fabric_rounds is None
    for rounds, message in (
        ({"ring": 13}, "exactly one base latency"),
        (None, "exactly one base latency"),
        ({"other": 14}, "must name every executed collective"),
        ({}, "must name every executed collective"),
        ({"ring": 0}, "disagrees with its executed artifacts"),
        ({"ring": 14.0}, "disagrees with its executed artifacts"),
    ):
        with pytest.raises(ValueError, match=message):
            outcome(rounds)
    with pytest.raises(ValueError, match="disagrees with its executed artifacts"):
        outcome({"ring": 14}, network_ps=0)
    with pytest.raises(ValueError, match="rate_authority must be one of"):
        outcome({"ring": 14}, rate_authority="arm")


def test_the_reported_rounds_are_a_copy():
    timing = outcome({"ring": 14})
    timing.fabric_rounds["ring"] = 1
    assert timing.fabric_rounds == {"ring": 14}


def test_the_floor_profile_has_no_transport_to_deduct():
    deducted = COLLECTIVE_FIXED_COST_FLOOR_PROFILE.with_propagation_deduplication()
    assert deducted.effective_surcharge_ps(8, fabric_rounds=14) == 0
    assert deducted.realized_fixed_cost_ps(8, fabric_rounds=14) == 28_000_000
