"""The coverage of measured service: what it answers, what it refuses, and the planner with it."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from itertools import product

import pytest

from simllm.calibration.batch_service_surface import BatchServicePoint
from simllm.calibration.canonical import canonical_sha256
from simllm.calibration.external_pass_parts import PartRow, PassPart
from simllm.deploy import (
    HBM_CAPACITY_EXCEEDED,
    SERVICE_NOT_COVERED,
    BudgetSpec,
    DeploymentCandidate,
    EnvelopeSpec,
    EstimatorInputs,
    FabricSpec,
    ModelRef,
    ModelWork,
    PoolSpec,
    ScanInputs,
    ServiceCoverage,
    ServiceNotCovered,
    SlaSpec,
    WorkloadPoint,
    estimate_covered_decode_step,
    estimate_covered_prefill_request,
    estimate_decode_step,
    estimate_prefill_request,
    scan,
    scan_covered,
    whole_node_partition,
)
from simllm.deploy.estimator import EvidenceClass, SimDerivedTerms, TermEstimate
from simllm.deploy.planning_extensions import (
    CollectiveProfilePricingConfig,
    DeclaredBytePartition,
    estimate_decode_step_with_collective_profile,
)
from simllm.traffic import B200_NCCL_2_27_LOCAL_PROFILE

MODEL = "a" * 64
STEPS = (1, 2, 4, 8, 16)
HELD_OUT = (2, 8)


def _key(*what: object) -> str:
    return canonical_sha256(list(what))


def _part(name, axes, steps, service, held_out=None) -> PassPart:
    return PassPart(
        name,
        axes,
        tuple(
            PartRow(place, service(*place), _key(name, *place)) for place in product(*steps)
        ),
        tuple(held_out or (HELD_OUT,) * len(axes)),
    )


def _coverage(*parts: PassPart, **changes) -> ServiceCoverage:
    return ServiceCoverage(
        **{
            "phase": "decode",
            "parallelism": "expert",
            "inventory_sha256": MODEL,
            "device": "h200",
            "evidence": EvidenceClass.MEASURED,
            "source": "a test",
            "parts": parts,
        }
        | changes
    )


def _whole(service=lambda width, batch, length: 2300, **changes) -> ServiceCoverage:
    """One part that depends on everything: a table of whole passes."""

    axes = ("width", "batch", "length")
    return _coverage(_part("pass", axes, (STEPS,) * 3, service), **changes)


def _with_row(coverage: ServiceCoverage, name: str, place, duration_ps: int) -> ServiceCoverage:
    return replace(
        coverage,
        parts=tuple(
            replace(
                part,
                rows=tuple(
                    replace(row, duration_ps=duration_ps) if row.place == place else row
                    for row in part.rows
                ),
            )
            if part.name == name
            else part
            for part in coverage.parts
        ),
    )


def _attention(batch: int, length: int) -> int:
    return 10**9 * batch * length


def _experts(width: int, group_tokens: int) -> int:
    return 7 * 10**9 * group_tokens * 16 // width


def _tokens(tokens: int) -> int:
    return 3 * 10**9 * tokens


def _parts(phase: str = "decode", *, expert: bool = True) -> tuple[PassPart, ...]:
    """Parts that are power laws, so that a straight line between logarithms is exact."""

    tokens = STEPS if phase == "decode" else (1, 2, 4, 8, 16, 32, 64, 128, 256)
    group = sorted({width * step for width in STEPS for step in tokens})
    held_out = tuple(step for step in group if step.bit_length() % 2 == 0)
    return (
        _part("attention", ("batch", "length"), (STEPS, STEPS), _attention),
        _part(
            "experts", ("width", "group_tokens"), (STEPS, group), _experts, (HELD_OUT, held_out)
        )
        if expert
        else _part("experts", ("width",), (STEPS,), lambda width: 10**9 * width),
        _part("tokens", ("tokens",), (tokens,), _tokens, (held_out,)),
    )


# What a coverage answers


def test_a_measured_pass_is_the_sum_of_its_rows() -> None:
    coverage = _coverage(*_parts())
    found = coverage.service(4, 2, 8)
    assert found.duration_ps == _attention(2, 8) + _experts(4, 8) + _tokens(2)
    assert found.measured
    assert found.largest_held_out_error == 0
    assert found.entry_keys_sha256 == (
        _key("attention", 2, 8), _key("experts", 4, 8), _key("tokens", 2)
    )
    assert coverage.measured_ps(4, 2, 8) == found.duration_ps
    assert coverage.measured_ps(4, 3, 8) is None


def test_a_measured_duration_does_not_pass_through_a_logarithm() -> None:
    coverage = _with_row(_whole(), "pass", (4, 4, 4), 10**17 + 1)
    assert coverage.service(4, 4, 4).duration_ps == 10**17 + 1
    assert coverage.part_ps("pass", (4, 4, 4)) == 10**17 + 1


def test_an_interpolated_pass_names_the_rows_around_it() -> None:
    found = _coverage(*_parts()).service(4, 2, 3)
    assert not found.measured
    assert found.entry_keys_sha256 == (
        _key("attention", 2, 2), _key("attention", 2, 4), _key("experts", 4, 8), _key("tokens", 2)
    )


@pytest.mark.parametrize("cell", [(3, 3, 3), (6, 4, 11), (16, 5, 1), (1, 16, 7), (12, 12, 12)])
def test_a_straight_line_between_logarithms_meets_a_power_law(cell) -> None:
    _, batch, length = cell
    found = _coverage(*_parts()).service(*cell)
    assert not found.measured
    assert found.duration_ps == pytest.approx(
        _attention(batch, length) + 7 * 10**9 * batch * 16 + _tokens(batch), rel=1e-12
    )
    assert found.largest_held_out_error < Fraction(1, 10**9)


def test_the_parts_see_tokens_of_a_gpu_and_of_the_group() -> None:
    decode = _coverage(*_parts())
    assert decode.places(8, 4, 16) == {
        "attention": (4, 16), "experts": (8, 32), "tokens": (4,)
    }
    prefill = _coverage(*_parts("prefill"), phase="prefill")
    assert prefill.places(8, 4, 16) == {
        "attention": (4, 16), "experts": (8, 512), "tokens": (64,)
    }
    shared = _coverage(*_parts("prefill"), phase="prefill", parallelism="tensor")
    assert shared.places(8, 4, 16)["experts"] == (8, 64)


def test_only_the_known_rows_predict() -> None:
    coverage = _whole(lambda width, batch, length: 1000 * width * batch * length)
    wrong = _with_row(coverage, "pass", (4, 4, 4), 1)
    assert wrong.interpolated_ps(2, 4, 4, known_only=True) < 1000
    assert wrong.interpolated_ps(2, 4, 4) == 32_000
    wrong = _with_row(coverage, "pass", (2, 2, 2), 1)
    assert wrong.interpolated_ps(2, 2, 2, known_only=True) == 8000
    assert wrong.held_out_error(2, 2, 2) == 7999
    assert wrong.part_ps("pass", (2, 2, 2)) == 1
    assert wrong.part_ps("pass", (2, 2, 2), known_only=True) == 8000


def test_every_corner_has_to_be_met_within_the_tolerance() -> None:
    coverage = _with_row(_whole(), "pass", (2, 4, 4), 2000)
    # 2300 was predicted: 15 percent of 2000 too much, and that is allowed
    assert coverage.service(3, 3, 3).largest_held_out_error == Fraction(3, 20)
    refused = _with_row(_whole(), "pass", (2, 4, 4), 1999)
    with pytest.raises(ServiceNotCovered, match="width 2, batch 4, length 4 by 15.1%"):
        refused.service(3, 3, 3)
    refused = _with_row(_whole(), "pass", (2, 4, 4), 2706)
    with pytest.raises(ServiceNotCovered, match="15% are allowed"):
        refused.service(3, 3, 3)
    assert _with_row(_whole(), "pass", (2, 4, 4), 2705).service(3, 3, 3)
    # the other side of the row, a box that does not touch it, and the row itself
    for cell in ((3, 5, 3), (1, 4, 4), (2, 4, 4)):
        if cell == (1, 4, 4) or cell == (2, 4, 4):
            assert refused.service(*cell).measured
        else:
            with pytest.raises(ServiceNotCovered):
                refused.service(*cell)
    assert refused.service(6, 6, 6)
    assert refused.service(3, 4, 1)
    assert replace(refused, tolerance_percent=16).service(3, 3, 3)


def _with_missed_passes(number: int, **changes) -> ServiceCoverage:
    """A table whose known rows miss this many of its 98 held-out passes, all at 16 GPUs."""

    coverage = _whole(**changes)
    places = [place for place in product((16,), STEPS, STEPS) if set(place) & set(HELD_OUT)]
    for place in places[:number]:
        coverage = _with_row(coverage, "pass", place, 4600)
    return coverage


def test_a_table_that_scatters_is_not_interpolated_anywhere() -> None:
    assert _whole().held_out_passes == (98, 98)
    # 94 of 98 are 95.9 percent, and a box without a missed pass is answered
    enough = _with_missed_passes(4)
    assert enough.held_out_passes == (94, 98)
    assert enough.service(3, 3, 3).duration_ps == 2300
    # 93 of 98 are 94.9 percent
    scattered = _with_missed_passes(5)
    assert scattered.held_out_passes == (93, 98)
    with pytest.raises(ServiceNotCovered, match="93 of 98 held-out passes within 15%, and 95%"):
        scattered.service(3, 3, 3)
    assert scattered.service(4, 4, 4).measured
    assert scattered.service(16, 1, 2).duration_ps == 4600
    # the share is exact: 93 of 98 are more than 94 percent
    assert replace(scattered, least_share_percent=94).service(3, 3, 3)
    assert replace(scattered, least_share_percent=0).service(3, 3, 3)
    assert replace(enough, least_share_percent=100).service(4, 4, 4)
    with pytest.raises(ServiceNotCovered, match="and 100% of them are needed"):
        replace(enough, least_share_percent=100).service(3, 3, 3)


def test_the_share_and_the_tolerance_are_enough_when_just_reached() -> None:
    part = _part(
        "pass", ("width", "batch", "length"), (STEPS,) * 3, lambda *_: 2300, ((), (), HELD_OUT)
    )
    coverage = _coverage(part, least_share_percent=94)
    for place in ((16, 16, 2), (16, 16, 8), (16, 8, 8)):
        coverage = _with_row(coverage, "pass", place, 4600)
    assert coverage.held_out_passes == (47, 50)
    assert coverage.service(4, 4, 3)
    with pytest.raises(ServiceNotCovered, match="47 of 50 held-out passes"):
        replace(coverage, least_share_percent=95).service(4, 4, 3)
    # 2300 was predicted, and that is 15 percent more than 2000
    assert _with_row(_whole(), "pass", (2, 4, 4), 2000).held_out_passes == (98, 98)
    assert _with_row(_whole(), "pass", (2, 4, 4), 1999).held_out_passes == (97, 98)


def test_passes_that_the_known_rows_do_not_reach_do_not_count() -> None:
    part = _whole().parts[0]
    last = _coverage(replace(part, held_out=((2, 16), (2, 8), (2, 8))))
    # of 125 passes, 25 have 16 GPUs, beyond the last known step, and 3 * 3 * 3 are known
    assert last.held_out_passes == (73, 73)


def test_nothing_is_answered_where_nothing_was_held_out() -> None:
    axes = ("width", "batch", "length")
    part = _part("pass", axes, (STEPS,) * 3, lambda *_: 2300, ((2, 8), (2, 8), (8,)))
    coverage = _coverage(part)
    with pytest.raises(ServiceNotCovered, match="pass, length 3: neither 2 nor 4 was held out"):
        coverage.service(1, 1, 3)
    assert coverage.service(1, 1, 5)
    assert coverage.service(1, 1, 4).measured
    untested = _coverage(replace(part, held_out=()))
    assert untested.service(4, 4, 4).measured
    with pytest.raises(ServiceNotCovered, match="width 3: neither 2 nor 4"):
        untested.service(3, 4, 4)


@pytest.mark.parametrize(
    ("index", "where"),
    [(0, "attention, batch 3: neither 2"), (1, "experts, width 3: neither 2"),
     (2, "tokens, tokens 3: neither 2")],
)
def test_every_part_has_to_be_tested_where_it_is_interpolated(index, where) -> None:
    parts = list(_parts())
    assert _coverage(*parts).service(3, 3, 4)
    # the other parts still have held-out rows at these steps, but this one predicts nothing
    parts[index] = replace(parts[index], held_out=())
    coverage = _coverage(*parts)
    with pytest.raises(ServiceNotCovered, match=where):
        coverage.service(3, 3, 4)
    # a part that has a row of its own for the pass is not interpolated
    assert coverage.service(*((4, 4, 3) if index else (3, 4, 4)))


def test_outside_the_steps_and_without_a_neighbour_there_is_no_answer() -> None:
    coverage = _whole()
    for cell in ((17, 1, 1), (1, 32, 1), (1, 1, 17)):
        with pytest.raises(ServiceNotCovered, match="is outside the measured steps 1 to 16"):
            coverage.service(*cell)
    part = coverage.parts[0]
    missing = _coverage(
        replace(part, rows=tuple(row for row in part.rows if row.place != (8, 8, 8)))
    )
    with pytest.raises(ServiceNotCovered, match="width 8, batch 8, length 8 was not measured"):
        missing.service(8, 8, 8)
    with pytest.raises(ServiceNotCovered, match="width 8, batch 8, length 8 was not measured"):
        missing.service(6, 6, 6)
    assert missing.service(3, 3, 3)
    # 16 held out: no known row lies beyond it, so nothing predicts it
    last = _coverage(replace(part, held_out=((2, 16), (2, 8), (2, 8))))
    with pytest.raises(ServiceNotCovered, match="or the known rows do not reach it"):
        last.service(12, 4, 4)
    assert last.service(16, 4, 4).measured


def test_a_part_without_rows_around_it_gives_no_answer() -> None:
    attention, experts, tokens = _parts()
    thin = replace(
        experts, rows=tuple(row for row in experts.rows if row.place != (4, 8))
    )
    coverage = _coverage(attention, thin, tokens)
    # every corner of the box has its rows, but 9 tokens in the group of 3 need those of 4
    assert all(
        coverage.measured_ps(*corner) for corner in product((2, 4), (1, 4), (1, 2))
    )
    assert coverage.service(3, 1, 1)
    with pytest.raises(ServiceNotCovered, match="has no rows around it"):
        _coverage(
            attention,
            replace(thin, rows=tuple(row for row in thin.rows if row.place != (2, 4))),
            tokens,
        ).service(3, 1, 1)


def test_a_step_counts_if_every_part_was_measured_there() -> None:
    attention, experts, tokens = _parts()
    last = _part("last token", ("batch",), ((1, 2, 4, 8, 16, 32),), _tokens)
    coverage = _coverage(attention, experts, tokens, last)
    assert coverage.steps("batch") == STEPS
    with pytest.raises(ServiceNotCovered, match="batch 20 is outside the measured steps 1 to 16"):
        coverage.service(4, 20, 4)
    with pytest.raises(ValueError, match="expected one of"):
        coverage.steps("tokens")


@pytest.mark.parametrize("cell", [(0, 1, 1), (1, -1, 1), (1, 1, 1.5), (True, 1, 1)])
def test_a_pass_has_positive_integers(cell) -> None:
    with pytest.raises((TypeError, ValueError)) as refusal:
        _whole().service(*cell)
    assert not isinstance(refusal.value, ServiceNotCovered)


def test_a_term_says_where_its_duration_comes_from() -> None:
    coverage = _with_row(_whole(), "pass", (2, 4, 4), 2000)
    term = coverage.term(3, 3, 3)
    assert term.evidence is EvidenceClass.MEASURED
    assert term.duration_ps == coverage.service(3, 3, 3).duration_ps
    assert term.source.startswith("a test; service-coverage-sha256:" + coverage.sha256)
    assert "decode of width 3, batch 3, length 3" in term.source
    assert "interpolated between passes that the known rows meet within 15.0%" in term.source
    keys = canonical_sha256(list(coverage.service(3, 3, 3).entry_keys_sha256))
    assert term.source.endswith("entry-keys-sha256:" + keys)
    assert "; measured; " in coverage.term(4, 4, 4).source
    assert coverage.term(4, 4, 4).source != coverage.term(4, 4, 8).source


# The file


def test_a_coverage_survives_its_json_form() -> None:
    coverage = _coverage(*_parts())
    form = json.loads(json.dumps(coverage.to_json()))
    again = ServiceCoverage.from_json(form)
    assert again == coverage
    assert again.sha256 == coverage.sha256 == form["coverage_sha256"]
    assert again.service(3, 3, 3) == coverage.service(3, 3, 3)
    assert hash(again) == hash(coverage)


def test_a_coverage_without_the_condition_on_all_passes_has_no_number_for_it() -> None:
    coverage = _coverage(*_parts())
    assert coverage.to_json()["least_share_percent"] == 95
    without = replace(coverage, least_share_percent=0)
    form = without.to_json()
    assert "least_share_percent" not in form
    assert ServiceCoverage.from_json(form) == without != coverage
    assert form["coverage_sha256"] == without.sha256 != coverage.sha256


def _signed(form: dict) -> dict:
    content = {name: value for name, value in form.items() if name != "coverage_sha256"}
    return {**content, "coverage_sha256": canonical_sha256(content)}


def test_a_changed_file_is_refused() -> None:
    form = json.loads(json.dumps(_coverage(*_parts()).to_json()))
    form["parts"][0]["rows"][0][1] += 1
    with pytest.raises(ValueError, match="the content has another digest"):
        ServiceCoverage.from_json(form)
    assert ServiceCoverage.from_json(_signed(form))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda form: form.update(schema="another"), "coverage.schema"),
        (lambda form: form.update(extra=1), "extra"),
        (lambda form: form.pop("tolerance_percent"), "tolerance_percent"),
        (lambda form: form.update(phase="both"), "coverage.phase"),
        (lambda form: form.update(parallelism="pipeline"), "coverage.parallelism"),
        (lambda form: form.update(inventory_sha256="A" * 64), "coverage.inventory_sha256"),
        (lambda form: form.update(device=" "), "coverage.device"),
        (lambda form: form.update(source=""), "coverage.source"),
        (lambda form: form.update(evidence="DECLARED"), "coverage.evidence"),
        (lambda form: form.update(tolerance_percent=0), "coverage.tolerance_percent"),
        (lambda form: form.update(tolerance_percent=101), "coverage.tolerance_percent"),
        (lambda form: form.update(least_share_percent=-1), "coverage.least_share_percent"),
        (lambda form: form.update(least_share_percent=101), "coverage.least_share_percent"),
        (lambda form: form.update(least_share_percent=True), "coverage.least_share_percent"),
        (lambda form: form.update(parts=[]), "expected parts with different names"),
        (lambda form: form.update(parts=form["parts"][:1] * 2), "different names"),
        (lambda form: form.update(parts=form["parts"][1:]), "no part depends on the batch"),
        (lambda form: form["parts"][0].update(axes=["batch", "batch"]), "different axes"),
        (lambda form: form["parts"][0].update(axes=["batch", "depth"]), "unknown axes"),
        (lambda form: form["parts"][0].update(held_out=[[2]]), "held_out"),
        (lambda form: form["parts"][0].update(held_out=[[2], [0]]), "held_out"),
        (lambda form: form["parts"][0].update(rows=[]), "rows at different places"),
        (lambda form: form["parts"][0]["rows"].append(form["parts"][0]["rows"][0]), "different"),
        (lambda form: form["parts"][0]["rows"][0].pop(), "a place, a duration and an entry key"),
        (lambda form: form["parts"][0]["rows"][0][0].pop(), "does not have 2 axes"),
        (lambda form: form["parts"][0]["rows"][0][0].__setitem__(0, 0), "place"),
        (lambda form: form["parts"][0]["rows"][0].__setitem__(1, 0), "duration_ps"),
        (lambda form: form["parts"][0]["rows"][0].__setitem__(1, True), "duration_ps"),
        (lambda form: form["parts"][0]["rows"][0].__setitem__(2, "x"), "entry_key_sha256"),
    ],
)
def test_a_file_with_a_right_digest_and_wrong_content_is_refused(change, message) -> None:
    form = json.loads(json.dumps(_coverage(*_parts()).to_json()))
    change(form)
    with pytest.raises((TypeError, ValueError), match=message):
        ServiceCoverage.from_json(_signed(form))


def test_every_axis_needs_a_step_that_all_its_parts_have() -> None:
    attention, experts, tokens = _parts()
    other = _part("last token", ("batch",), ((3, 5),), _tokens)
    with pytest.raises(ValueError, match="no batch was measured for all parts"):
        _coverage(attention, experts, tokens, other)


# The planner


def _candidate(
    width: int = 8, *, role: str = "decode", expert: bool = True, context: int = 4, **changes
) -> DeploymentCandidate:
    return DeploymentCandidate(
        **{
            "candidate_id": f"{role}-{width}",
            "model": ModelRef("synthetic", "synthetic/model", MODEL),
            "pools": tuple(
                PoolSpec(
                    role=one,
                    engines=1,
                    gpus_per_engine=width,
                    tensor_parallel=1 if expert else width,
                    pipeline_parallel=1,
                    expert_parallel=width if expert else 1,
                    data_parallel=width if expert else 1,
                    device="h200",
                )
                for one in (("decode",) if role == "decode" else ("prefill", "decode"))
            ),
            "fabric": FabricSpec(400_000_000_000, 900_000_000_000),
            "workload": WorkloadPoint(None, context, 16, context),
            "sla": SlaSpec(None, None),
            "budget": BudgetSpec(None, None),
        }
        | changes
    )


def _inputs(*, exchanged: int = 1_000_000, **more) -> EstimatorInputs:
    return EstimatorInputs(
        model_work=ModelWork("decode", 10**9, 10**9, 10**6, exchanged, MODEL, "a test"),
        envelopes={"h200": EnvelopeSpec("h200", 10**15, 10**12, 1.0, "a test")},
        **more,
    )


def _step(width: int, batch: int, length: int) -> int:
    return _coverage(*_parts()).service(width, batch, length).duration_ps


def test_a_covered_step_has_the_measured_kernel_and_the_landed_network() -> None:
    coverage, inputs = _coverage(*_parts()), _inputs(exchanged=4 * 10**9)
    found = estimate_covered_decode_step(_candidate(), 3, inputs, coverage)
    landed = estimate_decode_step(_candidate(), 3, inputs)
    assert found.kernel_floor == coverage.term(8, 3, 4)
    assert landed.kernel_floor.evidence is EvidenceClass.ROOFLINE
    assert found.intra_floor.duration_ps == landed.intra_floor.duration_ps == 13_333_333_333
    assert found.fabric_floor.duration_ps == landed.fabric_floor.duration_ps == 0
    assert found.analytical_step_ps == found.step_ps == _step(8, 3, 4) > landed.step_ps
    assert [term.name for term in found.stamp.terms] == [
        term.name for term in landed.stamp.terms
    ]
    assert found.stamp.terms[0].estimate == found.kernel_floor


def test_the_slowest_of_kernel_and_network_is_the_step() -> None:
    coverage = _coverage(*_parts())
    slow = _inputs(
        exchanged=10**12, sim_derived=SimDerivedTerms(5_000, 7_000, "a-record.json", "c" * 64)
    )
    found = estimate_covered_decode_step(_candidate(16), 2, slow, coverage)
    # two nodes: half of the bytes stay, and the other half is one flow of the port
    assert found.fabric_floor.duration_ps == 10**12 * 8 * 10**12 // 400_000_000_000
    assert found.intra_floor.duration_ps == 10**12 * 10**12 // 900_000_000_000
    assert found.analytical_step_ps == found.fabric_floor.duration_ps
    assert found.step_ps == found.fabric_floor.duration_ps + 5_000
    assert found.kernel_floor.duration_ps == _step(16, 2, 4)
    # one node: all bytes stay
    found = estimate_covered_decode_step(_candidate(8), 2, slow, coverage)
    assert found.intra_floor.duration_ps == 2 * 10**12 * 10**12 // 900_000_000_000
    assert found.step_ps == found.intra_floor.duration_ps + 7_000


def test_a_collective_profile_prices_the_network_as_before() -> None:
    coverage, inputs = _coverage(*_parts()), _inputs(exchanged=128_000)
    profile = CollectiveProfilePricingConfig(
        enabled=True, profile=B200_NCCL_2_27_LOCAL_PROFILE, collectives_per_step=128
    )
    found = estimate_covered_decode_step(_candidate(), 3, inputs, coverage, profile)
    landed = estimate_decode_step_with_collective_profile(_candidate(), 3, inputs, profile)
    assert found.intra_floor == landed.intra_floor
    assert found.intra_floor != estimate_covered_decode_step(
        _candidate(), 3, inputs, coverage
    ).intra_floor
    assert found.kernel_floor == coverage.term(8, 3, 4)
    with pytest.raises(ServiceNotCovered):
        coverage.service(8, 17, 4)
    assert estimate_covered_decode_step(
        _candidate(), 17, inputs, coverage, profile
    ) == estimate_decode_step_with_collective_profile(_candidate(), 17, inputs, profile)


@pytest.mark.parametrize("width", [8, 16, 72])
def test_whole_nodes_have_the_partition_of_the_landed_shapes(width) -> None:
    inputs = _inputs(exchanged=9 * 10**8)
    candidate = _candidate(width)
    landed = estimate_decode_step(candidate, 7, inputs)
    declared = estimate_decode_step_with_collective_profile(
        candidate, 7, inputs, declared_byte_partitions={width: whole_node_partition(width)}
    )
    assert declared.fabric_floor.duration_ps == landed.fabric_floor.duration_ps
    assert declared.intra_floor.duration_ps == landed.intra_floor.duration_ps
    assert declared.step_ps == landed.step_ps


def test_a_partition_for_whole_nodes_only() -> None:
    assert [whole_node_partition(width) for width in (12, 20, 100)] == [None] * 3
    found = {width: whole_node_partition(width) for width in (1, 2, 4, 8, 32, 128)}
    assert {width: (one.denominator, one.fan_in) for width, one in found.items()} == {
        1: (1, 0), 2: (1, 0), 4: (1, 0), 8: (1, 0), 32: (4, 3), 128: (16, 15)
    }
    assert whole_node_partition(4, gpus_per_node=2).fan_in == 1


def test_a_width_without_whole_nodes_needs_the_callers_partition() -> None:
    coverage, inputs = _coverage(*_parts()), _inputs()
    with pytest.raises(ValueError, match="no byte-partition source for width 12"):
        estimate_covered_decode_step(_candidate(12), 4, inputs, coverage)
    partition = {12: DeclaredBytePartition(2, 1, "a caller")}
    found = estimate_covered_decode_step(
        _candidate(12), 4, inputs, coverage, declared_byte_partitions=partition
    )
    assert found.kernel_floor.duration_ps == _step(12, 4, 4)
    assert found.fabric_floor.source.endswith("a caller")
    # a declared partition also wins over the one of whole nodes
    found = estimate_covered_decode_step(
        _candidate(16), 4, inputs, coverage,
        declared_byte_partitions={16: DeclaredBytePartition(4, 3, "a caller")},
    )
    assert found.fabric_floor.source.endswith("a caller")


def test_without_a_coverage_the_landed_step_answers() -> None:
    inputs = _inputs()
    assert estimate_covered_decode_step(_candidate(), 3, inputs) == estimate_decode_step(
        _candidate(), 3, inputs
    )
    with pytest.raises(ValueError, match="DEPLOY-4 owns coverage beyond 8, 16 and 72"):
        estimate_covered_decode_step(_candidate(4), 3, inputs)


def test_a_declared_surface_is_used_as_declared() -> None:
    surface = tuple(
        BatchServicePoint(batch, batch * 10**9, 0.0, _key(batch), "MEASURED-EXTERNAL")
        for batch in (1, 8)
    )
    inputs = _inputs(surfaces=surface, surface_evidence=EvidenceClass.MEASURED_EXTERNAL)
    coverage = _coverage(*_parts())
    for batch in (1, 3, 8):
        found = estimate_covered_decode_step(_candidate(), batch, inputs, coverage)
        assert found == estimate_decode_step(_candidate(), batch, inputs)
        assert found.kernel_floor.duration_ps != _step(8, batch, 4)


def test_outside_the_coverage_the_landed_step_answers_or_refuses() -> None:
    coverage, inputs = _coverage(*_parts()), _inputs()
    found = estimate_covered_decode_step(_candidate(), 17, inputs, coverage)
    assert found == estimate_decode_step(_candidate(), 17, inputs)
    assert found.kernel_floor.evidence is EvidenceClass.ROOFLINE
    with pytest.raises(ValueError, match="DEPLOY-4 owns coverage") as refusal:
        estimate_covered_decode_step(_candidate(4), 17, inputs, coverage)
    assert isinstance(refusal.value.__context__, ServiceNotCovered)
    assert "batch 17 is outside" in str(refusal.value.__context__)


def test_a_coverage_has_to_be_about_the_candidate() -> None:
    coverage, inputs = _coverage(*_parts()), _inputs()
    for changes, message in (
        ({"inventory_sha256": "b" * 64}, "does not match candidate.model"),
        ({"device": "h100"}, "measured on 'h100', the pool has 'h200'"),
        ({"parallelism": "tensor"}, "'tensor' needs"),
        ({"phase": "prefill"}, "'prefill' does not price a decode pool"),
    ):
        with pytest.raises(ValueError, match=message) as refusal:
            estimate_covered_decode_step(_candidate(), 4, inputs, replace(coverage, **changes))
        assert not isinstance(refusal.value, ServiceNotCovered)
    with pytest.raises(ValueError, match="'expert' needs"):
        estimate_covered_decode_step(_candidate(expert=False), 4, inputs, coverage)
    with pytest.raises(TypeError, match="expected ServiceCoverage or None"):
        estimate_covered_decode_step(_candidate(), 4, inputs, coverage.to_json())
    with pytest.raises(TypeError, match="expected EstimatorInputs"):
        estimate_covered_decode_step(_candidate(), 4, None, coverage)


def test_the_gpus_of_a_tensor_group_share_its_requests() -> None:
    shared = _coverage(*_parts(expert=False), parallelism="tensor")
    candidate = _candidate(2, expert=False)
    found = estimate_covered_decode_step(candidate, 4, _inputs(), shared)
    assert found.kernel_floor.duration_ps == shared.service(2, 8, 4).duration_ps


def _prefill_inputs(**more) -> EstimatorInputs:
    return _inputs(handoff_ps=11, handoff_source="a test", **more)


def test_a_prefill_request_takes_its_measured_pass() -> None:
    coverage = _coverage(*_parts("prefill"), phase="prefill")
    candidate = _candidate(4, role="prefill", context=6)
    found = estimate_covered_prefill_request(candidate, _prefill_inputs(), coverage)
    service = coverage.term(4, 1, 6)
    assert found == estimate_prefill_request(
        candidate, _prefill_inputs(prefill_service=service)
    )
    assert found.request_ps == service.duration_ps + 11
    three = estimate_covered_prefill_request(
        candidate, _prefill_inputs(), coverage, prompts_per_pass=3
    )
    assert three.step_ps == coverage.service(4, 3, 6).duration_ps > found.step_ps


def test_decode_follows_the_context_and_prefill_the_prompt() -> None:
    workload = WorkloadPoint(None, 2, 16, 8)
    found = estimate_covered_decode_step(
        _candidate(workload=workload), 4, _inputs(), _coverage(*_parts())
    )
    assert found.kernel_floor.duration_ps == _step(8, 4, 8)
    coverage = _coverage(*_parts("prefill"), phase="prefill")
    found = estimate_covered_prefill_request(
        _candidate(4, role="prefill", workload=workload), _prefill_inputs(), coverage
    )
    assert found.step_ps == coverage.service(4, 1, 2).duration_ps


def test_a_declared_prefill_service_is_used_as_declared() -> None:
    coverage = _coverage(*_parts("prefill"), phase="prefill")
    declared = TermEstimate(7, EvidenceClass.DECLARED, "a caller")
    inputs = _prefill_inputs(prefill_service=declared)
    candidate = _candidate(4, role="prefill")
    found = estimate_covered_prefill_request(candidate, inputs, coverage)
    assert found == estimate_prefill_request(candidate, inputs)
    assert found.step_ps == 7


def test_prefill_without_a_service_is_refused_as_before() -> None:
    coverage = _coverage(*_parts("prefill"), phase="prefill")
    short = _candidate(4, role="prefill", context=17)
    with pytest.raises(ValueError, match="DEPLOY-5 owns measured prefill"):
        estimate_covered_prefill_request(short, _prefill_inputs())
    with pytest.raises(ValueError, match="DEPLOY-5 owns measured prefill") as refusal:
        estimate_covered_prefill_request(short, _prefill_inputs(), coverage)
    assert "length 17 is outside" in str(refusal.value.__context__)
    with pytest.raises(ValueError, match="'decode' does not price a prefill pool"):
        estimate_covered_prefill_request(short, _prefill_inputs(), _coverage(*_parts()))
    with pytest.raises(TypeError, match="expected EstimatorInputs"):
        estimate_covered_prefill_request(short, None, coverage)


# The scan


def _scan_inputs(static_bytes: int = 10**9, **more) -> ScanInputs:
    return ScanInputs(
        estimator_inputs=_inputs(**more),
        static_rank_bytes_per_pool={"decode": static_bytes},
        device_hbm_capacity_bytes={"h200": 141 * 10**9},
    )


def test_a_scan_has_measured_points_and_names_the_others() -> None:
    coverage = _coverage(*_parts())
    candidates = [_candidate(8), _candidate(16), _candidate(72)]
    found = scan_covered(candidates, (1, 3, 17), _scan_inputs(), coverage)
    eight, sixteen, wide = found.record.candidates
    assert [point.batch_per_gpu for point in eight.points] == [1, 3]
    assert [point.step_ps for point in sixteen.points] == [_step(16, 1, 4), _step(16, 3, 4)]
    assert eight.points[1].x_tokens_per_second_per_request == Fraction(10**12, _step(8, 3, 4))
    assert eight.points[1].y_tokens_per_second_per_gpu == Fraction(3 * 10**12, _step(8, 3, 4))
    assert all(
        point.stamp.terms[0].estimate.evidence is EvidenceClass.MEASURED
        for one in (eight, sixteen)
        for point in one.points
    )
    # the landed estimator would have priced all three from the data sheet
    assert not wide.accepted
    assert wide.rejection_reasons == (SERVICE_NOT_COVERED,)
    assert [(one.configuration_id, one.batch_per_gpu) for one in found.refused] == [
        ("decode-8", 17), ("decode-16", 17), ("decode-72", 1), ("decode-72", 3), ("decode-72", 17)
    ]
    assert "width 72 is outside" in found.refused[2].reason


def test_a_scan_rejects_what_does_not_fit_before_it_asks_for_a_service() -> None:
    found = scan_covered(
        [_candidate(72)], (1,), _scan_inputs(static_bytes=142 * 10**9), _coverage(*_parts())
    )
    assert found.record.candidates[0].rejection_reasons == (HBM_CAPACITY_EXCEEDED,)
    assert found.refused == ()


def test_a_scan_without_a_coverage_is_the_landed_one() -> None:
    candidates = [_candidate(8), _candidate(16), _candidate(72)]
    found = scan_covered(candidates, (1, 3, 17), _scan_inputs())
    assert found.record == scan(candidates, (1, 3, 17), _scan_inputs())
    assert found.refused == ()


def test_a_scan_uses_a_declared_surface_as_declared() -> None:
    surface = tuple(
        BatchServicePoint(batch, batch * 10**9, 0.0, _key(batch), "MEASURED-EXTERNAL")
        for batch in (20, 40)
    )
    inputs = _scan_inputs(surfaces=surface, surface_evidence=EvidenceClass.MEASURED_EXTERNAL)
    found = scan_covered([_candidate(8)], (20,), inputs, _coverage(*_parts()))
    assert found.record == scan([_candidate(8)], (20,), inputs)
    assert found.refused == ()


def test_a_scan_checks_what_it_is_given() -> None:
    coverage = _coverage(*_parts())
    for candidates, batches in (([], (1,)), ([_candidate()], ())):
        with pytest.raises(ValueError, match="must not be empty"):
            scan_covered(candidates, batches, _scan_inputs(), coverage)
    with pytest.raises(ValueError, match="duplicate candidate ids"):
        scan_covered([_candidate(), _candidate()], (1,), _scan_inputs(), coverage)
    with pytest.raises(TypeError, match="expected ScanInputs"):
        scan_covered([_candidate()], (1,), _inputs(), coverage)
