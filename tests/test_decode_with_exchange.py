"""The decode with its exchange: its rule, where it has no answer, and the planner with it.

Most rows here are the public ones of CORE-72 with a mechanism in the place of all others, as
the frozen rule of the study has them. The rows of H200 are those that its frozen rule predicts.
So these tests do not depend on the measured rows.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from simllm.calibration.external_decode_rows import (
    H100_DECODE_ROWS_SCHEMA,
    H100_DECODE_ROWS_SHA256,
    H200_DECODE_ROWS_SCHEMA,
    H200_DECODE_ROWS_SHA256,
    DecodeRows,
    H100DecodeRows,
    H200DecodeRows,
    default_h100_decode_rows_dir,
    load_h100_decode_rows,
    load_h200_decode_rows,
)
from simllm.deploy import (
    BudgetSpec,
    DeploymentCandidate,
    EnvelopeSpec,
    EstimatorInputs,
    FabricSpec,
    ModelRef,
    ModelWork,
    PoolSpec,
    ScanInputs,
    ServiceNotCovered,
    SlaSpec,
    WorkloadPoint,
    estimate_covered_decode_step,
    estimate_decode_step,
    scan_covered,
)
from simllm.deploy.decode_with_exchange import (
    SPREAD_OF_STATISTICS,
    DecodeWithExchange,
    _busiest,
    _line,
    _overlapped,
)
from simllm.deploy.estimator import EvidenceClass

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MODEL = "a" * 64


def _frozen(path: str):
    """A frozen rule. Neither its folders nor the rule that it builds on stay behind."""

    spec = importlib.util.spec_from_file_location("frozen_rule", EXAMPLES / path)
    module = importlib.util.module_from_spec(spec)
    folders, before = list(sys.path), sys.modules.pop("decode_rule", None)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = folders
        sys.modules.pop("decode_rule", None)
        if before is not None:
            sys.modules["decode_rule"] = before
    return module


RULE = _frozen("decode_exchange_overlap_v1/decode_rule.py")
ROWS = RULE.filled(RULE.known())
TABLE = H100DecodeRows.from_rows(ROWS, source="stand-ins", sha256="0" * 64)
H200_RULE = _frozen("h200_decode_exchange_v1/h200_rule.py")
H200_ROWS = H200_RULE.on_h200(H200_RULE.on_h100())
H200_TABLE = H200DecodeRows.from_rows(H200_ROWS, source="predicted", sha256="1" * 64)


def _decode(two: bool = False, rows: DecodeRows = TABLE, **more) -> DecodeWithExchange:
    return DecodeWithExchange(rows, MODEL, two, **more)


# The rule


@pytest.mark.parametrize("nvlink", [False, True])
@pytest.mark.parametrize("two", [False, True])
def test_the_library_gives_the_frozen_rule(two, nvlink) -> None:
    for spread, width, batch, length in product(
        (0, SPREAD_OF_STATISTICS, 0.119), RULE.GPUS, (2, 4, 6, 16, 50, 64, 100, 256), (1, 300, 2048)
    ):
        if two and batch < 4:
            continue
        found = _decode(two, nvlink=nvlink, spread=spread).pass_us(width, batch, length)
        frozen = RULE.decode_us(
            ROWS, width, batch, two, context=length, spread=spread, nvlink=nvlink
        )
        assert found == pytest.approx(frozen, rel=1e-12)


@pytest.mark.parametrize("two", [False, True])
def test_the_library_gives_the_frozen_rule_of_h200(two) -> None:
    batches = (4, 50, 256, 258, 300, 384, 512) if two else (2, 3, 50, 255, 256)
    for nvlink, spread, width, batch, length in product(
        (False, True), (0, 0.119), RULE.GPUS, batches, (1, 300, 2048)
    ):
        found = _decode(two, H200_TABLE, nvlink=nvlink, spread=spread)
        frozen = H200_RULE.decode_us(
            H200_ROWS, width, batch, two, context=length, spread=spread, nvlink=nvlink
        )
        assert found.pass_us(width, batch, length) == pytest.approx(frozen, rel=1e-12)


def _replayed(part: dict[str, float], layers: int) -> float:
    """Two batches stage by stage, in the order of the published code: the first is two ahead.

    The messages of an exchange fly while the GPU goes on. It comes back to wait for them.
    """

    send = {"dispatch": 18.0, "combine": 21.0}
    receive = {"dispatch": 30.0 - 18.0, "combine": 39.0 - 21.0}
    now, sent = 0.0, {}

    def stage(batch: int, number: int) -> None:
        nonlocal now
        if number == 0:
            now += part["prepare"]
        elif number == 1:
            now += part["core"] + part["router"]
        elif number == 2:
            sent[batch] = now
            now += send["dispatch"] + part["shared"]
        elif number == 3:
            now = max(now + receive["dispatch"], sent[batch] + part["dispatch"]) + part["experts"]
            sent[batch] = now
            now += send["combine"]
        else:
            now = max(now + receive["combine"], sent[batch] + part["combine"]) + part["rest"]

    stages = [number for _ in range(layers) for number in range(5)]
    for index in range(len(stages) + 2):
        if index < len(stages):
            stage(0, stages[index])
        if index >= 2:
            stage(1, stages[index - 2])
    return now


def test_two_batches_take_as_long_as_their_stages_one_by_one() -> None:
    rng = random.Random(65)
    names = ("prepare", "core", "router", "dispatch", "shared", "experts", "combine", "rest")
    for _ in range(200):
        part = {name: rng.uniform(1, 400) for name in names}
        assert _overlapped(part) == pytest.approx(_replayed(part, 58), rel=1e-12)


def test_a_line_meets_its_rows_and_goes_on_beyond_them() -> None:
    points = {2: 10.0, 4: 20.0, 8: 100.0}
    assert [_line(points, x) for x in (2, 3, 4, 6)] == [10, 15, 20, 60]
    assert [_line(points, x) for x in (1, 8, 9)] == [5, 100, 120]


def test_the_busiest_gpu_gets_closer_to_the_mean_with_more_tokens() -> None:
    for width in RULE.GPUS:
        loads = [_busiest(width, tokens, 0.119) for tokens in (2, 16, 128, 256)]
        assert loads == sorted(loads, reverse=True) and loads[-1] > 1
        assert _busiest(width, 128, 0) < _busiest(width, 128, 0.031) < _busiest(width, 128, 0.119)
    # without chance only the use of the experts is left: the mean of four on each GPU
    assert _busiest(64, 1e12, 0.1) == pytest.approx(1 + 2.34373 * 0.1 / 2, abs=1e-6)


def test_an_exchange_is_hidden_only_below_work_of_its_own_length() -> None:
    def changed(what: str, us: float) -> H100DecodeRows:
        nodes = {n: {t: us for t in row} for n, row in TABLE.exchange[what].items()}
        return replace(TABLE, exchange={**TABLE.exchange, what: nodes})

    for what in ("dispatch", "combine"):
        one, two = (
            [_decode(form, changed(what, us)).pass_us(64, 64, 2048) for us in (1.0, 2.0, 2000.0)]
            for form in (False, True)
        )
        # in one batch every microsecond counts, in 58 layers
        assert one[1] - one[0] == pytest.approx(58) and one[2] - one[1] == pytest.approx(58 * 1998)
        # with two batches a short exchange is free, and a long one is not
        assert two[0] == two[1] < two[2]


# Where it has no answer


@pytest.mark.parametrize(
    ("two", "width", "batch", "length", "message"),
    [
        (False, 8, 64, 2048, "width 8 is none of 16, 32, 64, 72"),
        (False, 40, 64, 2048, "width 40 is none of"),
        (False, 128, 64, 2048, "width 128 is none of"),
        (False, 64, 1, 2048, "batch 1 is outside 2 to 256"),
        (False, 64, 257, 1024, "batch 257 is outside 2 to 256"),
        (True, 64, 2, 2048, "batch 2 is outside 4 to 256"),
        (True, 64, 33, 2048, "batch 33 does not split"),
        (False, 64, 256, 2049, "length 2049 is beyond 2048, twice the longest .* 256 requests"),
        (True, 64, 130, 2049, "length 2049 is beyond 2048"),
        (False, 64, 128, 4097, "length 4097 is beyond 4096"),
        (False, 64, 33, 8193, "length 8193 is beyond 8192"),
        (False, 64, 16, 32769, "length 32769 is beyond 32768"),
    ],
)
def test_it_says_where_it_has_no_answer(two, width, batch, length, message) -> None:
    with pytest.raises(ServiceNotCovered, match=message):
        _decode(two).term(width, batch, length)
    assert _decode(two).term(64, 32, 2048).duration_ps > 0


def test_two_batches_go_as_far_as_the_products_that_all_requests_share() -> None:
    def most(rows: DecodeRows, two: bool) -> int:
        decode = _decode(two, rows)
        for batch in range(600, 0, -2):
            try:
                decode.term(64, batch, 1024)
            except ServiceNotCovered as refusal:
                assert f"batch {batch} is outside" in str(refusal)
            else:
                return batch

    assert [most(TABLE, two) for two in (False, True)] == [256, 256]
    assert [most(H200_TABLE, two) for two in (False, True)] == [256, 512]
    # one product that was measured less far is enough, and the context keeps its limit
    short = {key: dict(row) for key, row in H200_TABLE.products.items()}
    del short["bfloat16", 65536, 7168][512]
    assert most(replace(H200_TABLE, products=short), True) == 256
    with pytest.raises(ServiceNotCovered, match="length 2049 is beyond 2048, .* 256 requests"):
        _decode(True, H200_TABLE).term(64, 512, 2049)


@pytest.mark.parametrize("value", [0, -1, 2.0, True, "16"])
def test_a_pass_has_positive_integers(value) -> None:
    for at in range(3):
        place = [64, 32, 2048]
        place[at] = value
        with pytest.raises((TypeError, ValueError)) as refusal:
            _decode().term(*place)
        assert not isinstance(refusal.value, ServiceNotCovered)


def test_its_settings_are_checked() -> None:
    for changes in (
        {"rows": ROWS}, {"inventory_sha256": "a"}, {"two_batches": 1}, {"nvlink": None},
        {"spread": -0.1}, {"spread": 1}, {"spread": math.nan}, {"spread": "0.1"},
    ):
        with pytest.raises((TypeError, ValueError)):
            replace(_decode(), **changes)


def test_it_needs_the_rows_of_a_gpu() -> None:
    assert (_decode().device, _decode(rows=H200_TABLE).device) == ("h100", "h200")
    with pytest.raises(TypeError, match="expected H100DecodeRows or H200DecodeRows"):
        _decode(rows=DecodeRows.from_rows(ROWS, source="nobody's", sha256="0" * 64))


# The planner


def _candidate(width: int = 64, *, device: str = "h100", expert: bool = True, context: int = 2048):
    return DeploymentCandidate(
        candidate_id=f"decode-{width}",
        model=ModelRef("synthetic", "synthetic/model", MODEL),
        pools=(
            PoolSpec(
                role="decode",
                engines=1,
                gpus_per_engine=width,
                tensor_parallel=1 if expert else width,
                pipeline_parallel=1,
                expert_parallel=width if expert else 1,
                data_parallel=width if expert else 1,
                device=device,
            ),
        ),
        fabric=FabricSpec(400_000_000_000, 450_000_000_000),
        workload=WorkloadPoint(None, context, 16, context),
        sla=SlaSpec(None, None),
        budget=BudgetSpec(None, None),
    )


INPUTS = EstimatorInputs(
    model_work=ModelWork("decode", 10**9, 10**9, 10**6, 10**7, MODEL, "a test"),
    envelopes={
        device: EnvelopeSpec(device, 1_979_000_000_000_000, 3_350_000_000_000, 1.0, "a test")
        for device in ("h100", "h200")
    },
)


@pytest.mark.parametrize("two", [False, True])
def test_the_time_between_two_tokens_is_the_pass(two) -> None:
    decode = _decode(two)
    for width, batch in product(RULE.GPUS, (4, 64, 256)):
        found = estimate_covered_decode_step(_candidate(width), batch, INPUTS, decode)
        assert found.step_ps == round(1e6 * decode.pass_us(width, batch, 2048))
        assert found.kernel_floor == decode.term(width, batch, 2048)
        assert found.kernel_floor.evidence is EvidenceClass.MEASURED_EXTERNAL
        assert 0 < found.fabric_floor.duration_ps < found.step_ps
    source = found.kernel_floor.source
    assert ("two batches that overlap" if two else "one batch") in source
    assert "rows-sha256:" + "0" * 64 in source and "NVLink inside a node" in source


def test_the_exchange_reaches_the_time_between_two_tokens() -> None:
    silent = replace(
        TABLE,
        exchange={
            what: {n: {t: 1e-9 for t in row} for n, row in nodes.items()}
            for what, nodes in TABLE.exchange.items()
        },
    )
    for two, least in ((False, 1.5), (True, 1.1)):
        with_it, without = (
            estimate_covered_decode_step(_candidate(), 256, INPUTS, _decode(two, rows)).step_ps
            for rows in (TABLE, silent)
        )
        assert with_it > least * without


def test_the_gpu_of_the_rows_reaches_the_time_between_two_tokens() -> None:
    for two, batch in ((False, 64), (True, 64), (True, 256)):
        steps = {
            device: estimate_covered_decode_step(
                _candidate(device=device), batch, INPUTS, _decode(two, rows)
            ).step_ps
            for device, rows in (("h100", TABLE), ("h200", H200_TABLE))
        }
        assert steps["h200"] == round(1e6 * _decode(two, H200_TABLE).pass_us(64, batch, 2048))
        assert steps["h200"] != steps["h100"] == round(1e6 * _decode(two).pass_us(64, batch, 2048))
    # an exchange that was not measured on the GPU is named with every answer
    sources = [_decode(rows=rows).term(64, 64, 2048).source for rows in (TABLE, H200_TABLE)]
    assert ["the source has the same exchange for H100" in one for one in sources] == [False, True]


def test_where_it_has_no_answer_the_planner_does_what_it_does_without() -> None:
    found = estimate_covered_decode_step(_candidate(8), 32, INPUTS, _decode())
    assert found == estimate_decode_step(_candidate(8), 32, INPUTS)
    assert found.kernel_floor.evidence is EvidenceClass.ROOFLINE


def test_it_has_to_be_about_the_candidate() -> None:
    with pytest.raises(ValueError, match="measured on 'h200', the pool has 'h100'"):
        estimate_covered_decode_step(_candidate(), 32, INPUTS, _decode(rows=H200_TABLE))
    for candidate, message in (
        (_candidate(device="h200"), "measured on 'h100', the pool has 'h200'"),
        (_candidate(expert=False), "'expert' needs"),
        (
            replace(_candidate(), model=ModelRef("synthetic", "synthetic/model", "b" * 64)),
            "does not match candidate.model",
        ),
    ):
        with pytest.raises(ValueError, match=message) as refusal:
            estimate_covered_decode_step(candidate, 32, INPUTS, _decode())
        assert not isinstance(refusal.value, ServiceNotCovered)


def test_a_scan_has_its_points_and_names_the_others() -> None:
    scan = ScanInputs(
        estimator_inputs=INPUTS,
        static_rank_bytes_per_pool={"decode": 30 * 10**9},
        device_hbm_capacity_bytes={"h100": 80 * 10**9},
    )
    candidates = [_candidate(width) for width in (8, 16, 64)]
    decode = _decode(True)
    found = scan_covered(candidates, (2, 64, 256), scan, decode)
    points = [(one.configuration_id, p.batch_per_gpu, p.step_ps)
              for one in found.record.candidates for p in one.points]
    assert points == [
        (f"decode-{width}", batch, decode.term(width, batch, 2048).duration_ps)
        for width in (16, 64) for batch in (64, 256)
    ]
    assert [(one.configuration_id, one.batch_per_gpu) for one in found.refused] == [
        *(("decode-8", batch) for batch in (2, 64, 256)), ("decode-16", 2), ("decode-64", 2)
    ]
    assert [one.accepted for one in found.record.candidates] == [False, True, True]


def test_a_scan_has_more_requests_on_h200_in_two_batches() -> None:
    scan = ScanInputs(
        estimator_inputs=INPUTS,
        static_rank_bytes_per_pool={"decode": 30 * 10**9},
        device_hbm_capacity_bytes={"h200": 141 * 10**9},
    )
    for two, answered in ((False, [256]), (True, [256, 384, 512])):
        found = scan_covered([_candidate(device="h200")], (256, 384, 512, 640), scan,
                             _decode(two, H200_TABLE))
        (one,) = found.record.candidates
        assert [point.batch_per_gpu for point in one.points] == answered
        assert [no.batch_per_gpu for no in found.refused] == [
            batch for batch in (256, 384, 512, 640) if batch not in answered
        ]


# The rows


def _stored(folder: Path, payload: dict) -> Path:
    raw = json.dumps(payload).encode()
    place = folder / hashlib.sha256(raw).hexdigest()
    place.mkdir()
    (place / "rows.json").write_bytes(raw)
    return place


def test_the_rows_are_read_from_a_folder_that_has_their_digest(tmp_path) -> None:
    payload = {"schema": H100_DECODE_ROWS_SCHEMA, "source": "a test", "rows_us": ROWS}
    place = _stored(tmp_path, payload)
    found = load_h100_decode_rows(place)
    assert found.sha256 == place.name and found.source == "a test"
    assert replace(found, source=TABLE.source, sha256=TABLE.sha256) == TABLE
    (place / "rows.json").write_bytes((place / "rows.json").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="rows.json has the SHA-256"):
        load_h100_decode_rows(place)
    with pytest.raises(ValueError, match="unknown schema"):
        load_h100_decode_rows(_stored(tmp_path, {**payload, "schema": "another"}))


def test_the_rows_of_a_gpu_are_not_read_for_the_other(tmp_path) -> None:
    payload = {"schema": H200_DECODE_ROWS_SCHEMA, "source": "a test", "rows_us": H200_ROWS}
    place = _stored(tmp_path, payload)
    found = load_h200_decode_rows(place)
    assert replace(found, source=H200_TABLE.source, sha256=H200_TABLE.sha256) == H200_TABLE
    for read, folder, schema in (
        (load_h100_decode_rows, place, H200_DECODE_ROWS_SCHEMA),
        (load_h200_decode_rows, default_h100_decode_rows_dir(), H100_DECODE_ROWS_SCHEMA),
    ):
        with pytest.raises(ValueError, match=f"unknown schema '{schema}'"):
            read(folder)


def test_the_rows_of_this_repository_are_the_default() -> None:
    rows = load_h100_decode_rows()
    assert rows.sha256 == H100_DECODE_ROWS_SHA256 and rows.source.startswith("NVIDIA")
    # the two forms of the published run, as the page of the study has them
    found = [
        8 * 256e6 / _decode(two, rows, nvlink=False).pass_us(72, 256, 2048)
        for two in (False, True)
    ]
    assert found == pytest.approx([18825, 23527], abs=1)

    rows = load_h200_decode_rows()
    assert rows.sha256 == H200_DECODE_ROWS_SHA256 and "h200_sxm" in rows.source
    # the best passes of 16 and of 64 GPUs within 100 ms, as the page of the study has them
    found = [
        batch * 1e6 / _decode(True, rows).pass_us(width, batch, 2048)
        for width, batch in ((16, 448), (64, 336))
    ]
    assert found == pytest.approx([4626, 3448], abs=1)


def test_the_rows_are_in_order_and_positive() -> None:
    backwards = H100DecodeRows.from_rows(
        dict(reversed(ROWS.items())), source=TABLE.source, sha256=TABLE.sha256
    )
    assert backwards == TABLE
    assert list(backwards.attention[16]) == list(TABLE.attention[16])
    assert _decode(rows=backwards).pass_us(32, 100, 777) == _decode().pass_us(32, 100, 777)
    for key, us in (
        ("dispatch/8 nodes/16 tokens", 0.0), ("dispatch/8 nodes/16 tokens", math.inf),
        ("dispatch/8 nodes/16 tokens", 3), ("something/8 nodes/16 tokens", 1.0),
    ):
        with pytest.raises(ValueError, match=key):
            H100DecodeRows.from_rows({key: us}, source="a test", sha256="0" * 64)
