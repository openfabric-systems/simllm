"""Measured service by width, batch and length, and where it may be interpolated.

A :class:`ServiceCoverage` holds the measured parts of one model's decode steps or prefill
passes and says which of their steps were held out. It answers in two cases. At a pass whose
rows were all measured it gives their sum. Between measured passes it interpolates, but only
if the rows that were not held out meet every corner of the box of neighbouring passes within
the tolerance, and if each part was held out at one end of the step that it has to bridge.
A table whose rows scatter can pass that test at some corners by chance. So the known rows
also have to meet most of all held-out passes, or nothing is interpolated at all. Anywhere
else it raises :class:`ServiceNotCovered`, and the planner functions below do what they do
without a coverage.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property
from itertools import product
from typing import Any

from simllm.calibration.canonical import canonical_sha256
from simllm.calibration.external_db import ExternalOperationDatabase
from simllm.calibration.external_pass_parts import (
    PART_AXES,
    PartRow,
    PassPart,
    deepseek_v3_h200_parts,
    qwen3_32b_h200_prefill_parts,
)
from simllm.core._wire import _array, _enum_value, _fields, _integer, _object, _string
from simllm.deploy.candidate import (
    DeploymentCandidate,
    PoolSpec,
    candidate_key,
    check_feasibility,
)
from simllm.deploy.estimator import (
    PICOSECONDS_PER_SECOND,
    EstimatorInputs,
    EvidenceClass,
    NamedTermEstimate,
    StepEstimate,
    TermEstimate,
    _account_step,
    _service_pool,
    _sha256,
    estimate_prefill_request,
)
from simllm.deploy.frontier import (
    CandidateFrontier,
    FrontierPoint,
    FrontierRecord,
    PointClass,
    ScanInputs,
)
from simllm.deploy.planning_extensions import (
    CollectiveProfilePricingConfig,
    DeclaredBytePartition,
    estimate_decode_step_with_collective_profile,
    scan_with_collective_profile,
)

SERVICE_COVERAGE_SCHEMA = "simllm-service-coverage-v1"
SERVICE_NOT_COVERED = "service-not-covered"
_PASS_AXES = ("width", "batch", "length")
_MEASURED = (EvidenceClass.MEASURED, EvidenceClass.MEASURED_EXTERNAL)


class ServiceNotCovered(ValueError):
    """The coverage has no answer for a pass, and the message says why."""


class PassService:
    """Where the planner functions below take the service of a pass from.

    ``phase``, ``parallelism``, ``inventory_sha256`` and ``device`` say what it is about.
    :class:`ServiceCoverage` has measured passes. A class that works its passes out from
    something else has the same answers.
    """

    phase: str
    parallelism: str
    inventory_sha256: str
    device: str

    def term(self, width: int, batch: int, length: int) -> TermEstimate:
        """The service of a pass with its evidence, or :class:`ServiceNotCovered`."""

        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class CoveredService:
    """The service of one pass, and how it follows from measured rows."""

    duration_ps: int
    measured: bool
    """Whether every row of the pass was measured. If not, the service is interpolated."""
    largest_held_out_error: Fraction
    """By how much the known rows missed the worst neighbouring pass, as a share of it."""
    entry_keys_sha256: tuple[str, ...]
    """The keys of the rows that the service is made of."""


class _Table:
    """Rows of one part by their place, and the straight lines between their logarithms."""

    def __init__(self, axes: int, rows: Iterable[PartRow]) -> None:
        self.rows = {row.place: row for row in rows}
        self.steps = [tuple(sorted({place[axis] for place in self.rows})) for axis in range(axes)]

    def at(self, place: tuple[int, ...]) -> tuple[int, tuple[str, ...]] | None:
        """The service at a place with the keys of its rows, or None if one is missing."""

        if (row := self.rows.get(place)) is not None:
            return row.duration_ps, (row.entry_key_sha256,)
        sides = []
        for value, steps in zip(place, self.steps, strict=True):
            if (side := _around(value, steps)) is None:
                return None
            sides.append(side)
        logarithm, keys = 0.0, []
        for corner in product(*sides):
            if (row := self.rows.get(corner)) is None:
                return None
            weight = 1.0
            for value, side, step in zip(place, sides, corner, strict=True):
                if len(side) == 2:
                    share = math.log(value / side[0]) / math.log(side[1] / side[0])
                    weight *= share if step == side[1] else 1.0 - share
            logarithm += weight * math.log(row.duration_ps)
            keys.append(row.entry_key_sha256)
        return round(math.exp(logarithm)), tuple(keys)


@dataclass(frozen=True)
class ServiceCoverage(PassService):
    """The measured parts of one model's passes on one device.

    ``parallelism`` is ``"expert"`` if the experts are spread over the GPUs and each GPU has
    requests of its own, and ``"tensor"`` if the GPUs share every request.

    A pass between the measured ones needs every neighbouring pass within
    ``tolerance_percent``, and ``least_share_percent`` of all held-out passes as well. With a
    share of 0 the neighbours alone decide, and the JSON form does not have the number.
    """

    phase: str
    parallelism: str
    inventory_sha256: str
    device: str
    evidence: EvidenceClass
    source: str
    parts: tuple[PassPart, ...]
    tolerance_percent: int = 15
    least_share_percent: int = 95
    _errors: dict[tuple[int, int, int], Fraction | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.phase not in {"decode", "prefill"}:
            raise ValueError("coverage.phase: expected 'decode' or 'prefill'")
        if self.parallelism not in {"expert", "tensor"}:
            raise ValueError("coverage.parallelism: expected 'expert' or 'tensor'")
        _sha256(self.inventory_sha256, "coverage.inventory_sha256")
        _string(self.device, "coverage.device")
        _string(self.source, "coverage.source")
        if self.evidence not in _MEASURED:
            raise ValueError("coverage.evidence: expected MEASURED or MEASURED-EXTERNAL")
        if not 1 <= _integer(self.tolerance_percent, "coverage.tolerance_percent") <= 100:
            raise ValueError("coverage.tolerance_percent: expected 1 to 100")
        if not 0 <= _integer(self.least_share_percent, "coverage.least_share_percent") <= 100:
            raise ValueError("coverage.least_share_percent: expected 0 to 100")
        names = [part.name for part in self.parts]
        if not names or len(names) != len(set(names)):
            raise ValueError("coverage.parts: expected parts with different names")
        for part in self.parts:
            _check_part(part)
        for axis in _PASS_AXES:
            if not any(axis in part.axes for part in self.parts):
                raise ValueError(f"coverage.parts: no part depends on the {axis}")
        for axis, steps in self._pass_steps.items():
            if not steps:
                raise ValueError(f"coverage.parts: no {axis} was measured for all parts")

    @cached_property
    def sha256(self) -> str:
        """The digest of everything that the coverage says."""

        return canonical_sha256(self._content())

    @cached_property
    def _all(self) -> dict[str, _Table]:
        return {part.name: _Table(len(part.axes), part.rows) for part in self.parts}

    @cached_property
    def _known(self) -> dict[str, _Table]:
        return {
            part.name: _Table(
                len(part.axes), (row for row in part.rows if not _is_held_out(part, row.place))
            )
            for part in self.parts
        }

    def steps(self, axis: str) -> tuple[int, ...]:
        """The steps of ``width``, ``batch`` or ``length`` at which every part was measured."""

        if axis not in _PASS_AXES:
            raise ValueError(f"axis: expected one of {_PASS_AXES}, got {axis!r}")
        return self._pass_steps[axis]

    @cached_property
    def _pass_steps(self) -> dict[str, tuple[int, ...]]:
        return {
            axis: tuple(
                sorted(
                    set.intersection(
                        *(
                            set(self._all[part.name].steps[part.axes.index(axis)])
                            for part in self.parts
                            if axis in part.axes
                        )
                    )
                )
            )
            for axis in _PASS_AXES
        }

    def _untested(self, cell: tuple[int, int, int]) -> str | None:
        """Why no held-out row says how well a part is interpolated at a pass, if none does."""

        places = self.places(*cell)
        for part in self.parts:
            for index, value in enumerate(places[part.name]):
                side = _around(value, self._all[part.name].steps[index]) or ()
                held_out = part.held_out[index] if part.held_out else ()
                if len(side) == 2 and set(side).isdisjoint(held_out):
                    return (
                        f"{part.name}, {part.axes[index]} {value}: neither {side[0]} nor "
                        f"{side[1]} was held out, so nothing says how well the rows predict "
                        "what lies between them"
                    )
        return None

    def places(self, width: int, batch: int, length: int) -> dict[str, tuple[int, ...]]:
        """Where each part of a pass is looked up, along the axes of that part."""

        tokens = batch if self.phase == "decode" else batch * length
        at = {
            "width": width,
            "batch": batch,
            "length": length,
            "tokens": tokens,
            "group_tokens": tokens * width if self.parallelism == "expert" else tokens,
        }
        return {part.name: tuple(at[axis] for axis in part.axes) for part in self.parts}

    def measured_ps(self, width: int, batch: int, length: int) -> int | None:
        """The sum of the rows of a pass, or None if one of them was not measured."""

        places = self.places(width, batch, length)
        rows = [self._all[name].rows.get(place) for name, place in places.items()]
        return None if None in rows else sum(row.duration_ps for row in rows)

    def part_ps(
        self, name: str, place: tuple[int, ...], *, known_only: bool = False
    ) -> int | None:
        """One part at a place, from the rows around it if it was not measured there."""

        found = (self._known if known_only else self._all)[name].at(place)
        return None if found is None else found[0]

    def interpolated_ps(
        self, width: int, batch: int, length: int, *, known_only: bool = False
    ) -> int | None:
        """The parts of a pass added up, each from the rows around it.

        This does not ask how well the rows predict anything. ``known_only`` leaves the
        held-out rows away.
        """

        found = self._interpolate((width, batch, length), known_only=known_only)
        return None if found is None else found[0]

    def _interpolate(
        self, cell: tuple[int, int, int], *, known_only: bool
    ) -> tuple[int, tuple[str, ...]] | None:
        tables = self._known if known_only else self._all
        found = [tables[name].at(place) for name, place in self.places(*cell).items()]
        if None in found:
            return None
        return sum(ps for ps, _ in found), tuple(key for _, keys in found for key in keys)

    def held_out_error(self, width: int, batch: int, length: int) -> Fraction | None:
        """By which share of a measured pass the known rows miss it.

        None means that the pass was not measured or that the known rows do not reach it.
        """

        cell = (width, batch, length)
        if cell not in self._errors:
            measured = self.measured_ps(*cell)
            predicted = self.interpolated_ps(*cell, known_only=True)
            self._errors[cell] = (
                None
                if measured is None or predicted is None
                else Fraction(abs(predicted - measured), measured)
            )
        return self._errors[cell]

    @cached_property
    def held_out_passes(self) -> tuple[int, int]:
        """How many held-out passes the known rows meet within the tolerance, and of how many.

        A pass is held out if one of its rows is. Those that the known rows do not reach are
        not counted.
        """

        met = compared = 0
        for cell in product(*(self._pass_steps[axis] for axis in _PASS_AXES)):
            places = self.places(*cell)
            if not any(_is_held_out(part, places[part.name]) for part in self.parts):
                continue
            if (error := self.held_out_error(*cell)) is not None:
                compared += 1
                met += error * 100 <= self.tolerance_percent
        return met, compared

    def service(self, width: int, batch: int, length: int) -> CoveredService:
        """The service of a pass, or :class:`ServiceNotCovered` with the reason."""

        cell = tuple(
            _integer(value, axis, minimum=1)
            for axis, value in zip(_PASS_AXES, (width, batch, length), strict=True)
        )
        if self.measured_ps(*cell) is not None:
            duration_ps, keys = self._interpolate(cell, known_only=False)
            return CoveredService(duration_ps, True, Fraction(0), keys)
        sides = []
        for axis, value in zip(_PASS_AXES, cell, strict=True):
            steps = self._pass_steps[axis]
            side = _around(value, steps)
            if side is None:
                raise ServiceNotCovered(
                    f"{axis} {value} is outside the measured steps {steps[0]} to {steps[-1]}"
                )
            sides.append(side)
        if (reason := self._untested(cell)) is not None:
            raise ServiceNotCovered(reason)
        met, compared = self.held_out_passes
        if met * 100 < self.least_share_percent * compared:
            raise ServiceNotCovered(
                f"the known rows meet {met} of {compared} held-out passes within "
                f"{self.tolerance_percent}%, and {self.least_share_percent}% of them are needed "
                f"to interpolate {_name(cell)}"
            )
        worst = Fraction(0)
        for corner in product(*sides):
            error = self.held_out_error(*corner)
            if error is None:
                raise ServiceNotCovered(
                    f"the neighbouring pass {_name(corner)} was not measured, or the known "
                    "rows do not reach it"
                )
            if error * 100 > self.tolerance_percent:
                raise ServiceNotCovered(
                    f"the known rows miss the neighbouring pass {_name(corner)} by "
                    f"{float(error):.1%}, and {self.tolerance_percent}% are allowed"
                )
            worst = max(worst, error)
        found = self._interpolate(cell, known_only=False)
        if found is None:
            raise ServiceNotCovered(f"a part of the pass {_name(cell)} has no rows around it")
        return CoveredService(found[0], False, worst, found[1])

    def term(self, width: int, batch: int, length: int) -> TermEstimate:
        """The service of a pass as the planner's duration, with its evidence and source."""

        found = self.service(width, batch, length)
        how = (
            "measured"
            if found.measured
            else "interpolated between passes that the known rows meet within "
            f"{float(found.largest_held_out_error):.1%}"
        )
        return TermEstimate(
            duration_ps=found.duration_ps,
            evidence=self.evidence,
            source=(
                f"{self.source}; service-coverage-sha256:{self.sha256}; {self.phase} of "
                f"{_name((width, batch, length))}; {how}; "
                f"entry-keys-sha256:{canonical_sha256(list(found.entry_keys_sha256))}"
            ),
        )

    def _content(self) -> dict[str, Any]:
        share = self.least_share_percent
        return {
            "schema": SERVICE_COVERAGE_SCHEMA,
            "phase": self.phase,
            "parallelism": self.parallelism,
            "inventory_sha256": self.inventory_sha256,
            "device": self.device,
            "evidence": self.evidence.value,
            "source": self.source,
            "tolerance_percent": self.tolerance_percent,
            **({"least_share_percent": share} if share else {}),
            "parts": [
                {
                    "name": part.name,
                    "axes": list(part.axes),
                    "held_out": [list(steps) for steps in part.held_out],
                    "rows": [
                        [list(row.place), row.duration_ps, row.entry_key_sha256]
                        for row in part.rows
                    ],
                }
                for part in self.parts
            ],
        }

    def to_json(self) -> dict[str, Any]:
        """The coverage with its digest, as JSON values."""

        return {**self._content(), "coverage_sha256": self.sha256}

    @classmethod
    def from_json(cls, value: object) -> ServiceCoverage:
        """Read a coverage and refuse it if it is not what its digest says."""

        payload = _object(value, "coverage")
        if payload.get("schema") != SERVICE_COVERAGE_SCHEMA:
            raise ValueError(f"coverage.schema: expected {SERVICE_COVERAGE_SCHEMA!r}")
        _fields(
            payload,
            "coverage",
            required={
                "schema", "phase", "parallelism", "inventory_sha256", "device", "evidence",
                "source", "tolerance_percent", "parts", "coverage_sha256",
            },
            optional={"least_share_percent"},
        )
        coverage = cls(
            phase=payload["phase"],
            parallelism=payload["parallelism"],
            inventory_sha256=payload["inventory_sha256"],
            device=payload["device"],
            evidence=_enum_value(EvidenceClass, payload["evidence"], "coverage.evidence"),
            source=payload["source"],
            parts=tuple(
                _part_from_json(part, f"coverage.parts[{index}]")
                for index, part in enumerate(_array(payload["parts"], "coverage.parts"))
            ),
            tolerance_percent=payload["tolerance_percent"],
            least_share_percent=payload.get("least_share_percent", 0),
        )
        if coverage.sha256 != payload["coverage_sha256"]:
            raise ValueError("coverage.coverage_sha256: the content has another digest")
        return coverage


def _part_from_json(value: object, path: str) -> PassPart:
    payload = _object(value, path)
    _fields(payload, path, required={"name", "axes", "held_out", "rows"})
    rows = []
    for raw in _array(payload["rows"], f"{path}.rows"):
        entry = _array(raw, f"{path}.rows")
        if len(entry) != 3:
            raise ValueError(f"{path}.rows: expected a place, a duration and an entry key")
        rows.append(PartRow(tuple(_array(entry[0], f"{path}.rows.place")), entry[1], entry[2]))
    return PassPart(
        name=payload["name"],
        axes=tuple(_array(payload["axes"], f"{path}.axes")),
        rows=tuple(rows),
        held_out=tuple(
            tuple(_array(steps, f"{path}.held_out"))
            for steps in _array(payload["held_out"], f"{path}.held_out")
        ),
    )


def _check_part(part: PassPart) -> None:
    if not isinstance(part, PassPart):
        raise TypeError("coverage.parts: expected PassPart")
    path = f"coverage.parts[{_string(part.name, 'coverage.parts.name')!r}]"
    if not part.axes or len(part.axes) != len(set(part.axes)):
        raise ValueError(f"{path}.axes: expected different axes")
    if unknown := [axis for axis in part.axes if axis not in PART_AXES]:
        raise ValueError(f"{path}.axes: unknown axes {unknown}")
    if part.held_out and len(part.held_out) != len(part.axes):
        raise ValueError(f"{path}.held_out: expected steps for each of {part.axes}")
    for steps in part.held_out:
        for step in steps:
            _integer(step, f"{path}.held_out", minimum=1)
    if not part.rows or len({row.place for row in part.rows}) != len(part.rows):
        raise ValueError(f"{path}.rows: expected rows at different places")
    for row in part.rows:
        if len(row.place) != len(part.axes):
            raise ValueError(f"{path}.rows: {row.place} does not have {len(part.axes)} axes")
        for step in row.place:
            _integer(step, f"{path}.rows.place", minimum=1)
        _integer(row.duration_ps, f"{path}.rows.duration_ps", minimum=1)
        _sha256(row.entry_key_sha256, f"{path}.rows.entry_key_sha256")


def _is_held_out(part: PassPart, place: tuple[int, ...]) -> bool:
    return any(step in steps for step, steps in zip(place, part.held_out, strict=False))


def _around(value: int, steps: tuple[int, ...]) -> tuple[int, ...] | None:
    """The step itself, or the steps below and above, or None outside all steps."""

    at = bisect_left(steps, value)
    if at < len(steps) and steps[at] == value:
        return (value,)
    return None if at in (0, len(steps)) else (steps[at - 1], steps[at])


def _name(cell: tuple[int, ...]) -> str:
    return ", ".join(f"{axis} {value}" for axis, value in zip(_PASS_AXES, cell, strict=True))


# The steps of the public H200 tables, and every second one held out. Nothing above 128 GPUs
# tests what lies between 128 and 256, so 256 counts as held out and only measured passes of
# 256 GPUs are answered.
_DECODE_STEPS = {
    "batches": (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
    "lengths": (257, 513, 1025, 2049, 4097, 8193, 16385, 32769, 65537),
}
_PREFILL_STEPS = {
    "batches": (1, 2, 4, 8, 16),
    "lengths": (128, 256, 512, 1024, 2048, 4096, 8192),
    # One step more than the batches, so that 16 can be held out as well.
    "last_batches": (1, 2, 4, 8, 16, 32),
}
_HELD_OUT_TOKENS = (4, 16, 64, 256, 1024, 4096, 16384)
_HELD_OUT_EXPERTS = {"width": (4, 16, 64, 256), "group_tokens": (2, 8, 32, 128, 512, 2048, 8192)}
_HELD_OUT_PROMPTS = {"batch": (2, 8), "length": (256, 1024, 4096)}
_HELD_OUT = {
    "deepseek decode": {
        "attention": {"batch": (4, 16, 64, 256), "length": (513, 2049, 8193, 32769)},
        "experts": _HELD_OUT_EXPERTS,
        "tokens": {"tokens": _HELD_OUT_TOKENS},
        "last token": {"batch": _HELD_OUT_TOKENS},
    },
    "deepseek prefill": {
        "attention": _HELD_OUT_PROMPTS,
        "experts": _HELD_OUT_EXPERTS,
        "tokens": {"tokens": _HELD_OUT_TOKENS},
        "last token": {"batch": _HELD_OUT_TOKENS},
    },
    "qwen prefill": {
        "attention": {"width": (4,), **_HELD_OUT_PROMPTS},
        "tokens": {"width": (4,), "tokens": _HELD_OUT_TOKENS},
        "last token": {"width": (4,), "batch": _HELD_OUT_TOKENS},
    },
}


def _split(
    parts: Iterable[PassPart], held_out: Mapping[str, Mapping[str, tuple[int, ...]]]
) -> tuple[PassPart, ...]:
    return tuple(
        replace(part, held_out=tuple(held_out[part.name].get(axis, ()) for axis in part.axes))
        for part in parts
    )


def _external_source(database: ExternalOperationDatabase, what: str) -> str:
    source = database.source
    return (
        f"{source.backend} {source.database_version} on {source.system}, {what}; "
        f"payload-sha256:{database.payload_sha256}"
    )


def deepseek_v3_h200_coverage(
    database: ExternalOperationDatabase,
    phase: str,
    *,
    inventory_sha256: str,
    expert_load: str = "power_law_1.01_eplb",
) -> ServiceCoverage:
    """DeepSeek-V3 in FP8 on groups of 2 to 256 H200 with the experts spread over them.

    With the loads ``power_law_1.01`` and ``power_law_1.2`` the decode rows of the experts
    scatter so much that only measured passes are answered.
    """

    parts = deepseek_v3_h200_parts(
        database,
        phase,
        widths=(2, 4, 8, 16, 32, 64, 128, 256),
        expert_load=expert_load,
        **(_DECODE_STEPS if phase == "decode" else _PREFILL_STEPS),
    )
    return ServiceCoverage(
        phase=phase,
        parallelism="expert",
        inventory_sha256=inventory_sha256,
        device="h200",
        evidence=EvidenceClass.MEASURED_EXTERNAL,
        source=_external_source(database, f"DeepSeek-V3, expert load {expert_load}"),
        parts=_split(parts, _HELD_OUT[f"deepseek {phase}"]),
    )


def qwen3_32b_h200_prefill_coverage(
    database: ExternalOperationDatabase, *, inventory_sha256: str
) -> ServiceCoverage:
    """Prefill of Qwen3-32B-FP8 on 2, 4 and 8 tensor-parallel H200."""

    parts = qwen3_32b_h200_prefill_parts(database, widths=(2, 4, 8), **_PREFILL_STEPS)
    return ServiceCoverage(
        phase="prefill",
        parallelism="tensor",
        inventory_sha256=inventory_sha256,
        device="h200",
        evidence=EvidenceClass.MEASURED_EXTERNAL,
        source=_external_source(database, "Qwen3-32B-FP8"),
        parts=_split(parts, _HELD_OUT["qwen prefill"]),
    )


def whole_node_partition(width: int, *, gpus_per_node: int = 8) -> DeclaredBytePartition | None:
    """Where the exchanged bytes of a group go, if it fills whole nodes.

    Every GPU exchanges the same number of bytes with every other one. So ``1 / nodes`` of
    them stay in the node, and each other node sends the same share as one flow. The landed
    shapes of 8, 16 and 72 GPUs are of this form.
    """

    if width <= gpus_per_node:
        nodes = 1
    elif width % gpus_per_node == 0:
        nodes = width // gpus_per_node
    else:
        return None
    return DeclaredBytePartition(
        denominator=nodes,
        fan_in=nodes - 1,
        source=f"{width} GPUs on {nodes} node(s) of {gpus_per_node} exchange evenly",
    )


def _covered_pool(
    candidate: DeploymentCandidate, coverage: PassService, phase: str
) -> PoolSpec:
    """The pool that the coverage should price, if the coverage is about this candidate."""

    if not isinstance(coverage, PassService):
        raise TypeError("coverage: expected PassService or None")
    if not isinstance(candidate, DeploymentCandidate):
        raise TypeError("candidate: expected DeploymentCandidate")
    candidate.__post_init__()
    if coverage.phase != phase:
        raise ValueError(f"coverage.phase: {coverage.phase!r} does not price a {phase} pool")
    if coverage.inventory_sha256 != candidate.model.inventory_sha256:
        raise ValueError("coverage.inventory_sha256: does not match candidate.model")
    pool = _service_pool(candidate, phase)
    if pool.device != coverage.device:
        raise ValueError(
            f"coverage.device: measured on {coverage.device!r}, the pool has {pool.device!r}"
        )
    width = pool.gpus_per_engine
    shape = (
        pool.tensor_parallel, pool.pipeline_parallel, pool.expert_parallel, pool.data_parallel
    )
    wanted = (1, 1, width, width) if coverage.parallelism == "expert" else (width, 1, 1, 1)
    if shape != wanted:
        raise ValueError(
            f"coverage.parallelism: {coverage.parallelism!r} needs (tensor, pipeline, expert, "
            f"data) parallel {wanted} on {width} GPUs, the pool has {shape}"
        )
    return pool


def _with_kernel(estimate: StepEstimate, kernel: TermEstimate) -> StepEstimate:
    """The same step with another kernel term."""

    fabric_ps, intra_ps = estimate.fabric_floor.duration_ps, estimate.intra_floor.duration_ps
    analytical_ps, step_ps = _account_step(
        kernel_floor_ps=kernel.duration_ps,
        ideal_fabric_wire_ps=fabric_ps,
        ideal_intra_node_wire_ps=intra_ps,
        simulated_fabric_ps=fabric_ps + estimate.fabric_excess_ps,
        simulated_intra_node_ps=intra_ps + estimate.intra_excess_ps,
    )
    terms = tuple(
        NamedTermEstimate("kernel_floor", kernel) if term.name == "kernel_floor" else term
        for term in estimate.stamp.terms
    )
    return replace(
        estimate,
        kernel_floor=kernel,
        analytical_step_ps=analytical_ps,
        step_ps=step_ps,
        stamp=replace(estimate.stamp, terms=terms),
    )


def _measured_decode_step(
    candidate: DeploymentCandidate,
    batch_per_gpu: int,
    inputs: EstimatorInputs,
    coverage: PassService,
    profile_config: CollectiveProfilePricingConfig | None,
    declared_byte_partitions: Mapping[int, DeclaredBytePartition] | None,
) -> StepEstimate:
    """The landed step with a measured kernel term, or :class:`ServiceNotCovered`."""

    width = _covered_pool(candidate, coverage, "decode").gpus_per_engine
    batch = _integer(batch_per_gpu, "batch_per_gpu", minimum=1)
    requests = batch if coverage.parallelism == "expert" else batch * width
    kernel = coverage.term(width, requests, candidate.workload.kv_context_tokens)
    own = whole_node_partition(width)
    partitions = {**({} if own is None else {width: own}), **(declared_byte_partitions or {})}
    estimate = estimate_decode_step_with_collective_profile(
        candidate,
        batch,
        inputs,
        profile_config,
        declared_byte_partitions=partitions,
    )
    return _with_kernel(estimate, kernel)


def estimate_covered_decode_step(
    candidate: DeploymentCandidate,
    batch_per_gpu: int,
    inputs: EstimatorInputs,
    coverage: PassService | None = None,
    profile_config: CollectiveProfilePricingConfig | None = None,
    *,
    declared_byte_partitions: Mapping[int, DeclaredBytePartition] | None = None,
) -> StepEstimate:
    """Price one decode step, with the measured service of its width where there is one.

    The measured service takes the place of the roofline kernel term. The network terms are
    those of :func:`estimate_decode_step_with_collective_profile`, and a group of whole nodes
    gets its byte partition unless the caller declares another. Without a coverage, with a
    batch surface in ``inputs``, and for a step that the coverage does not answer, the result
    is that function's own, and so is its refusal of a width without a source.
    """

    def landed() -> StepEstimate:
        return estimate_decode_step_with_collective_profile(
            candidate,
            batch_per_gpu,
            inputs,
            profile_config,
            declared_byte_partitions=declared_byte_partitions,
        )

    if coverage is None:
        return landed()
    if not isinstance(inputs, EstimatorInputs):
        raise TypeError("inputs: expected EstimatorInputs")
    if inputs.surfaces is not None:
        return landed()
    try:
        return _measured_decode_step(
            candidate, batch_per_gpu, inputs, coverage, profile_config, declared_byte_partitions
        )
    except ServiceNotCovered:
        # If this refuses as well, its error has the reason of the coverage as its context.
        return landed()


def estimate_covered_prefill_request(
    candidate: DeploymentCandidate,
    inputs: EstimatorInputs,
    coverage: PassService | None = None,
    *,
    prompts_per_pass: int = 1,
) -> StepEstimate:
    """Price a prefill request from the measured pass of its prompt and width.

    ``prompts_per_pass`` counts the prompts that one pass reads: on each GPU of an
    expert-parallel group, in the whole tensor-parallel group. All of them wait for the whole
    pass. A ``prefill_service`` in ``inputs`` is used as declared. Without one and outside
    the coverage :func:`estimate_prefill_request` refuses, as it does without a coverage.
    """

    if coverage is None:
        return estimate_prefill_request(candidate, inputs)
    if not isinstance(inputs, EstimatorInputs):
        raise TypeError("inputs: expected EstimatorInputs")
    if inputs.prefill_service is None:
        pool = _covered_pool(candidate, coverage, "prefill")
        try:
            service = coverage.term(
                pool.gpus_per_engine, prompts_per_pass, candidate.workload.prompt_tokens
            )
        except ServiceNotCovered:
            # This refuses too, and its error has the reason of the coverage as its context.
            return estimate_prefill_request(candidate, inputs)
        inputs = replace(inputs, prefill_service=service)
    return estimate_prefill_request(candidate, inputs)


@dataclass(frozen=True, slots=True)
class RefusedPoint:
    """A candidate and batch that the coverage has no answer for."""

    configuration_id: str
    batch_per_gpu: int
    reason: str


@dataclass(frozen=True, slots=True)
class CoveredScan:
    """A frontier of measured services only, and the points that it leaves out."""

    record: FrontierRecord
    refused: tuple[RefusedPoint, ...]


def scan_covered(
    candidates: Iterable[DeploymentCandidate],
    batches: Iterable[int],
    inputs: ScanInputs,
    coverage: PassService | None = None,
    profile_config: CollectiveProfilePricingConfig | None = None,
    *,
    declared_byte_partitions: Mapping[int, DeclaredBytePartition] | None = None,
) -> CoveredScan:
    """Scan candidates with measured services, and list the points that have none.

    A roofline next to a measured service would look faster than it is. So a point that the
    coverage does not answer is not priced by another rule but listed in ``refused``, and a
    candidate without any covered batch is rejected with :data:`SERVICE_NOT_COVERED`. Without
    a coverage the record is that of :func:`scan_with_collective_profile`.
    """

    if coverage is None:
        record = scan_with_collective_profile(
            candidates,
            batches,
            inputs,
            profile_config,
            declared_byte_partitions=declared_byte_partitions,
        )
        return CoveredScan(record, ())
    candidate_values, batch_values = tuple(candidates), tuple(batches)
    if not candidate_values or not batch_values:
        raise ValueError("candidates and batches: must not be empty")
    if not isinstance(inputs, ScanInputs):
        raise TypeError("inputs: expected ScanInputs")
    inputs.__post_init__()
    ids = [candidate.candidate_id for candidate in candidate_values]
    if len(ids) != len(set(ids)):
        raise ValueError("candidates: contains duplicate candidate ids")
    frontiers: list[CandidateFrontier] = []
    refused: list[RefusedPoint] = []
    for candidate in candidate_values:
        key = candidate_key(candidate)
        feasibility = check_feasibility(
            candidate,
            static_rank_bytes_per_pool=inputs.resolve_static_rank_bytes(candidate),
            device_hbm_capacity_bytes=inputs.device_hbm_capacity_bytes,
        )
        points: list[FrontierPoint] = []
        for batch in batch_values if feasibility.accepted else ():
            estimator_inputs = inputs.resolve_estimator(candidate, batch)
            price = (
                _measured_decode_step
                if estimator_inputs.surfaces is None
                else estimate_covered_decode_step
            )
            try:
                estimate = price(
                    candidate, batch, estimator_inputs, coverage, profile_config,
                    declared_byte_partitions=declared_byte_partitions,
                )
            except ServiceNotCovered as reason:
                refused.append(RefusedPoint(candidate.candidate_id, batch, str(reason)))
                continue
            tokens_per_second = Fraction(PICOSECONDS_PER_SECOND, estimate.step_ps)
            points.append(
                FrontierPoint(
                    candidate_key=key,
                    configuration_id=candidate.candidate_id,
                    batch_per_gpu=batch,
                    x_tokens_per_second_per_request=tokens_per_second,
                    y_tokens_per_second_per_gpu=batch * tokens_per_second,
                    point_class=(
                        PointClass.SIMULATED
                        if estimate.stamp.consumes_sim_derived
                        else PointClass.ESTIMATE
                    ),
                    step_ps=estimate.step_ps,
                    stamp=estimate.stamp,
                )
            )
        reasons = feasibility.reasons
        if feasibility.accepted and not points:
            reasons = (SERVICE_NOT_COVERED,)
        frontiers.append(
            CandidateFrontier(
                candidate_key=key,
                configuration_id=candidate.candidate_id,
                configuration_label=inputs.configuration_label(candidate),
                accepted=not reasons,
                rejection_reasons=reasons,
                points=tuple(points),
            )
        )
    return CoveredScan(
        FrontierRecord(candidates=tuple(frontiers), anchors=inputs.anchors), tuple(refused)
    )


__all__ = [
    "SERVICE_COVERAGE_SCHEMA",
    "SERVICE_NOT_COVERED",
    "CoveredScan",
    "CoveredService",
    "PassService",
    "RefusedPoint",
    "ServiceCoverage",
    "ServiceNotCovered",
    "deepseek_v3_h200_coverage",
    "estimate_covered_decode_step",
    "estimate_covered_prefill_request",
    "qwen3_32b_h200_prefill_coverage",
    "scan_covered",
    "whole_node_partition",
]
