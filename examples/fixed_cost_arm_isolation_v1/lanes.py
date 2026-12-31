"""The scored families and the refusal controls of this study.

    python lanes.py isolation|propagation|envelopes|refusals FOLDER

``run_study.py`` starts each lane in its own process.
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple

from study_io import (
    CROSS,
    EXPECTED,
    FIVE_ARMS,
    INTRA,
    MEASURED,
    REPOSITORY,
    arm,
    message_of,
    refused,
    verdict,
    write_answer,
)

if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from workload import (
    DENSE,
    FLUID,
    LAYERS,
    PACKETS,
    RATES,
    WORKLOAD,
    Ran,
    config,
    narrowed,
    run_all,
    step,
)

from simllm.backends import HtsimStepSink
from simllm.traffic import (
    A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE,
    B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE,
    B200_NCCL_2_27_LOCAL_PROFILE,
    COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
    CollectiveFixedCostEnvelope,
    CollectiveLatencyProfile,
    resolve_collective_fixed_cost_envelope,
)
from simllm.traffic.collective_protocol import NcclRingProtocolModel

LOCAL = B200_NCCL_2_27_LOCAL_PROFILE
PROVISIONAL = B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE
SOCKET = A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE
DECLARED = {"collective_endpoint_rate": "declared"}
PER_ROUND = {"collective_propagation_per_round": True}
DEDUPLICATED = {"deduplicate_backend_propagation": True}
#: how the propagation is counted, by the name that the frozen numbers use
BOOKINGS = {"per_round": PER_ROUND, "per_collective": {}}
#: the two exchanges between engines of each layer round up to 3 ps each
ROUNDING_PS = {"engine-per-node": 2 * LAYERS * WORKLOAD["all_to_all_rounding_ps"]}
Answer = dict[str, dict[str, Any]]


# Families I and C: only the fixed cost changes, or the rate changes with it


def name_of(cell: dict[str, Any]) -> str:
    return (
        f"{cell['placement']}-{cell['phase']}-{cell['network']}-{cell['gbps']}g"
        f"-{cell['nvlink'] // 10**9}"
    )


def local_ps(one: Ran) -> int:
    services = zip(one.locality.local_phase_service_ps, one.locality.local_phase_medium, strict=True)
    return sum(service_ps for service_ps, medium in services if medium == "nvlink")


def without_the_arm(one: Ran) -> Any:
    """The locality record less the fixed cost, and the sums that contain it."""

    return replace(one.locality, base_phase_latency_ps=(), composed_phase_service_ps=())


def isolation_lane() -> Answer:
    frozen = {name_of(cell): cell for cell in EXPECTED["isolation"]["cells"]}
    related = {
        name_of(cell): cell
        for phase, gbps, nvlink in product(
            WORKLOAD["tokens"], RATES, WORKLOAD["nvlink_bytes_per_second"]
        )
        for cell in [
            {
                "placement": "engine-per-node",
                "phase": phase,
                "network": PACKETS,
                "gbps": gbps,
                "nvlink": nvlink,
            }
        ]
    }
    adds, coupled = EXPECTED["isolation"]["arm_adds_ps"], EXPECTED["coupled"]
    charged = {name: options for name, options in FIVE_ARMS.items() if name != "off"}

    def added_ps(placement: str, selected: str) -> int:
        return adds[placement][FIVE_ARMS[selected]["collective_fixed_cost_envelope"]][
            FIVE_ARMS[selected]["collective_fixed_cost_arm"]
        ]

    jobs: dict[Any, dict[str, Any]] = {
        (name, selected): {
            "placement": cell["placement"],
            "tokens": WORKLOAD["tokens"][cell["phase"]],
            "network": cell["network"],
            "gbps": cell["gbps"],
            "nvlink_bandwidth_bytes_per_second": cell["nvlink"],
            **options,
            **DECLARED,
        }
        for (name, cell), (selected, options) in product(
            (frozen | related).items(), FIVE_ARMS.items()
        )
    }
    jobs |= {
        (placement, phase, selected): {
            "placement": placement,
            "tokens": WORKLOAD["tokens"][phase],
            **options,
        }
        for placement, phases in coupled.items()
        for phase in phases
        for selected, options in charged.items()
    }
    ran = run_all(jobs)

    i1, i2, i3, i4, c1, c2 = ({} for _ in range(6))
    for name, cell in (frozen | related).items():
        off = ran[name, "off"]
        late_ps = ROUNDING_PS.get(cell["placement"], 0)
        i3[f"{name}-has-files"] = bool(off.files) == (cell["placement"] != "one-node-tp8")
        if name in frozen:
            i1[name] = 0 <= off.step_ps - cell["off_step_ps"] <= late_ps
        for selected in FIVE_ARMS:
            one = ran[name, selected]
            if selected != "off":
                i2[f"{name}-{selected}"] = one.step_ps - off.step_ps == added_ps(
                    cell["placement"], selected
                )
                i3[f"{name}-{selected}"] = one.files == off.files and (
                    without_the_arm(one) == without_the_arm(off)
                )
            rates = {one.locality.nvlink_bandwidth_bytes_per_second}
            if one.timing is not None:
                rates |= {one.timing.bandwidth_bytes_per_second}
            i4[f"{name}-{selected}"] = rates == {cell["nvlink"]} and (
                name in related
                or local_ps(one) == cell["local_ps"]
                and 0 <= sum(one.locality.fabric_phase_service_ps) - cell["fabric_ps"] <= late_ps
            )
    for (placement, phases), selected in product(coupled.items(), charged):
        for phase, wanted in phases.items():
            off = ran[f"{placement}-{phase}-{FLUID}-400g-450", "off"]
            one = ran[placement, phase, selected]
            label = f"{placement}-{phase}-{selected}"
            c1[label] = (
                one.step_ps - off.step_ps == added_ps(placement, selected) + wanted["rate_adds_ps"]
            )
            c2[label] = (local_ps(one), one.timing.bandwidth_bytes_per_second) == (
                wanted["local_ps"],
                WORKLOAD["fitted_bytes_per_second"],
            )
    return {
        "families": {
            "I1": verdict(i1),
            "I2": verdict(
                i2,
                step_ps={
                    name: {selected: ran[name, selected].step_ps for selected in FIVE_ARMS}
                    for name in frozen | related
                },
            ),
            "I3": verdict(i3),
            "I4": verdict(i4),
            "C1": verdict(
                c1,
                step_ps={
                    f"{placement}-{phase}": {
                        selected: ran[placement, phase, selected].step_ps for selected in charged
                    }
                    for placement, phases in coupled.items()
                    for phase in phases
                },
            ),
            "C2": verdict(c2),
        }
    }


# Family P: the propagation of every round


class Collective(NamedTuple):
    """What a step recorded for one collective."""

    entry: Any
    network_ps: int
    whole_ps: int


def collectives_of(one: Ran) -> Iterator[Collective]:
    for entry in one.timing.executed_collectives:
        parts = [
            part
            for part in one.timing.artifacts
            if part.collective_operation_id == entry.collective_operation_id
        ]
        yield Collective(
            entry,
            sum(part.fabric_transport_ps for part in parts),
            sum(part.composed_service_ps for part in parts),
        )


def bytes_ps(wanted: dict[str, Any], network: str, gbps: int) -> int:
    """The time of a collective on the network that its bytes take."""

    size = wanted["fabric_bytes_per_round"]
    if size and network == PACKETS:
        size += 64 * -(-size // 4096) + 4160
    return wanted["rounds"] * size * 8000 // gbps


def propagation_lane() -> Answer:
    frozen = EXPECTED["propagation"]
    booked, steps = frozen["booked"], frozen["deduplicated_steps_400g_fluid_ps"]
    planned = {
        placement: LAYERS
        * [one for one in entry["collectives"] for _ in range(one["per_layer"])]
        for placement, entry in booked.items()
    }
    eight_bytes = {
        "placement": "two-nodes-tp2",
        "tokens": 1,
        "dims": replace(DENSE, hidden_size=4, num_heads=1, num_kv_heads=1, head_size=4),
        "collective_latency_profile": SOCKET.profile_id,
        **DECLARED,
    }
    deductions = {
        "per_round": DEDUPLICATED | PER_ROUND,
        "per_collective": DEDUPLICATED,
        "without": {},
    }
    jobs: dict[Any, dict[str, Any]] = {
        ("booked", placement, network, gbps, how): {
            "placement": placement,
            "network": network,
            "gbps": gbps,
            **arm(CROSS, "upper"),
            **DECLARED,
            **booking,
        }
        for placement, network, gbps, (how, booking) in product(
            booked, (FLUID, PACKETS), RATES, BOOKINGS.items()
        )
    }
    #: the profile of each deduplicated run, by the name that the frozen numbers use
    sources = {"local": arm(CROSS, "lower"), "provisional": arm(CROSS, "upper")}
    deduplicated = [
        *product(steps, sources.items()),
        ("two-nodes-tp2", ("socket", arm(MEASURED, "upper"))),
    ]
    jobs |= {
        ("deduplicated", placement, source, how): {
            "placement": placement,
            **options,
            **DECLARED,
            **DEDUPLICATED,
            **booking,
        }
        for (placement, (source, options)), (how, booking) in product(
            deduplicated, BOOKINGS.items()
        )
    }
    jobs |= {
        ("eight-bytes", network, how): {"network": network, **eight_bytes, **options}
        for network, (how, options) in product((FLUID, PACKETS), deductions.items())
    }
    ran = run_all(jobs)

    p1 = {}
    for placement, network, gbps, how in product(booked, (FLUID, PACKETS), RATES, BOOKINGS):
        holds = []
        found = collectives_of(ran["booked", placement, network, gbps, how])
        for one, wanted in zip(found, planned[placement], strict=True):
            pairwise = wanted["collective"] == "all-to-allv"
            waited_ps = one.network_ps - bytes_ps(wanted, network, gbps)
            late_ps = waited_ps - wanted["booked_per_round_ps"]
            holds.append(
                one.entry.participant_count == wanted["width"]
                and one.entry.realized_propagation_ps == wanted[f"booked_{how}_ps"]
                and (
                    (pairwise and network == PACKETS)
                    or 0 <= late_ps <= (WORKLOAD["all_to_all_rounding_ps"] if pairwise else 0)
                )
            )
        p1[f"{placement}-{network}-{gbps}g-{how}"] = all(holds)

    p2: dict[str, bool] = {}
    #: what a ring of one width costs beyond its bytes, from the recorded times
    rings: dict[str, Any] = defaultdict(lambda: defaultdict(dict))
    exchanges: dict[str, Any] = defaultdict(dict)
    for (placement, (source, _)), how in product(deduplicated, BOOKINGS):
        one = ran["deduplicated", placement, source, how]
        if source in sources:
            frozen_ps = steps[placement][how][{"local": "lower", "provisional": "upper"}[source]]
            p2[f"{placement}-{source}-{how}"] = (
                0 <= one.step_ps - frozen_ps <= ROUNDING_PS.get(placement, 0)
            )
        for found, wanted in zip(collectives_of(one), planned[placement], strict=True):
            charged_ps = found.entry.collective_base_latency_ps
            if wanted["collective"] == "all-to-allv":
                exchanges[source].setdefault(how, set()).add(charged_ps)
            elif found.network_ps:
                width = str(wanted["width"])
                total_ps = charged_ps + found.network_ps - bytes_ps(wanted, FLUID, 400)
                rings[source][width].setdefault(how, set()).add(
                    (charged_ps, total_ps, found.entry.realized_fixed_cost_ps)
                )
    p3 = {}
    for source, widths in frozen["deduplicated_ring"].items():
        for width, wanted in widths.items():
            for how in BOOKINGS:
                charged = {charged_ps for charged_ps, _, _ in rings[source][width][how]}
                totals = {total_ps for _, total_ps, _ in rings[source][width][how]}
                label = f"{source}-{width}-{how}"
                p2[f"{label}-surcharge"] = charged == {wanted[f"surcharge_{how}_ps"]}
                p2[f"{label}-total"] = totals == {wanted[f"total_{how}_ps"]}
            stated_ps = {
                "local": PROVISIONAL.base_latency_band_ps(int(width))[0],
                "provisional": PROVISIONAL.base_latency_ps(int(width)),
                "socket": SOCKET.base_latency_ps(2),
            }[source]
            [(_, total_ps, booked_ps)] = rings[source][width]["per_round"]
            p3[f"{source}-{width}"] = stated_ps == total_ps == booked_ps
    p3["low-edge"] = frozen["provisional_band_low_edge_ps"] == {
        str(width): PROVISIONAL.base_latency_band_ps(width)[0]
        for width in PROVISIONAL.supported_participant_counts
    }

    anchor = frozen["measured_8_byte_all_reduce"]
    took = {
        how: {
            network: sorted({c.whole_ps for c in collectives_of(ran["eight-bytes", network, how])})
            for network in (FLUID, PACKETS)
        }
        for how in deductions
    }
    percent_more = {
        how: round(100 * times[FLUID][0] / anchor["measured_ps"] - 100, 2)
        for how, times in took.items()
    }
    return {
        "families": {
            "P1": verdict(p1),
            "P2": verdict(
                p2,
                step_ps={
                    f"{placement}-{source}-{how}": ran["deduplicated", placement, source, how].step_ps
                    for (placement, (source, _)), how in product(deduplicated, BOOKINGS)
                },
                ring_beyond_its_bytes_ps={
                    source: {
                        width: {how: sorted(t for _, t, _ in found) for how, found in hows.items()}
                        for width, hows in widths.items()
                    }
                    for source, widths in rings.items()
                },
                exchange_surcharge_ps={
                    source: {how: sorted(charges) for how, charges in hows.items()}
                    for source, hows in exchanges.items()
                },
            ),
            "P3": verdict(p3),
            "P4": verdict(
                {
                    f"{network}-as-measured": took["per_round"][network] == [ps]
                    for network, ps in anchor["simulated_ps_400g"].items()
                }
                | {
                    "once-per-collective": round(percent_more["per_collective"]) == 5,
                    "without-a-deduction": round(percent_more["without"]) == 10,
                },
                all_reduce_ps=took,
                percent_more_than_measured=percent_more,
            ),
        }
    }


# Family M: the measured envelope


def envelopes_lane() -> Answer:
    def tables(name: str) -> dict[str, dict[str, list[int]]]:
        envelope = resolve_collective_fixed_cost_envelope(name)
        widths = envelope.supported_participant_counts
        return {
            "bracket_ps": {str(width): list(envelope.bracket_ps(width)) for width in widths},
            "realized_bracket_ps": {
                str(width): list(envelope.realized_bracket_ps(width)) for width in widths
            },
        }

    frozen, measured = EXPECTED["envelopes"], resolve_collective_fixed_cost_envelope(MEASURED)
    new = frozen[MEASURED]
    m2 = {name: table == new[name] for name, table in tables(MEASURED).items()} | {
        "profiles": (new["lower_profile"], new["upper_profile"])
        == (measured.lower_profile.profile_id, measured.upper_profile.profile_id),
        "participant_counts": list(measured.supported_participant_counts)
        == new["participant_counts"],
        "source_payload_bytes": list(measured.source_payload_bounds) == new["source_payload_bytes"],
        "ring": {"2": list(measured.realized_bracket_ps(2, fabric_rounds=2))}
        == new["realized_bracket_of_a_ring_ps"],
    }
    cells = {
        (network, gbps, column): wanted
        for network, rates in new["step_ps"].items()
        for gbps, columns in rates.items()
        for column, wanted in columns.items()
    }
    ran = run_all(
        {
            (network, gbps, column): {
                "placement": "two-nodes-tp2",
                "network": network,
                "gbps": int(gbps),
                **arm(MEASURED, column.split("_")[0]),
                **DECLARED,
                **(DEDUPLICATED | PER_ROUND if column.endswith("deduplicated_per_round") else {}),
            }
            for network, gbps, column in cells
        }
    )
    steps: dict[str, dict[str, int]] = defaultdict(dict)
    for (network, gbps, column), one in ran.items():
        steps[f"{network}-{gbps}g"][column] = one.step_ps
    return {
        "families": {
            "M1": verdict(
                {
                    f"{name}-{table}": found == frozen[name][table]
                    for name in (INTRA, CROSS)
                    for table, found in tables(name).items()
                }
            ),
            "M2": verdict(m2),
            "M3": verdict(
                {
                    f"{network}-{gbps}g-{column}": ran[network, gbps, column].step_ps == wanted
                    for (network, gbps, column), wanted in cells.items()
                },
                step_ps=steps,
            ),
        }
    }


# Refusals


def refused_step(
    words: Iterable[str], placement: str, tokens: int = WORKLOAD["tokens"]["prefill"], **options: Any
) -> bool:
    """The sink refuses the step before it writes a file."""

    with tempfile.TemporaryDirectory() as folder:
        sink = HtsimStepSink(config(Path(folder), placement, **options))
        return refused(words, lambda: sink(step(tokens))) and not any(Path(folder).iterdir())


def rounds_in_order(envelope: CollectiveFixedCostEnvelope, width: int) -> int | None:
    """The most rounds whose propagation can be deducted before the arms meet."""

    deducted = envelope.with_propagation_deduplication()
    for rounds in range(1, 100):
        if message_of(lambda n=rounds: deducted.realized_bracket_ps(width, fabric_rounds=n)):
            return rounds - 1
    return None


def refusals_lane() -> Answer:
    def select(**options: Any) -> Callable[[], Any]:
        def build() -> None:
            with tempfile.TemporaryDirectory() as folder:
                config(Path(folder), "two-nodes-tp2", **options)

        return build

    def envelope(lower: Any, upper: Any, coverage: str = "intersection") -> Callable[[], Any]:
        return lambda: CollectiveFixedCostEnvelope(
            "test", "a test", lower, upper, coverage=coverage
        )

    declared, measured = arm(INTRA, "lower") | DECLARED, resolve_collective_fixed_cost_envelope(MEASURED)
    another_rate = {"nvlink_bandwidth_bytes_per_second": 900_000_000_000}
    calibration = REPOSITORY / "examples/nccl_protocol_model_v1/calibration/models.json"
    model = NcclRingProtocolModel.from_json(json.loads(calibration.read_text(encoding="utf-8"))[0])
    with_protocol = CollectiveLatencyProfile(
        profile_id="with-protocol",
        bandwidth_bytes_per_second=model.endpoint_rate_bytes_per_second,
        participant_latency_ps=((model.width, model.startup_ps),),
        source_payload_bytes_min=model.payload_min_bytes,
        source_payload_bytes_max=model.payload_max_bytes,
        propagation_reference_ps=0,
        protocol_models=((model.width, model),),
        protocol_arm="central",
    )
    other_payload = replace(
        PROVISIONAL, source_payload_bytes_min=300_000, source_payload_bytes_max=400_000
    )
    #: a cheap arm without transport, below one that the second round of a ring deducts
    software_ps = tuple((width, 8_000_000) for width in (2, 4, 8))
    software = replace(
        COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
        profile_id="software-only",
        participant_latency_ps=software_ps,
        provenance=replace(
            COLLECTIVE_FIXED_COST_FLOOR_PROFILE.provenance,
            participant_latency_band_ps=tuple((width, ps, ps) for width, ps in software_ps),
        ),
    )
    reversing = arm(envelope(software, LOCAL)(), "upper") | DEDUPLICATED
    both_arms = ("lower", "upper")
    shared_payload = {"placement": "two-nodes-tp2", "tokens": 32, **DECLARED}
    ran = run_all({name: shared_payload | arm(MEASURED, name) for name in both_arms})
    ran["reversing"] = run_all({0: {"placement": "two-nodes-tp2", **reversing}})[0]

    no_fixed_cost = ("qualify a fixed cost",)
    controls = {
        "R1": {
            "declared-rate-without-a-fixed-cost": refused(no_fixed_cost, select(**DECLARED)),
            "booking-without-a-fixed-cost": refused(no_fixed_cost, select(**PER_ROUND)),
            "legacy-profile": refused(
                no_fixed_cost, select(collective_latency_profile="legacy", **DECLARED)
            ),
            "unknown-rate": refused(
                ("collective_endpoint_rate must be one of",),
                select(**arm(INTRA, "lower"), collective_endpoint_rate="arm"),
            ),
            "booking-that-is-no-bool": refused(
                ("must be a bool",),
                select(**arm(INTRA, "lower"), collective_propagation_per_round=1),
                TypeError,
            ),
        },
        "R2": {
            "another-rate": refused(
                ("owns its bandwidth; do not also override",),
                select(**arm(INTRA, "lower"), **another_rate),
            ),
            "packet-network": refused(
                ("currently requires profile='rnic-nn-fluid'",),
                select(**arm(INTRA, "lower"), network=PACKETS),
            ),
            "declared-accepts-both": message_of(select(**declared, **another_rate)) is None
            and message_of(select(**declared, network=PACKETS)) is None,
        },
        "R3": {
            name: refused(
                ("on top of a null network", "rnic-cn"),
                select(**arm(CROSS, name), **DECLARED, network="rnic-cn"),
            )
            for name in both_arms
        },
        "R4": {
            "protocol-model": refused(
                ("with-protocol", "owns the service of its bytes"),
                select(collective_latency_profile=with_protocol, **DECLARED),
            )
        },
        "R5": {
            "widths": refused(
                ("must support the same participant counts",),
                envelope(narrowed(LOCAL, (2,), cheaper_ps=1), LOCAL, "identical"),
            ),
            "measured-arms": refused(
                ("must share bandwidth_bytes_per_second",), envelope(PROVISIONAL, SOCKET, "identical")
            ),
        },
        "R6": {
            "unknown-coverage": refused(
                ("coverage must be one of",), envelope(LOCAL, PROVISIONAL, "union")
            ),
            "no-common-width": refused(
                ("share no participant count",), envelope(narrowed(LOCAL, (4, 8)), SOCKET)
            ),
            "no-common-payload": refused(
                ("share no source payload",), envelope(LOCAL, other_payload)
            ),
            "lower-arm-not-cheaper": refused(
                ("does not bracket participant count 2",), envelope(SOCKET, PROVISIONAL)
            ),
        },
        "R7": {
            f"{ask}-{width}": refused(
                (f"{lacking} arm has no anchor", f"participant count {width}"),
                lambda a=ask, w=width: getattr(measured, a)(w),
            )
            for ask in ("bracket_ps", "realized_bracket_ps")
            for width, lacking in ((4, "upper"), (8, "upper"), (16, "lower"))
        }
        | {
            f"sink-{name}": refused_step(
                ("upper arm has no anchor", "participant count 4"),
                "two-nodes-tp4",
                **arm(MEASURED, name),
                **DECLARED,
            )
            for name in both_arms
        },
        "R8": {
            f"sink-{name}": refused_step(
                ("lower arm has no anchor", "endpoint_bytes 270336"),
                "two-nodes-tp2",
                33,
                **arm(MEASURED, name),
                **DECLARED,
            )
            for name in both_arms
        }
        | {
            f"largest-shared-payload-{name}": ran[name].timing.executed_collectives[
                0
            ].critical_endpoint_bytes
            == 262_144
            for name in both_arms
        },
        "R9": {
            name: refused(("different endpoint rates", "declared"), select(**arm(MEASURED, name)))
            for name in both_arms
        }
        | {"off-is-accepted": message_of(select(**arm(MEASURED, "off"))) is None},
        # as frozen: the measured envelope is one whose arms change places
        "R10": {
            f"measured-envelope-{name}": message_of(
                select(**arm(MEASURED, name), **DECLARED, **DEDUPLICATED, **PER_ROUND)
            )
            is not None
            for name in both_arms
        },
    }
    lasting = {
        name: {
            str(width): rounds_in_order(resolve_collective_fixed_cost_envelope(name), width)
            for width in resolve_collective_fixed_cost_envelope(name).supported_participant_counts
        }
        for name in (INTRA, CROSS, MEASURED)
    }
    return {
        "refusal_controls": {name: verdict(checks) for name, checks in controls.items()},
        "after_the_freeze": {
            "order-over-the-rounds-of-a-collective": verdict(
                {
                    "reversing-arms-refused-over-a-ring": refused_step(
                        ("does not bracket participant count 2 over 2 rounds",),
                        "two-nodes-tp2",
                        **reversing,
                        **PER_ROUND,
                    ),
                    "the-same-arms-run-with-one-deduction": ran["reversing"].step_ps > 0,
                    "no-shipped-arms-meet-over-a-ring": all(
                        rounds is None or rounds >= 2 * (int(width) - 1)
                        for widths in lasting.values()
                        for width, rounds in widths.items()
                    ),
                },
                most_rounds_in_order=lasting,
            )
        },
    }


LANES: dict[str, Callable[[], Answer]] = {
    "isolation": isolation_lane,
    "propagation": propagation_lane,
    "envelopes": envelopes_lane,
    "refusals": refusals_lane,
}


def main(lanes: dict[str, Callable[[], Answer]]) -> None:
    lane, folder = sys.argv[1], Path(sys.argv[2])
    folder.mkdir(parents=True)
    write_answer(folder, lanes[lane]())


if __name__ == "__main__":
    main(LANES)
