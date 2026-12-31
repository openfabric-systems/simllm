"""Families O1 and O2: what the step sink reports without the new selections.

    python off_path.py CODE_ROOT FOLDER [--name-the-defaults]

``run_study.py`` starts this with the packages of the freeze commit, with those of
this tree, and with those of this tree and the new selections at their defaults, and
compares the files. Nothing else here may use a name that the freeze commit does not
have.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
from collections.abc import Iterator
from itertools import product
from pathlib import Path
from typing import Any

from study_io import CROSS, FIVE_ARMS, INTRA, arm, message_of

CODE_ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(CODE_ROOT))

from workload import FLUID, PACKETS, PLACEMENTS, WORKLOAD, config, narrowed, run_all

import simllm
from simllm.core.step_io import step_result_to_json
from simllm.traffic import (
    A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE,
    B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE,
    B200_NCCL_2_27_LOCAL_FIRSTPARTY_PROFILE,
    B200_NCCL_2_27_LOCAL_PROFILE,
    COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
    CROSS_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE,
    INTRA_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE,
    CollectiveFixedCostEnvelope,
)

NAMED = (
    {"collective_endpoint_rate": "profile", "collective_propagation_per_round": False}
    if "--name-the-defaults" in sys.argv[3:]
    else {}
)
PROFILES = (
    COLLECTIVE_FIXED_COST_FLOOR_PROFILE,
    B200_NCCL_2_27_LOCAL_PROFILE,
    B200_NCCL_2_27_LOCAL_FIRSTPARTY_PROFILE,
    B200_NCCL_2_27_CROSS_NODE_PROVISIONAL_PROFILE,
    A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE,
)
DEDUPLICATED = (
    INTRA_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE,
    CROSS_NODE_COLLECTIVE_FIXED_COST_DEDUP_ENVELOPE,
)


def configurations() -> Iterator[tuple[str, dict[str, Any]]]:
    """Every selection that the freeze commit accepts, on every placement."""

    charged = {name: options for name, options in FIVE_ARMS.items() if name != "off"}
    for placement, place in PLACEMENTS.items():
        widths = {place["tp"], place["tp"] * place["dp"]}
        bare = {
            profile.profile_id: {"collective_latency_profile": profile.profile_id}
            for profile in PROFILES
            if widths <= set(profile.supported_participant_counts)
        }
        #: one profile does not say how much of it is transport
        whole = {p.profile_id for p in PROFILES if not p.source_transport_ps}
        for name, options in (charged | bare).items():
            yield f"{placement}-{name}", {"placement": placement, **options}
            if name not in whole:
                yield f"{placement}-{name}-deduplicated", {
                    "placement": placement,
                    "deduplicate_backend_propagation": True,
                    **options,
                }
        for envelope, name in product(DEDUPLICATED, ("lower", "upper")):
            yield f"{placement}-{envelope.envelope_id}-{name}", {
                "placement": placement,
                **arm(envelope.envelope_id, name),
            }
        for network, (name, options) in product(
            (FLUID, PACKETS), {"no-envelope": {}, "off": FIVE_ARMS["off"]}.items()
        ):
            yield f"{placement}-{name}-{network}", {
                "placement": placement,
                "network": network,
                **options,
            }
        yield f"{placement}-decode-cross-upper", {
            "placement": placement,
            "tokens": WORKLOAD["tokens"]["decode"],
            **FIVE_ARMS["cross-upper"],
        }


def refusals() -> dict[str, str | None]:
    """What the freeze commit says to the selections that it does not accept."""

    def sink(**options: Any):
        with tempfile.TemporaryDirectory() as folder:
            config(Path(folder), "two-nodes-tp2", **options, **NAMED)

    def envelope(lower: Any, upper: Any):
        return lambda: CollectiveFixedCostEnvelope("test", "a test", lower, upper)

    local, socket = B200_NCCL_2_27_LOCAL_PROFILE, A100_NCCL_2_31_CROSS_NODE_SOCKET_PROFILE
    twice = {"nvlink_bandwidth_bytes_per_second": WORKLOAD["nvlink_bytes_per_second"][1]}
    charged = {
        "intra-lower": arm(INTRA, "lower"),
        "cross-upper": arm(CROSS, "upper"),
        "profile": {"collective_latency_profile": local.profile_id},
    }
    said = {}
    for name, options in charged.items():
        said[f"{name}-with-another-rate"] = message_of(lambda o=options: sink(**o, **twice))
        for network in (PACKETS, "rnic-cn"):
            said[f"{name}-on-{network}"] = message_of(
                lambda o=options, n=network: sink(**o, network=n)
            )
    said["arms-with-different-widths"] = message_of(
        envelope(narrowed(local, (2,), cheaper_ps=1), local)
    )
    said["arms-with-different-rates"] = message_of(envelope(local, socket))
    return said


def main() -> None:
    if not Path(simllm.__file__).resolve().is_relative_to(CODE_ROOT):
        raise RuntimeError(f"{simllm.__file__} is not the code of {CODE_ROOT}")
    target = Path(sys.argv[2])
    target.mkdir(parents=True)
    texts = {"refusals": refusals()}
    ran = run_all({name: options | NAMED for name, options in configurations()})
    for name, one in ran.items():
        timing = one.timing
        texts[f"step-{name}"] = {
            "result": step_result_to_json(one.result),
            "outcome": dataclasses.asdict(one.outcome),
            "locality": dataclasses.asdict(one.locality),
            "timing": None if timing is None else timing.to_locality_record(),
            "ledger": [] if timing is None else list(map(repr, timing.executed_collectives)),
            "files": one.files,
        }
    for name, value in texts.items():
        text = json.dumps(value, indent=1, sort_keys=True)
        (target / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
