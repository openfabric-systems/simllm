"""Work out what the study of KV swaps and transfers must find.

It uses the published rates of three machines and whole numbers, and nothing of the
repository. The two times of each ``restore`` cell under ``today`` are the exception: the
code before the change gave them, and this program only builds on them.

    python predict.py           compare with expectations.json
    python predict.py --write   write the predicted parts into it
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

EXPECTATIONS = Path(__file__).with_name("expectations.json")
PS = 10**12


def ceil_div(value: int, by: int) -> int:
    return -(-value // by)


def wire_ps(size: int, rate: int) -> int:
    """Time of ``size`` bytes at ``rate`` bytes per second."""

    return ceil_div(size * PS, rate)


def copy_ps(size: int, rate: int, setup_ps: int = 0) -> int:
    """Time of a copy engine whose clock moves one byte per cycle."""

    return ceil_div((ceil_div(setup_ps * rate, PS) + size) * PS, rate)


class Clock:
    """Times of the operations of one graph, each on the resources that it occupies."""

    def __init__(self) -> None:
        self.free: dict[str, int] = {}
        self.rows: dict[str, list[int]] = {}

    def run(self, name: str, duration: int, *uses: str, after: int = 0) -> int:
        """Start as soon as the operation is ready and all of its resources are free."""

        start = max([after, *(self.free.get(resource, 0) for resource in uses)])
        for resource in uses:
            self.free[resource] = start + duration
        self.rows[name] = [start, start + duration]
        return start + duration


def movements(frozen: dict[str, Any]) -> dict[str, Any]:
    """One request writes its KV, and the blocks then go to every place one after the other."""

    cells = {}
    for machine, rates in frozen["machines"].items():
        for tokens in frozen["movement_tokens"]:
            for overheads in (False, True):
                if overheads and tokens != frozen["overheads"]["tokens"]:
                    continue
                extra = frozen["overheads"] if overheads else {}
                setup = extra.get("copy_setup_ps", 0)
                launch = extra.get("launch_service_ps", 0)
                delivery = extra.get("completion_delivery_ps", 0)
                size = tokens * frozen["kv"]["bytes_per_token"]
                memory = wire_ps(size, rates["memory"])
                work = [
                    ("allocate", None),
                    ("write", memory),
                    ("to-host", copy_ps(size, rates["host"], setup)),
                    ("from-host", copy_ps(size, rates["host"], setup)),
                    ("to-gpu-in-node", wire_ps(size, rates["nvlink"])),
                    ("to-gpu-in-other-node", wire_ps(size, rates["network"])),
                    ("release", None),
                ]
                rows, before = {}, 0
                for index, (name, duration) in enumerate(work):
                    start = max(before, (index + 1) * launch)
                    before = start if duration is None else start + duration + delivery
                    rows[name] = [start, start + (duration or 0), before]
                cells[f"{machine}-{tokens}{'-overheads' if overheads else ''}"] = {
                    "machine": machine,
                    "tokens": tokens,
                    "overheads": overheads,
                    "bytes": size,
                    "started_finished_completed_ps": rows,
                    "times_the_memory_time": {
                        name: round(duration / memory, 3)
                        for name, duration in work
                        if duration is not None and name != "write" and not overheads
                    },
                }
    return cells


def sharing(frozen: dict[str, Any]) -> dict[str, Any]:
    """Several operations that want the same resource, or do not."""

    rates = frozen["machines"]["h100"]
    size = frozen["sharing"]["tokens"] * frozen["kv"]["bytes_per_token"]
    kernel = frozen["sharing"]["kernel_ps"]
    host = copy_ps(size, rates["host"])
    inside = copy_ps(size, rates["memory"] // 2)
    near = wire_ps(size, rates["nvlink"])
    far = wire_ps(size, rates["network"])
    cells = {}

    def cell(name: str, *steps: tuple[Any, ...]) -> None:
        clock = Clock()
        for operation, duration, uses, *after in steps:
            clock.run(
                operation,
                duration,
                *uses,
                after=max((clock.rows[other][1] for other in after), default=0),
            )
        cells[name] = clock.rows

    # a copy holds its engine and the memory of its GPU, a kernel its GPU and the memory
    cell("one-engine", ("a-out", host, ["memory"]), ("b-out", host, ["memory"]))
    cell("two-engines", ("a-out", host, ["memory"]), ("b-out", host, ["memory"]))
    cell("out-and-in", ("a-out", host, ["memory"]), ("c-in", host, ["memory"]))
    cell("kernel-and-copy", ("kernel", kernel, ["memory"]), ("a-out", host, ["memory"]))
    cell("kernel-without-memory", ("kernel", kernel, ["gpu"]), ("a-out", host, ["memory"]))
    cell("copy-within", ("a-copy", inside, ["memory"]))
    # a send holds the port of the GPU that sends, and nothing else
    cell(
        "send-beside-kernels",
        ("a-send", near, ["link 0"]),
        ("kernel", kernel, ["memory"]),
        ("kernel-1", kernel, ["memory 1"]),
    )
    cell("two-sends", ("a-send", near, ["link 0"]), ("b-send", near, ["link 0"]))
    cell("two-senders", ("a-send", near, ["link 0"]), ("d-send", near, ["link 1"]))
    cell("two-far-sends", ("a-send", far, ["card 0"]), ("b-send", far, ["card 0"]))
    cell("two-far-senders", ("a-send", far, ["card 0"]), ("d-send", far, ["card 1"]))
    cell(
        "two-far-senders-one-receiver",
        ("a-send", far, ["card 0", "card 8"]),
        ("d-send", far, ["card 1", "card 8"]),
    )
    cell("from-host-memory", ("c-send", far, ["card 0"]))
    cell(
        "both-ends-ready",
        ("kernel", kernel // 2, ["memory"]),
        ("kernel-1", kernel, ["memory 1"]),
        ("a-send", near, ["link 0"], "kernel", "kernel-1"),
    )
    return cells


def handoff(frozen: dict[str, Any]) -> dict[str, Any]:
    """One GPU computes the prompt, another one the second token."""

    rates = frozen["machines"]["h100"]
    size = frozen["handoff"]["tokens"] * frozen["kv"]["bytes_per_token"]
    prefill, decode = frozen["handoff"]["prefill_ps"], frozen["handoff"]["decode_ps"]
    read = wire_ps(size, rates["memory"])
    return {
        name: {
            "ttft_ps": prefill,
            "tpot_ps": wire_ps(size, rate) + read + decode,
            "attribution_of_the_second_step_ps": {
                owner: wire_ps(size, rate), "kv_ps": read, "kernel_ps": decode
            },
        }
        for name, rate, owner in (
            ("near", rates["nvlink"], "collective_ps"),
            ("far", rates["network"], "nic_ps"),
        )
    }


def restore(frozen: dict[str, Any]) -> dict[str, Any]:
    """The second turn of a conversation whose first turn is in host memory."""

    cells = {}
    for name, cell in frozen["restore"].items():
        size = cell["held_tokens"] * frozen["kv"]["bytes_per_token"]
        kept, again = cell["today"]["kept_ttft_ps"], cell["today"]["computed_again_ttft_ps"]
        link = frozen["machines"][cell["machine"]]["host"]
        even = Fraction(size * PS, again - kept)
        slower, faster = int(even * Fraction(99, 100)), int(even * Fraction(101, 100)) + 1
        cells[name] = {
            "bytes": size,
            "swap_out_step_ps": copy_ps(size, link),
            "swapped_in_ttft_ps": kept + copy_ps(size, link),
            "times_faster_than_computing_again": round(
                (again - kept) / copy_ps(size, link), 2
            ),
            "break_even_bytes_per_second": int(even),
            "slower_link": {
                "bytes_per_second": slower,
                "ttft_ps": kept + copy_ps(size, slower),
                "winner": "compute again",
            },
            "faster_link": {
                "bytes_per_second": faster,
                "ttft_ps": kept + copy_ps(size, faster),
                "winner": "swap in",
            },
        }
        assert cells[name]["slower_link"]["ttft_ps"] > again > cells[name]["faster_link"]["ttft_ps"]
    return cells


def offload(frozen: dict[str, Any]) -> list[dict[str, Any]]:
    """One request leaves a full pool, and half of its blocks come back from a second pool.

    ``device`` and ``host`` count the live, the reclaimable and the free blocks.
    """

    rates = frozen["machines"]["h100"]
    block = frozen["kv"]["block_tokens"] * frozen["kv"]["bytes_per_token"]
    sizes = [frozen["offload"][name] for name in ("device_blocks", "host_blocks")]

    def memory(blocks: int) -> int:
        return wire_ps(blocks * block, rates["memory"])

    def copy(blocks: int) -> int:
        return copy_ps(blocks * block, rates["host"])

    rows = []
    for after, device, host, takes, stored, loaded in (
        ("a and b fill four blocks each", (8, 0), (0, 0), 2 * memory(4), 0, 0),
        ("b is stored and gives its blocks back", (4, 4), (4, 0), copy(4), 4, 0),
        ("a takes two of them and fills them", (6, 2), (4, 0), memory(2), 4, 0),
        ("a ends", (0, 8), (4, 0), 0, 4, 0),
        (
            "b finds two blocks, loads the other two and reads all",
            (4, 4), (0, 4), copy(2) + memory(4), 4, 2,
        ),
    ):
        rows.append(
            {
                "after": after,
                "device": [*device, sizes[0] - sum(device)],
                "host": [*host, sizes[1] - sum(host)],
                "takes_ps": takes,
                "device_transfer_bytes": stored * block,
                "host_transfer_bytes": loaded * block,
            }
        )
    return rows


def predict(frozen: dict[str, Any]) -> dict[str, Any]:
    return {
        "movements": movements(frozen),
        "sharing": sharing(frozen),
        "handoff": handoff(frozen),
        "restore": restore(frozen),
        "offload": offload(frozen),
    }


def main() -> None:
    frozen = json.loads(EXPECTATIONS.read_text(encoding="utf-8"))
    found = json.loads(json.dumps(predict(frozen["inputs"])))
    if sys.argv[1:] == ["--write"]:
        frozen["predicted"] = found
        text = json.dumps(frozen, indent=1) + "\n"
        EXPECTATIONS.write_text(text, encoding="utf-8", newline="\n")
    elif found != frozen["predicted"]:
        raise SystemExit("expectations.json does not follow from its inputs")


if __name__ == "__main__":
    main()
