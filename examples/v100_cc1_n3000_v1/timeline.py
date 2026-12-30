"""Create an offline, time-down resource view for connected CC1 captures."""

import argparse
import json
from pathlib import Path

from . import graph, live, retime, strict

TEMPLATE = Path(__file__).with_name("timeline.template")


def sender_schedule(w):
    """Use the same rank order and time units as replay."""
    return {
        "paired": bool(w.paired),
        "append": w.append_bytes,
        "send": w.slots_ns,
        "offsets": w.sender_offsets_ns,
        "waveTicks": live.paired_wave(w.image_id)[0] if w.paired else 0,
    }


def series(row):
    stats = live.summarize(row)
    if stats["missed"]:
        raise ValueError("missed timetable")
    groups = []
    image = row[0].image_id
    if image:
        strict.shape(row)
    for w in row:
        if image:
            bits, _ = strict.site(w)
        else:
            bits = graph.site(w) if w.site_mask is not None else w.kernel_mask
        groups.append(
            {
                "id": w.group,
                "key": w.key,
                "start": w.release_ns,
                "budget": w.budget_ns,
                "arm": w.arm_ns,
                "lead": w.lead_cycles * live.TICK_NS,
                "drain": w.drain_cycles * live.TICK_NS,
                "join": w.join_cycles * live.TICK_NS,
                "end": w.arm_ns + w.reserved_ns,
                "advance": w.overlap_ns,
                "prearm": w.prearm_ns,
                "direct": w.key in graph.FAMILY and bool(bits & (graph.DIRECT | graph.SPARSE_PAGE)),
                "count": w.groups,
                "slot": w.slot_cycles * live.TICK_NS,
                "size": w.payload_bytes,
                "gpu": w.ranks_ns,
                "dispatch": w.dispatch_ns,
                "post": w.key in graph.FAMILY and bool(w.groups and bits & graph.PUSH),
                # Keep all bits even when IDs exceed JavaScript's safe integer range.
                "mask": str(bits) if image else bits,
                "variant": str(w.variant_id),
                **sender_schedule(w),
            }
        )
    return {
        "total": stats["last_tag_ns"],
        "period": stats["scheduled_ns"],
        "slack": stats["min_slack_ns"],
        "reserved": stats["reserved_ns"],
        "overlap": stats.get("overlap_ns", 0),
        "target": strict.TARGET_NS if image else live.TARGET_NS,
        "image": str(image) if image else "",
        "type": "Tied" if row[0].tied else "Dense",
        "groups": groups,
    }


def render(destination, campaigns, default):
    data = {}
    for name, steps in campaigns.items():
        summary = retime.report(steps)
        if steps[0][0].image_id:
            summary["implementation"] = [str(v) for v in summary["implementation"]]
        data[name] = {"summary": summary, "steps": [series(row) for row in steps]}
    if default not in data:
        raise ValueError("missing default capture")
    payload = json.dumps({"runs": data, "pick": default}, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    destination.write_text(
        TEMPLATE.read_text(encoding="utf-8").replace("/*CAPTURES*/null", payload), encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--default", required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--pipeline", action="store_true", help="Add the pipelined hardware steps")
    source.add_argument("--strict", type=Path, help="Use only this image-specific capture CSV")
    a = p.parse_args()
    if a.strict:
        runs = strict.campaigns(a.strict)
    else:
        runs = retime.campaigns(graph.DATA)
        runs["run43"] = retime.campaigns(graph.reshape.DATA)["run43"]
    if a.pipeline:
        from . import pipeline

        runs.update(pipeline.campaigns())
    render(a.output, runs, a.default)
