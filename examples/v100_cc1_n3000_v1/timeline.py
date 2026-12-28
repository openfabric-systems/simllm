"""Create an offline, time-down resource view for connected CC1 captures."""

import argparse
import json
from pathlib import Path

from . import graph, live, retime

TEMPLATE = Path(__file__).with_name("timeline.template")


def series(row):
    stats = live.summarize(row)
    if stats["missed"]:
        raise ValueError("missed timetable")
    groups = []
    for w in row:
        bits = graph.site(w) if w.site_mask is not None else w.kernel_mask
        groups.append(
            {
                "id": w.group,
                "key": w.key,
                "start": w.release_ns,
                "budget": w.budget_ns,
                "arm": w.arm_ns,
                "lead": w.lead_cycles * 6,
                "drain": w.drain_cycles * 6,
                "join": w.join_cycles * 6,
                "count": w.groups,
                "slot": w.slot_cycles * 6,
                "size": w.payload_bytes,
                "gpu": w.ranks_ns,
                "dispatch": w.dispatch_ns,
                "post": bool(w.groups and bits & graph.PUSH),
                "mask": bits,
            }
        )
    return {
        "total": stats["last_tag_ns"],
        "period": stats["scheduled_ns"],
        "slack": stats["min_slack_ns"],
        "reserved": stats["reserved_ns"],
        "type": "Tied" if row[0].tied else "Dense",
        "groups": groups,
    }


def render(destination, campaigns, default):
    data = {
        k: {"summary": retime.report(steps), "steps": [series(row) for row in steps]}
        for k, steps in campaigns.items()
    }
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
    a = p.parse_args()
    runs = retime.campaigns(graph.DATA)
    runs["run43"] = retime.campaigns(graph.reshape.DATA)["run43"]
    render(a.output, runs, a.default)
