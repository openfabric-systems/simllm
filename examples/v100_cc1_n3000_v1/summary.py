"""Print a compact comparison for the five eight-rank design points."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

from .model import OBS, Config
from .run import CASES, replay


def comparison():
    ceiling = int(OBS["slots"]["low_dec"]["max8_pair_ns"]["max"])
    result = {}
    for key, changes in CASES.items():
        config = Config(**changes)
        row, _, _ = replay(config)
        budget = config.budget

        def price(config=config, **kwargs):
            return replay(replace(config, **kwargs))[0]["period_ns"]

        result[key] = {
            "archive_ns": price(scalar=False, ffn_ns=None) if key != "packed" else None,
            "refit_pair_only_ns": price(scalar=False),
            "model_ns": row["period_ns"],
            "upper_sample_ns": price(ffn_ns=ceiling),
            "two_issue_cycles_ns": price(issue_gap=2),
            "ddr12_ns": price(delivered=12),
            "gpu_entries": row["gpu_entries"],
            "wire_windows": row["wire_windows"],
            "mixers": row["mixers"],
            "routers": row["routers"],
            "refill_peak_gbps": round(row["peak_refill_gbps"], 6),
            "components_ns": row["components_ns"],
            "total_partial": asdict(budget.total),
            "margin75": asdict(budget.margin75),
            "generic_codec_lut6": budget.codec_lut6,
            "screen": row["screen"],
            "integrated_fit": row["integrated_fit"],
        }
    return result


if __name__ == "__main__":
    print(json.dumps(comparison(), indent=2))
