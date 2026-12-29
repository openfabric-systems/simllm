"""Extract measured, warp-only alternatives with their complete exchange calendars."""

import re
from statistics import median

from . import live, pipeline, strict


def equivalent(keys, example):
    """Saturate measured layouts within a site, retaining arithmetic dependencies.

    The extractor accepts complete measured implementations. Rewriting a
    subterm alone never creates a price. The physical bank and image were
    checked when loading the observations.
    """
    from egglog import bindings

    families = {
        "dot": ("Dot", "DotLeaves"),
        "octet": (
            "OriginalMixer",
            "TimeMajor5",
            "TimeMajor8",
            "ByteLeaves",
            "ByteUpper",
            "TimeMajor5ByteUpper",
            "TimeMajor8ByteUpper",
            "ByteLeavesByteUpper",
        ),
        "leaf": (
            "Offset5",
            "Signed5",
            "Signed5Post",
            "First5",
            "First5Post",
            "ScaleLeafOne",
            "ScaleLeafTwo",
        ),
        "fused_up": ("SeparateRootUp", "FusedRootUpOne", "FusedRootUpTwo", "FusedRootUpFour"),
        "upper_rows": ("OneRow128", "OneRow64", "TwoRows32", "TwoRows128"),
        "upper_hint": ("OriginalUpper", "UpperQuarter", "UpperHalf", "UpperAll"),
        "lane_layout": ("OrderedLanes", "TransposeTwo", "TransposeFour"),
        "scaled_activation": ("ScaleCoefficient", "ScaleActivation"),
        "recoded_ffn": ("FfnOriginalBytes", "FfnPostFour", "FfnGateScaled"),
        "panel_layout": ("SequentialChannels", "SwizzledChannels"),
        "row_four": ("LookupParent", "LookupFour", "WidePairsFour", "VectorLatent"),
        "early_lower": ("OriginalLower", "HintFront", "HintFull", "SignedWarpTable"),
        "fold_quarter": (
            "OriginalFold",
            "QuarterPartials",
            "NormAtRoot",
            "QuarterPartialsNormAtRoot",
            "NormAtRoot64",
            "NormAtRoot128",
            "NormAtRoot256",
            "NormAtRoot512",
        ),
        "up": ("Pair", "Table", "Wide"),
        "axis": ("RegularInput", "JoinedInput", "PickJoined", "MaskJoined"),
        "gdn_suffix": (
            "OriginalRecurrent",
            "AffineInput",
            "AffinePage",
            "AffineBoth",
            "WarmQ4",
            "AffineInputWarmQ4",
            "WarmAffinePage",
            "WarmAffineBoth",
        ),
        "rank": (
            "Rank",
            "Sort",
            "FastRank",
            "FastSort",
            "HalfSort",
            "PackedSort",
            "SpanSort",
            "RmsSpan",
            "LateGate",
            "DeferredValue",
        ),
        "values": ("Values", "Neighbors", "OrderedKeysStripedValues"),
        "state": (
            "State",
            "StateTwo",
            "StateFour",
            "StateTile",
            "StateReload",
            "StatePrime",
            "StateShelf",
            "StatePlane",
            "StateLate",
            "TreePageOne",
            "TreePageTwo",
            "TreePageFour",
            "PackedTree",
            "PackedPlane",
            "PageVector8",
            "PageQuad8",
            "PageQuad16",
            "RelayTwo",
            "CarryFour",
            "TurnFour",
            "CarryFourK",
        ),
        "gate": (
            "Gate",
            "Dual",
            "Compact",
            "Tier",
            "DualTier",
            "RouteTail",
            "Prepack4",
            "PairElect",
        ),
        "wide": (
            "PlainPost",
            "WidePost",
            "PairedCoefficients",
            "PairedBlock",
            "VectorStore",
            "Lookup8",
            "HalfPair8",
        ),
        "co_grid": ("Separate", "CoGrid"),
        "split_kv": ("FusedKV", "SplitKV"),
        "vote": ("SeparateVote", "CombinedVote"),
        "sparse_gate": ("SeparateGate", "CombinedGate"),
        "packed": ("Single", "Parallel"),
        "keyed": ("DirectRoute", "KeyedRoute"),
        "delivery": ("Raw", "Appended"),
        "phase": ("FullRms", "ExchangeRms", *(f"Rms{i}{j}" for i in (1, 2, 4) for j in (1, 2, 4))),
        "post": ("Post2", "Post4", "Post8"),
        "page": ("Page", "DualPage", "TwoRows"),
        "sparse_page": ("PackedScale", "SignedSector"),
        "readers": ("OrderedKV", "SectorKV"),
        "sparse_tail": (
            "OriginalAttention",
            "JointFoldEight",
            "JointFoldFour",
            "TwoOrdinalKeys",
            "FourOrdinalKeys",
            "ColumnValuesFour",
            "ColumnValuesTwo",
            "XorRankKeys",
        ),
        "projection": (
            "NaturalUp",
            "Q4Inline",
            "Q4Split",
            "ByteInline",
            "ByteSplit",
            "Q4All",
            "Q4Vote",
            "Q4Separate",
            "OriginalVote",
        ),
        "stripe": ("Stripe32", "Stripe64", "Stripe128", "Stripe256"),
        "router": ("Router32", "Router64", "Router128", "Router256"),
        "lut": ("Lut32", "Lut64", "Lut128", "Lut256"),
        "ffn_slice": ("WholeGate", "OrdinalGate", "TwoResidues", "FourResidues"),
        "ffn_pull": (
            "OriginalOutput",
            "HintOutput",
            "BiasOutput",
            "HintBiasOutput",
            "BiasViewOutput",
            "HintBiasViewOutput",
        ),
        "ffn_stream": (
            "OriginalGate",
            "TwoPanelHalf",
            "FourPanelHalf",
            "OnePanelFloat",
            "TwoPanelFloat",
            "FourPanelFloat",
            "SharedFloat",
            "SharedFloatTwo",
        ),
        "gate_block": (
            "Gate32",
            "GateB128",
            "GateI128",
            "GateW128",
            "GateB256",
            "GateI256",
            "GateW256",
        ),
        "digit": ("Digit1", "Digit2"),
        "pick": ("Pick3", "Pick5", "Pick6"),
        "commit": ("LocalCommit", "WireCommit"),
    }
    constructors = " ".join(f"({op} Term)" for fam in families.values() for op in fam)
    laws = [
        f"(datatype Term (Input i64) {constructors})",
        "(relation Reference (i64 Term))",
        "(relation Observed (i64 i64 i64 Term))",
        "(relation Eligible (i64 i64 i64))",
        "(rule ((Observed i m v x) (Reference i x)) ((Eligible i m v)))",
    ]
    for first, *others in families.values():
        laws += [f"(rewrite ({first} x) ({alt} x))" for alt in others]

    def term(i, choices):
        out = f"(Input {i})"
        for name, family in families.items():
            code = choices.get(name, 0)
            if code >= len(family) or code < 0:
                raise ValueError("unknown physical variant")
            out = f"({family[code]} {out})"
        return out

    for i in range(len(example)):
        laws.append(f"(Reference {i} {term(i, {})})")
    for i, m, v in sorted(keys):
        kind = example[i].key
        choices = strict.lowering(kind, m, v)
        if bool(choices.get("delivery")) != bool(i and example[i - 1].paired):
            raise ValueError("incompatible return")
        laws.append(f"(Observed {i} {m} {v} {term(i, choices)})")
    laws += [f"(run {len(families) + 2})", f"(print-function Eligible {max(1, len(keys))})"]
    result = bindings.EGraph().parse_and_run_program("\n".join(laws))[-1]
    return {
        tuple(map(int, x.split())) for x in re.findall(r"\(Eligible ([0-9 ]+)\) ->", str(result))
    }


def early_grid(row, i):
    """Match the first load to the raw or appended delivery experiment."""
    w = row[i]
    if not w.advance_cycles or i + 1 == len(row):
        return False
    reader = row[i + 1]
    leaf = strict.lowering(reader.key, *strict.site(reader)).get("leaf", 0)
    if leaf not in (5, 6):
        return False
    if w.image_id in strict.SUM_IMAGES and w.paired:
        return not strict.qualified_pair(w, reader)
    # Run332 matched the final raw bytes yet consumed stale sums. Run343
    # paid the full return at 12 and used no more than 485 ticks elsewhere.
    return (
        w.image_id != 4
        or w.front_end != 21
        or w.paired
        or i == 12
        or leaf == 5
        or reader.key not in ("ffn_pair", "gdn_project")
        or w.advance_cycles > 485
    )


def visibility_exclusions(row):
    """Exclude unsafe producer releases, including unverified advances on new waves."""
    return tuple(
        i
        for i, w in enumerate(row)
        if strict.unqualified_wave(w)
        or early_grid(row, i)
        or (
            w.paired
            and (w.image_id == 4 or (w.advance_cycles and w.image_id not in strict.SUM_IMAGES))
        )
        or (
            w.image_id == 4
            and (
                (i == 8 and w.advance_cycles > 0)
                # Run243 failed exact sums despite every receipt being on time.
                or (i == 12 and w.variant_id == 852037 and w.advance_cycles > 0)
                or (w.key == "sparse_project" and w.advance_cycles > 400)
            )
        )
    )


def search(training, *, guard_ns, startup_ns, observed_edges=False):
    """Minimize the period from complete group prices and empirical allowances."""
    from ortools.sat.python import cp_model as cp

    if min(guard_ns, startup_ns) < 0:
        raise ValueError("negative allowance")
    menus = strict.price(training)
    example = next(iter(training.values()))[0]
    first = example[0]
    if first.front_end not in strict.COMMANDS:
        raise ValueError("unsupported command front end")
    # A shared wire shape does not imply a shared producing kernel.
    # live.price has already required a stable program across each capture.
    for name, rows in training.items():
        excluded = visibility_exclusions(rows[0])
        if excluded:
            raise ValueError(f"unsafe producer advances at {excluded} in {name}")
    eligible = equivalent({(i, m, v) for i, menu in enumerate(menus) for m, v in menu}, example)
    if any(w.prearm_cycles for w in example):
        raise ValueError("strict pricing does not support producer prearm")
    tick = live.TICK_NS
    model = cp.CpModel()
    picks = []
    release = 0
    retired = 0
    for i, (w, menu) in enumerate(zip(example, menus, strict=True)):
        costs = []
        for (m, v), (ns, source) in sorted(menu.items()):
            if (i, m, v) not in eligible:
                continue
            ns = max(ns + guard_ns, startup_ns if i == 0 else 0, strict.schedule_floor_ns(w))
            costs.append((live.align(ns) // tick, m, v, source))
        if not costs:
            raise ValueError(f"no measured choice for group {i}")
        index = model.new_int_var(0, len(costs) - 1, f"lower_{i}")
        budget = model.new_int_var(1, max(x[0] for x in costs), f"budget_{i}")
        model.add_element(index, [x[0] for x in costs], budget)
        if picks and (observed_edges or (example[i - 1].paired and example[i - 1].advance_cycles)):
            # A syntactically valid edge can change cache and command
            # behavior. Require at least one campaign with this exact
            # ordered pair while keeping the full worst-case site price.
            prior, previous = picks[-1]
            pairs = {
                (strict.site(rows[0][i - 1]), strict.site(rows[0][i])) for rows in training.values()
            }
            allowed = [
                (j, k)
                for j, (_, a, b, _) in enumerate(previous)
                for k, (_, c, d, _) in enumerate(costs)
                if ((a, b), (c, d)) in pairs
            ]
            model.add_allowed_assignments([prior, index], allowed)
        picks.append((index, costs))
        end = release + budget
        if w.groups:
            model.add(end >= retired + 64)
            retired = end + (w.reserved_ns // tick - w.join_cycles)
            release = retired + w.join_cycles - w.advance_cycles
        else:
            release = end
    model.minimize(release)
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    if status != cp.OPTIMAL:
        raise ValueError(solver.status_name(status))
    chosen = [menu[solver.value(x)] for x, menu in picks]
    budgets = [x[0] * tick for x in chosen]
    period, starts, arms = live.replay(example, budgets)
    if period != solver.value(release) * tick:
        raise ValueError("calendar reconstruction mismatch")
    return {
        "period_ns": period,
        "observed_edges": observed_edges,
        "image_id": first.image_id,
        "front_end": first.front_end,
        "command_layout": strict.COMMANDS[first.front_end],
        "source_floors_ns": [strict.schedule_floor_ns(w) for w in example],
        "target_ns": strict.TARGET_NS,
        "delta_ns": period - strict.TARGET_NS,
        "profiles": [(m, v) for _, m, v, _ in chosen],
        "sources": [v[-1] for v in chosen],
        "budget_ns": budgets,
        "release_ns": starts,
        "arm_ns": arms,
        "training": sorted(training),
        "guard_ns": guard_ns,
        "startup_ns": startup_ns,
    }


def holdout(training, plan, name, rows):
    """Require a fresh execution with the chosen operators and all calendar fields."""
    if name in training or sorted(training) != plan["training"]:
        raise ValueError("holdout must be separate from the training captures")
    strict.price({**training, name: rows})
    return compare_plan(plan, name, rows)


def compare_plan(plan, name, rows):
    """Compare physical site choices and all optimised timing fields."""
    for row in rows:
        if (row[0].image_id, row[0].front_end) != (plan["image_id"], plan["front_end"]):
            raise ValueError("different image or command front end from extracted plan")
        if [list(strict.site(w)) for w in row] != [list(x) for x in plan["profiles"]]:
            raise ValueError("different implementations from the extracted plan")
        for field in ("budget_ns", "release_ns", "arm_ns"):
            if [getattr(w, field) for w in row] != plan[field]:
                raise ValueError(f"holdout has different {field}")
    obs = [live.summarize(row) for row in rows]
    if any(rec["scheduled_ns"] != plan["period_ns"] for rec in obs):
        raise ValueError("period differs from plan")
    tags = [rec["last_tag_ns"] for rec in obs]
    return {
        "capture": name,
        "steps": len(tags),
        "median_ns": median(tags),
        "min_ns": min(tags),
        "max_ns": max(tags),
        "min_slack_ns": min(rec["min_slack_ns"] for rec in obs),
    }


def projection_budget(rows):
    """Per-step sensitivity at fixed wire and non-projection service.

    A projection spans a complete group on its critical rank. Discard
    unused timetable allowances for this diagnostic only. An overlapping
    send is already counted exactly once in the net reservation.
    """
    live.price(rows)
    samples = []
    for trial, row in enumerate(rows):
        strict.shape(row)
        t = pipeline.account([row])
        families = {
            key: sum(w.measured_ns for w in row if w.key == key) for key in strict.PROJECTIONS
        }
        projected = sum(families.values())
        other = t["gpu_ns"] - projected
        available = strict.TARGET_NS - t["net_wire_ns"] - other
        samples.append(
            {
                "step_index": trial,
                "tied": row[0].tied,
                "last_ns": t["last_ns"],
                "projection_ns": families,
                "other_service_ns": other,
                "unused_ns": t["unused_ns"],
                "net_wire_ns": t["net_wire_ns"],
                "overlap_ns": t["consumer_advance_ns"] + t["prearm_ns"],
                "dispatch_within_service_ns": t["card_release_to_send_ns"],
                "available_projection_ns": available,
                "required_reduction_ns": max(0, projected - available),
            }
        )
    return samples


def main():
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=strict.DATA)
    p.add_argument("--training", nargs="+", default=["run136", "run137"])
    p.add_argument("--guard-ns", type=int, default=2500)
    p.add_argument("--startup-ns", type=int, default=14500)
    p.add_argument(
        "--observed-edges", action="store_true", help="require measured adjacent layouts"
    )
    p.add_argument("--holdout")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = strict.campaigns(args.csv)
    training = {k: data[k] for k in args.training}
    plan = search(
        training,
        guard_ns=args.guard_ns,
        startup_ns=args.startup_ns,
        observed_edges=args.observed_edges,
    )
    print("MODEL empirical calendar (ns)", plan["period_ns"], "target", plan["target_ns"])
    if args.holdout:
        obs = holdout(training, plan, args.holdout, data[args.holdout])
        print("MEASURED", obs)
        plan["holdout"] = obs
        plan["derived_zero_allowance"] = projection_budget(data[args.holdout])
    if args.out:
        args.out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
