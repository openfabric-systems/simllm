"""Extract measured, warp-only alternatives with their complete exchange calendars."""

import re
from statistics import median

from . import live, strict


def equivalent(keys, example):
    """Saturate measured layouts within a site, retaining arithmetic dependencies.

    The extractor accepts complete measured implementations. Rewriting a
    subterm alone never creates a price. The physical bank and image were
    checked when loading the observations.
    """
    from egglog import bindings

    families = [
        ("Dot", "DotLeaves"),
        ("Pair", "Table", "Wide"),
        ("Rank", "Sort", "FastRank", "FastSort", "HalfSort", "PackedSort"),
        ("Values", "Neighbors"),
        ("State", "StateTwo", "StateFour"),
        ("Gate", "Dual", "Compact", "Tier", "DualTier"),
        ("PlainPost", "WidePost"),
        ("Separate", "CoGrid"),
        ("FusedKV", "SplitKV"),
        ("SeparateVote", "CombinedVote"),
        ("SeparateGate", "CombinedGate"),
        ("Single", "Parallel"),
        ("Raw", "Appended"),
    ]
    constructors = " ".join(f"({op} Term)" for fam in families for op in fam)
    laws = [
        f"(datatype Term (Input i64) {constructors})",
        "(relation Reference (i64 Term))",
        "(relation Observed (i64 i64 i64 Term))",
        "(relation Eligible (i64 i64 i64))",
        "(rule ((Observed i m v x) (Reference i x)) ((Eligible i m v)))",
    ]
    for first, *others in families:
        laws += [f"(rewrite ({first} x) ({alt} x))" for alt in others]

    def term(i, choices):
        out = f"(Input {i})"
        for family, code in zip(families, choices, strict=True):
            if code >= len(family) or code < 0:
                raise ValueError("unknown physical variant")
            out = f"({family[code]} {out})"
        return out

    for i in range(len(example)):
        laws.append(f"(Reference {i} {term(i, [0] * len(families))})")
    for i, m, v in sorted(keys):
        kind = example[i].key
        sparse = kind == "sparse_project"
        state = kind == "gdn_project"
        ffn = kind == "ffn_pair"
        mixer = bool(m & (1 << 45))
        layout = (v >> 7) & 3
        if kind in strict.PROJECTIONS:
            if layout == 3 or (layout == 2 and not state) or ((layout or v & 1) and not mixer):
                raise ValueError("incompatible mixer")
            if bool(m & (1 << 44)) != bool(i and example[i - 1].paired):
                raise ValueError("incompatible return")
            choices = [
                v & 1,
                layout,
                (v >> 1) & 7 if sparse else 0,
                (v >> 4) & 1 if sparse else 0,
                ((v >> 1) & 3) - 1 if state else 0,
                (v >> 16) & 7 if ffn else 0,
                (v >> 2) & 1 if ffn else 0,
                (v >> 1) & 1 if ffn else 0,
                (m >> 49) & 1 if sparse else 0,
                (m >> 48) & 1 if sparse else 0,
                (m >> 50) & 1 if sparse else 0,
                (m >> 40) & 1 if ffn else 0,
                (m >> 44) & 1,
            ]
        else:
            choices = [0] * len(families)
        laws.append(f"(Observed {i} {m} {v} {term(i, choices)})")
    laws += ["(run 18)", f"(print-function Eligible {max(1, len(keys))})"]
    result = bindings.EGraph().parse_and_run_program("\n".join(laws))[-1]
    return {
        tuple(map(int, x.split())) for x in re.findall(r"\(Eligible ([0-9 ]+)\) ->", str(result))
    }


def visibility_exclusions(row):
    """Return producers excluded because a repeat exposed stale loads."""
    if row[0].image_id != 4:
        return ()
    return tuple(
        i
        for i, w in enumerate(row)
        if (i == 8 and w.advance_cycles > 0)
        or (w.key == "sparse_project" and w.advance_cycles > 400)
    )


def search(training, *, guard_ns, startup_ns):
    """Minimize the period from complete group prices and empirical allowances."""
    from ortools.sat.python import cp_model as cp

    if min(guard_ns, startup_ns) < 0:
        raise ValueError("negative allowance")
    menus = strict.price(training)
    example = next(iter(training.values()))[0]
    excluded = visibility_exclusions(example)
    if excluded:
        raise ValueError(f"unsafe producer advances at {excluded}")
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
            ns = max(ns + guard_ns, startup_ns if i == 0 else 0)
            costs.append((live.align(ns) // tick, m, v, source))
        if not costs:
            raise ValueError(f"no measured choice for group {i}")
        index = model.new_int_var(0, len(costs) - 1, f"lower_{i}")
        budget = model.new_int_var(1, max(x[0] for x in costs), f"budget_{i}")
        model.add_element(index, [x[0] for x in costs], budget)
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
    for row in rows:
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


def main():
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=strict.DATA)
    p.add_argument("--training", nargs="+", default=["run136", "run137"])
    p.add_argument("--guard-ns", type=int, default=2500)
    p.add_argument("--startup-ns", type=int, default=14500)
    p.add_argument("--holdout")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = strict.campaigns(args.csv)
    training = {k: data[k] for k in args.training}
    plan = search(training, guard_ns=args.guard_ns, startup_ns=args.startup_ns)
    print("MODEL empirical calendar (ns)", plan["period_ns"], "target", plan["target_ns"])
    if args.holdout:
        print("MEASURED", holdout(training, plan, args.holdout, data[args.holdout]))
    if args.out:
        args.out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
