"""Select measured CC1 kernel and wire combinations jointly.

Each service price is for an observed input wire, operator and output
wire at one fixed site. The wire includes its overlap, framing and drain.
Only boundaries between adjacent eligible observations can be joined.
"""

from dataclasses import dataclass

from . import live, strict, strict_search


@dataclass(frozen=True)
class Option:
    window: live.Window
    incoming: tuple
    outgoing: tuple
    producer: tuple
    service_ns: int
    source: str

    @property
    def identity(self):
        return self.producer, self.incoming, strict.site(self.window), self.outgoing


def sender_floor_ns(w: live.Window) -> int:
    """Reserve known-good source time independently of GPU completion."""
    # Run225 stopped with all GPU tags on time at the recurrent sender.
    # Use the same observed reservation as run217 for this entry.
    if (w.image_id, w.front_end, w.group) == (4, 21, 5):
        return 43_146
    # Run224 starved the first packed FFN sender under this program.
    # Keep the run217 reservation for this exact image and grouped store.
    if (w.image_id, w.front_end, w.group, w.variant_id) == (4, 21, 12, 557077):
        return 59_154
    return strict.schedule_floor_ns(w)


def menus(training):
    if not training:
        raise ValueError("empty training")
    options = [{} for _ in range(91)]
    edges = [set() for _ in options]
    reference = None
    for name, rows in training.items():
        prices = strict.price({name: rows})
        example = rows[0]
        layout = strict.shape(example)
        # The command layout, image, clock and payload stay fixed.
        base = (example[0].implementation, tuple(s[:12] for s in layout))
        if reference is None:
            reference = base
        if reference != base:
            raise ValueError("different image, commands, payload or frame layout")
        if any(w.prearm_cycles for w in example):
            raise ValueError("prearm not supported")
        if example[0].front_end not in strict.COMMANDS:
            raise ValueError("unknown command layout")
        if strict_search.visibility_exclusions(example):
            raise ValueError("unsafe consumer advance")
        keys = {(i, *strict.site(w)) for i, w in enumerate(example)}
        if keys != strict_search.equivalent(keys, example):
            raise ValueError("unproven operator lowering")
        prev = None
        for i, w in enumerate(example):
            service, source = prices[i][strict.site(w)]
            # Two identical consumers can have different costs following
            # distinct FFN stores. Keep the producer in the calibration key.
            producer = strict.site(example[i - 1]) if i else ()
            entry = Option(w, layout[i - 1] if i else (), layout[i], producer, service, source)
            key = entry.identity
            former = options[i].get(key)
            if former is None or (service, source) > (former.service_ns, former.source):
                options[i][key] = entry
            if i:
                edges[i].add((prev, key))
            prev = key
    return [list(menu.values()) for menu in options], edges


def search(training, *, guard_ns, startup_ns=14500, site_guards=None, edge_guards=()):
    """Find the minimum observed-edge schedule. No unseen wire may acquire a price."""
    from ortools.sat.python import cp_model as cp

    # A caller may widen discovery around specific groups, for example
    # after a miss. These allowances cannot make any other site cheaper.
    floors = dict(site_guards or {})
    if any(not 0 <= i < 91 or ns < 0 for i, ns in floors.items()):
        raise ValueError("invalid site guard")

    if min(guard_ns, startup_ns) < 0:
        raise ValueError("negative allowance")
    options, edges = menus(training)
    # The workload keys and numbering belong to the fixed physical shape.
    # A floor covers each occurrence of an operator transition, including
    # every choice of layout. It cannot relax an existing allowance.
    keys = [menu[0].window.key for menu in options]
    for first, left, right, ns in edge_guards:
        if not 1 <= first < len(keys) or ns < 0:
            raise ValueError("invalid edge guard")
        hits = [i for i in range(first, len(keys)) if (keys[i - 1], keys[i]) == (left, right)]
        if not hits:
            raise ValueError("edge guard has no matching consumers")
        for i in hits:
            floors[i] = max(floors.get(i, 0), ns)
    guards = [max(guard_ns, floors.get(i, 0)) for i in range(91)]
    tick = live.TICK_NS
    model = cp.CpModel()
    picks = []
    start = retired = 0
    for i, menu in enumerate(options):
        index = model.new_int_var(0, len(menu) - 1, f"choice_{i}")
        if i:
            legal = [
                (j, k)
                for j, a in enumerate(options[i - 1])
                for k, b in enumerate(menu)
                if a.outgoing == b.incoming and (a.identity, b.identity) in edges[i]
            ]
            model.add_allowed_assignments([picks[-1][0], index], legal)
        picks.append((index, menu))
        budgets = [
            live.align(
                max(
                    t.service_ns + guards[i],
                    startup_ns if i == 0 else 0,
                    sender_floor_ns(t.window),
                )
            )
            // tick
            for t in menu
        ]

        def pick(values, tag, index=index, i=i):
            variable = model.new_int_var(min(values), max(values), f"{tag}_{i}")
            model.add_element(index, values, variable)
            return variable

        end = start + pick(budgets, "service")
        if menu[0].window.groups:
            model.add(end >= retired + 64)
            physical = [t.window.reserved_ns // tick - t.window.join_cycles for t in menu]
            join = [t.window.join_cycles - t.window.advance_cycles for t in menu]
            retired = end + pick(physical, "retirement")
            start = retired + pick(join, "join")
        else:
            start = end
    model.minimize(start)
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    if status != cp.OPTIMAL:
        raise ValueError(solver.status_name(status))
    chosen = [menu[solver.value(x)] for x, menu in picks]
    windows = [t.window for t in chosen]
    budgets = [
        live.align(
            max(
                t.service_ns + guards[i],
                startup_ns if not i else 0,
                sender_floor_ns(t.window),
            )
        )
        for i, t in enumerate(chosen)
    ]
    period, release, arm = live.replay(windows, budgets)
    if period != solver.value(start) * tick:
        raise ValueError("calendar reconstruction mismatch")
    return {
        "period_ns": period,
        "training": sorted(training),
        "guard_ns": guard_ns,
        "site_guard_ns": guards,
        "startup_ns": startup_ns,
        "image_id": windows[0].image_id,
        "front_end": windows[0].front_end,
        "budget_ns": budgets,
        "release_ns": release,
        "arm_ns": arm,
        "profiles": [strict.site(w) for w in windows],
        "sender_floor_ns": [sender_floor_ns(w) for w in windows],
        "producers": [t.producer for t in chosen],
        "sources": [t.source for t in chosen],
        "paired": [w.paired for w in windows],
        "advance_cycles": [w.advance_cycles for w in windows],
        "appended_bytes_per_rank": sum(w.append_bytes for w in windows),
        "exposed_ns": sum(w.reserved_ns - w.overlap_ns for w in windows),
        "target_ns": strict.TARGET_NS,
        "delta_ns": period - strict.TARGET_NS,
    }


def holdout(training, plan, name, rows):
    """Require the selected site's incoming and outgoing wire, including its timing."""
    if name in training or plan["training"] != sorted(training):
        raise ValueError("holdout must be separate from training")
    strict.price({name: rows})
    profiles = {k: strict.shape(v[0]) for k, v in training.items()}
    if len(plan["sources"]) != 91 or not set(plan["sources"]) <= training.keys():
        raise ValueError("unknown price source")
    selected = tuple(profiles[k][i] for i, k in enumerate(plan["sources"]))
    producers = [()] + [strict.site(w) for w in rows[0][:-1]]
    for i, k in enumerate(plan["sources"]):
        donor = training[k][0]
        if strict.site(donor[i]) != strict.site(rows[0][i]) or (
            i
            and (strict.site(donor[i - 1]) != producers[i] or profiles[k][i - 1] != selected[i - 1])
        ):
            raise ValueError("different source operator or predecessor")
    if [tuple(p) for p in plan["producers"]] != producers:
        raise ValueError("different predecessor in holdout")
    if strict.shape(rows[0]) != selected:
        raise ValueError("held-out physical delivery differs from solution")
    if plan["paired"] != [w.paired for w in rows[0]] or plan["advance_cycles"] != [
        w.advance_cycles for w in rows[0]
    ]:
        raise ValueError("held-out timing or pairing differs")
    # The single-profile helper deliberately disallows a mixture of
    # profiles. Compare instances after matching the selected shape.
    return strict_search.compare_plan(plan, name, rows)


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=strict.DATA)
    parser.add_argument("--training", nargs="+", required=True)
    parser.add_argument("--guard-ns", type=int, required=True)
    parser.add_argument("--startup-ns", type=int, default=14500)
    parser.add_argument(
        "--site-guard",
        action="append",
        nargs=2,
        metavar=("GROUP", "NS"),
        type=int,
        help="raise the discovery allowance at one group, repeat for more groups",
    )
    parser.add_argument(
        "--edge-guard",
        action="append",
        nargs=4,
        metavar=("FIRST", "PRODUCER", "CONSUMER", "NS"),
        help="raise the allowance for this transition from consumer group FIRST onwards",
    )
    parser.add_argument("--holdout")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = strict.campaigns(args.csv)
    training = {k: data[k] for k in args.training}
    floors = {}
    for i, ns in args.site_guard or ():
        if ns < 0:
            parser.error("negative site guard")
        floors[i] = max(floors.get(i, 0), ns)
    try:
        edges = [(int(i), left, right, int(ns)) for i, left, right, ns in args.edge_guard or ()]
    except ValueError:
        parser.error("edge guard requires an integer group and allowance")
    plan = search(
        training,
        guard_ns=args.guard_ns,
        startup_ns=args.startup_ns,
        site_guards=floors,
        edge_guards=edges,
    )
    print("MODEL", plan["period_ns"], "ns", sum(plan["paired"]), "paired broadcasts")
    if args.holdout:
        rows = data[args.holdout]
        plan["holdout"] = holdout(training, plan, args.holdout, rows)
        print("MEASURED", plan["holdout"])
        plan["derived_zero_allowance"] = strict_search.projection_budget(rows)
    if args.out:
        args.out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
