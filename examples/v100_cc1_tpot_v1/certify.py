"""Optional independent checks for the CC1 ownership and schedule search."""

from __future__ import annotations

from .prices import Calibration, degrees


def check_degrees(ranks: int) -> None:
    """Generate legal partitions in egglog from the actual profile envelope."""
    from egglog import bindings

    if ranks not in (32, 128, 512):
        raise ValueError("unsupported rank count")
    profile = Calibration().provider.pricing_provenance()
    outputs = [n for n, width, _ in profile["projection_ps"] if width == 2048]
    keys = [n for n, _ in profile["score_ps"]]
    # Try every cohort size, including non-powers of two. Router shards
    # also project the shared gate. Sparse owners divide ranks over 16 heads.
    for family, rows, extra, cohort, support in (
        ("router", 256, 1, ranks, outputs),
        ("sparse", 4096, 0, ranks // 16, keys),
    ):
        candidates = " ".join(f"(degree {p})" for p in range(2, cohort + 1))
        program = f"""
        (datatype Layout (Whole i64) (Shard i64 i64))
        (relation degree (i64))
        {candidates}
        (rule ((= x (Whole n)) (degree p)
               (= 0 (% n p)) (= 0 (% {cohort} p))
               (>= (+ (/ n p) {extra}) {min(support)})
               (<= (+ (/ n p) {extra}) {max(support)}))
              ((union x (Shard p (/ n p)))))
        (let $root (Whole {rows}))
        (run 2)
        (extract $root {cohort + 1})
        """
        graph = bindings.EGraph()
        result = graph.parse_and_run_program(program)[-1]
        dag = result.termdag
        owners = []
        for term in result.terms:
            node = dag.get(term)
            if node.name == "Shard":
                p, count = (int(dag.to_string(arg)) for arg in node.args)
                if p * count != rows:
                    raise AssertionError((family, p, count, rows))
                owners.append(p)
        generated = tuple(sorted(owners))
        expected = degrees(ranks, family)
        if generated != expected:
            raise AssertionError((ranks, family, generated, expected))


def check_optimum(fixed_ticks: int, sites: list[dict[str, int]], expected_ticks: int) -> None:
    """Prove the best total over all 40 router and ten sparse site choices."""
    from ortools.sat.python import cp_model

    if len(sites) != 50 or any(not site for site in sites):
        raise ValueError("expected 50 nonempty site menus")
    if (
        type(fixed_ticks) is not int
        or fixed_ticks < 0
        or any(type(t) is not int or t < 0 for site in sites for t in site.values())
    ):
        raise ValueError("expected nonnegative integer tick costs")

    # Fixed serial work commutes with site costs. The bounds below come
    # solely from the input menus, independent of the proposed optimum.
    model = cp_model.CpModel()
    cursor = fixed_ticks
    horizon = fixed_ticks
    for i, site in enumerate(sites):
        costs = list(site.values())
        horizon += max(costs)
        choice = model.new_int_var(0, len(costs) - 1, f"choice_{i}")
        duration = model.new_int_var(min(costs), max(costs), f"duration_{i}")
        model.add_element(choice, costs, duration)
        end = model.new_int_var(fixed_ticks, horizon, f"end_{i}")
        model.add(end == cursor + duration)
        cursor = end
    model.minimize(cursor)
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    status = solver.solve(model)
    if status != cp_model.OPTIMAL:
        raise AssertionError(f"CP-SAT status {solver.status_name(status)}")
    if solver.value(cursor) != expected_ticks or solver.best_objective_bound != expected_ticks:
        raise AssertionError((solver.value(cursor), solver.best_objective_bound, expected_ticks))
