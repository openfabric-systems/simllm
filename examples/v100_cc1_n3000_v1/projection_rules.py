"""Saturate the permitted CC1 graph rewrites at fixed broadcast boundaries."""

import re

# All terms denote the whole live tuple, including observable state. These
# are declared arithmetic contracts for this workload, not general identities.
RULES = """
(datatype Path (Source)
  (Sum Path) (Normalize Path) (Joined Path) (Parts Path) (Merge Path)
  (Mix Path) (ByteMix Path) (CardMix Path)
  (Select Path) (Gate Path) (WarpGate Path) (SelectGate Path)
  (ScaledGate Path) (ScaledSelectGate Path) (Down Path) (Pair Path)
  (GInput Path) (Recur Path) (GOut Path)
  (History Path) (State Path) (Readout Path) (ScaledHistory Path) (ScaledReadout Path)
  (SInput Path) (WarpQKV Path) (Vote Path) (Bins Path) (Pick Path)
  (Tile Path) (Keys Path) (Values Path) (Softmax Path) (SOut Path) (Finish Path))
(relation goal (i64 Path))
(relation measured (i64 i64 Path))
(relation usable (i64 i64))
(rule ((goal family p) (measured family code p)) ((usable family code)))
(rewrite (Normalize (Sum x)) (Joined x))
(rewrite (Normalize (Sum x)) (Merge (Parts x)))
(rewrite (Gate (Select x)) (SelectGate x))
(rewrite (Gate x) (WarpGate x))
(rewrite (WarpGate x) (ScaledGate x))
(rewrite (SelectGate x) (ScaledSelectGate x))
(rewrite (Down x) (Pair x))
(rewrite (GOut (Recur (GInput x))) (Readout (State (History x))))
(rewrite (SInput x) (WarpQKV x))
(rewrite (Vote x) (Pick (Bins x)))
(rewrite (Tile x) (Values (Keys x)))
(rewrite (SOut (Softmax x)) (Finish x))
"""
FAMILIES = ("ffn_pair", "gdn_project", "sparse_project")


def path(key, mask):
    """Return the ordered operation chain inside a family, before its send."""
    if key == "ffn_pair":
        gate = ["Select", "Gate"]
        if mask & 128:
            gate = ["ScaledSelectGate" if mask & 8192 else "SelectGate"]
        elif mask & 1024:
            gate = ["Select", "ScaledGate" if mask & 8192 else "WarpGate"]
        return [*gate, "Pair" if mask & 2048 else "Down"]
    if key == "gdn_project":
        if mask & 32768:
            return ["ScaledHistory", "State", "ScaledReadout"]
        if mask & 256:
            return ["History", "State", "Readout"]
        return ["GInput", "Recur", "GOut"]
    if key != "sparse_project":
        raise ValueError("unknown family")
    return [
        "WarpQKV" if mask & 512 else "SInput",
        *(["Bins", "Pick"] if mask & 65536 else ["Vote"]),
        *(["Keys", "Values"] if mask & 16384 else ["Tile"]),
        *(["Finish"] if mask & 4096 else ["Softmax", "SOut"]),
    ]


def term(ops):
    out = "(Source)"
    for op in ops:
        out = f"({op} {out})"
    return out


def extract(shared, observed, *, byte_weights, small_scales):
    """Match measured implementations in the three output equivalence classes."""
    from egglog import bindings

    program = [RULES]
    if byte_weights:
        program.append("(rewrite (Mix x) (ByteMix x))")
    if small_scales:
        program.append(
            "(rewrite (Readout (State (History x))) (ScaledReadout (State (ScaledHistory x))))"
        )
    # The shell has no card mixer. No rule can make CardMix eligible.
    # This prefix applies to interior mixed sites. Groups immediately
    # after the split Up in the prologue consume its canonical result
    # directly. They use the same family suffix and their own site price.
    incoming = ["Sum", "Normalize"]
    if shared & 64:
        incoming = ["Joined"]
    if shared & 131072:
        incoming = ["Parts", "Merge"]
    prefix = incoming + ["ByteMix" if shared & 32 else "Mix"]
    for i, key in enumerate(FAMILIES):
        reference = term(["Sum", "Normalize", "Mix", *path(key, 0)])
        program.append(f"(goal {i} {reference})")
        for code in sorted(observed[key]):
            candidate = term([*prefix, *path(key, code)])
            program.append(f"(measured {i} {code} {candidate})")
    program.append("(run 10)\n(print-function usable 1024)")
    out = str(bindings.EGraph().parse_and_run_program("\n".join(program))[-1])
    rows = [[] for _ in FAMILIES]
    for family, code in re.findall(r"\(usable (\d+) (\d+)\) ->", out):
        rows[int(family)].append(int(code))
    return [sorted(row) for row in rows]
