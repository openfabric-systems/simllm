# Mixed ownership crossing v1: pre-registered expectations (BACK-45)

This document freezes the acceptance contract for `BACK-45`
(`Precision; P1; M` in `docs/modules/backends.md`) before the read-only
crossing-inspection helper in `simllm/backends/step_attribution.py`, before the
study runner `examples/mixed_ownership_crossing_v1/run_study.py`, and before any
execution of the cells below.

## Working-tree status at freeze time

Branch `codex/back45-mixed-ownership-crossing` sits on `origin/main` commit
`0f2b77b4` with zero tracked modifications. This freeze commit adds only
`examples/mixed_ownership_crossing_v1/{.gitattributes,expectations.json,expectations.md}`.
No cell of the near-crossing sweep was executed prior to this commit; every
closed-form prediction below is derived from the cited C++ and Python source
lines alone.

## Mechanism analysis from source

1. **Per-artifact argmax and tie rule (`simllm/backends/step_attribution.py:293-320`).**
   Each serial collective phase artifact composes as
   `fixed_ps + max(local_ps, fabric_ps)`. When `local_ps > fabric_ps`, the
   artifact is owned by `nvlink` (`nvlink_ps += local_ps`,
   `masked.fabric_ps += fabric_ps`). When `fabric_ps > local_ps`, it is owned
   by `fabric` (`fabric_ps += fabric_ps`, `masked.nvlink_ps += local_ps`).
   When `local_ps == fabric_ps > 0`, neither medium is uniquely critical and it
   is owned by `co-critical` (`co_critical_ps += realized_ps`, zero masked
   service on both sides).
2. **Why `examples/mixed_attribution_v1` left the crossing boundary unqualified.**
   In `mixed_attribution_v1`, each `2,048`-byte vector priced at `5,000` to
   `28,000 ps` on NVLink against `2,081,920` to `2,122,881 ps` on the fabric
   (`74x` to `424x` separation). Every mixed-media artifact was therefore
   fabric-owned in every cell, and `co_critical_ps` had unit-test evidence only.
3. **Matched receiving-capacity semantics across local and fabric media.**
   - **Local NVLink (`simllm/traffic/locality.py:62-84, 254-266`):** since
     `CORE-41`, `_endpoint_byte_ledger` accumulates both egress and ingress per
     local rank and charges `ceil(max(egress_bytes, ingress_bytes) * 1e9 /
     nvlink_bandwidth_bytes_per_second) * 1000` ps.
   - **Ingress-aware fabric (`htsim/sim/rnic_fluid_manifold_runtime.cpp:41-52`,
     `rnic_fluid_manifold.cpp:114-124, 205-208`, and `rnic_packetized_manifold`):**
     both `rnic-nn-fluid` and packetized `rnic-nn` enforce per-destination
     downlink capacity (`destination_downlinks[node] = linkspeed_bps`) alongside
     per-source uplink capacity, plus `fixed_propagation_delay_ps = 2,000,000`
     (`rnic_atlahs_cli.h:36`).
   - **Ingress-blind fabric comparator (`LogGOPSim.cpp:366-388, 574-579` via
     `LogGopsimStepSink`):** `OP_SEND` serializes `nextgs` by
     `floor((size - 1) * G)`, whereas `OP_MSG` sets `nextgr` with `g = 0` and
     zero per-byte receive gap. On a many-to-one combine phase where distinct
     remote ranks `2` and `3` converge onto rank `0`, an ingress-blind model
     under-charges the fabric combine by roughly `2x` on serialization and can
     mis-assign ownership to `nvlink` near the crossing boundary.

## Swept parameters and cell matrix

The near-crossing fixture holds `4` MoE layers (`8` collective phase artifacts
and `4` fixed `1,000 ps` compute artifacts = `12` serial artifacts per step)
over `3` steps (`1` prefill + `2` decode intervals for `crossing-req`,
`25` new tokens per step, `hidden_size = 3,000`, `dtype_bytes = 2`, `top_k = 4`,
`ep_ranks = (0, 1, 2, 3)`), giving exact per-pair payload
`B = (25 * 4 * 3,000 * 2) // 4 = 150,000` bytes on `(0 -> 1, 2, 3)` in dispatch
and `(1, 2, 3 -> 0)` in combine, at `linkspeed_bps = 400_000_000_000`.

Three axes vary across `8` near-crossing cells:

1. **NVLink bandwidth:** `25,000,000,000` (`nv25`, `local_ps = 6,000,000 ps`),
   `18,750,000,000` (`nv1875`, `local_ps = 8,000,000 ps`), and `15,000,000,000`
   bytes/s (`nv15`, `local_ps = 10,000,000 ps`).
2. **Fabric model and receiving-capacity authority:** ingress-aware fluid
   (`rnic-nn-fluid`), ingress-aware packetized (`rnic-nn`, `4,160`-byte max wire
   packet with `64`-byte DATA header), and ingress-blind `LogGopsimStepSink`
   (`latency_ns = 2,000`, `acknowledge_fan_in = True`).
3. **Placement locality:** `AABB = ("a", "a", "b", "b")` (`1` local peer + `2`
   remote peers converging on rank `0`) versus `AAAB = ("a", "a", "a", "b")`
   (`2` local peers converging `300,000` bytes on rank `0` + `1` remote peer).

Beside those `8` cells, all `5` far-from-crossing cells of
`examples/mixed_attribution_v1` (`all-local-450`, `all-local-225`, `mixed-450`,
`mixed-225`, `all-remote-450`) execute unmodified to prove exact `0 ps`
preservation.

## First-principles closed forms and bounds

- **`fluid-aabb-nv25`, `fluid-aabb-nv1875`, `fluid-aabb-nv15` (`AABB`, `rnic-nn-fluid`):**
  Two `150,000`-byte cross-node flows share source `0` in dispatch and
  destination `0` in combine (`200 Gbit/s` each -> `6,000,000 ps` service +
  `2,000,000 ps` propagation = `8,000,000 ps` per collective artifact).
  - At `nv25` (`local_ps = 6,000,000`, ratio `4/3`): all `8` collectives are
    `fabric`-owned; `TTFT = TPOT = 64,004,000 ps`, `fabric_ps = 64,000,000`,
    `nvlink_ps = 0`, `co_critical_ps = 0`, `masked.nvlink_ps = 48,000,000`.
  - At `nv1875` (`local_ps = 8,000,000`, ratio `1/1`): all `8` collectives are
    `co-critical`; `TTFT = TPOT = 64,004,000 ps`, `co_critical_ps = 64,000,000`,
    `fabric_ps = 0`, `nvlink_ps = 0`, `masked.nvlink_ps = 0`,
    `masked.fabric_ps = 0`.
  - At `nv15` (`local_ps = 10,000,000`, ratio `5/4`): all `8` collectives flip
    to `nvlink`; `TTFT = TPOT = 80,004,000 ps`, `nvlink_ps = 80,000,000`,
    `fabric_ps = 0`, `co_critical_ps = 0`, `masked.fabric_ps = 64,000,000`.
- **`packet-aabb-nv25`, `packet-aabb-nv1875`, `packet-aabb-nv15` (`AABB`, `rnic-nn`):**
  Each `150,000`-byte flow segments into `36` full `4,160`-byte wire packets and
  `1` `2,608`-byte tail packet (`74` wire packets across the `2` shared-endpoint
  flows), placing per-collective `fabric_ps` strictly inside
  `(8,000,000, 9,000,000) ps`.
  - At `nv25` (`6,000,000 < fabric_ps`): `8` `fabric`-owned.
  - At `nv1875` (`8,000,000 < fabric_ps < 9,000,000`, dominance ratio inside
    `(1, 9/8]`): packet headers and slot serialization break the fluid tie toward
    `fabric` (`8` `fabric`-owned, `co_critical_ps = 0`).
  - At `nv15` (`10,000,000 > fabric_ps`): all `8` collectives flip to `nvlink`,
    giving exact `TTFT = TPOT = 80,004,000 ps` and `nvlink_ps = 80,000,000 ps`
    while `masked.fabric_ps > 64,000,000 ps`.
- **`loggopsim-noingress-aabb-nv25` (`AABB`, ingress-blind `LogGopsimStepSink`):**
  `bandwidth_cost = floor((150,000 - 1) * 0.02) = 2,999 ns`. Source-serialized
  dispatch costs `2,999 + 2,000 + 2,999 = 7,998 ns = 7,998,000 ps > 6,000,000 ps`
  (`fabric`-owned), while ingress-blind combine costs `2,000 + 2,999 = 4,999 ns
  = 4,999,000 ps < 6,000,000 ps` (mis-assigned to `nvlink`, giving `4` `fabric`
  + `4` `nvlink` per step, `nvlink_ps = 24,000,000 ps`,
  `fabric_ps = 31,992,000 ps`, `TTFT = TPOT = 55,996,000 ps`).
- **`fluid-aaab-nv25` (`AAAB`, `rnic-nn-fluid` at `25 GB/s`):**
  Rank `0` exchanges `2 * 150,000 = 300,000` bytes locally (`local_ps =
  12,000,000 ps`) and `1 * 150,000` bytes remotely (`fabric_ps = 5,000,000 ps`),
  flipping all `8` collectives to `nvlink` (`TTFT = TPOT = 96,004,000 ps`,
  `nvlink_ps = 96,000,000`, `masked.fabric_ps = 40,000,000`).

## Evidence classes (strictly separate, never summed)

- **Fatal guards (`G1`..`G8`, unscored):** expectation hash and ancestor check,
  interval and step conservation, zero inactive buckets, backend quiescence,
  medium-tuple length and NVLink service conservation, legacy-stripped
  all-remote identity, zero backend runs on all-local cells, and clean git
  worktree. Any violation marks the run `VOID`.
- **Exact-oracle rows (`E1`..`E6`):** independent stdlib recomputation across
  all `13` cells (`39` steps), `0 ps` preservation of all `5`
  `mixed_attribution_v1` cells, exact fluid 3-arm closed forms, exact
  LogGOPSim ingress-blind combine undercharge, exact `AAAB` local-ingress closed
  form, and exact rational `Fraction` ratios in `inspect_step_crossing`.
- **Prospective behavioral instances (`B1`..`B6`):** ingress-aware combine
  ownership flip (`nvlink -> fabric`), fluid rate-ladder flip
  (`fabric -> co-critical -> nvlink`), packetized tie-breaking at `nv1875`,
  packetized `nv1875 -> nv15` flip with off-critical-path packetization masking,
  `AABB -> AAAB` placement consolidation flip under matched receiving capacity,
  and masked-service non-additivity across every crossing transition.
- **Refusal controls (`R1`..`R6`):** pre-invocation `LogGopsimFanInError` and
  five fail-closed validation refusals on `inspect_step_crossing` and
  `compare_step_ownership_flip`.
