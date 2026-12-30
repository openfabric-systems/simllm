# MiniMax Successor Collective-Completion Authority Rebinding (`TRAF-83`)

## Summary and Chronology

- **Expectations-only freeze commit**: `4c9931380ad553973be31a08171118d043c61ef1`
  (`expectations.json` LF SHA-256
  `ee94c40e0fa54be3485b309e158a10ec1c6a23a79d27508852dd258f21a28ddf`), committed
  before any explicit authority-selector implementation or study execution.
- **Evaluated implementation commit**: `a98917442d31b8ec54af3212e0932557fcfb4300`
  (`run1`, preserved untouched in the external run archive and tracked in
  [results.json](results.json) and [results.csv](results.csv)).
- **Calibration status**: `calibration_claim: false`. No new hardware capture,
  fit, or acceptance band is introduced; the frozen MiniMax `expectations_v2.md`
  lower bound of `1.0` and `65` represented layer executions are unchanged.
- **Verdict (`run1`, unwidened)**: **`NONVOID`** with **`6/6` fatal guards held**,
  **`8/8` exact-oracle rows passed**, **`5/6` prospective behavioral instances
  passed** (`F1` ledgered on `B3` alongside `1/1` post-specified `PS1`, kept
  strictly outside the prospective denominator), and **`8/8` refusal controls
  passed**, reported in separate evidence classes and never summed.

## Superseding MiniMax `Family D` Publication (`1 of 3` Legacy Pin -> `0 of 3` Successor Binding)

All four external MiniMax-M2.5 dispatch and decode step hex totals were
reproduced live in `${SIMLLM_EXTERNAL_AIC_VENV}`, and all three measured Clos
packet topologies (`EP 8`, `EP 32`, `EP 128`) were executed live through
`${SIMLLM_TXT2BIN}` and `${SIMLLM_HTSIM_RNIC}` across two bit-equal fresh
worker processes (`G2` SHA-256
`f82f4e74ef5c526b9035fb797015523b3b5b5c0c806c9b842f010128678ebfc7` on both
runs; verify exact hashes in [results.json](results.json)).

| EP | Scored | Operation buffer B | Fabric JCT ps / phase | External ms | Legacy (`floor-v1`) ms | Legacy ratio | Legacy outcome | Successor (`anchor-v4`) direct query | Successor effective ms | Successor ratio | Successor outcome |
|---:|---|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| 8 | yes | 196,608 | 0 | 1.922050 | 2.131828400 | 1.109143050 | `PASS` | calibrated (`14,808,334` + `13,186,667` ps/layer) | 1.819675065 | 0.946736591 | `REFUTED` |
| 32 | yes | 786,432 | 53,827,200 | 19.822203 | 8.640873540 | 0.435918938 | `REFUTED` | rejected (`ranks=32` unfitted); explicit rank-8 donor transfer | 8.640873540 | 0.435918938 | `REFUTED` |
| 128 | yes | 3,145,728 | 227,075,200 | 36.779342 | 31.163113540 | 0.847299382 | `REFUTED` | rejected (`ranks=128` unfitted); explicit rank-8 donor transfer | 31.163113540 | 0.847299382 | `REFUTED` |
| 256 | no | 6,291,456 | component-wise `31/15` | 51.395449 | 62.650874607 | 1.218996537 | `UNSCORED DIAGNOSTIC` | rejected (`ranks=256` unfitted); explicit rank-8 donor transfer | 62.650874607 | 1.218996537 | `UNSCORED DIAGNOSTIC` |

- **`EP 8` reversal (`B1`, `E2..E4`)**: At the exact `196,608` B half-precision
  coordinate, `h200-nccl-2.26.2-aggregate-anchor-v4` serves `all_gather` at
  `14,808,334` ps (`same-operation-affine` between `half/all_gather/r8/i08` and
  `i10`) and `reduce_scatter` at `13,186,667` ps (`same-operation-affine`
  between `half/reduce_scatter/r8/i07` and `i09`), each with
  `serialization_ps = 0`. Summing `27,995,001` ps per layer across `65`
  represented layer executions yields `1,819,675,065` ps (`1.819675065` ms,
  `-312,153,335` ps vs legacy `2,131,828,400` ps) and quotient
  `0.9467365911396686 < 1.0`, reversing the legacy `PASS` to **`REFUTED`**
  under the unchanged `1.0` floor.
- **Wider widths and tally (`B2`, `B6`, `E5`)**: Direct successor `estimate()`
  fails closed on unfitted ranks `{32, 128, 256}` (`ValueError`) and unfitted
  sparse operations (`moe_dispatch`, `moe_combine`). Explicit compatibility
  donor transfers (`estimate_transfer` with `donor=("half", op, 8)` and
  `acknowledge_transferred_at_use=True`) preserve `8,640,873,540` ps (`EP 32`,
  quotient `0.435918938 < 1.0`, `REFUTED`), `31,163,113,540` ps (`EP 128`,
  quotient `0.847299382 < 1.0`, `REFUTED`), and `62.65087460666667` ms (`EP 256`,
  `UNSCORED DIAGNOSTIC`), reducing MiniMax `Family D` from `1 of 3` (valid only
  under the legacy authority pin) to **`0 of 3`** under successor binding.

## Evidence Breakdown by Class

### 1. Fatal Guards (`6/6` Held, Unscored)

- **`G1`**: Freeze commit `4c993138` precedes `a9891744`, and LF-normalized
  `expectations.json` matches `ee94c40e...`.
- **`G2`**: Two fresh subprocess evaluations produced bit-identical JSON bytes.
- **`G3`**: All seven pinned files in `examples/minimax_ep_scaling_v1/`
  (`record.json` `7f8a3a07...`, `results.csv` `0fe423d2...`, figure PNG/PDF/JSON,
  and both frozen expectation markdown files) retained their exact SHA-256
  digests, and all `16` published legacy MiniMax queries reproduced to `0` ps.
- **`G4`**: Default `HtsimStepSinkConfig` (`None`) and explicit
  `collective_floor_authority="off"` reproduced `pre_wave_bypass_golden.json`
  byte for byte (`0` timestamp, byte-count, completion-order, invocation-order,
  or RNG drift).
- **`G5`**: Live `${SIMLLM_EXTERNAL_AIC_VENV}` execution reproduced all four
  frozen MiniMax dispatch and decode step hex literals (`4/4` Family E bit-equal,
  `4/4` Family C quotient `1.0`).
- **`G6`**: Live Clos packet simulations reproduced `[0, 0]`,
  `[53,827,200, 53,827,200]`, and `[227,075,200, 227,075,200]` ps per phase at
  `EP 8`, `EP 32`, and `EP 128` above every physical serialization floor.

### 2. Exact-Oracle Rows (`8/8` Passed)

- **`E1`**: Resolved `h200-nccl-2.26.2-aggregate-anchor-v4` matched canonical
  pre-run SHA-256 `04b694b18c9ccd02963617d71bbdddbed4b0873eab5cc64354126ea3cdb85f09`
  and `model_form == "geometric-symmetric-transition-v4"`.
- **`E2`, `E3`, `E4`**: Exact `14,808,334` ps (`all_gather`), `13,186,667` ps
  (`reduce_scatter`), `27,995,001` ps/layer (`-4,802,359` ps/layer), and
  `1,819,675,065` ps (`-312,153,335` ps over `65` layers) at `EP 8`.
- **`E5`**: Exact `8,640,873,540` ps, `31,163,113,540` ps, and
  `62.65087460666667` ms compatibility donor transfers at `EP 32`, `128`, `256`.
- **`E6`**: Single-step `TP = 8` `196,608` B (`2` ring `all-reduce`s)
  `HtsimStepSink` delta `55,992,002 - 65,596,720 = -9,604,718` ps (`0` ps
  residual).
- **`E7`, `E8`**: `compare_collective_service_to_floor` at `15,000,000` ps
  observed service shifted `all_gather` residual `1,025,967 -> 191,666` ps
  (`-834,301` ps) and `reduce_scatter` residual `-3,823,327 -> 1,813,333` ps
  (`+5,636,660` ps).

### 3. Prospective Behavioral Instances (`5/6` Passed; `F1` Ledgered on `B3`, `1/1` Post-Specified `PS1`)

- **`B1` (`PASS`)**: `EP 8` outcome reversal `1.109143050` (`PASS`) ->
  `0.946736591` (`REFUTED`) under unchanged `1.0` band.
- **`B2` (`PASS`)**: Full `Family D` tally reversal `1/3 -> 0/3` with `EP 256`
  kept `UNSCORED DIAGNOSTIC`.
- **`B3` (`MISS`, ledgered as Finding `F1`)**: Across all `9` intra-node
  `(W in {2, 4, 8} x P in {65,536, 196,608, 1,048,576})` `HtsimStepSink` cells,
  successor `anchor-v4` charged `100%` opaque floor (`local_service_ps == 0`),
  legacy `floor-v1` split positive floor plus positive serialization, `"off"`
  matched default `None` to `0` ps, and strict width monotonicity
  `T(2, P) < T(4, P) < T(8, P)` held on every `(authority, P)` pair. However,
  `B3` also asserted `T(W, 1,048,576) > max(T(W, 65,536), T(W, 196,608))` across
  all three arms (`"off"`, `"legacy"`, `"successor"`). While both `"off"` and
  `"successor"` satisfied that inequality at every width (`W = 8` successor:
  `67,998,468 > max(56,307,878, 55,992,002)` ps), **legacy `floor-v1` at
  `W = 8` inverted between `65,536` B (`69,009,396` ps, Regime 0
  `[512, 131,071]`) and `1,048,576` B (`67,599,736` ps, Regime 1
  `[131,072, 33,554,431]`)** because Regime 0's steep small-payload BIC slope
  overshoots the Regime 1 transition by `1,409,660` ps across two `all-reduce`s.
  `expectations.json` is kept unwidened; this legacy piecewise-BIC boundary
  inversion is ledgered as **`F1`**, and **post-specified `PS1`** (`1/1`,
  reported separately) records that `"off"` and `"successor"` satisfy
  `T(W, 1,048,576) > max(T(W, 65,536), T(W, 196,608))` across all `W in {2, 4, 8}`.
- **`B4` (`PASS`)**: Closed-loop 2-step `TP = 8` prefill (`196,608` B) plus
  batched decode (`65,536` B) propagated `-9,604,718` ps (`65,596,720 -> 55,992,002`
  ps) into `TTFT` and `-12,701,518` ps (`69,009,396 -> 56,307,878` ps) into
  `TPOT`, with `"off"` matching default `None` (`1,542,000` and `534,000` ps)
  to `0` ps.
- **`B5` (`PASS`)**: `0` ps agreement across direct MiniMax phase pricing,
  `HtsimStepSink` per-allreduce `composed_service_ps`, and
  `compare_collective_service_to_floor` across all `6` `(W, authority)` cells.
- **`B6` (`PASS`)**: Strictly disjoint calibrated (`{8}`) vs rejected/donor
  (`{32, 128, 256}`) widths under successor binding.

### 4. Refusal Controls (`8/8` Passed)

All eight fail-closed refusal surfaces (`R1..R8`) held: implicit aliases
(`""`, `"default"`, `"latest"`, `"auto"`, `"legacy"`, `"successor"`) are
rejected across `resolve_h200_collective_authority`, `HtsimStepSinkConfig`, and
`examples/minimax_ep_scaling_v1/run_study.py --authority`; conflicting `"off"`
or mismatched `(authority_id, calibration)` pairs fail closed; cross-node or
unfitted `TP = 16` steps, unfitted wider ranks `{32, 128, 256}`, unfitted sparse
operations, and unacknowledged environment or range transfers are rejected.
