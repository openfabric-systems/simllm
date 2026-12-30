# Second Freeze: Multi-MTU Batched Decode vs Sub-MTU Pacer Invariance (`moe_directional_precision_v1`)

## Why Freeze 1 Scored `4/6` Behavioral and Remains Preserved Unchanged

Freeze 1 (`8d9497f56281f9f62eb7f4d2827c3f8b7b74ce16`, `expectations.json`
SHA-256 `40fcfdb450275112e3c7954b4fbbe3dff97334324a85f3c52dfb9be60398cbae`)
passed all `6/6` fatal guards, all `6/6` exact oracles (`vLLM 0.27.1` and
`SGLang bfeae4e` config extraction, directional byte tables and conservation,
baseline graph/GOAL/packet byte-identity, `CoarseDeviceRuntime` source-only and
`receiver_ingress=True` `TTFT`/`TPOT`, `HtsimStepSink` `rnic-nn-fluid` `TTFT`
and `TPOT` with exact `86,056,960 ps` prefill and `5,365,760 ps` decode phase
halving deltas, and observed two-microbatch DBO / routed-compute / sequenced
GOAL lowering), all `6/6` refusal controls, and `4/6` behavioral predicates
(`B1` packet prefill `dir_1_2` excess ratio `0.7619`, `B2` packet prefill
`low_1_1` excess ratio `0.5239`, `B5` strict `TTFT`/`TPOT` ordering across all
four metric chains plus `2.000000` inverse-rate scaling at `200` vs `400 Gbit/s`,
and `B6` two-microbatch DBO overlap latency reduction).

Predicates `B3` and `B4` in Freeze 1 missed (`0.974803` vs `[0.77, 0.85]` and
`0.949606` vs `[0.55, 0.68]`) because Freeze 1 modeled packet-level `rnic-nn`
`2`-token decode (`1,024..4,096 B` per peer, all at most one `4,096 B` MTU
packet) as fluid byte serialization plus fixed `64 B` packet headers. In the
pinned `htsim_rnic` transport, the sender/receiver pull pacer spaces single
packets at full `1`-MTU (`4,160 B = 83,200 ps` at `400 Gbit/s`) slots: for `K`
single-packet sub-MTU flows `(p_1, ..., p_K)` with `0 < p_j <= 4,096 B`, flow
`j` completes at `2,000,000 + j * 83,200 + (p_j + 64) * 20 ps`, so the phase
makespan is `2,000,000 + K * 83,200 + (p_K + 64) * 20 ps`. Halving a sub-MTU
payload from `2 B` to `1 B` leaves the packet count `K` unchanged (`1` packet
per peer) and shrinks only the final store-and-forward serialization term
`(p_K + 64) * 20 ps`. Freeze 1 and its `4/6` behavioral record are preserved
unchanged without widening any band.

## Untouched Prospective Cells Registered Before Implementation or Execution

This second expectations-only commit precedes all code and runs for three
untouched decode cells on the same `24`-layer Granite-shaped geometry and
`8`-node `400 Gbit/s` expert-parallel fabric `(0, 8, 16, 24, 32, 40, 48, 56)`:

1. **Exact sub-MTU pacer oracle (`E7`, untouched `B = 1` decode step)**:
   - One `1`-token decode request (`context_len = 17`) with deterministic
     expert selection `(4 * k + layer) % 32` for `k = 0..7`, sending `1` vector
     to each of the `K = 7` remote ranks (`2,048 B` at `2 B` vs `1,024 B` at
     `1 B`).
   - By the single-packet MTU-pacer theorem above, each `2 B` phase takes
     `2,000,000 + 7 * 83,200 + (2,048 + 64) * 20 = 2,624,640 ps` and each `1 B`
     phase takes `2,000,000 + 7 * 83,200 + (1,024 + 64) * 20 = 2,604,160 ps`,
     giving exact `48`-phase packet network times (`T_step - T_compute`) of
     `125,982,720 ps` (`sym_2_2`), `125,491,200 ps` (`dir_1_2`), and
     `124,999,680 ps` (`low_1_1`), with exact `491,520 ps` phase-halving deltas
     at `0 ps` tolerance.
2. **Prospective multi-MTU batched decode bands (`B3` and `B4`, untouched
   `B = 24` and `B = 32` concurrent decode requests)**:
   - At production batched decode sizes `B = 24` and `B = 32` (`1` token per
     request, `context_len = 17`) with deterministic routed selection
     `(7 * token_idx + 11 * layer + 3 * k) % 32` (`k = 0..7`), each remote rank
     receives `17..20` vectors (`B = 24`, `34..40 KiB` at `2 B` vs `17..20 KiB`
     at `1 B`) or `25` vectors (`B = 32`, `51,200 B` = `13` MTU packets at
     `2 B` vs `25,600 B` = `7` MTU packets at `1 B`, exact step dispatch totals
     `8,396,800 B` at `2 B` and `4,198,400 B` at `1 B`).
   - Because per-peer decode messages span multiple `4,096 B` MTU packets in
     both widths, halving element width reduces packet counts from `9..13` to
     `5..7` packets per peer, so packet-level `rnic-nn` decode serialization
     excess above `T_compute + 96,000,000 ps` (`48 * 2,000,000 ps` propagation)
     scales inside `[0.73, 0.80]` for `dir_1_2 / sym_2_2` (`B3`) and inside
     `[0.48, 0.58]` for `low_1_1 / sym_2_2` (`B4`) at **both** `B = 24` and
     `B = 32`.

All four evidence classes (`fatal_guards`, `exact_oracles`,
`prospective_behavioral_instances`, `refusal_controls`) remain strictly
separate and are never summed.
