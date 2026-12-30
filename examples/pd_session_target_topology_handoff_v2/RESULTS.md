# Tail-free Ring-CAM target-topology packet KV handoff result (v2)

The tail-free Ring-CAM target-topology packet KV handoff study **PASSES** across
every separate evidence class, closing TRAF-64 and TRAF-61. All fatal guards
hold (`0` findings), all `33/33` prospectively scored behavioral instances hold
across four families, all `39` exact-oracle rows hold in their separate classes
with `0 ps` signed TTFT residual and unchanged decode TPOT, and all `12/12`
explicitly labeled post-specified regression rows hold.

Configuring `PacketKvHandoffPolicy(ring_window_ps=2_000_000)` above the
network-calculus eight-rail sub-critical VoQ burst bound (`42,112` wire bytes:
`1,684,480 ps` at `200 Gbit/s` and `842,240 ps` at `400 Gbit/s`) eliminates the
early-packet `GAP_NACK` recovery plateau discovered and preserved in
[v1](../pd_session_target_topology_handoff_v1/RESULTS.md). Raising the
receiver Ring-CAM delay window by `+1,216,121 ps` over the `64`-node default
(`783,879 ps`) reduces end-to-end `448`-rank Clos handoff service and TTFT by
`2,966,400` to `6,960,000 ps` across `{8, 16, 22}` prompt tokens and `{200,
400}` Gbit/s on `boundary` (`prefill-node-15 -> decode-node-39`), while
restoring strict monotonicity with respect to both link bandwidth and prompt
context across `origin`, the held-out unseen `mid` pair (`prefill-node-7 ->
decode-node-19`), and `boundary`.

## Provenance and chronology

All five tracked files of `examples/pd_session_target_topology_handoff_v1`
(including its `REFUTED` `11/12` verdict at commit
`580b70428f194b18ed235dc035f525f5135118bd`) remain byte-identical, alongside
all 19 historical baseline files of `pd_session_v1`,
`pd_session_fabric_handoff_v1`, and `disaggregated_target_topology_v1`.

The v2 expectations-only freeze landed in
`9fbe40eeaf1cff0018df2d289a49b761662ccaa2` before any `ring_window_ps` or VoQ
bound implementation, before the v2 study harness, and before any v2 artifact or
execution. Because the pinned prompt fixture
(`examples/preplay_trace_v1/granite_length_cap.jsonl`) holds `22` input tokens,
v2 froze `{8, 16, 22}` prompt tokens (`{393,216, 786,432, 1,081,344}` aggregate
KV bytes; `{12, 24, 33}` `4,096`-byte payload packets per rail) rather than `32`
tokens while keeping `v1/RESULTS.md` untouched.

Commit `e5ea2a8b0da0c5a4cc93bd8ae2359356a8a96c8d` added
`DisaggregatedClosProjection.subcritical_voq_burst_delay_ps()`,
`PacketKvHandoffPolicy.ring_window_ps`, unit tests, and
`examples/pd_session_target_topology_handoff_v2/run_study.py`. The scored run
(`$SIMLLM_TRAF64_RUN_ROOT/v2-run1`) executed offline on Python `3.10.18` and
`vLLM` `0.27.1` against pinned `third_party/htsim`
`6efec16c54595e8905d37eb45ed9fc9fd7650be2` and `third_party/atlahs`
`6ffbc358337c17101e9489c7218ba10c7d05bafa`. The raw result JSON has SHA-256
`6677ab3e6c051814d98c1a1ae622fb7336bb30ed3cb6cb1503c7be07b2feea5f`; the tracked
portable summary is [results.json](results.json).

## Separate evidence classes

- **Fatal unscored guards:** `HELD` (`0` findings). All 24 historical baseline
  file locks (including `v1`), all 9 pre-v2 `git-blob:580b7042` source locks,
  the `448`-rank, `56`-leaf, `8`-spine, `896`-link
  `simllm-disaggregated-448-clos-declared-v1` manifest
  (`5f372f96b73e9b0c2c632ae4ffd4062f92620c4d1efb2b67c2cd2e0e1da70c75`) and
  placement (`48029d871293762007ab33082d59a7b5a4efb22583394e718c97e733717fd709`),
  eight four-link Clos paths per target request, `[RNIC manifest]
  ring_window_ps=2000000` on all 18 tail-free Clos runs, `20,000,000 ps` PCIe
  submission ordering, backend quiescence, disabled-arm non-emission (`36`
  packet directories across `42` session requests), bounded TRAF-62 schema
  preservation, and all 18 tight first-principles `[floor, ceiling]` brackets
  held.
- **Exact-oracle rows (reported by class, never summed with behavioral counts):**
  - `18/18` primary tail-free (`ring_window_ps = 2,000,000 ps`) `448`-rank
    `rnic-cn` Clos live-metric conservation rows (`0 ps` signed TTFT residual
    and exact decode TPOT and token-ID match);
  - `6/6` default-window (`ring_window_ps = None`) `448`-rank `rnic-cn` Clos
    live-metric conservation rows on `boundary` (`0 ps` signed TTFT residual);
  - `6/6` held-out unseen `mid` (`prefill-node-7 -> decode-node-19`, ranks
    `56..63 -> 280..287`) `448`-rank four-hop `rnic-nn` propagation-shift rows
    (`+2,000,000 ps` exact shift over bounded TRAF-62 and `0 ps` TTFT residual);
  - `6/6` bounded `deployment=None` `rnic-nn` compatibility rows (`0 ps` TTFT
    residual across `{8, 16, 22}` tokens x `{200, 400}` Gbit/s);
  - `3/3` `declared-constant` minus `off` `100,000,000 ps` identity rows across
    `{8, 16, 22}` tokens (`6` non-emitting control requests).
- **Explicitly labeled post-specified regressions (unscored):** `12/12` held
  (`4` `pd_session_v1` control timestamps at `{8, 16}` tokens, `4` bounded
  TRAF-62 timestamps at `{8, 16}` tokens x `{200, 400}` Gbit/s, and `4` `v1`
  `boundary` default-window timestamps at `{8, 16}` tokens x `{200, 400}`
  Gbit/s).
- **Prospectively scored behavioral relations:** `33/33` held across `4`
  families:
  - `9/9` `bandwidth-reduction-increases-tail-free-clos-service` (`200` vs
    `400 Gbit/s` across `{8, 16, 22}` tokens x `{origin, mid, boundary}`, deltas
    `+1,660,800` to `+3,824,000 ps`);
  - `12/12` `context-increase-increases-tail-free-clos-service` (`8 -> 16` and
    `16 -> 22` tokens across `{200, 400}` Gbit/s x `{origin, mid, boundary}`,
    deltas `+748,800` to `+2,332,800 ps`);
  - `6/6` `tail-free-ring-window-reduces-service-below-default-recovery`
    (`ring_window_ps = 2,000,000 ps` vs `None` on `boundary` across `{8, 16,
    22}` tokens x `{200, 400}` Gbit/s, reductions `2,966,400` to
    `6,960,000 ps`);
  - `6/6` `physical-tail-free-clos-exceeds-ideal-4hop-manifold` (tail-free
    `rnic-cn` vs four-hop `rnic-nn` on held-out `mid` across `{8, 16, 22}`
    tokens x `{200, 400}` Gbit/s, deltas `+2,432,000` to `+3,680,000 ps`).

## Tail-free Clos versus default-window and four-hop manifold timings

| Pair | Prompt tokens | Aggregate KV bytes | Link | `4`-hop `rnic-nn` service | Default-window `rnic-cn` service | Tail-free `rnic-cn` service (`2.0 us`) | Tail-free `[floor, ceiling]` | Tail-free `rnic-cn` TTFT | Signed TTFT delta vs constant | TPOT |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `origin` (`0..7 -> 128..135`) | 8 | 393,216 | 200G | n/a | n/a | 9,340,800 ps | `[5,966,080, 13,218,666]` | 202,716,800 ps | -70,659,200 ps | 77,952,000 ps |
| `mid` (`56..63 -> 280..287`, unseen) | 8 | 393,216 | 200G | 6,163,200 ps | n/a | 9,340,800 ps | `[5,966,080, 13,218,666]` | 202,716,800 ps | -70,659,200 ps | 77,952,000 ps |
| `boundary` (`120..127 -> 440..447`) | 8 | 393,216 | 200G | n/a | 16,300,800 ps | 9,340,800 ps | `[5,966,080, 13,218,666]` | 202,716,800 ps | -70,659,200 ps | 77,952,000 ps |
| `origin` (`0..7 -> 128..135`) | 8 | 393,216 | 400G | n/a | n/a | 7,590,400 ps | `[4,983,040, 12,109,333]` | 200,966,400 ps | -72,409,600 ps | 77,952,000 ps |
| `mid` (`56..63 -> 280..287`, unseen) | 8 | 393,216 | 400G | 5,081,600 ps | n/a | 7,513,600 ps | `[4,983,040, 12,109,333]` | 200,889,600 ps | -72,486,400 ps | 77,952,000 ps |
| `boundary` (`120..127 -> 440..447`) | 8 | 393,216 | 400G | n/a | 13,827,200 ps | 7,680,000 ps | `[4,983,040, 12,109,333]` | 201,056,000 ps | -72,320,000 ps | 77,952,000 ps |
| `origin` (`0..7 -> 128..135`) | 16 | 786,432 | 200G | n/a | n/a | 11,673,600 ps | `[7,932,160, 15,437,333]` | 224,585,600 ps | -68,326,400 ps | 77,976,000 ps |
| `mid` (`56..63 -> 280..287`, unseen) | 16 | 786,432 | 200G | 8,160,000 ps | n/a | 11,673,600 ps | `[7,932,160, 15,437,333]` | 224,585,600 ps | -68,326,400 ps | 77,976,000 ps |
| `boundary` (`120..127 -> 440..447`) | 16 | 786,432 | 200G | n/a | 16,300,800 ps | 11,670,400 ps | `[7,932,160, 15,437,333]` | 224,582,400 ps | -68,329,600 ps | 77,976,000 ps |
| `origin` (`0..7 -> 128..135`) | 16 | 786,432 | 400G | n/a | n/a | 8,761,600 ps | `[5,966,080, 13,218,666]` | 221,673,600 ps | -71,238,400 ps | 77,976,000 ps |
| `mid` (`56..63 -> 280..287`, unseen) | 16 | 786,432 | 400G | 6,080,000 ps | n/a | 8,761,600 ps | `[5,966,080, 13,218,666]` | 221,673,600 ps | -71,238,400 ps | 77,976,000 ps |
| `boundary` (`120..127 -> 440..447`) | 16 | 786,432 | 400G | n/a | 15,491,200 ps | 9,011,200 ps | `[5,966,080, 13,218,666]` | 221,923,200 ps | -70,988,800 ps | 77,976,000 ps |
| `origin` (`0..7 -> 128..135`) | 22 | 1,081,344 | 200G | n/a | n/a | 13,334,400 ps | `[9,406,720, 17,101,333]` | 241,030,400 ps | -66,665,600 ps | 77,976,000 ps |
| `mid` (`56..63 -> 280..287`, unseen) | 22 | 1,081,344 | 200G | 9,657,600 ps | n/a | 13,337,600 ps | `[9,406,720, 17,101,333]` | 241,033,600 ps | -66,662,400 ps | 77,976,000 ps |
| `boundary` (`120..127 -> 440..447`) | 22 | 1,081,344 | 200G | n/a | 16,300,800 ps | 13,334,400 ps | `[9,406,720, 17,101,333]` | 241,030,400 ps | -66,665,600 ps | 77,976,000 ps |
| `origin` (`0..7 -> 128..135`) | 22 | 1,081,344 | 400G | n/a | n/a | 9,510,400 ps | `[6,703,360, 14,050,666]` | 237,206,400 ps | -70,489,600 ps | 77,976,000 ps |
| `mid` (`56..63 -> 280..287`, unseen) | 22 | 1,081,344 | 400G | 6,828,800 ps | n/a | 9,760,000 ps | `[6,703,360, 14,050,666]` | 237,456,000 ps | -70,240,000 ps | 77,976,000 ps |
| `boundary` (`120..127 -> 440..447`) | 22 | 1,081,344 | 400G | n/a | 15,491,200 ps | 9,760,000 ps | `[6,703,360, 14,050,666]` | 237,456,000 ps | -70,240,000 ps | 77,976,000 ps |

## Mechanism verification on unseen `22`-token and `mid` cells

1. **Unseen `22`-token default-window plateau confirmation:** On `boundary` with
   `ring_window_ps=None`, the unseen `22`-token cell (`33` packets per rail,
   `1,081,344` aggregate bytes) also completed in `16,300,800 ps` at `200
   Gbit/s` and `15,491,200 ps` at `400 Gbit/s`, matching the `16`-token cell to
   `0 ps` at both bandwidths. Because the original `33`-packet tail arrives
   around `31.33 us` (at `200 Gbit/s`) and `27.76 us` (at `400 Gbit/s`), early
   packet `attempt = 1` `GAP_NACK` recovery (`36,300,800 ps` at `200 Gbit/s`;
   `35,491,200 ps` at `400 Gbit/s`) continues to mask payload growth whenever
   the Ring-CAM delay window is left below the `42,112`-byte VoQ burst bound.
2. **Tail-free restoration (`ring_window_ps = 2,000,000 ps`):** Across all three
   node pairs (including held-out `mid`), packet service scales almost uniformly
   with payload at `200 Gbit/s` (`9.34 us` -> `11.67 us` -> `13.33 us`, adding
   `+2.33 us` for `+12` packets/rail and `+1.66 us` for `+9` packets/rail, exact
   to the `0.9 x 200 Gbit/s = 180 Gbit/s` paced rail rate of `184,889 ps` per
   `4,160`-byte wire packet) and at `400 Gbit/s` (`7.51..7.68 us` ->
   `8.76..9.01 us` -> `9.51..9.76 us`), with node-seeded PRBS phase differences
   across `origin`, `mid`, and `boundary` bounded within `<= 250,000 ps`
   (`0.25 us`).

## Registry closure

TRAF-64 and TRAF-61 close on this clean prospective pass, with `v1` preserved
unchanged as the mechanism discovery record.
