# Tail-free Ring-CAM target-topology packet KV handoff expectations (v2)

This is the expectations-only freeze for the successor TRAF-64 (and TRAF-61)
target-topology packet KV handoff study. It precedes the `ring_window_ps`
extension on `PacketKvHandoffPolicy`, the eight-rail Clos VoQ delay-bound helper
on `DisaggregatedClosProjection`, the v2 study harness, every v2 Group Operation
Assembly Language (GOAL), topology and backend artifact, and every v2 execution.

All five tracked files of `examples/pd_session_target_topology_handoff_v1`
(including its `REFUTED` `results.json` and `RESULTS.md`) are byte-locked in
`expectations.json` alongside `examples/pd_session_v1`,
`examples/pd_session_fabric_handoff_v1` and
`examples/disaggregated_target_topology_v1`.

## Why v1 refuted one relation and what v2 tests

In `pd_session_target_topology_handoff_v1`, all fatal guards and all 20
exact-oracle rows held with `0 ps` signed TTFT residual, and 11 of 12 behavioral
relations held, but `boundary` (`prefill-node-15 -> decode-node-39`) at
`200 Gbit/s` produced `16,300,800 ps` packet service at both 8 and 16 prompt
tokens (`0 ps` delta). Omitting `-rnic_cn_ring_window_ps` left the `rnic-cn`
receiver Ring-CAM resequencing window at the `64`-node default `783,879 ps`,
below the transient VoQ queueing burst created when eight tensor-parallel rails
release simultaneously onto a source leaf's eight uplinks. Early packets
(`packet_index = 3..5` on rail `124 -> 444`) were rejected as `late` and
recovered via deterministic `GAP_NACK` (`attempt = 1`, release at
`36,300,800 ps`), creating a recovery-RTT plateau that masked the shorter
`12`-packet and `24`-packet original tails.

### Network-calculus tail-free Ring-CAM window bound

On `PLACE-5`'s `448`-rank two-tier Clos (`56` leaves of `8` endpoints and `8`
uplinks, `8` spines of `56` downlinks), a role-paired node-to-node KV handoff
launches eight `1:1` rail flows from one source leaf to one destination leaf.
Under `margin_ppm = 900,000`, aggregate offered traffic across the eight rails
is `8 x 0.9 R = 7.2 R < 8 R` (strictly sub-critical per uplink and spine
downlink, `rho = 0.9 < 1`), so the transient VoQ backlog bound is independent of
total message length. Over one eight-uplink per-packet round-robin cycle with
strict-priority `64`-byte `DECLARE` control frames and `0.9x` PRBS phase skew
across the eight rails, the transient two-stage (`leaf -> spine -> leaf`) wire
burst ahead of a packet's no-load `eta_ps` is bounded by `10 x 4,160 + 8 x 64 =
42,112` wire bytes:

- at `200 Gbit/s`: `42,112 x 8 x 10^12 / 200e9 = 1,684,480 ps` (`1.68448 us`);
- at `400 Gbit/s`: `42,112 x 8 x 10^12 / 400e9 = 842,240 ps` (`0.84224 us`),
  which also explains why `783,879 ps` experienced `GAP_NACK` recovery at
  `400 Gbit/s` in `v1`.

Setting `ring_window_ps = 2,000,000` (`2.0 us = 125` Ring-CAM ticks of
`16,000 ps`) strictly dominates that sub-critical VoQ burst bound at both
`200` and `400 Gbit/s`, eliminating late Ring-CAM rejections (`0` `GAP_NACK`s)
for arbitrary prompt context lengths.

## Frozen runtime, source and sweep

Runtime and binary digests remain identical to `v1`: Python `3.10.18`, `vLLM`
`0.27.1`, pinned `third_party/htsim` `6efec16c54595e8905d37eb45ed9fc9fd7650be2`,
pinned `third_party/atlahs` `6ffbc358337c17101e9489c7218ba10c7d05bafa`, and
offline execution (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
`VLLM_ENABLE_V1_MULTIPROCESSING=0`, `CUDA_VISIBLE_DEVICES=""`).

Four parameters are swept on the live `VllmDisaggregatedSession`:

1. **Prompt context length (`3` levels, including unseen full-fixture `22`
   tokens):** `{8, 16, 22}` tokens from
   `examples/preplay_trace_v1/granite_length_cap.jsonl`, giving aggregate KV
   payloads `{393,216, 786,432, 1,081,344}` bytes and per-rail chunks
   `{49,152, 98,304, 135,168}` bytes (`{12, 24, 33}` `4,096`-byte payload
   packets = `{49,920, 99,840, 137,280}` wire bytes per rail).
2. **Physical Clos link bandwidth (`2` levels):** `{200, 400}` Gbit/s.
3. **Role-derived target node pair (`3` pairs, including unseen `mid`):**
   - `origin`: `("prefill-node-0", "decode-node-0")` -> `0..7` (`leaf-000`) to
     `128..135` (`leaf-016`);
   - `mid` (**held-out unseen pair**): `("prefill-node-7", "decode-node-19")` ->
     `56..63` (`leaf-007`) to `280..287` (`leaf-035`);
   - `boundary`: `("prefill-node-15", "decode-node-39")` -> `120..127`
     (`leaf-015`) to `440..447` (`leaf-055`).
4. **Ring-CAM delay window mode (`2` modes on `rnic-cn`):**
   - Primary tail-free Clos arm (`18` cells: `3` prompts x `2` bandwidths x `3`
     pairs): `ring_window_ps = 2,000,000` (`ring_wire_capacity_bytes =
     4,194,304`, `prbs_seed = 1`).
   - Default-window recovery comparator (`6` cells on `boundary`: `3` prompts x
     `2` bandwidths): `ring_window_ps = None` (`htsim_rnic` default
     `783,879 ps`).

Reference and compatibility cells in the same live session:

- `6` `off` and `declared-constant` (`100,000,000 ps`) control requests at
  `{8, 16, 22}` tokens (`0` backend runs and `0` packet directories);
- `6` bounded `deployment=None` `rnic-nn` requests (`(0, 8)..(7, 15)` at
  `{8, 16, 22}` tokens x `{200, 400}` Gbit/s);
- `6` target `448`-rank four-hop `rnic-nn` requests on the unseen `mid` pair
  (`(56, 280)..(63, 287)` at `{8, 16, 22}` tokens x `{200, 400}` Gbit/s, using
  resolved `4,000,000 ps` forward propagation).

Total session requests: `42` (`36` packet requests emitting `36` artifact
directories, plus `6` non-emitting constant/off controls).

## Exact closed forms, physical bounds and post-specified regressions

1. **Live metric conservation (`36` exact-oracle packet rows across `18`
   tail-free Clos, `6` default-window Clos, `6` target `4`-hop `rnic-nn` and
   `6` bounded `rnic-nn`, reported by class):**
   `packet_ttft_ps - constant_ttft_ps == (20,000,000 + packet_service_ps) -
   100,000,000` with `0 ps` residual, while decode `tpot_ps` and
   `decode_token_ids` equal the corresponding constant control.
2. **Exact four-hop propagation shift on unseen `mid` target `rnic-nn` (`6`
   exact-oracle rows across `{8, 16, 22}` tokens x `{200, 400}` Gbit/s):**
   `target_4hop_service_ps - bounded_service_ps == 2,000,000 ps` (`0 ps`
   residual).
3. **Constant versus off identity (`6` control rows):** `constant_ttft_ps -
   off_ttft_ps == 100,000,000 ps` at `{8, 16, 22}` tokens, and `{8, 16}` match
   `pd_session_v1` literals (`273,376,000` / `173,376,000` and `292,912,000` /
   `192,912,000 ps`).
4. **Explicitly labeled post-specified regressions (separate from prospective
   scoring):**
   - `4` bounded `{8, 16}` x `{200, 400}` Gbit/s TRAF-62 timestamps
     (`4,163,200`, `3,081,600`, `6,160,000`, `4,080,000 ps`);
   - `4` `v1` `boundary` `{8, 16}` x `{200, 400}` Gbit/s default-window
     `ring_window_ps=None` timestamps (`16,300,800`, `13,827,200`, `16,300,800`,
     `15,491,200 ps`, preserving the observed `0 ps` recovery plateau when
     `ring_window_ps` is omitted).
5. **Tight first-principles tail-free physical bounds on all `18`
   `ring_window_ps = 2,000,000` Clos cells:**
   - Floor: `4,000,000 + (chunk_bytes * 8 * 10^12) // R`.
   - Tail-free ceiling: `4,000,000 + (wire_bytes * 8 * 10^12) // (9 * R // 10) +
     2,000,000 + 5,000,000`, giving `[5,966,080, 13,218,666]` (`8` tok, `200G`),
     `[4,983,040, 12,109,333]` (`8` tok, `400G`), `[7,932,160, 15,437,333]`
     (`16` tok, `200G`), `[5,966,080, 13,218,666]` (`16` tok, `400G`),
     `[9,406,720, 17,101,333]` (`22` tok, `200G`), and `[6,703,360, 14,050,666]`
     (`22` tok, `400G`) picoseconds. Every tail-free ceiling lies strictly below
     the `v1` recovery-dominated `13.83` to `19.64 us` range at `{8, 16}` tokens.

## Prospectively scored behavioral relations

Four behavioral families (`33` genuine-risk instances total, never summed with
exact-oracle, regression or guard counts):

1. `bandwidth-reduction-increases-tail-free-clos-service` (`9` instances across
   `{8, 16, 22}` tokens x `{origin, mid, boundary}` at `ring_window_ps =
   2,000,000`): `service(200G) > service(400G)` and `ttft(200G) - ttft(400G) ==
   service(200G) - service(400G) > 0`.
2. `context-increase-increases-tail-free-clos-service` (`12` instances: `8 ->
   16` and `16 -> 22` tokens across `{200, 400}` Gbit/s x `{origin, mid,
   boundary}` at `ring_window_ps = 2,000,000`): `service(16) > service(8)` and
   `service(22) > service(16)` strictly on every pair, including `boundary` at
   `200 Gbit/s`.
3. `tail-free-ring-window-reduces-service-below-default-recovery` (`6` instances
   on `boundary` across `{8, 16, 22}` tokens x `{200, 400}` Gbit/s):
   `service(ring_window_ps=2,000,000) < service(ring_window_ps=None)`. Raising
   the Ring-CAM delay window by `+1,216,121 ps` strictly *reduces* end-to-end
   handoff service and TTFT across all six cells by eliminating `GAP_NACK`
   retransmission round trips.
4. `physical-tail-free-clos-exceeds-ideal-4hop-manifold` (`6` instances on
   unseen `mid` across `{8, 16, 22}` tokens x `{200, 400}` Gbit/s):
   `service_cn_tail_free > service_nn_4hop`.

All provenance, baseline byte-locks, `448`-rank topology and four-link path
checks, `[RNIC manifest] ring_window_ps=2000000` verification, PCIe ordering,
quiescence, disabled-arm non-emission, bounded-schema preservation and physical
bounds are **fatal and unscored**: any violation marks the run `VOID`.

## Scope and closure

A clean `PASS` (`33/33` prospective behavioral instances, all exact-oracle and
post-specified regression rows, and `fatal_guards == HELD`) qualifies the packet
KV handoff on PLACE-5's `448`-rank target topology and closes TRAF-64 and
TRAF-61.
