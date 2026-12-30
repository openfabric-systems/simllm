# Target-topology packet KV handoff result (v1)

The target-topology packet KV handoff mechanism holds every fatal guard and all
20 exact-oracle rows across its separate evidence classes, with 0 ps signed
TTFT residual and unchanged decode TPOT, but the frozen behavioral suite is
**REFUTED** on 1 of 12 scored instances (`11/12` behavioral relations held). On
the upper-boundary node pair (`prefill-node-15 -> decode-node-39`, global ranks
`120..127 -> 440..447`) at 200 Gbit/s, doubling prompt context from 8 to 16
tokens (`49,152` to `98,304` bytes per rail) produces an identical packet
service of `16,300,800 ps` (`0 ps` difference) rather than a strict increase.
Because the default `rnic-cn` Ring-CAM delay window (`783,879 ps`) lies below
the eight-rail leaf-uplink round-robin phase-collision burst (`1,684,480 ps` at
200 Gbit/s; `842,240 ps` at 400 Gbit/s), early packets trigger deterministic
`GAP_NACK` recovery whose retransmission arrival at `36,300,800 ps` masks the
shorter `12`-packet and `24`-packet original tails. TRAF-64 and TRAF-61 remain
open on this v1 study and proceed to a separately frozen tail-free Ring-CAM
qualification (`pd_session_target_topology_handoff_v2`).

## Provenance and chronology

Initial expectations were committed in `d0e13743`; the final pre-implementation,
pre-run expectations-only commit is `fbaf6c3d0e4529ca4858e42bfe471ded4ae09df8`
(fixing only the pre-existing prompt fixture SHA-256 before any implementation
or run). The target-topology projector, `PacketKvHandoffPolicy` extension and
study harness landed in `67344968`.

An initial attempt (`run1` under `$SIMLLM_TRAF64_RUN_ROOT/run1`) completed the
first `htsim_rnic` execution (`physical_quiescence_time_ps=26163200`) and
stopped in Python manifest token validation because `[RNIC manifest]` prints
per-rank `nics=1` alongside `ranks=448` and `physical_nodes=448` rather than
`nics=448`. Commit `00e11d04da9b5a7ddd8ad288a3b76b8b437ad9da` corrected that
two-line token check without touching `expectations.md` or `expectations.json`.
`run1` is retained in external run storage and never rescored.

The scored execution (`run2` under `$SIMLLM_TRAF64_RUN_ROOT/run2`) ran offline
on Python `3.10.18` and `vLLM` `0.27.1` against pinned `third_party/htsim`
`6efec16c54595e8905d37eb45ed9fc9fd7650be2` and `third_party/atlahs`
`6ffbc358337c17101e9489c7218ba10c7d05bafa`. The raw result JSON has SHA-256
`13229bcffa4edb0d9e6edfc4613b0865074bf30964cb49c19d4d16d758ded757`; the tracked
portable summary is [results.json](results.json).

## Separate evidence classes

- **Fatal unscored guards:** `HELD` (`0` findings). The `448`-rank, `56`-leaf,
  `8`-spine, `896`-link `simllm-disaggregated-448-clos-declared-v1` manifest
  (`5f372f96b73e9b0c2c632ae4ffd4062f92620c4d1efb2b67c2cd2e0e1da70c75`) and
  placement (`48029d871293762007ab33082d59a7b5a4efb22583394e718c97e733717fd709`),
  all 19 historical baseline files, role-derived endpoint pairs, eight
  four-link resolved Clos paths per target request, projected `ns-tm3`
  `target-clos.topo`, `20,000,000 ps` PCIe ordering, backend quiescence,
  disabled-arm non-emission (`16` packet directories across `20` session
  requests), and `[floor, ceiling]` physical bounds all held.
- **Exact-oracle rows (reported by class, never summed with behavioral counts):**
  - `8/8` primary `448`-rank `rnic-cn` Clos live-metric conservation rows (`0 ps`
    signed TTFT residual and exact TPOT match);
  - `4/4` target `448`-rank `rnic-nn` four-hop manifold rows (`+2,000,000 ps`
    exact propagation shift over bounded TRAF-62 and `0 ps` TTFT residual);
  - `4/4` bounded `deployment=None` TRAF-62 compatibility rows (`0 ps` drift and
    exact artifact-schema preservation);
  - `4/4` `declared-constant` and `off` control rows (`0 ps` drift from
    `pd_session_v1`).
- **Scored behavioral relations:** `11/12` across `3` families (`4/4`
  `bandwidth-reduction-increases-clos-service`, `3/4`
  `context-doubling-increases-clos-service`, `4/4`
  `physical-clos-exceeds-ideal-4hop-manifold`).

## Observed target Clos and manifold timings

| Pair | Context | Link | Target `rnic-nn` service | Target `rnic-cn` service | Complete `rnic-cn` handoff | `rnic-cn` TTFT | Constant TTFT | Signed TTFT delta | TPOT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `origin` (`0..7 -> 128..135`) | 8 | 200 Gbit/s | 6,163,200 ps | 17,308,800 ps | 37,308,800 ps | 210,684,800 ps | 273,376,000 ps | -62,691,200 ps | 77,952,000 ps |
| `boundary` (`120..127 -> 440..447`) | 8 | 200 Gbit/s | n/a | 16,300,800 ps | 36,300,800 ps | 209,676,800 ps | 273,376,000 ps | -63,699,200 ps | 77,952,000 ps |
| `origin` (`0..7 -> 128..135`) | 8 | 400 Gbit/s | 5,081,600 ps | 14,659,200 ps | 34,659,200 ps | 208,035,200 ps | 273,376,000 ps | -65,340,800 ps | 77,952,000 ps |
| `boundary` (`120..127 -> 440..447`) | 8 | 400 Gbit/s | n/a | 13,827,200 ps | 33,827,200 ps | 207,203,200 ps | 273,376,000 ps | -66,172,800 ps | 77,952,000 ps |
| `origin` (`0..7 -> 128..135`) | 16 | 200 Gbit/s | 8,160,000 ps | 19,635,200 ps | 39,635,200 ps | 232,547,200 ps | 292,912,000 ps | -60,364,800 ps | 77,976,000 ps |
| `boundary` (`120..127 -> 440..447`) | 16 | 200 Gbit/s | n/a | 16,300,800 ps | 36,300,800 ps | 229,212,800 ps | 292,912,000 ps | -63,699,200 ps | 77,976,000 ps |
| `origin` (`0..7 -> 128..135`) | 16 | 400 Gbit/s | 6,080,000 ps | 15,657,600 ps | 35,657,600 ps | 228,569,600 ps | 292,912,000 ps | -64,342,400 ps | 77,976,000 ps |
| `boundary` (`120..127 -> 440..447`) | 16 | 400 Gbit/s | n/a | 15,491,200 ps | 35,491,200 ps | 228,403,200 ps | 292,912,000 ps | -64,508,800 ps | 77,976,000 ps |

## Mechanism of the single refuted relation

In `rnic-cn`, omitting `-rnic_cn_ring_window_ps` leaves the receiver Ring-CAM
delay window at the `64`-node default `783,879 ps` (`0.783879 us`), even when
`-rnic_cn_ring_capacity_bytes 4194304` satisfies the `448`-node wire-capacity
bound. When all eight tensor-parallel rails on a source leaf (`leaf-015`,
ranks `120..127`) release simultaneously at `20,000,000 ps`, per-packet path
round-robin starts every sender at route cursor `0` (`uplink 0`), while `0.9x`
node-seeded PRBS pacing shifts individual rails across adjacent slots. Under
sub-critical `0.9 R` aggregate arrival per uplink, the transient leaf-uplink and
spine-downlink VoQ backlog reaches up to `42,112` wire bytes (`1,684,480 ps` at
200 Gbit/s; `842,240 ps` at 400 Gbit/s), exceeding `783,879 ps`.

On `boundary` at 200 Gbit/s:

- Non-retried rails scale with payload as expected: for example, rail
  `120 -> 440` increases from `7,961,600 ps` (`49,152` bytes, `12` packets) to
  `9,958,400 ps` (`98,304` bytes, `24` packets), a `+1,996,800 ps` increase.
- On rail `124 -> 444`, early packets `3, 4, 5` (present in both the `12`-packet
  and `24`-packet transfers) exceed `783,879 ps` queueing age, are rejected by
  Ring-CAM as `late`, and trigger `GAP_NACK` at `26,626,560 ps`. Deterministic
  retransmissions (`attempt = 1`) inject at `30,176,000..30,841,600 ps` and
  release from receiver `444`'s Ring-CAM at `36,300,800 ps` (`16,300,800 ps`
  service).
- Because all `24` original packets of the `16`-token shard arrive and release
  around `29.96 us`, well before `36,300,800 ps`, ordered flow completion is
  pinned to that exact `attempt = 1` recovery release at both 8 and 16 tokens,
  producing `service(16) - service(8) = 0 ps`.

## Project effect

The frozen strict inequality is not relaxed after observation, and `v1` remains
permanently recorded as `REFUTED`. A separate prospectively frozen successor
study (`examples/pd_session_target_topology_handoff_v2`) exposes explicit
`ring_window_ps` configuration on `PacketKvHandoffPolicy` and tests the
network-calculus-derived tail-free Ring-CAM window (`2,000,000 ps`, `0`
`GAP_NACK`s) across `{8, 16, 32}` tokens and `{origin, mid, boundary}` node
pairs before closing TRAF-64 and TRAF-61.
