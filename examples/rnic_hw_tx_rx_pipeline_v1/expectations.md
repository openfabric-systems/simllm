# BACK-12 TX and RX Hardware Pipelines and Cross-Layer Fault Boundary: Pre-Registered Expectations

## Scope and Non-Claims

This study (`rnic_hw_tx_rx_pipeline_v1`) pre-registers the hardware pipeline stages, IEEE 802.1Qbb Priority Flow Control (`PFC`) state machine, `DCQCN` policy adapter integration, `ACK/NAK/RNR` retry and `ERR` transition rules, and cross-layer fault-injection boundary for `BACK-12` (`docs/modules/backends.md`):

- End-to-end TX hardware pipeline: WQE decode, `QPC` and `MPT/MTT` context/translation lookup, opcode-specific DMA (`SEND` and `RDMA_WRITE` requester payload read DMA vs zero requester payload read on `RDMA_READ` and `ATOMIC` request issue), MTU packetization with 24-bit `PSN` assignment, per-QP eligibility, round-robin multi-QP arbitration, `DCQCN` rate gating (`RnicCcReactionPoint`), per-priority (`0..7`) PFC egress pause gating, and MAC queue wire serialization.
- End-to-end RX hardware pipeline: per-priority ingress buffer with `XOFF/XON` hysteresis, per-priority headroom capacity, `512`-bit pause-quanta duration and pre-expiry `XOFF` refresh, insufficient-headroom drops, `HTSIM-9`-compatible `0x8808` (`opcode 0x0101`, `64 B`) fabric pause-frame envelopes, `PSN` sequence validation and message reassembly, `SEND`-to-`RQ` consumption (or `RNR NAK` backoff), one-sided `RDMA_WRITE`, `RDMA_READ` response generation, and `ATOMIC` read-modify-write + `ATOMIC_ACK`, Go-Back-N `PSN_SEQ_NAK` and `RTO` timeout recovery, `QP -> ERR` transition on retry/RNR exhaustion, and CQE production.
- Cross-layer fault boundary: deterministic index, seeded Bernoulli (`drop_ppm` over integer SplitMix64), and contiguous burst fault injection at named `tx_pipeline`, `wire_switch`, and `rx_pipeline` boundaries, where every loss emits location, reason, and `controlled`, `asserted`, or `inferred` evidence.
- `calibration_claim: false`: all pipeline stage service times, thresholds, and rates in this component study verify exact mechanism fidelity rather than new silicon measurements.

## Fatal Guards (`G1`-`G6`, Unscored)

1. `G1_provenance_and_external_output_dir`: external `--output-dir`, clean git tree, and frozen `expectations.json` SHA-256 verified.
2. `G2_existing_tx_rx_cc_header_byte_locks`: `rnic_tx_pipeline.h` (`b5df582c...`), `rnic_rx_pipeline.h` (`7b77e49c...`), and `rnic_cc.h` (`7d3d83f0...`) remain byte-identical.
3. `G3_native_rnic_werror_release_ctest`: `simllm_rnic` compiles in `Release` mode with `-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON` and passes all CTest targets.
4. `G4_every_loss_reports_location_reason_and_evidence_class`: every loss across all cells reports valid `location`, nonblank `reason`, and `evidence_class` in `{"controlled", "asserted", "inferred"}`.
5. `G5_one_sided_never_consumes_rq_while_send_consumes_one_rq_or_rnrs`: one-sided opcodes consume `0` `RQ` entries; each delivered `SEND` consumes `1` `RQ` entry or triggers `RNR NAK`.
6. `G6_pfc_xoff_xon_hysteresis_and_quanta_conservation`: `XOFF` fires only at `>= xoff_threshold_bytes`, `XON` fires only below `xon_threshold_bytes`, and `1` pause quantum equals `512` bit-times.

## Exact Oracles (`E1`-`E8`)

- `E1`: Closed-form stage and wire serialization at `400 Gbit/s` (`20 ps/B`), `wqe_decode = 40 ps`, `lookup = 60 ps`, `dma = 10 ps / 64 B`, `mtu = 1024 B`, `wire_delay = 500 ps`, `cqe_prod = 30 ps` across `send_2048b` (`2` packets, `2208 B` total wire, `rq_consumed = 1`, `responder_cqe = 44150 ps`, `requester_cqe = 45610 ps`), `rdma_read_2048b` (`0 B` requester TX payload DMA, `1` `64 B` request + `2` `1072 B` read responses = `2208 B`, `rq_consumed = 0`, `requester_cqe = 45930 ps`), and `atomic_faa_8b` (`76 B` request + `72 B` atomic ACK = `148 B`, `rq_consumed = 0`, `requester_cqe = 4110 ps`).
- `E2`: Round-robin `[101, 102, 101, 102]` MAC arbitration finishing at `80000 ps` (`4 * 20000 ps`) and single-CNP `DCQCN` cut halving `QP 101` to `200 Gbit/s` while `QP 102` remains at `400 Gbit/s`.
- `E3`: Priority-3 `100 Gbit/s` PFC (`10` quanta = `51200 ps`, `xoff = 4000 B`, `xon = 2000 B`, `headroom = 2000 B`): `1` `XOFF`, `0` priority-0 cross-blocking, `1` headroom absorption + `1` `pfc_headroom_overflow` (`controlled` at `rx_pipeline`), `1` pre-expiry `XOFF` refresh at `40960 ps`, and `1` `XON` upon draining below `2000 B`.
- `E4`: `4`-packet `SEND` under `PSN 1` drop (`1` `PSN_SEQ_NAK`, `1` `controlled` wire + `1` `asserted` RX fault, `3` Go-Back-N retransmissions, `"success"`), `PSN 3` tail drop (`1` `RTO`, `1` `controlled` wire + `1` `inferred` TX fault, `1` retransmission, `"success"`), and persistent loss (`max_retry_cnt = 2`, `3` timeouts -> `qp_state = "err"`, `"transport_retry_exceeded"`).
- `E5`: Empty-`RQ` `RNR NAK` single backoff recovery (`rnr_naks = 1`, `asserted`, `rq_consumed = 1`, `"success"`) vs RNR exhaustion (`max_rnr_retry = 2`, `rnr_naks = 3` -> `qp_state = "err"`, `"rnr_retry_exceeded"`).
- `E6`: Deterministic TX drop `[1, 4]`, repeatable SplitMix64 Bernoulli wire drop (`0` at `0 ppm`, exact repeat equality at `250000 ppm`, `400` at `1000000 ppm`), and contiguous RX burst drop `[2, 3, 4, 5]`.
- `E7`: `HTSIM-9` `64 B` Ethernet PFC frame (`ethertype = 0x8808 = 34824`, `opcode = 0x0101 = 257`, `class_enable_vec = 8`) emitted at `1000 ps` across `500 ps` wire pauses peer priority-3 TX over `[1500, 52700] ps` with `0 ps` non-paused priority delay.
- `E8`: `2 -> 1` `100 Gbit/s` fan-in where calibrated `DCQCN` reaction before the `PFC` `XOFF` threshold prevents both `XOFF` frames (`0`) and buffer overflow drops (`0`).

## Prospective Behavioral Sweeps (`B1`-`B6`) and Refusal Controls (`R1`-`R10`)

Behavioral sweeps verify Bernoulli loss-rate latency monotonicity (`B1`), contiguous burst vs spaced single-drop Go-Back-N efficiency (`B2`), headroom-shrink drop monotonicity (`B3`), `{1, 2, 4}`-QP round-robin line-rate aggregation (`B4`), `2x` vs `1x` wire-RTT scaling on `RDMA_READ` vs `RDMA_WRITE` (`B5`), and `XON/XOFF` hysteresis band oscillation reduction (`B6`), alongside ten fail-closed negative refusal controls (`R1`-`R10`).
