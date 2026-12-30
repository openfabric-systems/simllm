# BACK-12 TX and RX Hardware Pipelines and Cross-Layer Fault Boundary: Results

## Verdict

- **Verdict:** `PASS` (`calibration_claim: false`)
- **Fatal guards:** `6 / 6` passed (`G1`-`G6`)
- **Exact oracles:** `8 / 8` passed (`E1`-`E8`, `0 ps` and `0` byte/count residual on first scored run `run1`)
- **Prospective behavioral instances:** `6 / 6` passed (`B1`-`B6`, scored separately and never summed with guards, exact oracles, or refusal controls)
- **Refusal controls:** `10 / 10` passed (`R1`-`R10`)
- **Task closure:** Closes `BACK-12` in [backends.md](../../docs/modules/backends.md) and [task-ledger.json](../../docs/task-ledger.json).

## Pre-Registration and Run Provenance

1. **Expectations freeze commit (prior to implementation and execution):**
   - Commit: `f0c59bcf`
   - `expectations.json` SHA-256: `63f8972177f2907fc152f398da84a33bfd33397982deb184c2bb10a7c6621ac6`
   - Both [expectations.json](expectations.json) and [expectations.md](expectations.md) remained byte-identical across implementation and execution (`git diff f0c59bcf -- examples/rnic_hw_tx_rx_pipeline_v1/expectations.*` empty).
2. **Implementation commit:**
   - `fc2c2dca`: Native C++17 `RnicHwTxRxSession` (`simllm/rnic/rnic_hw_pipeline.h`, `src/rnic_hw_pipeline.cpp`), native CTest target (`simllm_rnic_hw_pipeline_test`), native validation probe (`simllm_rnic_hw_pipeline_probe`), Python unit tests (`tests/test_rnic_hw_tx_rx_pipeline.py`), and study harness (`examples/rnic_hw_tx_rx_pipeline_v1/run_study.py`).
3. **Run-attempt disclosure (external directory under `$SIMLLM_DATA_ROOT`):**
   - `run1` (at `fc2c2dca6618ef91f83c7c6afe2bfa56a25907ac`, `git_dirty: false`, first and only scored run, recorded in [results.json](results.json)): `PASS` across all `6/6` fatal guards, `8/8` exact oracles, `6/6` prospective behavioral instances, and `10/10` refusal controls.
   - Compiled Release `-Werror` binary SHA-256 digests (`run1`, temporary CMake build tree removed after digest capture):
     - `simllm_rnic_hw_pipeline_test`: `7e1a0a5b21ca2a25324a6f4384d2c92eaf50d7459ce74793750b776c37d1bf0b`
     - `simllm_rnic_hw_pipeline_probe`: `974d1ca5e22f9fadab35ba83c5d37562e5f3ebee2ae8950ca8dc8e0df3210a87`

Portable invocation:

```bash
source .env.local.sh
PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" -m examples.rnic_hw_tx_rx_pipeline_v1.run_study \
  --output-dir "$SIMLLM_DATA_ROOT/rnic_hw_tx_rx_pipeline_v1/run1"
```

## Fatal Guards (`6 / 6` Held, Unscored)

| Guard | Requirement | Observed | Status |
|---|---|---|---|
| `G1` | External `--output-dir`, clean git checkout, frozen `expectations.json` SHA-256 | `git_dirty = false`, `63f89721...` verified | Held |
| `G2` | Existing `rnic_tx_pipeline.h`, `rnic_rx_pipeline.h`, and `rnic_cc.h` SHA-256 byte-locks | All 3 SHA-256 digests (`b5df582c...`, `7b77e49c...`, `7d3d83f0...`) exact | Held |
| `G3` | Native `simllm_rnic` Release build with `-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON` and full CTest pass | `15 / 15` CTest targets passed (`0.11 s`) | Held |
| `G4` | Every loss across TX, wire, and RX boundaries reports location, reason, and `controlled`, `asserted`, or `inferred` evidence | `749 / 749` recorded fault events validated | Held |
| `G5` | One-sided opcodes (`RDMA_WRITE`, `RDMA_READ`, `ATOMIC`) consume `0` `RQ` entries while `SEND` consumes `1` `RQ` entry or raises `RNR NAK` | Verified across all `SEND` and one-sided cells | Held |
| `G6` | IEEE 802.1Qbb PFC `XOFF` and `XON` hysteresis thresholds and `512`-bit pause-quanta conservation | `10` quanta at `100 Gbit/s` = `51,200 ps`, `1` `XOFF` and `1` `XON` per cycle | Held |

## Exact Oracles (`8 / 8` Passed)

- **`E1` (TX/RX stage decomposition, opcode-specific DMA, packetization, and MAC serialization at `400 Gbit/s`):**
  - `send_2048b`: `2048 B` requester TX DMA (`320 ps`), `2` packets (`2208 B` total wire with `64 B` `ACK`), `1` `RQ` consumed, responder CQE at `44,150 ps`, requester CQE at `45,610 ps` (`0 ps` residual).
  - `rdma_read_2048b`: `0 B` requester TX payload DMA, `1` `64 B` read request + `2` `1072 B` read responses (`2208 B` total wire), `0` `RQ` consumed, `0` responder CQEs, requester CQE at `45,930 ps` (`0 ps` residual).
  - `atomic_faa_8b`: `0 B` requester TX payload DMA, `76 B` atomic request + `72 B` atomic `ACK` (`148 B` total wire), `0` `RQ` consumed, `0` responder CQEs, requester CQE at `4,110 ps` (`0 ps` residual).
- **`E2` (Multi-QP round-robin MAC arbitration and `DCQCN` rate gate):** `[101, 102, 101, 102]` grant order finishing MAC serialization at `80,000 ps`; single `CNP` on `QP 101` cuts `QP 101` to `200 Gbit/s` while `QP 102` holds `400 Gbit/s`.
- **`E3` (Per-priority `PFC` `XOFF` and `XON` hysteresis, refresh, and headroom overflow):** Priority-3 `100 Gbit/s` receiver (`xoff = 4000 B`, `xon = 2000 B`, `headroom = 2000 B`) emitted `1` `XOFF`, `1` pre-expiry `XOFF` refresh, and `1` `XON`, left priority-0 unblocked (`prio0_blocked_by_prio3_xoff = false`), absorbed `1` in-flight headroom packet, and recorded `1` `pfc_headroom_overflow` (`location = "rx_pipeline"`, `evidence_class = "controlled"`).
- **`E4` (`PSN_SEQ_NAK` Go-Back-N recovery vs `RTO` tail timeout and `QP -> ERR`):** `PSN 1` wire drop recovered via `1` `PSN_SEQ_NAK` (`1` `controlled` wire fault + `1` `asserted` RX fault, `3` retransmissions, `"success"`); `PSN 3` tail drop recovered via `1` `RTO` (`1` `controlled` wire fault + `1` `inferred` TX fault, `1` retransmission, `"success"`); persistent loss (`max_retry_cnt = 2`) transitioned QP to `"err"` after `3` timeouts with `"transport_retry_exceeded"`.
- **`E5` (`RNR NAK` backoff recovery vs `RNR` exhaustion):** Late `RQ` post recovered after `1` `asserted` `RNR NAK` (`rq_consumed = 1`, `"success"`), whereas empty `RQ` beyond `max_rnr_retry = 2` transitioned QP to `"err"` after `3` `RNR NAK`s with `"rnr_retry_exceeded"`.
- **`E6` (Deterministic, SplitMix64 Bernoulli, and contiguous burst fault injection across three boundaries):** `[1, 4]` at `tx_pipeline`, `0` / identical repeat / `400` drops across `{0, 250000, 1000000} ppm` at `wire_switch`, and `[2, 3, 4, 5]` burst drops at `rx_pipeline`.
- **`E7` (`HTSIM-9` `0x8808` Ethernet `PFC` frame envelope):** `64 B` frame (`ethertype = 34824`, `opcode = 257`, `class_enable_vec = 8`) emitted at `1,000 ps` over `500 ps` wire paused peer priority-3 TX over `[1500, 52700] ps` with `0 ps` non-paused priority-0 delay.
- **`E8` (`DCQCN` reaction before `PFC` threshold under `2 -> 1` `100 Gbit/s` fan-in):** Calibrated `DCQCN` (`10` rate cuts) held receiver occupancy below `XOFF` (`0` `XOFF` frames, `0` drops) whereas disabling `DCQCN` and `PFC` produced `29` buffer-overflow drops.

## Prospective Behavioral Relations (`6 / 6` Passed) and Refusal Controls (`10 / 10` Passed)

- `B1` (completion latency `[1,384,810 < 1,706,410 < 4,974,010] ps` across `{0, 50000, 150000} ppm` Bernoulli wire loss), `B2` (`4`-packet contiguous burst `1` episode (`563,050 ps`) < spaced `4` episodes (`691,690 ps`)), `B3` (`[2 < 4 < 10]` headroom drops across `[8192, 4096, 1024] B`), `B4` (`[20,420,000 > 10,200,000 > 5,120,000] ps` `{1, 2, 4}`-QP round-robin line-rate aggregation, `2.002x` and `1.992x`), `B5` (`+4,000` and `+19,000 ps` `2x` wire scaling on `RDMA_READ` vs `+2,000` and `+9,500 ps` `1x` arrival scaling on `RDMA_WRITE`), and `B6` (`22 > 15` pause frames on narrow vs wide `XON` and `XOFF` hysteresis) all passed.
- All ten refusal controls (`R1`-`R10`) failed closed on `xon >= xoff`, `priority > 7`, `drop_ppm > 1,000,000`, zero `MTU` or zero MAC wire rate, zero burst length, `ERR`-state WQE submission, `PFC` frame delivery with `PFC` disabled, `CNP` delivery with `DCQCN` disabled, retry transport with zero `RTO`, and fault records missing location or reason.
