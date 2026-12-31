# Pre-Registered Expectations: Declared Receive Service Framework Projection (`BACK-76`)

## Scope and Hypothesis

This pre-registration freezes the acceptance gates, closed-form integer
picosecond oracles, request-level width and rate behavioral sweeps, and
fail-closed refusal controls for `BACK-76` before any implementation code is
written.

`BACK-76` bridges two existing halves:

1. **Strict effective-hardware and session configuration:** expose declared
   receive service geometry (`beat_bytes`, `period_ps`, `phase_ps`,
   `token_capacity_bytes`, `ready_semantics`, `drain_bps`, and `ingress_bytes`)
   through the native C++17 (`session_record.cpp`) and Python
   (`simllm/backends/rnic_records.py` and `simllm/backends/composed_rnic.py`)
   effective-hardware and session configuration schemas when
   `SerializedPacketBeats` is explicitly selected, while omitting
   `network.receive_service` whenever selection is absent (`Fluid` or disabled
   receive pipeline) so every accepted `v1`, `v2`, `v3`, and bypass hash and
   artifact remains byte-identical.
2. **Native receive-event projection into `StepResult`, `TTFT`, and `TPOT`:**
   drive coupled native `RnicDevice` requester and responder endpoints under one
   retained native authority (`SimllmNativeRnicSession` in
   `RnicAuthorityMode.STRUCTURAL`), carry the responder's native serialized
   beat-drain completion events through transport delivery and requester CQE
   visibility into `ExecutionGraph`, `CoarseDeviceRuntime`, and
   `CompletionReducer`, and keep **component receive-service drain time**
   strictly distinct from **transport delivery** and **request completion**.

## Independent Closed-Form Derivation

Let wire link rate be $R_{\text{link}} = 200\text{ Gb/s}$, requester scalar
doorbell service $D = 1000\text{ ps}$, one-way wire propagation delay
$\tau_{\text{wire}} = 1800\text{ ps}$, requester scalar CQE write service
$C = 1000\text{ ps}$, RoCEv2 wire header $H = 64\text{ B}$, and virtual start
clock $T_0 = 7000\text{ ps}$.

For a packet of payload $p$ bytes and wire length $L = p + 64$ bytes:

- Link serialization time at $200\text{ Gb/s}$ is
  $\Delta_{\text{tx}}(L) = 8 L \cdot 10^{12} / (200 \cdot 10^9) = 40 L\text{ ps}$.
  For $p = 21\text{ B}$ ($L = 85\text{ B}$), $\Delta_{\text{tx}}(85) = 3400\text{ ps}$
  and packet 0 arrives at the responder PHY at
  $t_{\text{rx},0} = 1000 + 3400 + 1800 = 6200\text{ ps}$.
  For $p = 4032\text{ B}$ ($L = 4096\text{ B}$),
  $\Delta_{\text{tx}}(4096) = 163840\text{ ps}$ and
  $t_{\text{rx},0} = 1000 + 163840 + 1800 = 166640\text{ ps}$.
- On the responder's `RnicRxPipeline` (`SerializedPacketBeats`), beat ticks fall
  on $t_k = \phi + (k - 1) T_{\text{clk}}$ ($k \ge 1$). Initial credit is zero
  and resets across any positive empty interval. Each tick accrues
  $\Delta C = R_{\text{drain}} \cdot T_{\text{clk}}$ credit units (capped at
  $B_{\text{tok}} \cdot 8 \cdot 10^{12}$) and debits at most one beat
  $\min(W, r_{\text{front}})$ without cross-packet tail packing, so $P$ packets
  of wire length $L$ require $P \cdot \lceil L / W \rceil$ distinct beat events
  and have steady geometric ceiling
  $R_{\text{geom}}(L, W, T_{\text{clk}}) = \frac{8 L \cdot 10^{12}}{T_{\text{clk}} \lceil L / W \rceil}$.
  At $L = 85\text{ B}$ and $T_{\text{clk}} = 5000\text{ ps}$,
  $R_{\text{geom}} = 68\text{ Gb/s}$ for $W = 64\text{ B}$ and
  $136\text{ Gb/s}$ for $W = 128\text{ B}$ -- both strictly below
  $R_{\text{link}} = 200\text{ Gb/s}$, keeping multi-packet arrivals in a single
  continuous busy period across all six $(W, R_{\text{drain}})$ cells.
- On every active cell and every WQE, the four physical milestones remain
  strictly separated:
  1. **Responder arrival:** $t_{\text{first\_rx}} > 0$
  2. **Component drain span:**
     $\Delta_{\text{drain}} = t_{\text{last\_debit}} - t_{\text{first\_rx}} > 0$,
     with $t_{\text{last\_debit}} > \Delta_{\text{drain}}$
  3. **Transport delivery:**
     $t_{\text{terminal}} = t_{\text{last\_debit}} + \tau_{\text{wire}} > t_{\text{last\_debit}}$
  4. **WQE and request completion:**
     $t_{\text{completed}} = t_{\text{terminal}} + C > t_{\text{terminal}}$,
     projected into `StepResult.step_latency_ps`, `StepResult.completed_at_ps`,
     `TTFT`, and `TPOT`.

## Pre-Registered Gates and Rubrics

### Fatal Guards (`G1` to `G6`)

- **`G1`**: `expectations.json` SHA-256 and freeze commit ancestry verified;
  study writes only to an external `--output-dir` outside the repository tree.
- **`G2`**: Standalone Release and Debug CMake builds with
  `-DSIMLLM_RNIC_WARNINGS_AS_ERRORS=ON` and full `ctest --output-on-failure`
  pass with zero failures.
- **`G3`**: Zero diff on all nine byte-locked RNIC files, plus byte-identical
  preservation of accepted `rnic_session_records_v1` hashes, `rnic_live_v1`
  Tier B (`32/32`) and Tier C (`8/8`) request metrics, and regenerated RNIC
  golden CSVs.
- **`G4`**: Exact 1-to-1 C++ and Python effective-hardware accept, reject, and
  canonical JSON SHA-256 parity across `v1`, `v2`, and `v3` schemas.
- **`G5`**: Sole retained native authority (`SimllmNativeRnicSession`,
  `legacy_ledger_constructed == 0`, `random_draws == 0`), valid
  `check_completion_event_projection` on every step, and full requester and
  responder quiescence.
- **`G6`**: Strict inequality
  `0 < rx_service_drain_span_ps < last_service_debit_ps < terminal_at_ps < completed_at_ps <= step_latency_ps < step_completed_at_ps`
  on every active receive-service WQE and step.

### Exact Oracles (`E1` to `E5`)

- **`E1` (Absent-selection byte-identity):** `Fluid` and disabled-receive
  devices omit `network.receive_service`, match baseline effective-hardware
  SHA-256 digests identically, and match `rnic_live_v1` ABI-v2 `4096 B` cells
  at `200` and `400 Gb/s` and `D in {0, 1000} ps` with `0 ps` `StepResult`,
  `TTFT`, and `TPOT` delta.
- **`E2` (7-point effective-hardware hash sensitivity):** baseline
  `SerializedPacketBeats` record plus six single-axis perturbations produce
  seven pairwise-distinct SHA-256 digests (eight including `Fluid` control)
  identically in C++ and Python.
- **`E3` (Single `85 B` wire packet `2 x 3` closed-form oracle):** exact beat
  counts, `first_rx_at_ps`, `first_service_debit_ps`, `last_service_debit_ps`,
  `rx_service_drain_span_ps`, `terminal_at_ps`, `completed_at_ps`, `TTFT`,
  `TPOT`, and 3-step token completion timestamps across `W in {64, 128} B` and
  `R in {40, 96.6, 160} Gb/s`.
- **`E4` (Token-capacity binding separation):** `4032 B` payload (`4096 B` wire
  packet) at `W = 128 B`, `R = 160 Gb/s` separates `token_capacity_bytes = 4224`
  (`TTFT = TPOT = 370300 ps`) from `token_capacity_bytes = 128`
  (`TTFT = TPOT = 485300 ps`) by the exact `23`-clock `+115000 ps` shift.
- **`E5` (2-WQE FIFO 4-term decomposition and cross-WQE receive queuing):**
  `2 x 16`-packet WQEs (`payload = 336 B`, `mtu = 21 B`) at `W = 128` (`32`
  beats, WQE 1 `completed_at_ps = 165300 ps`) and `W = 64` (`64` beats, WQE 1
  `completed_at_ps = 325300 ps`), verifying exact cross-WQE head-of-line
  receive-FIFO queuing (`first_service_debit_ps[1] > first_rx_at_ps[1]`).

### Prospective Behavioral Sweeps (`B1` to `B4`)

- **`B1` (`2 x 3` width by rate `16`-packet request sweep):** exact closed-form
  `TTFT` and `TPOT` across `W in {64, 128} B` and `R in {40, 96.6, 160} Gb/s`,
  verifying strict rate monotonicity, rate-bound width invariance at `40 Gb/s`
  (`280300 == 280300 ps`), and geometry-bound width separation at `96.6 Gb/s`
  (`120300 < 170300 ps`) and `160 Gb/s` (`85300 < 165300 ps`).
- **`B2` (`2 x 2` period by width `16`-packet request sweep):** doubling
  `period_ps` from `5000` to `10000 ps` at `160 Gb/s` shifts `(W=64, W=128)`
  `TTFT` and `TPOT` from `(165300, 85300) ps` to `(325300, 165300) ps`, with
  exact iso-ceiling equivalence between `(T=10000, W=128)` and `(T=5000, W=64)`.
- **`B3` (Sub-period phase alignment sweep):** `phase_ps in {1250, 2500, 3750, 0} ps`
  at `period_ps = 5000 ps` shifts `last_service_debit_ps`, `TTFT`, and `TPOT` in
  exact `1250 ps` steps (`9050, 10300, 11550, 12800 ps`).
- **`B4` (4-step 2-request mixed prefill and decode session):** `req-a` and
  `req-b` across four steps with compute `[20000, 23000, 8000, 8000] ps` and
  2-WQE FIFO `16`-packet transfers per step establish `Fluid < W=128 < W=64` on
  every `StepResult.step_latency_ps`, `TTFT`, and `TPOT` with `TTFT != TPOT` on
  every request.

### Refusal Controls (`R1` to `R8`)

- **`R1` to `R8`** enforce fail-closed rejection of unsupported
  `ready_semantics`, invalid `mode` or `receive_service` on disabled networks,
  zero or overflowing geometry parameters, ABI-v1 or unpacketized native
  receive-service configs, conflated component-drain vs transport-delivery or
  request-completion observations, non-native authorities or unquiesced
  endpoints, mismatched `ComposedRnicSession` WQE submissions (`0` committed
  transactions), and malformed canonical JSON types or field sets.
