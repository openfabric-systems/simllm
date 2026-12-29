# Structural WQE bookkeeping v3 expectations (CORE-9)

Frozen before modifying `simllm/core/bookkeeping.py`, `simllm/core/bookkeeping_io.py`,
`simllm/core/__init__.py`, `simllm/backends/rnic_records.py`, or
`simllm/backends/rnic/tools/wq_probe.cpp`, before writing the study runner or
unit tests, and before executing any run. Every reference digest and integer
oracle in `expectations.json` is derived from the frozen
`docs/modules/core.md:1605-1615` and `docs/modules/backends.md:778-790`
contracts and the landed `RnicDevice` scalar timing model.

## Frozen contract (`CORE-9`)

1. **Versioned structural bookkeeping schema with strict v1 and v2 preservation:**
   - `simllm-request-bookkeeping-v3` (`BOOKKEEPING_V3_SCHEMA`) adds the
     structural WQE projection (`StructuralWqeRecord`,
     `StructuralWqeLifecycleRecord`, `StructuralRxMatchRecord`, and
     `CreatedObjectKind.SHARED_RECEIVE_QUEUE`) alongside `StageRecord`,
     `CreatedObjectRecord`, and `CompletionEvent` (including `CORE-50`'s
     `ResourceReference` union).
   - Strict `simllm-request-bookkeeping-v1` and `simllm-request-bookkeeping-v2`
     readers and writers remain unchanged, reject `SHARED_RECEIVE_QUEUE` and v3
     structural WQE facts, and reproduce canonical v1 (`3,780` bytes, SHA-256
     `8810852433dd535348734ec6ce9ef2af0c35362828e0b365d89aa6778f3f02e0`) and
     v2 (`4,244` bytes, SHA-256
     `564184b8a6631d8960e5708e5da3e06efe4e1f6a11ac7f51c9da1d4a2000e425`) bytes
     identically.
2. **Queue cardinality and later RX matching:**
   - A send WQE (`wq_kind = "send"`) names exactly one local `SEND_QUEUE` and
     one send `COMPLETION_QUEUE`; it never names or parents a remote `RQ` or
     `SRQ`.
   - A receive WQE names exactly one `RECEIVE_QUEUE` (`wq_kind = "receive"`) or
     `SHARED_RECEIVE_QUEUE` (`wq_kind = "shared_receive"`) and one receive
     `COMPLETION_QUEUE`. An `SRQ` receive WQE carries no pre-bound QP transport
     at post time and binds responder QP identity only when matched.
   - RX matching (`StructuralRxMatchRecord`, wire kind `"wqe-rx-match"`) is a
     later 1-to-1 relation between one two-sided send WQE key (`send` or
     `send_with_imm`) and one posted `RQ` or `SRQ` receive WQE key in the same
     session. One-sided opcodes (`rdma_write`, `rdma_read`,
     `atomic_cmp_and_swp`, `atomic_fetch_and_add`) emit no receive WQE and
     reject RX matching.
3. **Distinct lifecycle facts and unsignaled no-CQE conservation:**
   - `StructuralWqeLifecycleRecord` (wire kind `"wqe-event"`) represents
     `transport-retired`, `sq-reclaimed`, `cqe-visible`, and `cq-polled` as
     separate append-only facts ordered monotonically in picosecond time.
   - A successful unsignaled send (`signaled = False`,
     `completion_status = "success"`) records `transport-retired` and later
     `sq-reclaimed` (`later_signaled_cq_poll`, `modeled_drain`, or
     `qp_teardown`) while rejecting any `cqe-visible`, `cq-polled`, or
     `COMPLETION_QUEUE` `CompletionEvent`. An unsignaled send retiring in error
     retains its mandatory error CQE (`cqe-visible` and optional `cq-polled`).
   - `sq-reclaimed` applies only to send WQEs; `later_signaled_cq_poll` must
     reference a later `post_sequence` on the same `(session_id, endpoint,
     "send", wq_id)` that has already recorded `cq-polled`.
4. **Conservation key versus explicit aliases:**
   - `StructuralWqeKey = (session_id, endpoint, wq_kind, wq_id, post_sequence)`
     is the sole WQE conservation key.
   - `StructuralWqeAliases` holds `wr_id`, `goal_flow_id`, `native_wqe_id`, and
     `backend_tokens` as non-key aliases only: reusing `wr_id` across distinct
     `post_sequence` posts is valid, and lifecycle or RX-match joins never match
     on aliases.

## Evidence classes (strictly separate, never summed)

### 1. Fatal structural and v1/v2 compatibility guards (`G1..G5`, unscored; any failure voids the run)

- `G1`: clean provenance, frozen `expectations.json` SHA-256 intact, and output
  directory outside the repository checkout.
- `G2`: closed structural WQE enum vocabularies match `expectations.json`.
- `G3`: canonical `simllm-request-bookkeeping-v1` reference ledger reproduces
  exact `3,780` bytes and SHA-256
  `8810852433dd535348734ec6ce9ef2af0c35362828e0b365d89aa6778f3f02e0` and
  round-trips losslessly.
- `G4`: canonical `simllm-request-bookkeeping-v2` reference ledger reproduces
  exact `4,244` bytes and SHA-256
  `564184b8a6631d8960e5708e5da3e06efe4e1f6a11ac7f51c9da1d4a2000e425` and
  round-trips losslessly.
- `G5`: native C++ `simllm_rnic` builds and passes CTest in an external build
  directory outside the repository checkout.

### 2. Exact-oracle structural WQE and cross-language RNIC rows (`16` rows across `E1..E6`, unscored exact oracle)

- `E1` (`2` rows): two-sided send (`SQ` + send `CQ`, no `RQ` parent) and `RQ`
  receive (`RQ` + receive `CQ`), linked by a later `wqe-rx-match` relation,
  plus multi-WQ sharing of one `COMPLETION_QUEUE` with distinct CQE sequences.
- `E2` (`2` rows): `SRQ` receive WQE posted without a pre-bound QP, matched
  later with `matched_qpn = 77`, plus 1-to-1 consumption of two `SRQ` posts by
  two distinct senders/QPNs.
- `E3` (`2` rows): one-sided `rdma_write` (`4,096` bytes) and `rdma_read`
  (`8,192` bytes) records with zero receive queues, zero receive WQEs, and full
  v3 JSON round-trip identity.
- `E4` (`3` rows): unsignaled successful send reclaimed by a later signaled CQ
  poll (`0` CQE facts), all-unsignaled tail reclaimed by `modeled_drain` (`0`
  CQE facts), and unsignaled `transport_error` send emitting its mandatory error
  CQE.
- `E5` (`3` rows): four WQEs reusing `wr_id = 0` conserved under distinct
  `post_sequence` keys, alias-mutation invariance of projected key state, and
  joint v3 round-trip with `CORE-50` `RegisteredDeviceResourceRef` events.
- `E6` (`4` rows): live compiled C++ `simllm_rnic_wq_probe` (`8` WQEs,
  `doorbell_batch = 4`, `signal_every = 4`, `doorbell_service_ps = 1000`,
  `fetch_service_ps = 10`, `network_latency_ps = 0`) projected from
  `simllm-rnic-bookkeeping-v1` into `simllm-request-bookkeeping-v3` with `8`
  conserved keys, `0` receive queues, `6` unsignaled zero-CQE sends reclaimed by
  later signaled polls, and `2` signaled CQ polls at `1,040` ps and `2,040` ps.

### 3. Scored genuine-risk refusal matrix (`16` instances across `4` families, evaluated before fatal checks)

- `R_QUEUE_AND_MATCH_CARDINALITY` (`4` instances): send WQE naming an `RQ`,
  `SRQ` WQE pre-binding a QP transport at post time, RX match on a one-sided
  WQE, and duplicate RX match consumption rejected with `ValueError`.
- `R_UNSIGNALED_AND_LIFECYCLE_ORDER` (`5` instances): unsignaled successful
  `cqe-visible`, unsignaled `COMPLETION_QUEUE` `CompletionEvent`, `cq-polled`
  without `cqe-visible`, `sq-reclaimed` on a receive WQE, and invalid
  `later_signaled_cq_poll` target rejected with `ValueError`.
- `R_CONSERVATION_KEY_AUTHORITY` (`3` instances): duplicate `StructuralWqeKey`,
  unknown key despite matching `wr_id` alias, and conflicting `work_queue_ref`
  binding for the same `(session_id, endpoint, wq_kind, wq_id)` rejected with
  `ValueError`.
- `R_SCHEMA_BOUNDARY` (`4` instances): v1 writer fed structural/SRQ facts, v2
  writer fed structural/SRQ facts, v1/v2 readers fed v3 or SRQ payloads, and v3
  reader fed v1/v2 schemas or unknown wire fields rejected with `ValueError`.
