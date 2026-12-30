# Structural WQE bookkeeping v3 results (CORE-9)

## Provenance and pre-registration

- **Expectations-only freeze commit:** `ecc4922ccd29f3aa86746756e5b863e695c10cba`
- **Frozen `expectations.json` SHA-256:** `9b6da18ff1c6d821288f5d24b21a723784a3d9ffa095f26bb05fd37c6284efd0`
- **Implementation commit:** `14b68adee7a2d83c934177501340f85e4ba61d95`
- **Scored `run1` `results.json` SHA-256:** `3eef005d7b733c47f8d9a3c46b4bf2d6f2b23bfa505d611a86ada2f13e5e3102`
- **Run chronology:** `run1` passed cleanly on the first execution (`0` retries, `0` void runs, `0` post-freeze expectation edits).
- **Calibration claim:** `false` (`calibration_claim: false`; this study closes structural WQE bookkeeping schema, conservation-key authority, lifecycle separation, and cross-language RNIC projection under `CORE-9`).

## Outcome

**`PASS` (`run1`).** Evidence classes are reported separately and never summed:

| Evidence class | Passed | Total | Status |
|---|---:|---:|---|
| Scored genuine-risk refusal controls (`4` families) | 16 | 16 | PASS |
| Fatal structural and v1/v2 compatibility guards (`G1..G5`, unscored) | 5 | 5 | HELD |
| Exact-oracle structural WQE and native RNIC rows (`E1..E6`, unscored) | 16 | 16 | EXACT |

## 1. Scored genuine-risk refusal controls (`16/16`)

Evaluated before fatal checks:

- `R_QUEUE_AND_MATCH_CARDINALITY` (`4/4`): rejected a send WQE naming a
  `receive-queue`, an `SRQ` receive WQE pre-binding a `dcqcn-qp` transport at
  post time, a `wqe-rx-match` referencing a one-sided `rdma_write` WQE, and a
  second `wqe-rx-match` consuming an already-matched `RQ` receive WQE.
- `R_UNSIGNALED_AND_LIFECYCLE_ORDER` (`5/5`): rejected `cqe-visible` on an
  unsignaled successful send, a `COMPLETION_QUEUE` `CompletionEvent` targeting
  an unsignaled structural WQE, `cq-polled` without prior `cqe-visible`,
  `sq-reclaimed` on a receive WQE, and `later_signaled_cq_poll` referencing an
  unpolled send WQE.
- `R_CONSERVATION_KEY_AUTHORITY` (`3/3`): rejected duplicate `StructuralWqeKey`
  entries with differing `wr_id`/`goal_flow_id` aliases, a lifecycle event on an
  unknown key despite a matching `wr_id` alias, and conflicting
  `work_queue_ref` bindings for one `(session_id, endpoint, wq_kind, wq_id)`
  prefix.
- `R_SCHEMA_BOUNDARY` (`4/4`): rejected structural WQE and
  `shared-receive-queue` ledgers in strict `v1` and `v2` writers, rejected `v3`
  and `shared-receive-queue` JSON payloads in strict `v1` and `v2` readers, and
  rejected `v1`/`v2` schema tags and unknown wire fields in the strict `v3`
  reader.

## 2. Fatal structural and backward-compatibility guards (`5/5`)

- `G1_provenance_and_external_out_dir`: output directory verified outside the
  checkout; `expectations.json` SHA-256 matched
  `9b6da18ff1c6d821288f5d24b21a723784a3d9ffa095f26bb05fd37c6284efd0`.
- `G2_closed_structural_vocabularies`: closed `StructuralWqKind` (`3`),
  `StructuralWqeOpcode` (`7`, `4` one-sided), `StructuralWqeEventKind` (`4`),
  `SqReclaimReason` (`4`), and `StructuralCompletionStatus` (`5`) vocabularies
  matched the frozen specification.
- `G3_v1_canonical_byte_identity`: canonical `simllm-request-bookkeeping-v1`
  compatibility ledger matched `3,780` bytes and SHA-256
  `8810852433dd535348734ec6ce9ef2af0c35362828e0b365d89aa6778f3f02e0` and
  round-tripped losslessly.
- `G4_v2_canonical_byte_identity`: canonical `simllm-request-bookkeeping-v2`
  registered-resource ledger matched `4,244` bytes and SHA-256
  `564184b8a6631d8960e5708e5da3e06efe4e1f6a11ac7f51c9da1d4a2000e425` and
  round-tripped losslessly.
- `G5_native_rnic_build_and_ctest`: native C++ `simllm_rnic` built with
  `-Werror` in an external build directory and passed `11/11` CTest suites.

## 3. Exact-oracle structural WQE and native RNIC rows (`16/16`)

- `E1` (`2/2`): two-sided send (`sq:0` + `cq:send:0`, `0` receive-queue
  references) and `RQ` receive (`rq:1` + `cq:shared:1`) linked at `150` ps via
  `wqe-rx-match`, plus multi-WQ sharing of `cq:shared:1` (`rq:1` and `sq:1`
  allocating distinct CQE sequences `1` and `2`).
- `E2` (`2/2`): `SRQ` receive WQEs posted on `srq:2` without pre-bound QP
  transports (`transport_ref = None`, `qpn = None`), bound at RX match (`220`
  ps and `230` ps) to responder QPNs `77` and `78` across two distinct senders,
  with `11` recursive descendant entries returned by
  `RequestBookkeeper.for_object(srq.ref, recursive=True)`.
- `E3` (`2/2`): one-sided `rdma_write` (`4,096` bytes) and `rdma_read` (`8,192`
  bytes) completed `transport-retired -> cqe-visible -> cq-polled ->
  sq-reclaimed` with zero receive queues, zero receive WQEs, and exact `v3`
  JSON round-trips.
- `E4` (`3/3`): unsignaled send `post_sequence = 1` retired at `140` ps with
  zero CQE facts and reclaimed at `210` ps via `later_signaled_cq_poll` from
  `post_sequence = 2`; unsignaled tail `post_sequence = 3` reclaimed at `300`
  ps via `modeled_drain` with zero CQE facts; unsignaled `transport_error` send
  emitted its mandatory error CQE (`cqe_sequence = 2`).
- `E5` (`3/3`): four sends reusing `wr_id = 0` conserved four distinct
  `(session_id, endpoint, wq_kind, wq_id, post_sequence)` projections,
  alias mutation left key-projected lifecycle state invariant, and a combined
  `v3` ledger carrying `CORE-50` `RegisteredDeviceResourceRef` events
  round-tripped losslessly (`17` entries).
- `E6` (`4/4`): compiled C++ `simllm_rnic_wq_probe` (`8` WQEs,
  `doorbell_batch = 4`, `signal_every = 4`, `doorbell_service_ps = 1000`,
  `fetch_service_ps = 10`, `network_latency_ps = 0`) reported `posted = 8`,
  `delivered = 8`, `reclaimed = 8`, `doorbells = 2`, `cqes = 2`, and
  `jct_ps = 2040`, and `project_rnic_bookkeeping_to_ledger` projected its
  `simllm-rnic-bookkeeping-v1` output into `simllm-request-bookkeeping-v3` with
  `8` conserved keys, `0` receive-queue objects, `6` unsignaled zero-CQE sends
  reclaimed by later signaled polls, and `2` signaled CQ polls at `1,040` ps
  and `2,040` ps.

## Closure mapping

Closes `CORE-9` in [core.md](../../docs/modules/core.md) and
[task-ledger.json](../../docs/task-ledger.json). Reproduce with:

```bash
PYTHONPATH=. python examples/structural_wqe_bookkeeping_v1/run_study.py --out-dir ../core9-verify
```
