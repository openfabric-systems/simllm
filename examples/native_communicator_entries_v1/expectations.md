# Native COMP stack communicator entries for vLLM and SGLang expectations (VLLM-20, SGL-14)

Frozen before editing `simllm/compute/nccl_stack.py`, `simllm/compute/__init__.py`,
`simllm/adapters/vllm/communicator.py`, `simllm/adapters/sglang/communicator.py`,
unit tests, or `run_study.py`, and before executing any study run.

## Mechanism and audited NCCL `v2.30.7-1` symbol surface

1. **Native COMP stack entries (`simllm/compute/nccl_stack.py`):**
   - `ncclAllGather` (`src/collectives.cc`: `ncclAllGather`; `src/enqueue.cc`:
     `ncclEnqueueCheck`, `scheduleCollTasksToPlan`, `calcCollChunking`;
     `src/device/all_gather.h`: `runRing`): `world_size - 1` ring steps over
     each rank's `payload_bytes` input slice (`wire_bytes = (world_size - 1) *
     payload_bytes`, ring neighbor `(send_peer, receive_peer)`).
   - `ncclBroadcast` (`src/collectives.cc`: `ncclBroadcast`; `src/enqueue.cc`:
     `ncclEnqueueCheck`, `scheduleCollTasksToPlan`, `calcCollChunking`;
     `src/device/broadcast.h`: `runRing`): pipeline chain from `root` in
     `[0, world_size)` where `root` emits only the downstream send leg
     (`send_peer = (root + 1) % world_size`, `receive_peer = None`), interior
     ranks emit the receive leg from `(rank - 1) % world_size` and forward leg
     to `(rank + 1) % world_size`, and the terminal leaf
     `(root + world_size - 1) % world_size` emits only the receive leg
     (`send_peer = None`, `receive_peer = (rank - 1) % world_size`).
   - `ncclSend` (`src/collectives.cc`: `ncclSend`; `src/enqueue.cc`:
     `ncclEnqueueCheck`, `scheduleP2pTasksToPlan`, `calcP2pChunking`;
     `src/device/sendrecv.h`: `runSend`): directed point-to-point send to `peer`
     (`send_peer_rank = peer`, `receive_peer_rank = None`,
     `wire_bytes = payload_bytes`).
   - `ncclRecv` (`src/collectives.cc`: `ncclRecv`; `src/enqueue.cc`:
     `ncclEnqueueCheck`, `scheduleP2pTasksToPlan`, `calcP2pChunking`;
     `src/device/sendrecv.h`: `runRecv`; `src/transport/net.cc`:
     `recvProxyProgress`; `src/include/plugin/net/net_v12.h`: `ncclNet.irecv`;
     `src/include/ibvwrap.h`: `wrap_ibv_post_recv`): directed point-to-point
     receive from `peer` (`send_peer_rank = None`, `receive_peer_rank = peer`,
     `wire_bytes = payload_bytes`), traversing the CPU receive proxy, verbs
     `post_recv`, RNIC doorbell/CQE, CQ poll, and GPU `waitPeer`/`postPeer`
     receive FIFO on `INTER_NODE` and `genericOp` on `INTRA_NODE`.
2. **Domain extension (zero payloads and non-divisible positive byte counts):**
   - All four new native entries accept `payload_bytes == 0` explicitly
     (`stack_disposition == "entered"`, emitting `0`-chunk native entry/plan/kernel
     events rather than `zero_payload_bypass`) and partition any positive
     `payload_bytes > 0` across active `channel_count * warps_per_channel` lanes
     with exact tail-chunk byte conservation (`sum(chunk.byte_count) ==
     step_bytes`), removing the all-reduce ring lane/chunk divisibility
     restriction.
3. **Adapter lowering and compatibility off path (`VLLM-20`, `SGL-14`):**
   - Both `simllm.adapters.vllm.SimGroupCoordinator` and
     `simllm.adapters.sglang.SimGroupCoordinator` default to
     `native_stack_entries: bool = True`, routing `all_gather` (both tensor and
     SGLang `output_tensor_list` forms), `broadcast`, `send`, and `recv` to
     `ncclAllGather`, `ncclBroadcast`, `ncclSend`, and `ncclRecv` while leaving
     `all_reduce` on `ncclAllReduce`.
   - Passing `native_stack_entries=False` selects the explicit compatibility off
     path, reproducing the `ncclAllReduce`-shaped lowering, `zero_payload_bypass`,
     and ring-divisibility refusal byte for byte and timestamp for timestamp.

## Separate evidence classes (never summed)

1. **Fatal guards (`G1..G6`, `6` guards, unscored):** external `--out-dir` and
   frozen `expectations.json` ancestry/SHA-256; `validate_nccl_stack_events`
   causality and `0 ps` clock invariance across every emitted trace;
   byte-for-byte and timestamp-for-timestamp compatibility-off identity;
   byte-identical SGLang step-record fixtures; pinned vLLM `0.27.1` and SGLang
   signature parity; and `ncclNetRegMr` buffer-registration gate enforcement
   across all five COMP stack entries.
2. **Scored prospective behavioral instances (`B1..B10`, `10` instances):**
   `all_gather` ring identity and shape (`B1`); SGLang `output_tensor_list`
   native identity (`B2`); `broadcast` root, interior, and leaf peer roles across
   `INTRA_NODE` and `INTER_NODE` (`B3`); `send` directed P2P identity (`B4`);
   `recv` directed P2P and `INTER_NODE` receive-proxy FIFO leg (`B5`); explicit
   `0`-byte native stack representation (`B6`); prime and non-divisible byte
   counts `{1, 7, 10, 13, 65, 1031}` over `4` ranks x `2` channels x `2` warps
   with `chunk_bytes=16` (`B7`); vLLM-versus-SGLang shared event identity (`B8`);
   and live subprocess execution in the pinned vLLM `0.27.1` (`B9`) and pinned
   SGLang (`B10`) environments.
3. **Exact-oracle byte-preservation and conservation rows (`16` rows across
   `E1..E4`, unscored):** `all_reduce` `14`/`17`-event reference preservation
   (`E1`), compatibility-off JSON digest preservation (`E2`), wire-byte
   conservation (`E3`), and singleton identity bypass (`E4`).
4. **Scored refusal controls (`R1..R6`, `6` instances):** pre-observation
   refusal without consuming `_operation_count` on invalid `src`/`dst` peers
   (`R1`), mismatched SGLang `output_tensor_list` (`R2`), invalid `all_gather`
   `dim` (`R3`), negative/boolean `payload_bytes` (`R4`), non-divisible payloads
   on the `native_stack_entries=False` compatibility off path (`R5`), and
   unregistered buffers under `require_buffer_registration=True` (`R6`).
