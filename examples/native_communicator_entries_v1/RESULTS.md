# Native COMP stack communicator entries for vLLM and SGLang results (VLLM-20, SGL-14)

Pre-registered study closing `VLLM-20` and `SGL-14` (`calibration_claim: false`).

## Chronology and artifact provenance

- Expectations-only freeze commit: `ac07f4db425ac7cdfb3c2f03bc8209c7bce79703`
  (`examples/native_communicator_entries_v1/expectations.json` LF-normalized
  SHA-256 `1b79719a422cafeaca1e2ab57982721d2d45aafee6ede07c97b07cc281df8559`).
- Implementation commit scored in `run1`:
  `447c6b3903e40859321be5245adda366cdaba280` (`ac07f4db` is a strict ancestor of
  `447c6b39`).
- Scored execution record: `run1` (`verdict: "PASS"`, `results.json` SHA-256
  `22be3a610dc0026d6e99514095a01395d701a54e0483249b6d26e91808471429`). No prior
  external run failed or voided.
- Portable reproduction command:

```bash
PYTHONPATH=. "$SIMLLM_VLLM_PYTHON" examples/native_communicator_entries_v1/run_study.py \
  --out-dir "$SIMLLM_DATA_ROOT/vllm20-sgl14-runs/run1" \
  --vllm-python "$SIMLLM_VLLM_PYTHON" \
  --sglang-python "$SIMLLM_SGLANG_ENV/bin/python"
```

## Mechanism summary

1. **Native COMP stack entries (`simllm/compute/nccl_stack.py`):** added
   name-mirrored zero-time `ncclAllGather`, `ncclBroadcast`, `ncclSend`, and
   `ncclRecv` entry points audited against NVIDIA NCCL `v2.30.7-1`, plus the
   flexible zero-payload and arbitrary-positive-byte chunk planner
   (`scheduleCollTasksToPlan`/`calcCollChunking` for collectives and
   `scheduleP2pTasksToPlan`/`calcP2pChunking` for point-to-point operations),
   device runners `runSend` and `runRecv` alongside `runRing`, and the
   inter-node receive channel/proxy/verbs leg (`recvProxyProgress`,
   `ncclNet.irecv`, `wrap_ibv_post_recv`, RNIC doorbell/CQE, `ncclNet.test`,
   `wrap_ibv_poll_cq`, receive-FIFO `tail_counter`, and GPU `waitPeer`/`postPeer`
   `head_counter`).
2. **Servable-domain extension:** zero-byte calls (`payload_bytes == 0`) enter
   the native stack explicitly (`stack_disposition == "entered"`, emitting
   `0`-chunk entry, planning, launch, device-runner, and completion events at
   `0 ps`) instead of taking `zero_payload_bypass`, and positive byte counts
   that do not divide evenly across ranks, channels, warps, or `chunk_bytes`
   partition across active lanes with exact tail-chunk byte conservation
   (`sum(chunk.byte_count) == step_bytes`).
3. **Adapter routing and compatibility off path (`simllm/adapters/vllm/communicator.py`, `simllm/adapters/sglang/communicator.py`):**
   `SimGroupCoordinator` in both adapters defaults to
   `native_stack_entries: bool = True`, routing `all_gather` (including SGLang's
   `all_gather(input_, output_tensor_list=...)` overload), `broadcast`, `send`,
   and `recv` to `ncclAllGather`, `ncclBroadcast`, `ncclSend`, and `ncclRecv`
   while keeping `all_reduce` on `ncclAllReduce`. Passing
   `native_stack_entries=False` selects the compatibility off path and preserves
   the `ncclAllReduce`-shaped lowering, `zero_payload_bypass`, and ring-layout
   divisibility checks byte for byte and timestamp for timestamp.

## Separate evidence classes (never summed)

| Evidence class | Tally | Details |
|---|---:|---|
| Fatal guards (`G1..G6`, unscored) | `6 / 6` held | `G1` external `--out-dir` and frozen `expectations.json` SHA-256/ancestry; `G2` `validate_nccl_stack_events` causality and `0 ps` clock invariance across `57` emitted traces; `G3` compatibility-off byte and timestamp identity; `G4` frozen SGLang step-record fixtures unchanged; `G5` pinned vLLM `0.27.1` and SGLang `0.5.19.dev345+gbfeae4e79` signature parity; `G6` `ncclNetRegMr` registration gate enforced across all five entries |
| Scored prospective behavioral instances (`B1..B10`) | `10 / 10` passed | `B1` `all_gather` `world_size - 1` ring identity and tensor shape; `B2` SGLang `output_tensor_list` native `ncclAllGather` identity and in-place mutation; `B3` `broadcast` root, interior, and terminal-leaf peer roles across `INTRA_NODE` and `INTER_NODE`; `B4` `send` directed P2P identity (`scheduleP2pTasksToPlan`, `calcP2pChunking`, `runSend`); `B5` `recv` directed P2P and `INTER_NODE` receive-proxy FIFO leg (`recvProxyProgress`, `ncclNet.irecv`, `wrap_ibv_post_recv`, `runRecv`); `B6` explicit `0`-byte native stack representation across all four operations; `B7` non-divisible and prime payloads `{1, 7, 10, 13, 65, 1031}` over `4` ranks x `2` channels x `2` warps (`chunk_bytes=16`); `B8` shared vLLM-versus-SGLang event identity; `B9` live pinned vLLM `0.27.1` subprocess execution; `B10` live pinned SGLang `0.5.19.dev345+gbfeae4e79` subprocess execution |
| Exact-oracle byte-preservation and conservation rows (`E1..E4`, unscored) | `16 / 16` exact | `E1` `4/4` `all_reduce` `14`-event (`INTRA_NODE`) and `17`-event (`INTER_NODE`) reference preservation; `E2` `4/4` compatibility-off JSON SHA-256 locks across `{2, 4}` ranks x `{8, 16}` elements in both adapters; `E3` `4/4` native wire-byte conservation identities; `E4` `4/4` singleton identity bypass (`0` nested stack events) |
| Scored refusal controls (`R1..R6`) | `6 / 6` passed | Pre-observation refusal without consuming `_operation_count` on invalid `src`/`dst` peers (`R1`), mismatched SGLang `output_tensor_list` length/shape/dtype (`R2`), invalid `all_gather` `dim` (`R3`), negative or boolean `payload_bytes` (`R4`), non-divisible payloads on `native_stack_entries=False` (`R5`), and unregistered destination buffers under `require_buffer_registration=True` (`R6`) |

## Compatibility-off SHA-256 digest table (`E2`)

| Cell | vLLM `native_stack_entries=False` SHA-256 | SGLang `native_stack_entries=False` SHA-256 |
|---|---|---|
| `G=2, elems=8` (`32 B`) | `834be8b75e154c9010bc0a5d9ed2d59dd13540aadc681bdec9cc68c4b7059133` | `92a7db18226effeb40586db694044a000ddceb31ff07e8a646affb92a53fa6c2` |
| `G=2, elems=16` (`64 B`) | `28bc349f4ea581a50609133e9c0d889cafdd8b1d805a753e986f90b21a1188e8` | `b0e341311e4de23d02828df72ab0715e1fcfb3bf03d5478ab698786e831be168` |
| `G=4, elems=8` (`32 B`) | `6cd3b0b6ef3f75c497abc26c5d4ac610c0f4c9502ba4a22a55669983b5c589ff` | `494dfa52873b8ecb8217fc712b97237df2ba9c7178b3808b1b4ef832bd574ec4` |
| `G=4, elems=16` (`64 B`) | `c141d8415d9f170890cb97a01716bc9efa16552add81a7071df0d242b46dcc19` | `4855ff046da975536950ed6e1416de919945e063e3b2673169e553bfb962bc99` |

## Scope boundary

This closure replaces the `ncclAllReduce`-shaped zero-time surrogate with
operation-specific COMP stack entries (`ncclAllGather`, `ncclBroadcast`,
`ncclSend`, `ncclRecv`) and removes the ring-divisibility restriction in both
simulated communicators (`VLLM-20`, `SGL-14`). Calibrated service timing,
metric-live runtime projection (`VLLM-19`, `SGL-13`, `COMP-15`), and
framework-level dispatch/synchronization wall-service measurement (`VLLM-48`,
`SGL-15`) remain with their registered owners.
