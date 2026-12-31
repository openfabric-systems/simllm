# Moving a KV cache to host memory and to another GPU v1 expectations (CORE-3)

Frozen before the feature exists in the repository and before the first scored run.
The numbers live in `expectations.json`, and `predict.py` computes all of them again.
This page says what they mean, what was already known, and what would refute them.
No number here calibrates anything (`calibration_claim: false`).

## Scope

A graph can say that the blocks of a KV cache leave the memory of their GPU: `SWAP` moves
them to host memory or back, and `TRANSFER` copies them to another place. The architecture
contract gives both to the copy engines and the network. Today the runtime serves their
bytes from the memory of the GPU alone, so a copy over PCIe takes as long as a read by a
kernel. It is 52 times too fast on an H100 and 64 times on an A100. Without a KV pool the
same bytes take no time at all.

The change gives each movement to the service that the runtime already has for such bytes.
The place where the blocks are and the place that `cause` names decide which one it is:

| from | to | service |
| --- | --- | --- |
| GPU memory | host memory, or back | a copy engine of that GPU |
| GPU memory | the same GPU | a copy engine of that GPU |
| GPU memory | another GPU of the node | the NVLink port of the GPU that sends |
| GPU or host memory | a GPU of another node | the network card of the rank that sends |

It adds no service of its own. A copy holds the memory of its GPU for as long as it lasts, and
one flat rate stands for NVLink. CORE-11 and CORE-13 own these two simplifications.

A second change belongs to it. After a movement come operations without bytes: the blocks
are released, or a request binds them. They wait for the movement. The runtime executes
such a step, but the reducer that turns it into a result refuses it. The published study
`kv_cache_strategies` has such steps, so it does not run any more.

Not in scope: `RECOMPUTE`, an adapter that observes swaps in a live engine (VLLM-45), and a
copy that goes on while the step that started it runs its layers.

## What was known before this freeze

These runs used the unmodified repository at `baseline_commit`. Nothing of them is scored
as a prediction.

- The source of the runtime, its copy engines and its sends.
- One graph of four operations in which a write and a release without bytes wait for a
  kernel of 1 ns. The reducer refused it with and without a launch cost.
- The study `kv_cache_strategies`. With the packages of its own commit it writes a
  `results.json` with the digest under `landed_study`, and all of its instances pass. With
  the packages of `baseline_commit` it stops at the reducer's refusal. Both the study and the
  check that refuses it are from the same day, on two branches.
- The two times under `today` of each `restore` cell: the first token of the second turn of
  a conversation if the first turn is still in the memory of the GPU, and if everything is
  computed again. The step sink gave them with a KV service by layers.

Prospective, that is never run in any form before this freeze: every operation that moves
blocks through a copy engine or a network, since the runtime cannot do it yet.

## Fatal guards

A failed guard voids the run; it is not a score.

- `G1`: this freeze commit is a strict ancestor of `HEAD`, it touches only
  `examples/kv_movement_v1`, its three files still carry the LF SHA-256 they had in it,
  and the scored tree is clean.
- `G2`: every file in `locked_files_lf_sha256` keeps its digest. The list holds the kernels,
  the roofline and the copy engine, on which the predicted times rest.
- `G3`: the old packages come from `baseline_commit`, an ancestor of the freeze commit.

## The machines

The rates are published peak values in bytes per second and one direction, so every time
is a lower bound. A token of Llama-3.1-8B has 131,072 bytes of KV in its 32 layers.

| machine | GPU memory | host link | NVLink | network card |
| --- | ---: | ---: | ---: | ---: |
| `a100` | 2,039 GB/s | 32 GB/s, PCIe 4.0 x16 | 300 GB/s | 25 GB/s |
| `h100` | 3,350 GB/s | 64 GB/s, PCIe 5.0 x16 | 450 GB/s | 50 GB/s |
| `gh200` | 4,000 GB/s | 450 GB/s, NVLink-C2C | 450 GB/s | 50 GB/s |

`S` bytes take `ceil(S 10^12 / rate)` picoseconds. A copy engine adds its setup time.

## What must come out

All times are exact, in picoseconds.

- `M1`, single movements. A request fills its blocks, which then go to host memory, back, to
  another GPU of the node and to one of another node. Every operation starts, finishes and
  completes when `movements` says so, on three machines with 16 to 65,536 tokens, and once
  per machine with a setup time, a launch time and a completion delay.
- `M2`, shared resources. The fourteen cells of `sharing` have operations that are ready at
  the same time. Two copies of one GPU follow each other, with one copy engine and with two.
  A copy waits for a kernel that uses the memory, not for one that does not. Two sends of
  one GPU follow each other and sends of two GPUs do not, unless the runtime models the
  card that receives. A send runs beside kernels, and it starts when both ends are ready.
- `M3`, a handoff. One GPU computes 8,192 tokens and the first output token, the blocks go to
  another GPU, and that one computes the second token. The time to first token does not
  change. The time per output token has the whole transfer in it, under the name of NVLink
  or of the network card.
- `M4`, a second turn. A conversation comes back with 128 new tokens while its first turn is
  in host memory. The first token comes later than with the first turn in the memory of the
  GPU by exactly the copy, and the next token does not change. The copy is 8 to 35 times
  faster than computing the first turn again. A host link that is 1 percent slower than
  `break_even_bytes_per_second` turns the comparison around, and one that is 1 percent faster
  does not.
- `M5`, two pools. A request is stored in a pool in host memory, loses half of its blocks and
  loads that half again. After each of the five steps both pools hold what `offload` says,
  the step takes `takes_ps`, and the transferred bytes are counted in the pool that they
  leave.
- `M6`, bytes. In all runs of `M1` to `M5` each movement visits one copy engine, NVLink port
  or network card, once and with all of its bytes. The counters of the KV ledger and the
  completion event of the operation have the same bytes.
- `M7`, no new service. If a `DmaWork` with the same name and bytes takes the place of a
  movement by a copy engine, all visits of the graph stay the same in every field. The send
  of a movement to another GPU starts, finishes and completes when the send of an all-to-all
  with this one pair does.
- `M8`, refusals. The runtime refuses the twelve graphs under `refusals` with an error that
  names the reason, and its state stays as it was.
- `M9`, waiting operations. The reducer accepts every step of `M3` and `M4`, and the graph of
  the known defect. It still refuses the five results under `forgeries`.
- `M10`, unchanged paths. For the three groups under `unchanged` the old and the new packages
  give the same result, report and KV report, byte for byte. The study `kv_cache_strategies`
  runs again and writes the file that it wrote with the code of its own commit.

## Controls

A control shows that the study can tell the difference.

- `K1`: with the old packages every movement of `M1` without overheads takes the memory time,
  so none of its 48 times is the predicted one.
- `K2`: with the old packages the reducer refuses the graph of the known defect, and the
  runtime accepts a swap without a KV pool and gives it no time.

## What it would mean

If `M1` and `M2` hold, a graph with swaps or transfers has the cost of the links that carry
them. If `M4` holds, a study of a tiered KV cache can ask when it is worth to keep a
conversation in host memory: on an H100 a link of 2.9 to 7.8 GB/s is enough, and PCIe 5.0
has 64. These are peak rates of a roofline and of links. A real copy reaches less, and a
real prefill too.
