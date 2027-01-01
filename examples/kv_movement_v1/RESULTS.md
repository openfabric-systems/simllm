# Moving a KV cache to host memory and to another GPU v1 results (CORE-3)

## Verdict

**PASS (first scored run, `calibration_claim: false`).** The run scored commit
`1604e1388cfc950e6fa13a001e5f4aa32ef12bda` against the expectations frozen in
`0d421e508ec37ccdfd6c7d2c2808c03dc9f029f8` (`expectations.json` LF SHA-256
`f9e54396e1ab54cde81f60499a7aae87aaabef5493584e725ba7f0dc77de6b5c`,
`expectations.md` LF SHA-256
`c3999bb8b0932233e42d6f83c766cbb596af64d3806cb3acbc01a85816707f3f`,
`predict.py` LF SHA-256
`8ae0ec3242126330d6e177d0fa472971d0a60a41871f8d400d88f936cc69a375`). All
`3/3` fatal guards held, and all `10/10` families and `2/2` controls passed. `results.json`
has the SHA-256 `280883d083419391d82bbbe8a737ca190a4aa108e9a565e08f0e45c38beb8638`.

What the study means:

- A graph that moves a KV cache now has the cost of the link that carries it. For 8,192
  tokens of an 8B model on an H100 that is 16.8 ms over PCIe, 2.4 ms over NVLink and 21.5 ms
  through a network card. Before, each of the three took 0.3 ms, or no time at all without a
  KV pool.
- A study can ask when it is worth to keep a conversation in host memory. In the six cases
  here the first token comes 2.8 to 32 times earlier than if everything is computed again,
  and a link of 1 to 8 GB/s would be enough.
- A step in which a release or a prefix hit waits for a copy can now be turned into a
  result. The study [kv_cache_strategies](../kv_cache_strategies/RESULTS.md) has such steps.
  It did not run any more, and now writes its published file again.
- Reads, writes and graphs without swaps and transfers keep every byte of their results.

## What a movement takes

The times are for 8,192 tokens, which are 1.07 GB, in milliseconds:

| Machine | Before, on every way | Host memory and back | GPU of the node | GPU of another node |
|---|---:|---:|---:|---:|
| `a100` | 0.53 | 33.55 | 3.58 | 42.95 |
| `h100` | 0.32 | 16.78 | 2.39 | 21.47 |
| `gh200` | 0.27 | 2.39 | 2.39 | 21.47 |

A handoff on an H100 shows them in a request. One GPU computes the prompt and the first
token, and another one the second token. The first token comes after 180.0 ms. The second
comes 8.7 ms later if the other GPU is in the same node, and 27.8 ms later if it is not.

## A conversation that comes back

A conversation comes back with 128 new tokens. The table has the time to its first token, in
milliseconds. In the first column its first turn is still in the memory of the GPU, in the
second it has to come back from host memory, and in the third it is computed again. The last
column is the rate of the host link, in GB/s, at which the second and the third are equal:

| Machine and first turn | In GPU memory | From host memory | Computed again | Equal at |
|---|---:|---:|---:|---:|
| `a100`, 1,024 tokens | 10.6 | 14.8 | 75.3 | 2.1 |
| `a100`, 8,192 tokens | 11.3 | 44.8 | 615.6 | 1.8 |
| `a100`, 65,536 tokens | 28.4 | 296.8 | 9,378.2 | 0.9 |
| `h100`, 1,024 tokens | 6.5 | 8.6 | 23.8 | 7.8 |
| `h100`, 8,192 tokens | 6.9 | 23.7 | 194.3 | 5.7 |
| `h100`, 65,536 tokens | 10.1 | 144.3 | 2,958.8 | 2.9 |

The link of the `a100` has 32 GB/s and the one of the `h100` 64. The step that stores the
blocks takes as long as the one copy that brings them back, and the next output token is the
same in all three columns.

## The checks

| Check | What the run found |
|---|---|
| `G1` | the freeze is an ancestor of the scored commit and has only the three frozen files, which are unchanged; the tree was clean |
| `G2` | the kernels, the roofline and the copy engine are the ones of the freeze |
| `G3` | the old packages come from `400c107d`, before the freeze and without the feature |
| `M1` | in 15 cells every movement starts, finishes and completes at the predicted picosecond |
| `M2` | so do 14 cells whose operations want the same engine, memory or port |
| `M3` | the handoff keeps its time to first token, and its second token has the whole transfer under the right name |
| `M4` | the second turn has the predicted times in six cells, and links 1 percent slower and faster than the last column of the table turn the comparison around and do not |
| `M5` | two pools hold the right blocks and tokens after each of five steps |
| `M6` | 136 movements with 243,777,142,784 bytes visit one engine, port or card each, once and with all of their bytes; the ledger and the events have the same bytes |
| `M7` | 30 graphs keep every visit if a `DmaWork` takes the place of the copy, and 43 sends take the times of an all-to-all with one pair |
| `M8` | all 12 graphs are refused for the right reason, and the state stays as it was |
| `M9` | the reducer accepts the steps of `M3` and `M4` and the graph of the known defect, and refuses all five forged results |
| `M10` | the three groups of unchanged graphs give the same bytes as the old packages, and `kv_cache_strategies` its published file |
| `K1` | with the old packages all 48 movements take the memory time and none the predicted one |
| `K2` | the old reducer refuses the known defect, and the old runtime gives a swap without a pool no time |

## What changes for a graph of today

A graph that has swaps or transfers with bytes can now be refused, or take longer:

- They need a KV pool, a `cause` that names where the blocks go, and a service between the two
  places. A swap has to move all tokens that its blocks hold.
- A kernel cannot read or write a block that is in host memory. That holds after a swap
  without bytes too, and for a pool that is itself in host memory.
- The reducer refuses a KV operation without bytes that ends before the operations it waits
  for.
- The runtime's message about a missing KV pool now names the action, for example
  `KV SWAP`, and no longer `READ/WRITE`.

## What it does not show

- The rates are peak values of links and of a roofline. A real copy reaches less, and so does
  a real prefill.
- A copy holds the memory of its GPU for as long as it lasts, so a kernel that needs the
  memory waits for it (CORE-11). One flat rate stands for NVLink (CORE-13).
- A step here waits for its copies. An engine that copies while the next step computes would
  hide a part of them.
- The study writes its own swaps. No adapter observes them in a live engine yet (VLLM-45).
- Only `CoarseDeviceRuntime` moves blocks. The packet network refuses a graph with KV
  operations (TRAF-103). The template identity of the offline calibration has the action of a
  movement, but not its destination (COMP-97).

## What ran before

[The frozen page](expectations.md) lists what was known before the freeze. After it, and
before the scored run:

- The tests of the change ran while it was written. Some of them compare with the frozen
  numbers, and they did not lead to a change of any.
- The study program ran several times from a tree with uncommitted changes. In its first
  complete trial 7 of the 10 families passed. The other three had mistakes in the program
  itself. It took the start of a send from the visit of the card that receives, which takes no
  time. It looked for other words in one refusal. And it asked one check of the reducer to
  refuse a forged write with bytes, which another check of the reducer refuses.
- One graph of the unchanged group wrote the same tokens twice into a pool without layers,
  which the ledger refuses. That was a mistake in the graph.

After the scored run, 30 single changes were made in copies of its outputs, among them a
start that is 1 ps later, a refusal that never ran and another byte in a file. The study
program noticed each of them in the right family.

## How to run it again

The study needs this repository with its history and takes about seven seconds:

```bash
python examples/kv_movement_v1/run_study.py \
  --output-root <new folder outside the repository> --check
```

`python examples/kv_movement_v1/predict.py` computes the frozen numbers again. It does not
need the packages of this repository.

The command gives these results at commit `656dd077d9bed810567d58c2db8c31b0f4454145`. Guard
`G2` compares the files that the freeze lists with those of the tree, so on later code the
study ends as VOID once one of them has changed, even where its numbers are the same.
