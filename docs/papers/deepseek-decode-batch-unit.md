# The batch of the published decode runs is per GPU

[The disclosures page](deepseek-deployment-disclosures.md) gives the two decode runs of
the SGLang blog a "batch per node" of 256 and 128. The table of the blog has a row
"Batch Size" there, without a unit. It means the requests on each GPU:

| Source | What it says |
|---|---|
| [the blog](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/), on what the overlap of two batches gains | "-27% at 32 tokens/device", and "25.5% at 256 tokens with a performance of 22,310 tokens per second". A step makes one token for each request |
| the same passage, with simulated multi-token prediction | "35% speedup at 128 sequences/device, with throughput 17,552 tokens per second" |
| [its instructions](https://github.com/sgl-project/sglang/issues/6017) to repeat the runs | the 72 GPUs start with `--max-running-requests 18432`, which are 256 on each, and "to ensure a batch size of 256 for 72 decode GPUs, it is reasonable to send 40000 requests" |
| [DeepSeek's profile](https://github.com/deepseek-ai/profile-data), which has the 128 in the next column of the same row | "a batch size of 128 requests per GPU" |
| a picture of the blog with the throughput for every batch | seven of them, from "2 bsz / device" to "256 bsz / device" |
| the blog, on the latency | about 100 ms between two tokens |

The table of the blog has 22,282 and 17,373 tokens per second and node for these two
batches. The last line can be checked, and the flagship has it among its anchors. With 256
requests on each of eight GPUs, 22,282 tokens per second and node are a token every 91.9 ms.
With 256 requests on the whole node they would be a token every 11.5 ms.

The 128 is not what the engine ran. It had no multi-token prediction, so the blog simulated
it. There were 256 requests with 2,000 tokens of context on each GPU, the attention was made
as slow as in DeepSeek's profile, and the result was counted as 128 requests with 4,000
tokens that make 1.7 tokens in a step, because 70 percent of the second tokens are taken as
right.

The prefill table of the blog has the same row, with 16,384. There the disclosures page
says "tokens per device", and that is right. But the 5.6 percent that it gives for the
prefill of 50,302 tokens per second belong to the run with a perfectly balanced load, which
has 59,337. DeepSeek's profile has 62,713, and 50,302 are 20 percent less. No score uses
that number.

## What was compared at another batch

| Study | What it has | What the source means |
|---|---:|---:|
| `deployment_curve_v1`, standard decode: requests on each GPU | 32 | 256 |
| `deployment_curve_v1`, simulated multi-token prediction: requests on each GPU | 16 | 128 |
| the published point in `deployment_frontier_v1`, `deployment_scan_v1` and `frontier_ladder_v1`: tokens per second for each request | 87.0 | 10.9 |

There is a second difference, in CORE-63. It spreads the 256 tokens of one node over the
288 expert slots of all nine nodes. So the four slots of a GPU get 28.4 tokens, one ninth of
the 256 in the capture. But the tokens of all nine nodes go to these slots, and with 32
requests on each GPU that makes 256, as in the capture. With 256 requests on each GPU it
makes 2,048. At 32 requests this changes little: the prediction was 8,950 tokens per second
and node without the one ninth, and it is 9,545 with it.

The results of these studies are published and stay as they are. Two of their freezes, that
of CORE-64 and that of the fourth scored run, lock the disclosures page by its content. So
this note stands beside it.

## What it means for the open gap

The flagship predicts 9,545 tokens per second and node for the standard decode, 57 percent
less than the published 22,282. CORE-65 and CORE-66 were to find what is missing. But the
prediction has 32 requests on each GPU where the published run had 256, and the batch alone
can make such a difference. The public tables of the H200 have both. 64 GPUs with 32
requests of 2,049 tokens on each come to 9,957 tokens per second and node, and with 256
requests to 26,853
([where the planner may interpolate](../../examples/deploy_service_coverage_v1/RESULTS.md)).

If the flagship gained as much from the batch as these sums do, it would predict 25,742
tokens per second and node, and with the other loads of the experts in these tables 19,328
to 21,252. The published run lies between them. That is an estimate from another GPU and
from sums of parts, and no result.

[The study of CORE-72](../../examples/published_decode_batch_v1/RESULTS.md) made the
comparison with public tables of the H100, by a rule that was frozen before they were read.
With 256 requests on each GPU it gives 24,847 tokens per second and node. That is 11.5
percent more than the published run, and its limit was 10. For 32 requests the picture of
the blog has a number as well: 7,520 tokens per second and node, and 5,500 with the overlap
of two batches. So at its own batch the flagship is 27 percent too fast, and not 57 percent
too slow. Its decode has no exchange between the GPUs.

The planner has a decode with this exchange now, and with the overlap of two batches
([the study of CORE-65](../../examples/decode_exchange_overlap_v1/RESULTS.md)). It also has
the uneven load of the steps that the blog shows. For 32 requests in one batch it gives
8,020 tokens per second and node, 7 percent more than the blog. For 256 in two batches it
gives 23,527, and that is 5 percent more. The published results of the flagship stay as they
are.
