# Measured one-token V100 costs for layout selection

**Measured.** Fusing the router and fusing sparse scoring with selection
each reduced median completion time on two inputs. On the dense input,
the median paired savings were **0.080 µs for routing** and **0.811 µs
for sparse selection**. Exchanging the layouts' positions in the queue
gave 0.148 and 0.714 µs. The small router lead is sensitive to placement.

**Derived from receive stamps.** The median two-direction mean for a
scheduled 1 KiB transfer was **2.720 µs**. It runs from a scheduled transmit
slot through receiver DMA. The two components and the transport were timed
separately. The overlap results below come from simulation.

## Reproduce and use

From the repository root with the development dependencies installed, run

```sh
python -m examples.v100_cc1_v1.run_study --out build/v100_cc1_v1
python -m pytest -q tests/test_v100_cc1_study.py
```

[run_study.py](run_study.py) rebuilds the [timing table](profile.json)
and [results](results.json) using the reduced observations below. This
takes no GPU. To use a measured duration in another planner, request the
specific operation, fixture, percentile and clocks.

```python
from simllm.compute import KernelSpec, ProfileTableProvider
from simllm.compute.volta import V100_STREAM_HMMA_FP16

table = ProfileTableProvider.load("examples/v100_cc1_v1/profile.json")
clocks = (("sm_mhz", 1005), ("memory_mhz", 877))
spec = KernelSpec("cc1_dense_router_fused_p50", 0, 0, clocks)
assert table.estimate(spec, V100_STREAM_HMMA_FP16).duration_ps == 9_942_839
```

Each cost includes dispatch and one completion receipt on a busy queue.
The profile has 32 keys, covering eight operations, two inputs and two
percentiles. Use the paired split duration when the second kernel follows
the first in the same window. Adding separate launch times or summing two
standalone windows would overcharge that path. The provider's 0.05
uncertainty is a library default with no confidence interpretation here.
The transfer interval is a separate input. Defaults are unchanged.

## Hardware observations

Eight V100 and FPGA pairs ran with 1,005 MHz SM and 877 MHz memory clocks
on 27 December 2026. These independent implementations use fixed FP16
inputs and weights, FP32 reductions and one token. The dense input varies
the rows. The striped input repeats seven rows to exercise ties. There
is no checkpoint, multi-token serving workload or end-to-end period.

* The replicated router projects a 2,048-element input using 257 blocks
  of 256 threads. It selects eight of 256 experts with lower ID first on
  ties, normalizes those eight with softmax and takes a sigmoid of the
  remaining shared logit.
* Four 128-element queries score 4,096 pooled keys representing 16,384
  positions. Each score sums positive dot products and scales by the
  reciprocal square root of 128. A stable 10, 10, 11 bit radix selection
  emits 512 groups, strict winners by ascending ID followed by threshold
  ties by ascending ID. The split grids are 158 × 416 and 1 × 512.
  The fused grid is 128 × 512. The selector uses 8,264 shared bytes.
* Fused kernels elect the last block with a counter. No block polls.
  The terminal scores, expert IDs and ordered groups matched independent
  CPU arithmetic on every device and fixture. Router probabilities
  matched across layouts and were checked to tolerance on the CPU.
  Intermediate invocations reuse the output buffers.

Each [calibration row](kernel.csv) represents one device replay. The first
three of 227 windows prime the queue. Fourteen groups each run all eight
cases in rotating order and then in reverse order. The interval for each
case is the difference between consecutive FPGA completion receipts.
Columns ending in `_ns` hold sums over 28 intervals, except `_max_ns`,
which gives the longest single interval. Discard the first four of 104
replays per device and fixture. The table reports linear percentiles over
800 replay means. The [position holdout](swapped.csv) exchanges the split
and fused layouts within each pair and stays separate from the profile.

| Operation, µs | Dense median | Dense p95 | Striped median | Striped p95 |
| --- | ---: | ---: | ---: | ---: |
| Empty control | 2.322 | 2.343 | 2.322 | 2.348 |
| Projection alone | 5.191 | 5.267 | 5.192 | 5.275 |
| Router split | 10.034 | 10.081 | 10.033 | 10.082 |
| Router fused | 9.943 | 10.005 | 9.942 | 10.007 |
| Score alone | 5.913 | 6.010 | 5.913 | 6.013 |
| Selector alone | 13.464 | 13.550 | 11.850 | 11.921 |
| Sparse split | 18.927 | 19.040 | 17.303 | 17.415 |
| Sparse fused | 18.113 | 18.253 | 16.478 | 16.601 |

The paired median of differences can differ from a difference of medians.
Across the eight devices the dense calibration's paired median saving
ranged from 18 to 116 ns for routing and 707 to 873 ns for sparse selection.
Some router replay means favored splitting by as much as 23 ns. All
sparse replay means favored fusion in both captures. Durations reflect
repeated buffers and this queue order. Maxima provide sample information
only.

### Scheduled transfer

The root sent a 1 KiB fanout on a 25 Gb/s fabric. Seven peers each sent
a separate 1 KiB return. Each [fabric row](fabric.csv) pairs opposite
directions for one peer within a round. There are eight trains of 16
rounds, giving 896 pairs. Two endpoint copies of each receive stamp
matched. The stamp follows payload write acknowledgments and precedes
GPU consumption.

For each direction subtract the scheduled transmit slot in the appropriate
clock domain from the receive stamp. Add the two residuals before dividing
by two to cancel constant clock offset. The CSV retains that integer sum
in `slot_sum_ns` and the corresponding sum of sender-local taps in
`tap_sum_ns`. The fanout tap is reused across peers. Observations share
a schedule and can cluster. This measurement cannot identify either
individual one-way latency.

| Paired interval, µs | Median | p95 | p99 | Max |
| --- | ---: | ---: | ---: | ---: |
| Slot to remote DMA stamp | 2.720 | 2.793 | 2.855 | 2.864 |
| Slot to local tap | 0.605 | 0.610 | 0.666 | 0.672 |
| Remote minus local | 2.115 | 2.188 | 2.249 | 2.258 |

The slot measurement includes endpoint work and serialization. It prices
one scheduled service interval. It cannot isolate switch propagation or
stand in for an all-gather, smaller packet or multi-rank critical path.

## Simulated layout choice

Use the single-queue planner for 40 router stages and 10 sparse stages.
Enumerate both layouts independently for the two components. In the
serial case each stage costs its window plus the transfer service time.
When both can start together the cost is their maximum. Multiply one
service time by the assumed number of serial transfers per stage. This
is an overlap sensitivity study. Transfer counts are hypothetical.
The p95 scenarios use p95 inputs and carry no percentile guarantee for
the total.

| Dense median inputs, concurrent | Both split, µs | Both fused, µs | Lowest time |
| --- | ---: | ---: | --- |
| 0 intervals | 590.616 | 578.843 | Both fused |
| 1 interval | 590.616 | 578.843 | Both fused |
| 4 intervals | 624.473 | 616.330 | Either router, sparse fused |
| 8 intervals | 1,088.000 | 1,088.000 | All four layouts tie |

The [prediction](expectations.md) of a 35 to 55 µs advantage without
transfers missed. Using the median of each operation separately gave
**11.773 µs on dense and 11.887 µs on striped**. The router advantage
was only about 0.09 µs per stage at these inputs. Serial transfers
added the same amount to all choices. One concurrent interval fit under
each operation in the layout comparison, four hid the router difference
and eight hid both differences, for both percentiles and both fixtures.
Only these 50 operations contribute to the modeled times.
