# Dispatch on the critical path of a V100 decode step

For one greedy token at CC1, the calibrated model selects **452 GPU
entries** on every rank. All 40 routers and ten sparse selectors use
their fused implementations. The workload has 16,384 visible positions
and selects 2,048. The result depends on the reconstructed schedule and
the launch model. No distributed checkpoint run enters these results.

## Model results

Times in microseconds per token. The native policy releases a preloaded
chain after data arrives. The gated policy releases every entry separately.

| V100s | Original | Native | Gated | Native with free dispatch, same layout | Reoptimized with free dispatch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2,859.856 | 4,066.496 | 4,248.384 | 2,954.416 | 2,863.376 |
| 128 | 2,774.576 | 3,981.216 | 4,163.104 | 2,869.136 | 2,778.096 |
| 512 | 2,758.400 | 3,965.040 | 4,146.928 | 2,852.960 | 2,761.920 |

Open the [offline explorer](explorer.html) in a browser to change the
two dispatch prices in 16 ns steps. It reselects the dense layouts for
each rank count. The two sliders cover startup together with ordered
releases, and local GPU launches.

## Replay

Run from the repository root with the development dependencies installed.

```sh
python -m examples.v100_cc1_tpot_v1.run_study --out build/cc1
python -m pytest -q tests/test_cc1_tpot_optimizer.py tests/test_cc1_tpot_wire.py
```

For the optional independent search checks, install `egglog==14.0.0`
and `ortools==9.15.6755` and add `--certify` to the study command. The
[expectations](expectations.md) predate the calibrated run. The
[results](results.json) use integer nanoseconds unless indicated.

## What stays on the critical path

**MODEL** For each row, solve with dispatch prices, keep the winner's
layout and set all three prices to zero. Replay both schedules through
SimLLM's selective-stage queue. Their difference is exposed dispatch.
The last column above instead lets the optimizer choose again.

- Every winning rank has one initial release, 255 releases after network
  chains and 196 consecutive GPU entries. The nominal charge is
  `256 × 2.864 + 196 × 1.936 = 1,112.640 µs`. Each collective finishes
  and its data must be available before releasing its consumer. Ordered
  releases include startup in this formula. Consecutive GPU entries run
  as a preloaded local chain. No persistent kernel is required.
- In the only concurrent branch, a 3.424 µs gather overlaps 2.864 µs
  of normalization. Replaying the fork hides 0.560 µs of the local
  launch. All other dependencies serialize. **1,112.080 µs, or 99.95%,
  is exposed** at each width. Excluding startup leaves 1,109.216 µs.
  With startup, dispatch accounts for 27.35%, 27.93% and 28.05% of TPOT.
  With a separate gate for every kernel as in the original release rule,
  the corresponding exposed total is **1,293.968 µs**.
- Free dispatch changes all 40 routers to eight-owner projections and
  all ten sparse sites to separate kernels. It saves another 91.040 µs
  in computation and transfers combined, making **1,203.120 µs** the
  total gain including layout changes. The extra 40 gathers now need
  ordered releases. The result has 502 entries.

At the native prices, scaling from 128 to 512 ranks saves only 16.176 µs.
The locked GPU work falls by 60.080 µs and the network bill grows by
43.904 µs. **MODEL, not built.** If all release types including startup
had one common cost, the largest 16 ns multiples keeping TPOT strictly
below 3 ms are **272, 432 and 464 ns** for the three widths. The study
solves at each boundary and its next tick. Even free local launches with
the measured external release estimate leave all three above 3.5 ms.

## Where the prices come from

The workload follows the Qwen4-35B-A3B graph with 30 Gated DeltaNet and
ten sparse layers. Each sparse layer selects 512 groups of four out of
4,096 groups. Each layer has eight active experts out of 256 plus one
shared expert. The final vocabulary has 248,320 entries.

**MEASURED inputs and MODEL attribution.** Use the
[one-token layout profile](../v100_cc1_v1/RESULTS.md) and the
[launch and shape profile](../v100_timing_v1/RESULTS.md) for eight
V100s at 1,005 MHz SM and 877 MHz HBM. The native path uses preloaded
work without a per-kernel host call. In [prices.py](prices.py) each
component is rounded up to the next 16 ns tick after conversion.

- The external estimate sums 8 ns from release to push, 54 ns from push
  to send and 2,791 ns from send to estimated first GPU marker. The
  2,853 ns sum rounds to 2,864 ns. The estimate includes a short prologue.
  The chain price uses 1,925.040 ns between dependent markers, rounded
  to 1,936 ns. That interval includes marker work. Neither interval
  isolates pure hardware submission latency.
- Whole layout windows include one receipt and queue service. Subtract
  the matched 2,322.464 ns empty control on dense median inputs. A split
  window also contains its second launch. Subtract one unrounded chain
  gap there before applying the selected policy. Restoring the control
  and the native gap recovers each measured window within tick rounding.
  The attribution to the second launch is a modeling assumption.
- For row partitions, change only the projection or score part of the
  split window by the within-profile difference between the two shapes.
  A router owner projects `256 / owners + 1` rows of width 2,048.
  Keep the shared logit locally and gather FP32 routed logits. Sparse
  owners score `4096 / owners` keys and gather FP32 scores. The gather
  replaces a local edge with an ordered release. The calibrated menu
  excludes 16- and 32-owner routers because those shapes fall below
  33 outputs. The original PTX controls retain their FP16 messages.
  Reuse, cache state and arithmetic differences between implementations
  remain sources of uncertainty.

**MODEL** Dense cost per site in µs, excluding the common first launch
and including any extra launch and transfer. All three widths support
the listed router choices. The sparse row below is the 512-rank menu.
The 32- and 128-rank menus allow at most two and eight sparse owners.

| Site | Fused | Split | 2 owners | 4 owners | 8 owners | 16 owners |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Router | 7.632 | 7.728 | 9.488 | 9.024 | 8.496 | n/a |
| Sparse | 15.792 | 16.624 | 18.704 | 18.480 | 18.400 | 18.432 |

At a fixed external price of 2,864 ns, local split and fused kernels
tie at **1,840 ns** for routing and **1,104 ns** for sparse selection.
The router margin at the nominal price is only 96 ns. The measured
layout study found that changing queue position changes that margin.
These thresholds depend on how the measured windows were separated.

## Reference and scope of the search

[optimizer.py](optimizer.py) reconstructs the serial dependencies and
the normalization fork from the reference calendar. It uses aggregate
cold PTX times for the 402 unchanged entries at 1,005 MHz SM and
850 MHz DRAM. The reference GPU sums were 2,313.440, 2,172.128 and
2,112.048 µs. Subtract 40 × 6.480 µs and 10 × 10.544 µs before
repricing the two families. Serial work outside the fork is combined
for period replay. This reconstruction does not recover individual
start times or rerun a PTX simulator.

[wire.py](wire.py) uses the original nonblocking 100 Gb/s fabric with
1,030 ns one-way propagation, 256 payload bytes per 320-byte cell and a
32 ns packet slot. Network chains have one GPU release at their end.
There are 335, 376 and 376 windows with 540.160, 593.632 and 637.536 µs
of raw wire time. Reductions add 64 ns apiece, or 5.120, 7.680 and
7.680 µs in total. Vocabulary exchange first gathers 32 eight-byte
candidates, then exchanges the bundles across cohorts on wider systems.
Packet replay verifies every source and destination on 48 original
templates and nine FP32 variants across the three widths. It assumes
no internal switch contention. No new switch trace was collected.

One 4 µs launch and free later entries recover the three original
periods exactly. The reference split plan has 462 entries. The
452-entry fused alternative costs 5.440 µs more before dispatch. A
uniform additional **exposed** charge of 544 ns ties them. Applying
that charge as a launch inside the fork hides one 544 ns increment
from both plans and preserves the tie.

Each of the 50 sites rejoins the same dependency chain before the next
choice. Summing their minima plus the fixed path gives an attainable
lower bound. With [certification](certify.py), egglog independently
generates supported owner counts and CP-SAT minimizes a chain of 50
choices. Its objective and lower bound must equal the simulated period.
This establishes optimality within the reconstructed menu and overlap
rules. It does not cover arbitrary fusion, new kernels, new routing,
extra streams, queue jitter or trained-model correctness.

## Calibration checks and sensitivity

**MEASURED versus MODEL.** A separate check uses two prequeued
100-window marker trains. Predict their first-to-last GPU interval
using 99 measured queued gaps of 2.544 µs and 352 or 362 local gaps
of 1.936 µs. Startup and terminal receipts are outside both intervals.

| Markers | Simulated span, µs | Device median of medians, µs | Relative error |
| ---: | ---: | ---: | ---: |
| 452 | 933.328 | 998.912 | −6.57% |
| 462 | 952.688 | 1,020.928 | −6.68% |

The short gap model underprices these trains. They were prequeued and
carry no layer work. Their errors cannot be applied as a uniform
correction to TPOT. A local alternative uses the paired GPU difference
of 22.528 µs for ten additional markers. The following cases each
rerun the optimizer. The two layout changes in the first two rows keep
the launch profile fixed.

**MODEL** Sensitivity in µs per token for the same CC1 workload.

| Changed input | 32 | 128 | 512 |
| --- | ---: | ---: | ---: |
| Striped layout windows | 4,050.176 | 3,964.896 | 3,948.720 |
| Dense p95 layout windows | 4,069.056 | 3,983.776 | 3,967.600 |
| PTX reference sites with native launches | 3,973.376 | 3,888.096 | 3,871.920 |
| Paired marker difference, 2.256 µs local | 4,129.216 | 4,043.936 | 4,027.760 |
| Queued marker gap, 2.544 µs local | 4,185.664 | 4,100.384 | 4,084.208 |
| Free local launches | 3,602.960 | 3,517.680 | 3,501.504 |
| External price 0.864 µs | 3,509.056 | 3,423.776 | 3,407.600 |
| External price 4.864 µs | 4,578.496 | 4,493.216 | 4,477.040 |
| Direct 1 KiB residual on every window | 4,585.040 | 4,563.392 | 4,547.216 |

The external price sweep uses half the 1.950 µs clock bracket plus
one 1.024 µs timer step either side of 2.853 µs before rounding. It
omits drift. At the low price the eight-owner router wins. The sweep
gives sensitivity only. No row estimates an end-to-end percentile or
a hard deadline.

The last row is a stress test. The measured 25 Gb/s direct path takes
2.719750 µs from slot through receiver DMA for 1 KiB. Subtract the
1.168 µs two-rank wire estimate and apply that residual once per
window before rounding. No direct measurement covers the modeled
100 Gb/s permutations, producer publication through safe consumer read
or full 32-, 128- or 512-rank execution. The main results retain the
reference fabric. The aggregate exposure follows from the release
rules and elapsed-time estimates. It is unverified on a live model.
