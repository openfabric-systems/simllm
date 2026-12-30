# A 3.789072 ms calendar for eight V100s at CC1

The [restructured projection timetable](RESHAPE.md) reached **5.097039 ms**
at the median over six live synthetic CC1 steps with reduced recording.
It includes eight-rank transfers and a replayable egglog and CP-SAT search.

For measured connected steps with GPU mixing and actual eight-rank transfers,
see the [live CC1 timetable](LIVE.md).

**Use `fast_guard` for the tested GPU release times.** The same 215-entry
GPU chain met **18,200 of 18,200** deadlines across two synthetic
score distributions. The slowest receipt had **630 ns** left.
**3.789072 ms is a MODEL period for a design not built.** The eight
controllers launched real kernels with inputs already on the devices.
No integrated mixer, live eight-rank exchange or end-to-end token was measured.

The request is one greedy Qwen4-35B-A3B decode row, 40 layers, 16,384
visible positions and 2,048 selected. The V100 clocks were 1,005 MHz SM
and 877 MHz memory. The [timetable](fusion_timetable.csv) starts with
the two adaptive replays. Filter by `profile`, then order by `group`.
Each row gives the scheduled start, rounded release, deadline, observed
durations and signed minimum margin, all in ns.

## Where to continue the search

For graph changes, start with `fusion.configuration("adaptive")`. It
uses the larger of the two observed medians at each position. Use
`adaptive_guard` for the maximum over both input sets plus 1,280 ns.
These are **post-test estimates**. Keep `fast_guard` frozen to reproduce
the measurements. All periods below are **MODEL, not built**.

| Profile | Mixer lanes | Period in ms | How to use it |
| --- | ---: | ---: | --- |
| `fast` | 512 | 3.731456 | Fixed voting, measured serial selector, failed GPU deadlines |
| `fast_guard` | 768 | 3.789072 | Frozen before the adaptive tests, 10.928 µs under target |
| `adaptive` | 768 | 3.568528 | New median estimates for exploration |
| `adaptive_guard` | 768 | 3.780752 | New empirical allowances, no independent timing trial |
| `adaptive` at 832 lanes | 832 | 3.547952 | Lowest nominal time in the new 112-layout search |
| `adaptive_guard` at 832 lanes | 832 | 3.760176 | Additional arithmetic required |

The [solver results](fusion_search.json) also show a 3.526640 ms
estimate for fixed voting on tied scores only. That policy failed on
more varied scores. For an unseen distribution keep both histogram
paths in the comparison. Neither observed maximum is a time bound.

## Measured GPU deadlines

Each row covers 100 trials of 91 groups, with four warmups excluded.
The controllers issue on independent 6 ns grids. For each group take
the maximum of eight local release-to-completion intervals. Add it to
the release rounded up to the next grid slot, then compare with the
fixed deadline. A negative margin is a miss. The [raw group maxima](fusion_trials.csv)
preserve trial order and repeat or switch status.

| Input and implementation | Calendar | Late groups / 9,100 | Minimum margin in ns |
| --- | --- | ---: | ---: |
| Tied, original GDN and histogram, joined vocabulary | `joined` | 3,728 | −2,103 |
| Same | `joined_guard` | 0 | 104 |
| Tied, finiteQ and fixed voting | `fast` | 3,894 | −3,576 |
| Same | `fast_guard` | 0 | 220 |
| Varied, finiteQ and fixed voting | `fast_guard` | 802 | −4,494 |
| Varied, finiteQ and ordinary atomics | `fast_guard` | 0 | 518 |
| Tied, finiteQ and adaptiveVote | `fast_guard` | 0 | 630 |
| Varied, finiteQ and adaptiveVote | `fast_guard` | 0 | 631 |

All 802 misses on the varied input were sparse groups. The adaptive
kernel samples one of eight score keys per lane. If at least 16 lanes
of the warp share a key, it groups equal votes for all three histogram
passes. Otherwise it uses ordinary atomics. On the two fixtures the
largest matching group ranged from 25 to 27 lanes and from 1 to 5
respectively. The rule was designed after seeing both fixtures. These
retests do not cover mixed distributions or misleading samples. All
16,640 adaptive selector calls including warmups matched the expected
8,192 scores, 1,024 IDs and two cleared counters per call.

## Reproduce from the repository root

Use Python 3.10+ and NumPy. Calendar replay has no solver or hardware
dependency. The last command repeats the finite searches with the optional
packages egglog 14.0.0 and OR-Tools 9.15.6755.

```sh
python -m examples.v100_cc1_n3000_v1.fusion --report
python -m examples.v100_cc1_n3000_v1.fusion --profile fast_guard --out build/guard
python -m examples.v100_cc1_n3000_v1.fusion --profile fast_shared --out build/search
python -m examples.v100_cc1_n3000_v1.fusion --timetable build/windows.csv
python -m examples.v100_cc1_n3000_v1.optimize
```

Change one input at a time and reschedule the entire graph. A receipt
already includes dispatch through the final tag. Adding the launch
a second time would overprice it.

```python
from examples.v100_cc1_n3000_v1 import fusion, staging

p = fusion.configuration("fast_guard")
p["flight_ns"] += 16
print(staging.replay(**p).period_ns)  # 3794944
p["fpga_ns"]["router_project"] += 175
print(staging.replay(**p).period_ns)  # 3801952
```

The [optimizer](optimize.py) uses egglog to enumerate paths under declared
interface and progress contracts. Ordinary hardware launches exclude
cooperative residency and input-specific shortcuts. CP-SAT chooses among
the integer periods produced by full graph replay. Ties use tuple order.
This establishes an optimum over the menu, with no general equivalence
proof. The first 48-way screen uses optimistic issue and transition
estimates only to choose what to time. The next search prices 448 layouts
from two reversed captures. A four-way screen then proposes the finite
GDN fallback and the histogram change. The final search compares 116
layouts per pricing rule, including four baseline combinations. For the
holdout we used the smallest lane cap meeting 3.8 ms with the 1,280 ns
allowance. The histogram comparison minimizes the larger of the two
fixture prices before the cost of detection.

## What changed on the GPU

* **Vocabulary.** Concatenate four independent 7,760-row slabs and launch
  one 15,520-block grid before local selection. All 31,040 logits and 32
  local pick records were checked per rank. The pooled median fell by
  17.079 µs. Pairing adjacent FFN channels added 41.589 µs over 40 site
  medians, so the model keeps gate576 and downFast with alternating routes.
* **GDN.** After spair32768, finiteQ combines recurrence and bulk projection
  in an ordinary 80 by 512 launch. A consumer that exhausts its 256 probes
  atomically hands unfinished work to the final producer unless publication
  has already won. Both paths clear their counters. Forced handoff
  warmups exercised all 64 partitions. No fallback occurred in the timed
  fast trials. The recurrent state, history, activations and return
  matched the split implementation. Maximum FP32 deviation from the
  reference was 2.39e-7 or less, within 1e-5.
* **Sparse.** Keep packedTile and the separate gate. Within the index
  selector, combining equal votes replaces several histogram atomics by
  one weighted update. All three radix passes and ascending ID tie breaks
  remain. On the tied fixture each head has 3,308 equal scores at the
  cutoff and needs the first 40. The more varied fixture has one score
  at the cutoff. The selector and subsequent attention use separate
  fixtures. Their timing does not verify a model's complete dataflow.

The two challenge captures sum to 200 retained trials per arm. The
difference of the per-position medians totals 74.476 µs saved over
30 GDN groups and 150.694 µs over ten tied sparse groups. The median
of the sum of all 91 rank maxima fell from 2.558270 to 2.337626 ms.
These statistics exclude gaps and can select different slowest ranks.

## What the original simulation missed

The [archive replay](fusion.py) reproduces 3.708448 ms for three proposed
fusions and 3.576768 ms with resident sparse workers and down-first
weights. At those **offsets**, the autonomous split GDN and FFN chain with
packed sparse and an already valid input guard missed 8,548 and 8,531
of 9,100 GPU windows. These are different implementations.

In [isolated CUDA driver pairs](fusion_probes.csv), cooperative GDN saved
1.024 µs, cooperative FFN added 9.216 µs and packed sparse saved 4.096 µs
at the median. The six-stage 80 by 1,024 worker probe cost 1.434 µs per
handoff relative to the faster control, above the study's 0.910 µs
break-even estimate. Preposting at a CPU-mapped flag added median paired
delays of 3.467 µs with device routes and 3.745 µs with live host routes.
These controls leave GPUDirect ordering and visibility unresolved.

At matching offsets, adding an already successful local input poll and
fence to 80 groups raises the modeled period from 3.975104 to 4.216960 ms.
The new schedules assume the controller releases ordinary work only after
its inputs are visible. They wait for the complete GPU return and take
zero prepost credit. A live path that needs these polls must be repriced.

## FPGA and network work still to build

A rank reads 30,965,760 bytes from A+B at 12 GB/s, with at most 3.008 µs
of weight staging lead. The 768-lane model uses 200 MHz, a 608/416 split
of the 1,024 up rows and two mixed-output releases. The first batch covers
all four streams for the first 128 channels. Release waits for the last
dot products and a 36-cycle sigmoid drain. Each half costs 18 mix cycles
and multicasts to four then three peers. Eight parallel selectors scan 32
logits each, then three merges take four stages each. Keeping the measured
68-cycle remainder gives 112 cycles. The existing 324-cycle selector
would raise the guarded period to 3.832128 ms.

A dedicated router retains its measured 1.550 µs price. With folded
weight banks the **DERIVED** subtotal is 1,270 of 1,518 DSPs and 2,369
of 2,713 M20Ks before additional logic and scratch. Both exceed the 75%
engineering target. Sharing 256 arithmetic lanes would require a new
feedback path. An extra 35 clocks per projection plus 16 ns more flight
would put the guard 1.952 µs over target. There is no integrated fit or
timing closure.

Under four 25 Gb/s planes per rank, one 6 ns issue port, 1,030 ns flight,
6 GB/s PCIe and 256 ns setup, the native RNIC simulation delivered all
43,456 packets in their specified ticks on each of the four fast schedules.
The minimum rounding slack was 160 ps. Adding 1 ns without retiming misses
1,048 packets on `fast_guard`. Reschedule after changing flight time.
