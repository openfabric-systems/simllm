# V100 dependent dispatch cost

**Measured.** Adding an empty kernel after a 16 KiB store increased median
completion time by **1.747 µs** on eight FPGA and V100 pairs. Removing ten
dependent entries from a longer queue saved **16.479 µs** and **16.899 µs**
on two release schedules after balancing the order of the comparisons.
Use the cost for the dependency being modeled. The longer experiment used
different grids and its result differs from ten times the first measurement.

**Simulated.** If fusion replaces those ten entries with 5.440 µs of local
work, it saves **11.039 µs** or **11.459 µs** with no concurrent transfer.
Both alternatives finish together under a concurrent 20 µs transfer. These
are conditional stage times. The experiment measured neither a fused kernel
nor an inference workload.

## Reproduce the analysis

From the repository root with the development dependencies installed, run

```sh
python -m examples.v100_dispatch_v1.run_study --out build/v100_dispatch_v1
python -m pytest -q tests/test_v100_dispatch_study.py
```

The [script](run_study.py) rebuilds [profile.json](profile.json) and
[results.json](results.json) from two reduced CSVs. The tests compare both
outputs with the checked-in files. Replay needs no GPU. The CSVs preserve
the sums used below and omit individual receipts and warm-up rounds. The
[simulation checks](expectations.md) were written before the public replay
code, after the hardware results and order effect were known.

## Measuring one extra entry

Each pair had its own clock for timing. The V100 ran at 1,005 MHz SM and
877 MHz memory. The host recorded one command queue before replay and read
timestamps after completion. The FPGA released windows at a nominal 6 ns
spacing to queue work ahead. Inside a window each dependent kernel waited
for its predecessor to finish. The GPU returned one completion receipt per
window. Each interval after the first is the difference between successive
receipt times on the same FPGA clock.

In [primary.csv](primary.csv), each row is one replay. Pairs 0 to 3 shared
one host and 4 to 7 shared another. Each pair ran 104 replays. Dropping the
first four leaves 100 indexed rounds per pair. A replay began with three
single-block windows. Then eight groups each tested seven contrasts with
four windows per contrast, for 227 windows in all.

For the main contrast, A wrote 16 KiB with 32 blocks of 32 threads each
storing 16 bytes. B performed the same store followed by one empty block of
512 threads. Both arms paid for one release and one receipt. For each
contrast the order alternated between ABBA and BAAB across groups. In each
group subtract the two A intervals from the two B intervals. The eight
`store1_sum_ns` through `store8_sum_ns` fields hold those signed sums.
Divide each by two for its position estimate, or sum all eight and divide
by 16 for one replay estimate.

| Measured store contrast | Replays | Median ns | P95 ns | P99 ns |
| --- | ---: | ---: | ---: | ---: |
| All pairs | 800 | 1746.750 | 1761.753 | 1765.939 |

The two host medians were 1741.875 and 1753.125 ns. Position medians ranged
from 1581 to 1893 ns. Percentiles use linear interpolation across replay
estimates. Averaging within each replay hides individual dispatch tails.

| Control | Reduction per replay | Median ns |
| --- | --- | ---: |
| First release to first receipt | `first_ns` | 4451 |
| Next two single-entry windows | `queued_sum_ns / 2` | 2109 |
| Two empty 512-thread blocks versus one | `empty_sum_ns / 16` | 1535.250 |
| Eight such entries versus one | `chain_sum_ns / 112` | 1613.817 |
| Two empty 32-thread blocks versus one | `small_sum_ns / 16` | 1643.969 |
| Empty block after a fused multiply-add loop | `math_sum_ns / 16` | 1595.250 |
| Empty block after an 8 KiB read | `read_sum_ns / 16` | 1796.250 |
| An 8 KiB read after the store | `store_read_sum_ns / 16` | 2456.250 |

The last six fields sum the signed differences over all eight groups.
The chain adds seven entries in each of 16 comparisons. The final control
includes the read itself. The first receipt includes the initial empty
block and its return. The incremental contrasts include scheduling,
retirement and any difference in receipt latency. They cannot isolate the
first instruction or the cost of a host launch.

## Removing ten entries and checking order

[spans.csv](spans.csv) contains three captures. Each kept 200 of 204 rounds
per pair after four warm-ups, yielding 1,600 rows per capture. Each round
used two release tables, A and B. For each table, three lead windows preceded
two consecutive 100-window spans. Each span returned 100 receipts.

The short span had 452 empty kernels. Even positions and positions 1 and 51
used five entries each, with four elsewhere, indexing from zero. Each entry
used one 512-thread block except the last entry at positions 5, 15, …, 95,
which used 158 blocks of 416 threads. The long span appended one empty
512-thread block after each of these ten grids, giving 462 entries.

For each position subtract the short interval from the long interval,
regardless of order. The fields `all_a_ns`, `changed_a_ns` and `early_a_ns`
sum these differences over all 100 positions, the ten changed positions
and the 24 unchanged positions among the first 27, respectively. The
corresponding fields ending in `_b_ns` use table B. A positive difference
means removing entries saved time.

| Measured medians in ns | Original | Shifted | Reversed | Balanced, all | Balanced, changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, originally short first | 43410 | 44322 | −10452 | 16479 | 16467.5 |
| B, originally long first | 17370 | 16903 | 16428 | 16899 | 16892.75 |

Order changed the sign on A. The early unchanged positions alone contributed
a median of 24595 ns in the original order and −24144 ns in reverse.
Recording an unused prefix without executing it shifted the queue in memory
while preserving the original order. The discrepancy persisted. Its cause
remains open.

For each table and field, average the original and reversed medians. This
cancels an additive position effect if it stays constant across captures.
The shifted capture is a control. Round numbers across separate captures
have no pairing. The balanced totals differ from the estimates on just the
changed positions by 11.5 ns on A and 6.25 ns on B. Both pass the retrospective
20 ns agreement check. That check provides no bound for a different queue.

## Using the costs in SimLLM

Load the profile explicitly from the repository root.

```python
from simllm.compute import KernelSpec, ProfileTableProvider
from simllm.compute.volta import V100_STREAM_HMMA_FP16

profile = ProfileTableProvider.load("examples/v100_dispatch_v1/profile.json")
clocks = (("sm_mhz", 1005), ("memory_mhz", 877))
edge = KernelSpec("fpga_dependent_empty_512_after_store_16kib", 0, 0, clocks)
assert profile.estimate(edge, V100_STREAM_HMMA_FP16).duration_ps == 1_746_750
```

The keys `fpga_ten_dependent_entries_a` and `fpga_ten_dependent_entries_b`
each price a whole ten-entry difference with the same clocks. Use one
estimate per contrast and omit any dispatch cost already included in a
kernel duration. Keep initial submission separate. The profile carries
the provider's default exact-lookup uncertainty of 0.05. This field has
no statistical interpretation for these captures.

The replay uses one stage starting after a common producer. A local chain
of duration L and a transfer of duration W start together and the stage
waits for both. Stage time is `max(L, W)`. The exposed increment over the
transfer alone is `max(0, L - W)`. Disabling the profile sets L to zero.
The transfer durations are assumptions. All arithmetic uses integer
picoseconds.

| Simulated exposed time in µs | W = 0 µs | W = 5.440 µs | W = 20 µs |
| --- | ---: | ---: | ---: |
| No added entry | 0 | 0 | 0 |
| One store contrast | 1.74675 | 0 | 0 |
| Ten identical store contrasts | 17.4675 | 12.0275 | 0 |
| Ten entries on A | 16.479 | 11.039 | 0 |
| Ten entries on B | 16.899 | 11.459 | 0 |

The fusion comparison replaces ten entries with 5.440 µs of extra work
under the same overlap. Its saving is `max(L, W) - max(5.440 µs, W)`.
With no transfer and ten equal increments, fusion breaks even at 544 ns
per entry. It loses 10 ns at 543 ns and gains 10 ns at 545 ns. For other
schedules, model where each dependency sits relative to concurrent work
before applying any of these numbers.
