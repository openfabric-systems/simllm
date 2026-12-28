# Weight staging on eight ranks

**MODEL, full token unverified.** The simulated 3.786496 ms timetable
uses optimistic dispatch and in-kernel publication. On the same placement,
changing to bulk publication and loading the measured GPU prices gives
**4.319328 ms**. At 12 GB/s, starting the next weight transfer 3.008 µs
earlier now saves zero ticks. This is a useful place to revisit the GPU
kernels before spending more RAM on prefetch.

The workload is one greedy Qwen4-35B-A3B decode row, 40 layers, 16,384
visible positions and 2,048 selected, on eight V100s with four 25 Gb/s
ports per rank. The schedule places 78 mixers and 40 routers on a
hypothetical 512-lane FPGA. There is no measured end-to-end period for
that placement. The GPU trials used synthetic fixtures.

## Run from the repository root

Python 3.10 or later. The replay requires no archive, solver or device.
One output directory holds the resolved inputs, all events with their
dependencies and price sources, per-rank packet reservations, and site
times. Tick columns are 16 ns. Fields ending in _ns are nanoseconds.

```sh
python -m examples.v100_cc1_n3000_v1.calibrated --compare
python -m examples.v100_cc1_n3000_v1.calibrated --out build/staged
python -m examples.v100_cc1_n3000_v1.calibrated --profile archive --out build/original
python -m examples.v100_cc1_n3000_v1.calibrated --lead-ns 0 --ddr-gbps 12 --out build/no-lead
python -m examples.v100_cc1_n3000_v1.calibrated --stream --out build/early
```

| Assumptions | MODEL ms/token, full design unbuilt |
| --- | ---: |
| Archive, 1.936 µs selected releases, early publication | 3.786496 |
| Simulation, 2.864 µs selected releases, bulk publication | 3.911328 |
| Measured groups at original offsets, bulk publication | 4.299008 |
| Measured groups at spaced offsets, bulk publication | 4.319328 |
| Same, zero staging lead | 4.319328 |
| Same, speculative early publication | 4.269408 |
| Spaced, bulk, 10 GB/s | 4.319712 |
| Spaced, bulk, 9 GB/s | 4.557632 |

The original 16 ns calendar reproduces all 6,554 intervals, 11,541
dependencies, 82 site intervals and 5,432 per-rank packet reservations
(43,456 for the cluster). The model retains the 1,030 ns fabric flight
time, four planes, shared packet issue, ordered DMA, row gathers and
DDR bank lifetimes. The 188-tick lead applies to static down, gate and
normalization weights only. The previous up weights must survive their
last reader. Gaps in one resource can absorb changes in another.

## Measured intervals

The N3000 issued prebound graphs on eight V100s at 1,005 MHz core and
877 MHz HBM. The source simulation used 850 MHz HBM. For each slot take
the maximum release-to-tag time across eight devices for a trial and
then the median over 100 trials, after four warmups. The devices align
trial numbers before arming. Each duration uses its own card clock.
All launches internal to a measured group are already included.

The default `spaced` prices cover **218 of the 258 GPU entries** with
91 groups. Each group had at least 32 µs additional planned separation
from the previous one. No sampled group was outstanding at the next
release. At the original `scheduled` offsets there were 588 overlaps
among 9,000 adjacent pairs. The two profiles quantify sensitivity to
spacing and queueing. Neither capture included intervening fabric or
FPGA compute. The 40 remaining `peer1f1p0` projections use the source
timing trace. Its exact executable was absent. GPU stores becoming
visible over PCIe before return remains an assumption in `--stream`.

| Group | Occurrences | Median across spaced site prices, µs |
| --- | ---: | ---: |
| GDN projection and recurrence | 30 | 23.269 |
| QKV plus five sparse attention kernels | 10 | 80.103 |
| Fused experts and local reduction | 40 | 24.475 |
| Four vocabulary slices and local pick | 1 | 91.590 |

## Independent eight-rank validation

The [holdout](staging_holdout.csv) uses 91 predicted starts and ends
frozen before the fourth acquisition. Release is rounded up to the
card's next 6 ns tick. Each row reports the median and p95 of 100
slowest-rank durations. A late receipt finishes past the planned end.
The sum below is the median of per-trial sums, excluding all gaps.

| Profile | Predicted GPU µs | Measured GPU µs | Error | Mean absolute site error | Late / 9,100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `spaced` (holdout), 218 entries | 2,696.752 | 2,676.912 | +0.74% | 0.305 µs | 2,816 |
| `holdout_bulk`, 258 including 40 substitute entries | 2,972.992 | 2,944.9865 | +0.95% | 0.347 µs | 3,604 |

For the 218 entries the original budgets had 5.647 µs mean absolute
site error against this capture. One previous group was still outstanding
at the next release. The second row appends `s2p4096` in place of the
missing output projection and had two overlaps. Across four acquisitions
all 1,425,216 tags were collected and 72,432 output comparisons passed
on the first and final replays, including 65,184 byte-exact matches.

A separate 80-slot study priced the
GDN pairs, the initial QKV projections and the expert pairs. The original
budget was 1,532.960 µs. The median sum of the slowest ranks was
1,840.061 µs, then 1,840.200 µs on repeat. Rounding the first site
medians up to 16 ns predicted 1,838.064 µs for a fresh retimed run.
The measured sum was 1,869.1985 µs, a 1.67% underprediction. Mean
absolute site error fell from 4.163 to 0.356 µs. There were still
7,154 late receipts in 8,000 slots. A median is unsuitable as a hard
deadline. A receipt alone cannot establish consumer visibility.

## Which GPU changes help most?

At the original starts the 30 GDN projections took a median 13.626 µs
with the paired-row implementation, 14.180 µs with register prefetch and
14.534 µs with packed conversion. For the ten QKV sites the base and
prefetch kernels took 15.548 and 15.618 µs. The within-rank difference
ranged from −0.534 to +1.788 µs at p05 and p95. Keep both candidates.
Packed conversion took 16.487 µs. These are whole release-to-tag times.

The `transition` profile applies the 2.208 µs paired incremental blank
cost as a proxy for the 40 remaining local transitions. At 12 GB/s the
period is 4.330320 ms. Removing just these transitions gives 4.242000 ms,
so 88.320 µs is exposed in that counterfactual. Dispatch within the other
91 groups cannot be isolated from their receipts. The 62 ns median from
release to command sent only measures the first part of dispatch.

```sh
python -m examples.v100_cc1_n3000_v1.calibrated --profile transition --sensitivity
```

Shortening each group's inclusive service by 10% in turn saves 97.952 µs
for the expert pairs, 80.640 µs for the sparse groups and 70.128 µs for
GDN. Each number comes from retiming the complete graph with one change.
They are modeled opportunities on this placement. Kernel-body speedups
alone have a smaller effect when dispatch stays fixed.

## Change the graph or costs

```python
from examples.v100_cc1_n3000_v1.calibrated import configuration
from examples.v100_cc1_n3000_v1.staging import replay

args = configuration("spaced")
print(replay(**args).period_ns)
# Example only. Replace the entire recurrent pair with a hypothetical
# 18 us fused job, including its incoming dispatch.
del args["receipt_ns"]["gdn"]
args["receipt_ns"]["joint"] = 18_000
print(replay(**args, lead_ns=0).period_ns)
```

Use `receipt_ns` for whole launches or groups, `gpu_ns` for body-only
times and `fpga_ns` for DDR or arithmetic service times. The key
`router_project` replaces the local projection after full input
arrival. `Top 8 and softmax` overrides the selection stage. Use
`--overrides path.json` to patch individual labels in a CLI profile.
A null price removes a group, for example
`{"receipt_ns": {"gdn": null, "joint": 18000}}`.
Use `parameters(profile, **changes)` for the same merge in Python. The Python API accepts scalars and ordered lists per occurrence.
An overlapping or unused price is an error. Changing a measured group
requires removing that group before substituting its constituent kernels.

[Measurements](staging_receipts.json) also contain isolated controls,
including 115.878 µs for the joint projection and recurrent candidate.
Those sparse launches differ from the timetable. The pairs of one and
two blank entries give a median paired increment of 2.208 µs. This is
a local transition control. The initial empty receipt includes remote
launch, execution and return. Adding it to every group double counts
work. The additional CLI profiles `projections`, `base`, `pipe`,
`packed`, `lead3`, and `retimed` replace only the sampled fragments.
`bulk` uses the alternative compiled output kernel and `rebuilt` uses
a reconstruction. Neither proves the latency of the missing projection.

[The staging replay](staging.py) holds placement fixed. Use the
[placement search](README.md) for the earlier GPU and FPGA choices.
A different producer shape, packet topology or visibility contract
requires explicit dependency changes and independent evidence.
