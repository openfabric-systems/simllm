# Weight staging on eight ranks

For the latest GPU measurements and graph search, use the
[adaptive selector and 91-group timetable](TIMETABLE.md).

See the [matched projection study](MATCHED.md) for the follow-up with
all 258 GPU entries timed, a crossover experiment and fresh deadline trials.

**MODEL, full design unbuilt.** The same placement now projects
**4.381728 ms** per token, 15.72% above the original 3.786496 ms.
The N3000 met all three weight transfer budgets. Projection after
the last input and top-eight selection both missed their deadlines.
The calibrated replay charges for both stages. Starting the next
transfer 3.008 µs earlier saves zero ticks with these prices.

The workload is one greedy Qwen4-35B-A3B decode row, 40 layers, 16,384
visible positions and 2,048 selected, on eight V100s with four 25 Gb/s
ports per rank. The schedule places 78 mixers and 40 routers on a
hypothetical 512-lane FPGA. There is no measured end-to-end period for
that placement. The GPU trials used synthetic fixtures.

## Run from the repository root

Python 3.10 or later with NumPy. The replay requires no archive, solver or device.
One output directory holds the resolved inputs, all events with their
dependencies and price sources, per-rank packet reservations, and site
times. Tick columns are 16 ns. Fields ending in _ns are nanoseconds.

```sh
python -m examples.v100_cc1_n3000_v1.calibrated --compare
python -m examples.v100_cc1_n3000_v1.calibrated --deadlines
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
| Spaced plus measured local transition proxy, `transition` | 4.330320 |
| Measured GPU, local proxy, N3000 router and A+B, `board` (default) | 4.381728 |
| Same with measured FPGA maxima, `board_max` | 4.381728 |
| FPGA maxima and site p95 GPU prices, `board_p95` | 4.441600 |
| FPGA maxima and site maximum GPU prices, `board_peak` | 4.491888 |
| Same with 12 GB/s modeled DDR, `board12` | 4.381728 |
| Board, zero staging lead | 4.381728 |
| Board, speculative early publication | 4.331808 |
| Board, substitute bulk projection, `board_bulk` | 4.376304 |

The original 16 ns calendar reproduces all 6,554 intervals, 11,541
dependencies, 82 site intervals and 5,432 per-rank packet reservations
(43,456 for the cluster). The model retains the 1,030 ns fabric flight
time, four planes, shared packet issue, ordered DMA, row gathers and
DDR bank lifetimes. The 188-tick lead applies to static down, gate and
normalization weights only. The previous up weights must survive their
last reader. Gaps in one resource can absorb changes in another.

## Measured FPGA deadlines

One N3000 ran [100 trials per case](fpga_receipts.json) at 200 MHz.
Each number spans FPGA issue to observed completion, excluding the
host scan. The fixed fixture includes 224 preloaded peer logits.
Projection consumes a complete 2,048-element vector and computes 33
logits. Selection scans all 256 experts, orders eight and evaluates
the softmax and shared sigmoid. Test outputs matched 32,768 auxiliary
bytes, 1,024 lane sums and 33 logits exactly. All 100 selections had
the expected IDs. Maximum probability error was 2.55 × 10⁻⁷.

| Interval | Archive µs | Median µs | Maximum µs | Late / 100 | Revised slot µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 135,168 B router weights | 11.344 | 7.125 | 7.140 | 0 | 7.152 |
| 180,224 B norm, gate and down | 15.104 | 12.285 | 12.310 | 0 | 12.320 |
| 147,456 B up | 12.368 | 10.380 | 10.805 | 0 | 10.816 |
| First projection | 1.728 | 1.550 | 1.550 | 0 | 1.552 |
| Later projection after final input | 1.280 | 1.550 | 1.550 | 100 | 1.552 |
| Top eight and normalization | 0.608 | 1.620 | 1.620 | 100 | 1.632 |

The two projection rows compare the same samples against distinct
budgets. The archive overlaps partial dot products with input arrival
at 39 of 40 sites. The new model waits for all four input waves before
starting the full projection. Top eight takes 324 clocks, of which at
least 256 clocks are needed for one logit per clock. The original
608 ns allowance cannot fit even that scan. A faster implementation
would need more parallel input or earlier work before the last logit.
Using these two measured stages adds 51.408 µs to the period relative
to `transition`.

The revised column is the `board_max` scenario. Round each observed
maximum up to 16 ns. All observed samples fit those derived slots.
Those slots are empirical, with no worst-case guarantee. The median
`board` and maximum `board_max` replays give the same GPU releases.
Weight loading ends on the last decoded Q4 block or last returned
router stripe. The latter commits locally one 5 ns cycle later.
Concurrent down and up transfers had maxima of 12.300 and 10.800 µs
while a 512-lane 2.615 µs scan read the opposite bank. This exercises
a fraction of the transfer and does not establish full mixer overlap.

Use `fpga_prices(statistic="maximum")` or `--profile board_max` to
price the observed extrema. `concurrent` uses the overlapping down
load measurements at sites 4, 6, …, 78. Passing `--ddr-gbps` to the
board profiles replaces all measured transfer times with the rate model
and leaves the measured arithmetic in place.

## GPU validation after FPGA calibration

A [fifth acquisition](staging_board_holdout.csv) issued the GPU groups
at the retimed starts from the 4.381728 ms schedule. The sum is a
median over 100 trials of the slowest rank at each site. It excludes
all modeled gaps. The per-group mean absolute error fell from 5.644
to 0.305 µs for the 218 supplied entries.

| Profile | Predicted GPU µs | Measured GPU µs | Error | Late / 9,100 | Prior group outstanding |
| --- | ---: | ---: | ---: | ---: | ---: |
| `board`, supplied entries | 2,696.752 | 2,675.692 | +0.79% | 2,834 | 0 |
| `board_bulk`, 40 substitute projections | 2,972.992 | 2,945.415 | +0.94% | 3,636 | 3 |

The hardware CSV calls the second schedule `board_holdout_bulk`.
Across the first five acquisitions, 1,576,640 tags were recorded and
83,984 output comparisons passed, 75,456 byte-exact. The single-card
FPGA experiment and eight-rank GPU runs were separate. Live inter-rank
packets and the full mixer remain simulated.

## How frequently does a complete set of GPU groups fit?

On the peak schedule only 88 of 9,100 GPU receipts were late, yet
**48 of 100 trials had at least one late group**. A high slot success
rate can conceal a much lower probability of meeting every deadline.
No group was outstanding at the next release in these three captures.

| Profile | MODEL ms/token, unbuilt | MEASURED GPU sum µs | Late / 9,100 | Trials with a miss / 100 | Worst miss ns |
| --- | ---: | ---: | ---: | ---: | ---: |
| `board` | 4.381728 | 2,675.692 | 2,834 | 100 | 3,097 |
| `board_p95` | 4.441600 | 2,675.1815 | 352 | 88 | 1,681 |
| `board_peak` | 4.491888 | 2,683.6575 | 88 | 48 | 743 |

The sixth acquisition used [two new schedules](staging_tail_holdout.csv)
frozen from the third capture's spaced trials alone. For each of the
91 groups take the slowest rank in each of 100 trials, then the
linearly interpolated p95 or maximum at that site. Both
[price sets](staging_tail_ns.json) use the FPGA maxima and no extra
margin. The [per-trial data](staging_trials.csv) record the sum of
GPU group durations and the largest signed difference between receipt
and deadline across all 91 groups. A negative difference means time
remained. These measured misses apply only to the 218 available GPU
entries. No empirical profile establishes a hard bound.

## Measured GPU intervals

The N3000 issued prebound graphs on eight V100s at 1,005 MHz core and
877 MHz HBM. The source simulation used 850 MHz HBM. For each slot take
the maximum release-to-tag time across eight devices for a trial and
then the median over 100 trials, after four warmups. The devices align
trial numbers before arming. Each duration uses its own card clock.
All launches internal to a measured group are already included.

The `spaced` prices used by `board` cover **218 of the 258 GPU entries** with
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

## Earlier validation with the source FPGA prices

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

args = configuration("board")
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

## Hardware cost of adding the subsystem

The 200 MHz subsystem fits the Arria 10 GT 1150 with 51,027 ALMs,
882 M20Ks and 866 DSP blocks needed. All eight operating conditions met
timing with zero unconstrained paths. Across the fast conditions the
smallest setup and hold slacks are +1.129 and +0.016 ns. Across the
slow conditions they are +0.251 and +0.039 ns. The hardware experiment
uses a dedicated image with diagnostic PCIe endpoints.

Use `fabric.subsystem_resources` to add the post-route entity counts
to a candidate shell. Four channels and two memory interfaces cost a
combined 68 M20Ks. Local projection, logit storage and selection cost
210 M20Ks and 290 DSPs. Conversion, auxiliary storage, two Q20 matrices
and 512 multiply-accumulate lanes cost 538 M20Ks and 576 DSPs.

| DERIVED subtotal with reference shell, combined design unbuilt | ALMs | M20K | DSP | M20K left below 75% |
| --- | ---: | ---: | ---: | ---: |
| Router and ports | 291,345 | 1,831 | 438 | 203 |
| Staging and ports | 296,983 | 2,159 | 724 | −125 |
| Both with shared ports | 316,260 | 2,369 | 1,014 | −335 |

The subtotals omit the new controller, the remaining mixer operations
and wiring changes. They use DSP blocks needed after theoretical
merging as reported by the fitter. Physical placement used 930 DSPs
in the subsystem image. Use the analytic `capacity` function separately
for alternative storage layouts. Adding the two estimates would count
the same datapath twice.
