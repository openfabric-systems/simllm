# Where to stage each broadcast in the 40-layer CC1 graph

The [subsequent pipeline experiment](PIPELINE.md) measured a 3.796832 ms
median on the same restored synthetic workload. The results below describe
the earlier schedule with serial releases.

**MEASURED. Run 62 reached 4.890385 ms at the median of five steps on
eight V100s and eight N3000s.** This saves 206.654 µs (4.05%) from
[run 43](RESHAPE.md). The gap to 3.8 ms is 1.090385 ms. No tested
schedule met the target. All five steps passed the timing, transport,
score and mutable state checks. The narrowest GPU margin was 305 ns.

The workload is one restored synthetic Qwen4-35B-A3B-shaped greedy
decode row with 16,384 visible positions and 2,048 selected. The two
servers run four ranks each at a common GPU clock of 1,380 MHz. Time
starts at the scheduled FPGA epoch and ends with the last of eight GPU
token receipts. The 91 GPU groups and 89 live broadcasts run without
a host launch inside the step. Graph recording, restoring the inputs,
initialization and post-step reads are outside it. Sustained TPOT with
a trained checkpoint remains unverified.

## What changed on the critical path

The GPU can write a completed projection to a reusable FPGA page. That
copy costs GPU time but lets the card start the broadcast sooner. The
other option is for the card to read the output from GPU memory. CP-SAT
chooses the source separately at each projection. Sender slots remain
fixed, with no per-exchange host barrier. Each consumer still starts
after its reserved exchange. This last dependency limits pipelining.

The model column gives the programmed end including the last allowance.
The other times are medians of measured steps or sums of group maxima.
FPGA time is a reservation. Each maximum is the slowest of eight ranks
in one group, and the slowest rank can change between groups.

| Run | Recording | Steps | GPU posts per rank | Model ms | Measured ms | GPU sum ms | FPGA ms | Min margin ns |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 43, prior | Reduced | 6 | 0 | 5.098518 | 5.097039 | 3.664297 | 1.159536 | 77 |
| 59, reads only | Reduced | 4 | 0 | 4.966524 | 4.964314 | 3.609318 | 1.159536 | 765 |
| 58 | Reduced | 4 | 70 | 4.910208 | 4.908288 | 3.833676 | 0.891000 | 332 |
| **62** | Reduced | 5 | 57 | 4.892358 | **4.890385** | 3.805072 | 0.918864 | 305 |
| 63 | Full | 4 | 57 | 5.008536 | 5.006724 | 3.873742 | 0.918864 | 812 |
| 64, same calendar as 63 | Reduced | 4 | 57 | 5.008536 | 5.006690 | 3.791950 | 0.918864 | 703 |

Run 62 ranged from 4.890246 to 4.890549 ms. The median sums of the
FFN, recurrent and sparse groups were 1.713195, 1.162670 and 0.731215 ms.
These groups include their input processing and any page copy. Medians
of parts need not add to the median total. The card release-to-send
component sums to just 5.877 µs at the median, already inside the GPU
intervals. It covers only that part of dispatch.

Compared with run 59, run 62 saves 240.672 µs in reservations, spends
195.755 µs more in GPU intervals and saves about 29.175 µs in the
remaining schedule. This comparison includes retiming. Run 62 posts
33 FFN, 20 recurrent and four sparse outputs. Post-step counters confirm
331,776 bytes per rank per step and no page stall ticks. The other 32
broadcasts use reads. Run 58 posted 421,888 bytes per rank and had
70 stall ticks on one rank in one step. Posting more often cost more
than it saved.

**Recording comparison.** The two binaries in runs 63 and 64 used
identical releases, deadlines, inputs and sources. The difference in
median GPU sums was 81.792 µs, including changes to generated code.
The fixed releases absorbed almost all of it. The final medians differ
by 34 ns. The 3.8 ms gap persists with reduced recording.

## Reproduce or change a timetable

From the repository root, use Python 3.10 or later. The CSV and HTML
generator need only the standard library. The search uses egglog and
OR-Tools. The separate print generator uses ReportLab.

```sh
python -m pip install egglog==14.0.0 ortools==9.15.6755 reportlab
python -m examples.v100_cc1_n3000_v1.graph
python -m examples.v100_cc1_n3000_v1.timeline timetable.html --default run62
cd examples/v100_cc1_n3000_v1
python vertical_pdf.py graph.csv run62 0 timetable.pdf
```

The vertical timetable opens on the trial nearest the median. Read time
downward. Select a group to enlarge its sender slots. In trial 0, the
eight GPU lanes average 76.96% of step time, the shared exchange reserves
18.79% and sender slots occupy 8.19% within the step. Each sender has
1.02%. These shares describe release-to-tag intervals and reservations.
They cannot establish SM occupancy, logic toggling or physical link use.

```python
from examples.v100_cc1_n3000_v1 import graph, retime

runs = retime.campaigns(graph.DATA)
training = {name: runs[name] for name in graph.TRAINING}
plan, observed = graph.replay(runs, "run62")
print(plan["period_ns"], observed)
print(graph.calendar(runs["run47"][0], plan)[12])
# Unbuilt alternative with more allowance, keeping the same source options.
other = graph.search(training, guard_ns=1800, sparse_guard_ns=2600,
                     startup_ns=18000, read="slim", posted="buffer")
print(other["period_ns"], other["sources"])
print(graph.target(runs, plan))
print(graph.firmware(training, pipelined=True, tail_senders=1, flight_ns=1030))
```

[graph.csv](graph.csv) contains 44 accepted steps in 15 campaigns.
Runs 47 through 55 provide 20 reduced-recording calibration steps.
Runs 58, 59 and 62 are independent acquisitions using those prices.
The choice of wire and allowances evolved between trials. These are
empirical bring-up schedules with no worst-case guarantee. Run 61
provides three full-recording calibration steps for run 63. Run 64
copies the schedule of 63 as a control and supplies no training data.

Each price is the maximum over matching trials and ranks at one site.
The model keeps the clock, recording mode, input layout and dependencies
fixed. Prices include the posted copy. It would be incorrect to add a
second PCIe copy term. Every selected price names the capture supplying
the maximum. The held-out median absolute error per group was 369 ns in
run 62, with a maximum underestimate of 1,565 ns. Full recording in run
63 gave 289 ns and 1,088 ns respectively. The model regenerates every
release, producer deadline, arm and exchange interval before reporting.

### Layout and scheduling constraints

The [previous bundle 164287](RESHAPE.md) is the base. The graph module
requires its high-byte mixer and recurrent scale contracts. The optional
expert rewrite assumes positive m/1024 gate scales for integer m from
1 to 7. The sparse rewrite assumes m/512 with m from 1 to 8. Disable
these via `scaled_experts=False` or `scaled_sparse=False` where needed.
The egglog rules declare equivalence on these synthetic inputs. They
provide no proof for other weights. The compiler records the whole
binary in `kernel_mask` and the enabled flags in `site_mask`. The
[site function](graph.py) retains only flags used by that group.

| Added bit value | Layout |
| ---: | --- |
| 262144 | Collect consecutive rank pairs with eight-lane teams |
| 524288 | Split the up projection across four teams per warp |
| 1048576 | Warp expert routing and FFN path |
| 2097152 | Paired recurrent path |
| 4194304 | Paired sparse projection with scaled digit decoding |
| 8388608 | GPU posts this projection to an FPGA page |
| 16777216 | Warp down projection with striped weights |

Run 62 uses the first two changes and optional posts, mask 9339327.
CP-SAT selects a consistent arithmetic layout for the step and one
eligible source per site. An arithmetic entry first used partway through
a step was much slower than its calibration in run 56. Conservatively,
only the source selection can vary by layer within a family. CP-SAT
minimizes the serial period at the specified allowances. It charges
6 ns ticks and shares rounding across the local transition. The first
group has an 18 µs floor. Run 62 allows 1,420 ns per group and 2,400 ns
for sparse groups. Every 1 KiB frame group reserves eight 102 ns slots.
The first exchange keeps the original lead, drain and join. Later reads
use 624 or 736 ticks of lead and posts use 96 or 112, depending on size.
Drain and join are 632 and 24 ticks. The [geometry table](retime.py)
also retains earlier timing profiles for interpreting measurements.

The [same checks as run 43](RESHAPE.md) cover 248,320 scores, winner
220042, positions, routes, 66,060,288 bytes of mutable state and history,
31,813,888 delivered bytes, padding and 640 rounded rank sums per step.
Reduced recording observes nine direct return snapshots. The remaining
80 are checked against terminal receive data and consumer sums. Their
individual GPU loads remain unobserved. Full recording covers every
return directly. The exporter excludes interrupted runs 46, 56 and 57.
Run 60 missed four sparse budgets over six attempts, by up to 572 ns.
The whole run is excluded even though its data checks passed.

## What would get under 3.8 ms?

**MODEL, not built.** For the real run 62 reservations, keep the
release-to-send cost, startup, allowances and source choices. Scale the
rest of each selected interval and recompute the largest price across
the training samples. A uniform **30.21% reduction** across the three
projection families yields 3.799764 ms. This includes the return work
and page copies in those groups. The aggregate price limits are
1.203013 ms FFN, 0.815314 ms recurrent and 0.511008 ms sparse. Changing
only FFN requires a 63.51% cut. Sparse changes alone cannot reach 3.8 ms.

The CP-SAT firmware screen separates optimistic timing cases from the
measured graph. These are conditional calculations for this menu. No
new bitstream was built.

| MODEL, not built | Period ms | Assumptions |
| --- | ---: | --- |
| Serial sample minimum | 3.964772 | Fastest observed sample per site plus sender slots only |
| Ideal half-size attention payloads | 3.834212 | As above, 40 payloads reduced from 8 to 4 KiB |
| Pipelined, final eight senders exposed | 3.859029 | Cheapest site maxima and run 62 allowances, no flight |
| Pipelined, one final sender exposed | 3.795483 | Same, with zero flight or delivery overhead |
| One final sender plus modeled flight | 3.887153 | Add the [earlier model's](README.md) 1,030 ns per exchange |

The pipeline cases allow incompatible layouts across sites and hide
all earlier waves under each producer. Even the one-sender case leaves
just 4,517 ns across 89 exchanges, less than 51 ns each, for all omitted
costs. The 1,030 ns is an assumption. The live image cannot release
partial groups this way. The half-size case is also hypothetical.
Rounding each local pair to FP16 before summing ranks can change the
result. For example, the two pairs (1, 2⁻¹¹) and (−1, 0) would yield 0
instead of 2⁻¹¹ after one final rounding.

With the fitted image unchanged, 1,279 unused M20K blocks hold at most
3,274,240 bytes. The two high-byte matrices require 4,227,072 bytes.
A separate 5-bit bank for the 17 synthetic coefficient values would
take 2,641,920 bytes. Retaining the existing A+B staging reader and
channels uses another 606 blocks and leaves only 1,722,880 bytes for
that bank. A replacement datapath or sharding changes this constraint.
A fresh nine-expert Q4 load after selection at 128 bytes per 200 MHz
cycle takes at least 69.120 µs per layer even ignoring scales. The
solver chose no such offload. The existing image passed the four fast
timing corners. Slow setup and minimum pulse remained negative.

For the next search, model the arrival of each fragment and the first
consumer that can use it. A different release rule needs separate prices
for the affected producers, consumers and communication. A variation
that keeps the current dependencies can reuse the observed prices.
