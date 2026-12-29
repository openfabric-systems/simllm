# Image-specific CC1 capture replay

These tools describe one restored synthetic greedy decode step across eight
ranks, with 40 layers, 16,384 visible positions and 2,048 selected positions.
Each GPU interval includes dispatch and ends at that rank's tag. The step
ends at the final token receipt. A 2 ms line on the image-specific timeline
marks the optimization target. It carries no measured performance claim.

## Results from eight live ranks

**MEASURED** on two servers with one V100 and one N3000 per rank. The
workload is a restored synthetic, single-row Qwen4-35B-A3B-shaped decode.
The interval runs from the card epoch to the last GPU token receipt
across all ranks. Each step includes 89 exchanges. The harness alternates
dense and tied inputs. Restore, arming and collection outside that
interval mean that these timings cannot establish sustained TPOT or
throughput with trained weights.

## Joint pricing of kernels and senders

A sparse consumer can take different amounts of time after two different
FFN output layouts. To price that interaction, `delivery_search` keys each
observation by the site, the preceding GPU program, the incoming transfer,
the current GPU program and the outgoing transfer. It keeps the largest
observed time for that combination. The wires include their actual lead,
drain, start advance and physical shape. The search keeps the image,
clock, command layout, payload and framing fixed.

Egglog admits whole lowering choices, including paired FFN coefficient
loads, plane and tree state layouts, ordered sparse reads and vote
buckets. CP-SAT chooses the sequence and all 91 GPU reservations together.
Two neighboring choices must also have been seen together. A different
schedule can still change service. Replaying the output on all eight
ranks is the measurement. A discovery allowance is an empirical slot
size and provides no worst-case guarantee.

### Measured calibration and replay

All rows use image 4 at 1,380 MHz GPU clock. Each time in the last three
columns is the median over steps of the sum of slowest-rank service at
the corresponding sites. Those columns include GPU dispatch and output
stores. Discovery captures deliberately have wider calendars. Their
longer end-to-end times include the unused reservations.

| Capture | Steps | Median ms | Min margin ns | 40 FFN groups ns | 30 recurrent groups ns | 10 sparse groups ns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| run183 | 4 | 4.8492085 | 4893 | 1,662,459.5 | 1,041,930.0 | 655,874.5 |
| run190 | 6 | 4.2881420 | 284 | 1,661,349.5 | 1,041,134.0 | 655,202.0 |
| run214 | 4 | 5.0903210 | 4903 | 1,614,268.0 | 1,063,950.0 | 665,902.5 |
| run216 | 4 | 5.1583620 | 6309 | 1,654,734.0 | 1,061,308.5 | 661,488.5 |
| run217 | 4 | 4.6946375 | 3820 | 1,650,647.0 | 1,044,585.5 | 641,233.0 |
| run220 | 6 | 4.2680615 | 465 | 1,614,424.5 | 1,064,906.5 | 665,189.0 |
| run223 | 4 | 4.4689305 | 1679 | 1,614,081.5 | 1,046,348.5 | 648,299.0 |
| run227 | 4 | 4.6460000 | 4006 | 1,614,931.5 | 1,046,857.0 | 646,968.5 |
| run228 | 6 | 4.2305305 | 101 | 1,615,041.0 | 1,047,796.5 | 648,143.0 |
| run236 | 4 | 4.6915165 | 1012 | 1,512,445.5 | 1,039,072.0 | 662,750.0 |
| run239 | 4 | 4.8785270 | 1795 | 1,471,462.0 | 1,044,391.0 | 670,577.0 |
| run240 | 4 | 4.9890900 | 2590 | 1,431,874.5 | 1,048,767.5 | 655,116.0 |
| run241 | 6 | 4.1409180 | 134 | 1,511,921.5 | 1,038,552.5 | 661,797.5 |
| run247 | 4 | 4.2195765 | 2110 | 1,432,190.0 | 1,048,361.5 | 655,035.5 |
| run248 | 6 | 4.0731295 | 595 | 1,433,481.0 | 1,047,118.5 | 654,774.5 |
| run251 | 4 | 4.7318200 | 2583 | 1,486,451.0 | 1,077,409.0 | 661,881.0 |
| run252 | 4 | 4.4161760 | 2597 | 1,427,015.5 | 1,083,547.0 | 654,824.0 |
| run253 | 4 | 4.5094330 | 2380 | 1,451,033.5 | 1,071,767.0 | 683,706.0 |
| run261 | 4 | 4.3847100 | 1182 | 1,549,992.0 | 1,075,436.0 | 661,600.5 |
| run266 | 4 | 4.3649155 | 386 | 1,486,497.0 | 1,076,515.0 | 701,996.0 |
| run267 | 6 | 4.0526570 | 162 | 1,430,826.0 | 1,047,011.5 | 654,979.0 |

Run214 used two-column FFN output stores, a packed recurrent page
and byte-striped sparse voting. Run216 changed the FFN block size,
the recurrent reduction tree and the sparse score layout. Run217 restored
the original recurrent page. Run223 combined the two-column store with
the original recurrent page and the revised sparse voting. Run227
measured the same graph with L2 reads for the short dependent grids.
Its command layout 22 is a separate pricing domain.

Run236 shares each activated pair across four FFN output columns and
uses the plane layout at the two early recurrent sites. Run239 extends
the output to eight columns. Run240 also carries the low eight bits
of each router score key into gate selection, preserving the full
tie comparison. The corresponding FFN totals show why the solver
prices the integrated group. A global-memory store in a standalone
kernel model cannot measure the live card's page write.

Runs251 to 253 changed recurrent writes and sparse projection placement.
Run251 also decoded output coefficients with a warp lookup. Run261
expanded gate coefficients into signed bytes. Run266 moved part of
the sparse input projection into the vote and selection kernels.
These experiments were slower in aggregate on the live workload.
The fastest capture here, run267, uses the same kernels as run248.
Its tighter schedule takes the maximum service from runs247 and 248,
plus a 1,080 ns allowance per site and the independent sender minima.

Two independent sender reservations come from observed failures.
In run224 all GPU tags were on time at group 12, yet two ranks
missed the source beat. Run225 failed at group 5 after the first
reservation was enlarged. The joint search retains 59,154 ns for
the affected grouped FFN store at group 12 and 43,146 ns for group 5
on image 4 with command layout 21. Both are drawn from run217.
The original single-profile replay retains its historical timing rules.

Run243 met every tag deadline, but rank 2 used 127 incorrect sums
from exchange 12 on the third step. All raw returns were correct at
terminal. Run240 remains available for replay. Search excludes its
advanced release for that program. Run247 removed the 666-cycle
advance at exchange 12. The revised plan adds 3,996 ns of exposed
network time. The six held-out steps in run248 use that release.

Runs252 and 253 also used the affected sender and advance. They remain
available for inspection and cannot train the search. The order of the
training list does not change that exclusion.

Run215 recorded cross-domain drops. Runs222 and 237 missed deadlines.
The stopped runs224 and 225 produced no complete step. Run219 recorded
debug entry timestamps. None of these supply prices.

### Reproduce held-out calendars

Run the following from the repository root. The first command reproduces
the schedule used before the two new sender reservations. The other
commands use the joint search. Each holdout must match all operator
choices, releases, arms, budgets and delivery shapes.

```sh
python -m examples.v100_cc1_n3000_v1.strict_search --training run214 --guard-ns 1410 --observed-edges --holdout run220
python -m examples.v100_cc1_n3000_v1.delivery_search --training run223 --guard-ns 1420 --holdout run228
python -m examples.v100_cc1_n3000_v1.delivery_search --training run236 --guard-ns 1460 --holdout run241
python -m examples.v100_cc1_n3000_v1.delivery_search --training run247 --guard-ns 1460 --holdout run248 --out plan248.json
python -m examples.v100_cc1_n3000_v1.delivery_search --training run247 run248 --guard-ns 1080 --holdout run267 --out plan267.json
python -m examples.v100_cc1_n3000_v1.timeline timetable.html --strict examples/v100_cc1_n3000_v1/strict.csv --default run267
```

### Remaining time to the 2 ms target

**MEASURED** on run267, 4.052657 ms median from epoch to final
tag, with a range of 4.052529 to 4.052765 ms and a minimum
margin of 162 ns. The nearest-rank p99 equals the maximum in
this six-step sample. All 89 exchanges, sums, routes, mutable state and
248,320 logits per step matched the reference.

**DERIVED** from those six steps, the median sum of time from release
to command send was 7,923.5 ns. This lies within each GPU service
measurement. It does not isolate the command processor or the time
until the first GPU instruction. Scheduled broadcasts reserve 836,784 ns,
overlap 319,008 ns and expose 517,776 ns. Even with all unused
allowances removed, the projection groups would need to save another
1,828,962 to 1,919,976 ns at unchanged network and other service costs.

## What changed in the second campaign

The same restored row now uses an ordered sparse key layout, striped
reads of sparse values and a recurrent state layout with a separate
plane for each component. The projection and reduction orders stay
fixed. The solver learns the time from an entire group, including
the output writes and the final rank's completion. A shorter simulated
kernel can still make that group slower.

| MEASURED capture | Training captures | Allowance ns | Steps | Median ms | Minimum margin ns |
| --- | --- | ---: | ---: | ---: | ---: |
| run159 | run154 | 1520 | 4 | 4.6342645 | 611 |
| run180 | run136, run176, run177 | 1670 | 6 | 4.540083 | 786 |
| run185 | run182 | 1610 | 6 | 4.324049 | 538 |
| run190 | run183 | 1290 | 6 | 4.288142 | 284 |

Run180 keeps the original forward command layout. Run185 uses the
experimental childinvalidate layout. It retains the hardware grid
dependency and the child data cache invalidation, and omits the extra
parent L1 memory barrier. The external completions are unchanged.
These comparisons include different armed budgets. They do not isolate
the latency of a single command or establish memory ordering on other
workloads or devices. Captures with a different command layout cannot
supply a measured price.

The text-prefetch layout uses the original group 5 reservation of
43,938 ns on image 4. Run158 starved that source despite on-time GPU
receipts. Runs178 and 179 missed deadlines by 102 and 488 ns. Run187
missed a recurrent deadline by up to 1,462 ns. None supply training
prices. The failures also motivate requiring a previously observed
ordered pair of neighboring programs at each edge. This condition
does not guarantee that the complete sequence has been measured.

From the repository root, reproduce the selected calendars with

```sh
python -m examples.v100_cc1_n3000_v1.strict_search --training run154 --guard-ns 1520 --holdout run159
python -m examples.v100_cc1_n3000_v1.strict_search --training run136 run176 run177 --guard-ns 1670 --observed-edges --holdout run180
python -m examples.v100_cc1_n3000_v1.strict_search --training run182 --guard-ns 1610 --observed-edges --holdout run185
python -m examples.v100_cc1_n3000_v1.strict_search --training run183 --guard-ns 1290 --observed-edges --holdout run190 --out plan190.json
python -m examples.v100_cc1_n3000_v1.timeline timetable.html --strict examples/v100_cc1_n3000_v1/strict.csv --default run190
```

With a holdout, the JSON output includes all 91 budgets, releases and
arm times, the measured interval and one sensitivity calculation per
step. For each step, subtract the exposed broadcast reservation and
all non-projection service from 2 ms. The result is the budget available
for the 40 FFN, 30 recurrent and 10 sparse groups if *all* remaining
allowances vanished. Dispatch is inside service. Per-step sums reconcile
to the last tag, although separately computed medians need not add up.

## Earlier run190 projection budget

**MEASURED** run190 also uses childinvalidate. Its six trials range from
4.288016 to 4.288202 ms. The largest observation is also the nearest-rank
p99 in this small sample. There were no missed deadlines. All recorded
commands, arm times and deadlines match the solver plan trained on run183.

**DERIVED** using run190. At the median, the 91 group maxima add to
3.5741545 ms. The release to send component within those groups is
7.8545 microseconds. Broadcasts reserve 836.784 microseconds and overlap
323.004 microseconds, leaving 513.780 microseconds exposed. Even with
all unused time removed, the projections must collectively save
2.037393 to 2.152975 ms across the six trials to reach the target
at the same network and non-projection cost.

| Projection group | Groups per step | Dense median sum in ns | Tied median sum in ns |
| --- | ---: | ---: | ---: |
| FFN | 40 | 1,668,396 | 1,654,329 |
| Recurrent | 30 | 1,047,695 | 1,036,675 |
| Sparse | 10 | 690,165 | 620,794 |

**MEASURED** runs189 and 191 move three levels of the normalization
tree into the recurrent state writer. Each page reader requires the
corresponding private partials. Codes 10, 11 and 12 bind that pair with
8, 16 and 32 output bytes per warp. In run189 the median change in
group service against the same sites in run183 was +8,167 ns across
nine 8-byte sites and +5,250 ns across nine 16-byte sites. For 28
32-byte sites in run191 the median change was -47 ns. These are
differences of site medians on complete groups. They include all
changes in the program and cannot isolate PCIe latency.

Run193 reads each activated pair once for two FFN output columns.
The median sum of FFN group times was 1,618,809 ns across two steps,
compared with 1,662,459.5 ns in the four-step run183. The new layout
uses a distinct coefficient bank and has its own measured price. Run193
used wider discovery budgets and took 5.0585045 ms end to end at the
median. Full timing and all eight ranks are available for each of
the first 96 recorded steps in 24 campaigns.

## First six captures

| Image 4 capture | Steps | Median ms | Minimum margin ns | Use |
| --- | ---: | ---: | ---: | --- |
| run129 | 2 | 6.080718 | 4320 | Full return before use |
| run131 | 4 | 4.658586 | 874 | Replay only, stale reads in another run |
| run136 | 4 | 4.648708 | 838 | Training, 4.648661 to 4.648740 ms |
| run137 | 2 | 5.670107 | 3798 | Training, alternate kernels with wider windows |
| run139 | 4 | 4.765042 | 243 | Independent replay, 4.764996 to 4.765103 ms |
| run145 | 4 | 5.239033 | 1732 | Mixer lookup, sparse selection and coalesced value reads |

Each exported step passed recorded deadlines, raw payloads, padding,
consumer checks and exact reference comparisons of transmitted bytes,
routes, logits and recurrent state. All rows here use a 1380 MHz clock
and ASU-issued commands. Selected compiled bodies have at most 64 registers,
no local spills and no barrier or fence instructions. The sparse vote
uses a global integer atomic add to count histogram entries and allocate
bucket positions. It never polls for another worker. The earlier
3.796832 ms pipeline result remains a historical observation. That binary
used synchronization instructions and exceeded the current register limit.

**DERIVED** from run136, the fixed broadcast reservations total 836,784 ns.
Earlier consumer releases overlap 323,004 ns, leaving 513,780 ns charged
to the timetable. The median sum of card release to command send is
7,869.5 ns. This is one part of dispatch, already included in the measured
interval. It excludes the GPU's subsequent command processing. Removing
the entire exposed broadcast reservation alone would still leave more
than 4.13 ms in this trace.

## Reproduce the original held-out schedule

Install the optional egglog and OR-Tools dependencies, then run from the
repository root.

```sh
python -m examples.v100_cc1_n3000_v1.strict_search --holdout run139 --out timetable.json
python -m examples.v100_cc1_n3000_v1.timeline timeline.html --strict examples/v100_cc1_n3000_v1/strict.csv --default run136
```

**MODEL** trained on run136 and run137. Egglog represents the measured
ordered trees, vote and gate fusions, selector, loading and post layouts.
CP-SAT chooses a complete observed implementation at each group and
minimizes the final aligned deadline. Prices include both input classes
and all ranks. A 14,500 ns startup floor and 2,500 ns empirical allowance
per group reproduce all 91 choices, releases, arms and budgets of run139.
The resulting 4,767,720 ns deadline includes the terminal allowance. The
median receipt was 2,678.5 ns earlier. This tests schedule reconstruction.
The final receipt follows a fixed release, so close agreement alone cannot
establish a bound on unseen kernel service times. These are bring-up
calendars. No worst-case guarantee or 2 ms result is claimed.

**MEASURED exclusions.** No failed step is priced. Run127 encountered
an exchange refusal and run128 missed group 8. Runs 130 and 132 had
stale consumer reads despite correct final payloads. The extractor
excludes the affected early returns on image 4, including run131,
and caps sparse advances at 400 ticks. The 1,340 ns allowance in run138
missed group 69 by 631 ns. Run143 missed group 79 after a mixer change.
Runs 147 and 148 respectively encountered an exchange refusal and a
group 39 miss. This shows why recombinations need live confirmation
even when every component has a measured price. Paired sends and a
4 KiB appended sum are supported by the schema. Image 4 sends serially
and has no appended sums or savings attributed to them.


## Capture format

Keep the previous pipeline.csv and its training and holdout sets intact.
Use a separate CSV with the same column names followed by four integers.
The original schema remains readable by live.captures.

| Field | Meaning |
| --- | --- |
| image_id | Stable positive identifier of the tested FPGA image. Zero denotes the older schema. |
| paired | One for an outgoing exchange with simultaneous senders and an appended sum, zero for serial or local groups. |
| append_bytes | Bytes of the additional result per receiver. Exactly 4,096 when paired and zero otherwise. |
| variant_id | Stable ID for the physical implementation at this site, including launch choices beyond site_mask. |

Use the same IDs across captures. Changing the physical implementation
requires a new site mask or variant ID. The HTML stores IDs and large
masks as decimal strings. Input classes remain in the tied column. Keep
the same trial numbers, eight measured rank intervals and recorded
release, arm, lead, drain, join and advance fields as in the raw export.

## Timing

Each sender occupies one 17-tick slot per wave. Each tick is 6 ns.
The image and paired flag determine the schedule together. Image 9
with `paired=1` denotes the 76-tick schedule exclusively. Its serial
exchanges retain the ordinary rank order.

| Schedule | Ranks in successive slots | Start ticks within wave | Ticks between waves | Elapsed ticks for 4 / 8 waves |
| --- | --- | --- | ---: | ---: |
| Serial | 0 through 7 individually | 0 through 119 in steps of 17 | 136 | 544 / 1,088 |
| Earlier paired | (0,2), (1,3), (4,6), (5,7) | 0, 17, 64, 81 | 128 | 482 / 994 |
| Image 9 paired, MODEL | (0,1,2,3), (4,5,6,7) | 0, 17 | 76 | 262 / 566 |

Elapsed time ends at the last slot's exclusive end. A single sender
owns 68 or 136 ticks for four or eight waves respectively. Summing all
eight senders would overcount simultaneous slots. The HTML and PDF
use the same per-rank offsets and leave the gaps visible.

Charge the full recorded drain once. It includes delivery of the additional
sum. The append adds no frame to the raw broadcast. Each window reserves
lead, elapsed sender phase, drain and join. Net broadcast time deducts
early arming and the consumer's advance once each. A displayed overlap
refers to aligned schedule budgets. The CSV does not measure packet
arrival times or the duration of the append alone. The account reports
each component's median separately. For exact per-trial arithmetic, call
live.summarize on one row.

### Image 9 projection at unchanged GPU budgets

**MODEL, not built.** The projection uses the restored eight-rank CC1
calendar of run267. It replaces 78 posted broadcasts at sites 11 through
88, retains the lead and join and assumes drains of 985 and 1,193 ticks
for four and eight waves. It leaves the other exchanges unchanged and
gives no GPU saving to the new consumers. The resulting exposed network
time is 835,248 ns, up from 517,776 ns. The scheduled period increases
from 4,054,422 ns to 4,371,894 ns. Losing overlap costs more than the
shorter sender phase saves.

```python
from examples.v100_cc1_n3000_v1 import fold, strict

print(fold.wave9(strict.campaigns()["run267"][0]))
```

This calculation supplies no training prices. For image 9, both searches
require zero advance for each appended sum and full returns at sites 8
and 12. Raw sparse advances retain the 400-tick cap. An appended sum
requires a posted source and a matching reader. Future captures must
supply their own drain and both input classes to price a schedule.
No image 9 timing has been measured in this dataset.

## Measured pricing

The following commands take an identified-image CSV, an existing capture
name and its trial number. Run them from the repository root.

```sh
python -m examples.v100_cc1_n3000_v1.strict "$CSV" --capture "$RUN"
python -m examples.v100_cc1_n3000_v1.timeline timeline.html --strict "$CSV" --default "$RUN"
python examples/v100_cc1_n3000_v1/vertical_pdf.py "$CSV" "$RUN" "$TRIAL" timeline.pdf
```

The PDF requires ReportLab. The interactive HTML is self-contained.

```python
from pathlib import Path
from examples.v100_cc1_n3000_v1 import pipeline, strict

def prices(path, names):
    data = strict.campaigns(Path(path))
    training = {name: data[name] for name in names}
    return strict.price(training), {k: pipeline.account(v) for k, v in training.items()}
```

Each of the 91 returned menus maps a measured (site_mask, variant_id)
pair to the largest rank time in nanoseconds and the capture that supplied
it. Every training capture must cover both dense and tied inputs and pass
its recorded timetable. Prices stay within one image, clock, launch
profile, return layout, framing and release advance vector. One changed
sender can change the next consumer's cost. Unmeasured variants have no
price. A schedule that recombines measured sites remains a model until
replayed end to end on hardware. The earlier fold.screen estimates stay
separate from the measured menus.
