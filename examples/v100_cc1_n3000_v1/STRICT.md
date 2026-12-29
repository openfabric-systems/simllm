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

## How far the current graph is from 2 ms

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
the 96 recorded steps in 24 campaigns.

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
| paired | One if this outgoing exchange sends ranks in pairs, zero for serial or local groups. |
| append_bytes | Bytes of the additional result per receiver. Exactly 4,096 when paired and zero otherwise. |
| variant_id | Stable ID for the physical implementation at this site, including launch choices beyond site_mask. |

Use the same IDs across captures. Changing the physical implementation
requires a new site mask or variant ID. The HTML stores IDs and large
masks as decimal strings. Input classes remain in the tied column. Keep
the same trial numbers, eight measured rank intervals and recorded
release, arm, lead, drain, join and advance fields as in the raw export.

## Timing

A serial wave assigns 17 ticks to each rank in order. A paired wave sends
ranks (0,2), (1,3), (4,6) and (5,7) at ticks 0, 17, 64 and 81. Waves
start 128 ticks apart. Each tick is 6 ns. For four or eight paired waves
the elapsed sender phase is 482 or 994 ticks, including gaps. A single
sender owns 68 or 136 ticks respectively. Summing all eight senders
would double-count simultaneous slots. The HTML and PDF use the same
per-rank offsets and leave the gaps visible.

Charge the full recorded drain once. It includes delivery of the additional
sum. The append adds no frame to the raw broadcast. Each window reserves
lead, elapsed sender phase, drain and join. Net broadcast time deducts
early arming and the consumer's advance once each. A displayed overlap
refers to aligned schedule budgets. The CSV does not measure packet
arrival times or the duration of the append alone. The account reports
each component's median separately. For exact per-trial arithmetic, call
live.summarize on one row.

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
