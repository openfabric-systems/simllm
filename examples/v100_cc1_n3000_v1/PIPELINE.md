# The live eight-rank CC1 pipeline

**MEASURED.** On the previously fitted 6 ns image, run 126 took
**3.796832 ms** at the median of eight restored steps. The range was
3.796762 to 3.796979 ms. Every group met its deadline, with a minimum
margin of 137 ns. Compared with [run 62](GRAPH.md), the median fell by
1.093553 ms (22.36%). This measurement required no new logic on the card.

The request is one synthetic Qwen4-35B-A3B-shaped greedy decode row
through 40 layers, with 16,384 visible positions and 2,048 selected.
Each of two servers has four V100s and four N3000s. Each GPU ran at
1,380 MHz. The interval starts at the programmed card epoch and ends
with the last of eight GPU token receipts. Sustained TPOT on a trained
checkpoint, host response latency and worst-case guarantees remain open.

## From the solved time to the last receipt

The model includes the final allowance. Each measured column is the median
of its own quantity. GPU time sums the slowest rank in each group, which
may be a different rank at the next group. Net wire time is the programmed
reservation less the part overlapped by early GPU release. The remaining
time includes unused GPU allowances and clock alignment.

| Run | Priced from | Steps | Model ms | Measured ms | GPU ms | Net wire ms | Min margin ns |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 85 | 67,75 | 3 | 4.340982 | 4.339613 | 3.617015 | 0.547992 | 626 |
| 100 | 84 | 3 | 4.138572 | 4.137252 | 3.415550 | 0.534096 | 372 |
| 101 | 94 | 3 | 3.996630 | 3.995272 | 3.287344 | 0.536184 | 562 |
| 108 | 102 | 3 | 3.926058 | 3.924857 | 3.259410 | 0.513840 | 18 |
| 112 | 107 | 3 | 3.871848 | 3.870216 | 3.159828 | 0.518460 | 252 |
| 121 | 113 | 3 | 3.799266 | 3.797882 | 3.141785 | 0.504576 | 214 |
| 122 | 117 | 3 | 3.798054 | 3.797037 | 3.143061 | 0.504684 | 390 |
| 123 | 113 | 5 | 3.799266 | 3.797837 | 3.144498 | 0.504576 | 188 |
| 124 | 117 | 5 | 3.798054 | 3.796863 | 3.142781 | 0.504684 | 502 |
| 126 | 117,122 | 8 | 3.798882 | 3.796832 | 3.131977 | 0.504684 | 137 |

Runs 123 and 124 repeat the unchanged plans of 121 and 122. On the
same timetable as 122 and 124, a subsequent four-step run (125) missed
one FFN deadline at group 72 by 8 ns. The entire run is excluded. Run 126
uses prices from 117 and 122. Its guards account for that miss. A measured
pass means all steps in that campaign passed. It cannot certify another
run with the same settings.

In run 126 the 89 exchanges reserve 836.784 µs. Their lead times sum to
84.912 µs, sender slots to 400.656 µs, and drains and joins to 351.216 µs.
The consumer advances overlap 332.100 µs of that total, leaving 504.684 µs
on the schedule. For 70 FFN and recurrent posts the next release advances
666 ticks, starting 60 ns before the last sender slot ends. The other
18 noninitial broadcasts advance 485 ticks. The initial lookup has no
advance. The raw data must already be visible when the consumer actually
loads it.

The median sum of GPU intervals was 3.131977 ms, including 1.349133 ms
of FFN, 0.930572 ms of recurrent and 0.667261 ms of sparse groups. The
card's release-to-send intervals totaled 7.449 µs at the median and
are already included. They measure one part of dispatch. GPU work from
receipt through the tag still includes command processing and launches.
The observed group prices differed from training by a median absolute
323 ns. The largest positive difference was 933 ns before allowances.

To see overlap on a single trace, select run 126, trial 4 in the
vertical timetable. At 3.796824 ms this is one of the two trials nearest
the median. Each GPU lane spans 81.25% to 81.83% of the step. The
exchange reserves 22.04% gross and 13.29% after overlap. A rank has 491
sender slots, 102 ns each, about 1.32% of the step. GPU bars measure
release-to-tag intervals and the exchange shows reservations. Neither
establishes SM occupancy, physical link load or logic activity.

## What changed since run 62

The [earlier search](GRAPH.md) waited for each physical reservation to
end before releasing the next GPU group. The new table can start a
consumer during the final sender slot or the previous drain. The card still owns every release
and the programmed senders retain their slots. There are no CPU launches
between the common epoch and the final GPU receipt. Early release relies
on the delay between receiving a launch and using a particular word.
Visibility is an empirical constraint here. No polling kernel enforces it.

* The FFN gate computes both projections from the same packed digits.
  The down projection writes the outgoing page as its output tiles finish.
* Smaller recurrent output tiles produce the page directly. Sparse output
  has its own direct writer. This removes ten separate copy launches.
* The mixer stores the 17 possible synthetic weight codes in five bits.
  The decoder reconstructs their exact values and preserves the order of
  FP32 operations. This requires that weight alphabet. From run 122 onward,
  except in the repeat of 121, one lane shares widened activations between
  two heads in the upper projection.
* Command layout 9 puts the group arguments in one compact bank. The
  last producer hints the next group's command packet into L2. Its
  cost is already in the producer interval. There is no extra launch.

The two input cases use a dense cache and a cache with ties. Each step
starts with restored data. The model includes all 91 GPU groups, 89 live
exchanges and the last token selection, excluding setup, clock alignment,
recording, state restoration and host readback. Each source sends one
1 KiB frame per wave, including padding. There are eight senders and
eight destinations including each local copy. The 80 posted projections
send 491,520 bytes per rank per step. The other nine groups with a
broadcast use reads.

## Reproduce and change the schedule

[The calibration table](pipeline.csv) contains 108 complete steps from 44
accepted campaigns. The [solver entry point](pipeline.py) replays the ten
plans and repeats above. Durations are integer ns except fields explicitly
expressed in card cycles.

The HTML generator requires only Python 3.10 or later. The solver and
printable version use optional dependencies. Run from the repository root.

```sh
python -m pip install egglog==14.0.0 ortools==9.15.6755 reportlab
python -m examples.v100_cc1_n3000_v1.pipeline
python -m examples.v100_cc1_n3000_v1.timeline timetable.html --pipeline --default run126
python examples/v100_cc1_n3000_v1/vertical_pdf.py examples/v100_cc1_n3000_v1/pipeline.csv run126 4 timetable.pdf
```

```python
from examples.v100_cc1_n3000_v1 import pipeline

data = pipeline.campaigns()
plan, measured = pipeline.replay(data, "run126")
print(plan["period_ns"], measured)
print(pipeline.account(data["run126"]))
source = data[plan["training"][0]][0]
print(pipeline.calendar(source, plan)[12])
# MODEL, not built. Compare the measured command layouts at their
# recorded release advances with the same guard policy for every layout.
other = pipeline.best(
    {k: data[k] for k in ("run84", "run94", "run96", "run102", "run107", "run117")},
    guard_ns=1500, startup_ns=14500, sparse_guard_ns=3100,
    site_guards={5:4300, 11:2500},
)
print(other["training"], other["period_ns"])
```


To find the largest uniform additional allowance over measured group
prices for a selected profile, use the following. It keeps the selected
kernels and applies the larger of the uniform value and any site floor.
These are **MODEL, not built** schedules.

```python
balanced = pipeline.balance(
    {"run126": data["run126"]}, startup_ns=14500,
    site_floors={5:4300, 11:2500}, sparse_guard_ns=2200,
)
print(balanced["guard_ns"], balanced["period_ns"])
```

Each price is the largest rank time over all trials in the chosen
training captures for the same group and implementation. The two cache
cases share one plan. Egglog restricts the search to compatible layouts
and CP-SAT selects the source and complete group implementation. The
solver charges every reservation once, deducts the scheduled overlap
once, aligns releases to 6 ns and maintains the 64-cycle distance from
physical retirement to the next arm. The 91 guards in the solution are
total allowances, including any site overrides. Guard values here are
empirical. They do not establish worst-case timing bounds.

Use `pipeline.search` for an observed advance profile. Use
`pipeline.retime_pages` to run a second solve with different lead times
after FFN and recurrent direct writes. Use `pipeline.explore` with an
explicit vector to change all 91 positions independently. The latter two
can pool training observations across release advances. They cannot pool
different clocks, recording modes or command layouts. A new combination
can change cache behavior or consume a late word. It remains a model until
the full graph passes on the cards. The most useful next experiment is to
increase the smallest margins while keeping the same output and period.

## What a failed run teaches the search

Failed campaigns are excluded from the calibration table. Run 77
had a wrong consumer sum at 256 positions despite a matching winner
and correct final raw delivery. The GPU had started too early at an
8 KiB return. Runs 87 and 106 interrupted the initial recurrent page
transfer. Later schedules keep the first recurrent allowance separate
and do not arm producers early. Runs 82, 91, 103, 114, 115, 116 and
120 missed at least one GPU budget. In particular, run 115 finished all three
steps under 3.8 ms but had three late groups. Diagnostics guide the
allowances, including those in `SITE_GUARDS`. They never supply a faster
price. Instrumented runs 65 and 105 are excluded too.

The post-terminal comparison checks 31,813,888 received bytes per step,
all 640 reduction results, 248,320 logits and 66,060,288 bytes of mutable
state and history. It also checks replica routes, selected positions,
recurrence and the winner. Reduced recording retains direct consumer
snapshots for 356,608 bytes. For the 80 projection returns it compares
the actual reduction outputs and the received bytes. It cannot reconstruct
each original load from the GPU.

## A separate hardware option

`fold.screen(data["run112"][0], plan112, credit_ns=1500, data=data)`
in [fold.py](fold.py) prices a proposed receive reduction. Get `plan112`
from `pipeline.replay(data, "run112")[0]`. The hypothesis replaces two
GPU launches with one, pairing senders on separate lanes and appending
a rounded sum after every full raw return. At 78 sites the model charges
123 extra 6 ns drain cycles per site and a net 21.060 µs increase in wire
time after pairing. It assumes 1.500 µs saved on each consumer. The result
for run 112 is 3.775908 ms, **MODEL, not built**. With zero credit the
solver retains raw delivery. No FPGA reduction credit enters any measured
row in this report.
