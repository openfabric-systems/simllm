# Measured GPU and broadcast schedules for CC1

Follow the [projection search and live measurements](RESHAPE.md) for the next round.

**5.810533 ms with reduced recording, 5.928885 ms with full recording.**
Each is the median of five live steps with 1,380 MHz V100s. Each step
includes 89 real broadcasts across eight ranks. Every GPU group met its
budget. The 3.8 ms target remains open.

Use [the timing rows](retimed.csv) and [the solver](retime.py) to change
the schedule. The workload and timing boundary are the same as in the
[live report](LIVE.md). Each step starts at a common scheduled epoch and
ends on the last GPU token receipt. Each starts from restored state with
controlled synthetic weights, one row, 16,384 visible positions and 2,048
selected. This measures a greedy step. Sustained checkpoint TPOT remains
unmeasured by this experiment.

## What changed

The new GPU bundle uses a different warp reduction for the up projection,
packed down and router reads, a warp selector with an explicit tie rule
and a balanced binary64 sum for one or two heads. These changes preserve
the rounding of the finite FP16 contributions. The code still launches
620 GPU nodes in 91 groups. The FPGA is the same 166.667 MHz multicast
build as in the live report. The mixer and selector run on the GPUs.

The new `wide` plan keeps 1 KiB frames and 17-cycle sender slots. At
6 ns per cycle, it keeps 840 lead cycles on the first broadcast and
on payloads larger than 4 KiB. The other 48 broadcasts use 704 cycles.
All keep 744 drain cycles and 64 join cycles. Total reservation falls
from 1.280688 to 1.241520 ms. This includes delivery and synchronization
allowances. The 132 µs startup floor stays in the GPU schedule. Changing
the GPU clock alone on the original timetable had little effect on the
last tag. The solver must advance later releases too.

| Capture | GPU clock (MHz) | Bundle | Recording | Steps | Median GPU sum (ms) | Median step (ms) | Smallest margin (ns) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 12 | 1005 | original | full | 6 | 5.607362 | 7.209769 | 288 |
| 14 | 1380 | original | full | 4 | 4.536289 | 7.207840 | 3240 |
| 16 | 1005 | original | reduced | 4 | 5.387547 | 7.209752 | 1423 |
| 18 | 1380 | revised | full | 4 | 4.391531 | 6.292992 | 2542 |
| 19 | 1005 | revised | full | 4 | 5.440974 | 7.188544 | 472 |
| 20 | 1380 | revised | reduced | 4 | 4.246383 | 6.292951 | 3163 |
| 21 | 1380 | revised | full | 5 | 4.393941 | **5.928885** | 460 |
| 22 | 1380 | revised | reduced | 5 | 4.254103 | **5.810533** | 560 |
| 24 | 1005 | revised | full | 5 | 5.429448 | **7.007216** | 901 |

GPU sum is the sum of the maximum rank duration per group, from release
through tag. It includes dispatch and actual kernels. The narrow card
release-to-send portion had a median sum of 5.852 µs on run 22.

### How much was debugging?

Runs 12 and 16 used the same 1,005 MHz timetable. Omitting the diagnostic
stores in 80 fused return kernels reduced the median GPU sum by 0.219816 ms.
On the new 1,380 MHz kernel bundle, runs 18 and 20 had the same releases.
Their median GPU sums differed by 0.145149 ms. These are differences
between campaign medians. They measure the effect of dropping those
stores, including changes in compiled code. The host reads the logs
after the measured interval.

Every step checked all 31,813,888 delivered application bytes against
the transmitters, all extra frame bytes, the 640 rank-level rounded sums,
replicated routes, selected positions, recurrent state checks, the winning
ID and all 248,320 score values byte for byte against a verified replay.
Full mode also compared all consumed bytes against the GPU input snapshots.
Reduced mode retains direct snapshots of 356,608 bytes at the nine other
exchanges. For the 80 fused returns it checks the GPU sums against the
terminal receive buffers. This cannot establish every individual value
loaded in those 80 groups.

### Why the 3.789072 ms proposal did not carry over

The [proposal](TIMETABLE.md) priced parallel FPGA mixing and selection.
It tested the GPU releases with resident data. Matching all 91 groups
of that timetable to run 12 gives the following **DERIVED** comparison
of scheduled budgets in ms. These differences include the change of
operator placement, launches and guards. They do not isolate a kernel.

| Budget | Earlier proposal | Run 12 | Increase |
| --- | ---: | ---: | ---: |
| FFN groups | 0.834798 | 2.748293 | 1.913495 |
| Recurrent projection groups | 0.840716 | 1.764557 | 0.923841 |
| Sparse projection groups | 0.677608 | 1.009084 | 0.331476 |
| All GPU groups, including those above | 2.569778 | 5.930599 | 3.360821 |
| Other scheduled time | 1.219294 | 1.280945 | 0.061651 |
| Whole period | 3.789072 | 7.211544 | 3.422472 |

Even on run 22, median GPU work alone exceeds 3.8 ms. With fixed
communication reservations, eliminating unused GPU budgets leaves
about 2.558 ms for GPU groups. **MODEL, not built.** Scaling all GPU
intervals uniformly, the tightest of the five traces has a break-even
fraction of (3,800,000 − 1,241,520) / 4,275,649, about 59.84% of
the current time before alignment and allowances. The largest groups
are the FFNs and recurrent projections. Their median sums on run 22
were 1.976 and 1.298 ms. Moving work requires repricing the complete
consumer and the new network dependencies.

## Reproduce the measured search

Use Python 3.10 or newer. The report has no solver dependency.

```sh
python -m examples.v100_cc1_n3000_v1.retime
```

For the search, install egglog 14.0.0 and OR-Tools 9.15.6755. Candidate
prices are the maximum observed rank time across the training steps for
each group. Egglog filters the allowed combinations. CP-SAT minimizes
the complete aligned calendar across eligible bundle and network pairs.
The calibration identifies each GPU clock, kernel mask (0 original,
31 revised) and snapshot mode (1 full, 0 reduced). Pass a set of
matching training campaigns to fix the clock or kernel choices.
Mixed prices across implementations are rejected by `live.price`.
The tested pairs below have independent holdout steps. Each training
capture must contain both dense and tied inputs (column `tied` is 0 or
1 respectively). There are 41 steps in total, including the six run 12
steps from the earlier report.

```python
from examples.v100_cc1_n3000_v1 import retime

runs = retime.campaigns()
plans = ["base", "wide"]
train = {name: runs[name] for name in ("run14", "run18")}
print(retime.select(train, plans, guard_ns=1500))
# Run 21. The selected run18 kernel bundle on wide reserves 5930634 ns.
train.update({name: runs[name] for name in ("run16", "run20")})
print(retime.select(train, plans, guard_ns=1800, require_snapshots=False))
# Run 22. The selected run20 kernel bundle on wide reserves 5812350 ns.
period, releases, arms = retime.schedule(runs["run20"], wire="wide", guard_ns=1800)
train = {name: runs[name] for name in ("run12", "run19", "run16")}
print(retime.select(train, plans, guard_ns=1750, commit_guard_ns=3500))
# Run 24. The selected run19 kernel bundle on wide reserves 7010862 ns.
```

Rejected evidence stays outside the optimizer's timing table. Run 13
reported frames dropped from another domain. Run 15 missed a GPU budget
and then stopped in an 8 KiB transfer with a 576-cycle lead. The model
excludes that network option. Run 17 failed before launch because its
first compiled reduction required local stack space. Run 23 missed the
final commit budget once by 168 ns. The optional `commit_guard_ns` sets
a separate minimum allowance for the final group. The calendars are
empirical and provide no hard latency guarantee.

## Solve for the required GPU budgets

**MODEL, not built.** The following inverse calculation keeps run 22's
broadcast plan, 132 µs startup floor, 1.8 µs allowance per GPU group and
the maximum card release-to-send cost within each trial. For the selected
groups, CP-SAT finds the largest common fraction of the remaining work
that can fit strictly below 3.8 ms. It considers all run 20 training
observations. It rounds each group up to a 6 ns tick and uses integer
basis points (0.01%). The per-trial maximum dispatch and the maximum
GPU interval may be on different ranks. This decomposition is a model
assumption. The fixed release-to-send component is only part of dispatch.

| GPU groups scaled together | Share retained after dispatch | Required cut | Model period, not built |
| --- | ---: | ---: | ---: |
| FFN only | Infeasible even at zero | Infeasible | Outside budget |
| FFN and recurrent projection | 38.84% | 61.16% | 3.799842 ms |
| FFN, recurrent and sparse projections | 50.59% | 49.41% | 3.799920 ms |

For example, this produces the last row's 91 budgets, releases and arms.
The template supplies the network reservations. The GPU times used for
pricing come from the training data alone.

```python
from examples.v100_cc1_n3000_v1 import retime

runs = retime.campaigns()
keys = ["ffn_pair", "gdn_project", "sparse_project"]
share, budgets, period, releases, arms = retime.target(
    runs["run20"], runs["run22"][0], keys, guard_ns=1800
)
```

Applying that hypothetical scaling to the five run 22 traces yields a
minimum modeled margin of 1,173 ns. These numbers are design targets.
The measured GPU kernels cannot execute this calendar. When a change
moves work between groups or changes a broadcast, model the new
dependencies before using the solver again.
