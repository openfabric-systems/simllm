# Live CC1 after restructuring the three projection families

The [per-layer GPU and FPGA timetable](GRAPH.md) reached a **4.890385 ms** median
over five live synthetic CC1 steps. It includes the updated
egglog and CP-SAT model, a firmware feasibility study and vertical resource
timelines for all eight ranks.

**MEASURED. The fastest median was 5.097039 ms, 1.297039 ms above the
3.8 ms goal.** Six greedy steps with reduced recording took 5.096968
to 5.097140 ms. Against the [previous reduced run](RETIMED.md) at
5.810533 ms, the median fell by 0.713494 ms (12.28%). The narrowest
GPU margin was just 77 ns. The 1.8 µs allowance in run 42 gave 856 ns
of minimum observed margin. Neither allowance is a hard bound.

This is a restored synthetic Qwen4-35B-A3B-shaped CC1 step with one
row, 40 layers, 16,384 visible positions and 2,048 selected. The
interval starts at a common card epoch and ends on the last of eight
GPU token receipts. It includes 91 GPU groups and 89 live broadcasts
across two four-rank servers. No host launches work inside the interval.
Setup, recording the graph, restoring the input and reading back the
logs are outside it. Sustained TPOT with trained weights is unverified.

## What the solver chose

Each row uses held-out steps at 1,380 MHz. The model column gives the
programmed end, including the final allowance. Step time is the median
of measured final receipts. The last column covers all ranks and groups.

| Run | Recording | Mask | Wire | Choices | Guard (µs) | Steps | Model (ms) | Measured step (ms) | Min slack (ns) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 35 | Reduced | 447 | wide | 52 | 1.8 | 4 | 5.288868 | 5.286635 | 165 |
| 39 | Reduced | 255 | compact | 159 | 1.8 | 5 | 5.158080 | 5.156236 | 90 |
| 42 | Reduced | 164287 | compact | 342 | 1.8 | 6 | 5.152518 | 5.150432 | 856 |
| 43 | Reduced | 164287 | compact | 342 | 1.2 | 6 | 5.098518 | **5.097039** | 77 |
| 45 | Full | 164287 | compact | 3 | 1.8 | 4 | 5.419332 | 5.417503 | 748 |

The final reduced search compared 114 connected GPU programs with
three calendars each. The full-recording run compared only the three
calendars for the selected GPU program. We chose the smaller allowance
after observing run 42. The prices in both runs come from the same
earlier training campaigns. Run 43 tested the new allowance on fresh
steps. Final receipts depend strongly on releases, so close agreement
with the programmed end alone says little about the group estimates.
In run 43 the median absolute error before allowances was 356 ns over
546 groups. The worst overrun was 1,123 ns.

The FPGA remains the [fitted 166.667 MHz development build](LIVE.md).
All changes use its existing raw multicast and dispatch operations.
The GPUs retain the mixer, selection and reduction work. The winning
graph has 610 GPU nodes per rank, down from 620. Its FFN combines
stable top-eight selection with the gate and warp projection. Its
recurrence has three ordered stages covering the history convolution,
state update and readout. The sparse path kept its original QKV,
selector, tile and output sequence. Its shared mixer and return changed.
The measured alternatives included warp QKV, a coarse selection pass,
split tiles and a combined softmax and output.

### Costs inside the step

**MEASURED, ms.** Each entry sums the maximum rank duration of each
group in a step and takes the median over steps. Groups include return
handling, dispatch and connected kernels. Medians need not add.

| Groups | Count | Previous run 22 | Run 43 |
| --- | ---: | ---: | ---: |
| FFN | 40 | 1.975662 | 1.649816 |
| Recurrent | 30 | 1.298085 | 1.105420 |
| Sparse | 10 | 0.779237 | 0.711858 |
| All GPU groups | 91 | 4.254103 | 3.664297 |

The narrow card release-to-send component totals 5.860 µs at the
median in run 43. It is already inside the GPU intervals. This counter
does not isolate the full GPU launch cost. Broadcast reservations take
1.159536 ms per step. Remaining scheduled time including startup,
alignment and unused budgets was 0.273185 ms at the median.

The compact calendar retains 1 KiB frames, 17 ticks per sender slot
and a 132 µs first-group floor. Each tick is 6 ns. The lead, drain and
join are (840, 744, 64) on the first broadcast, (640, 688, 36) on 48
other broadcasts of at most 4 KiB and (760, 688, 36) on 40 larger
broadcasts. This saves 81.984 µs against wide. These are reservations
for the complete exchange, including waiting for the destination.

Runs 41 and 44 used identical releases and the same kernel mask. Their
median sums over GPU groups were 3.672074 and 3.947939 ms respectively.
Full recording added 0.275865 ms in that comparison, including changes
to generated code. The 3.8 ms shortfall persists with reduced recording.

## Reproduce the search

The [timing table](reshape.csv) records 59 complete steps in runs 26
through 45. The earlier run 25 had cross-domain drops and is excluded.
Dense and tied inputs each have a control step in run 29. Every accepted
step reproduced all 248,320 scores, the winning ID (220042), selected
positions, routes and 66,060,288 bytes of mutable state and history.
Checks include the 31,813,888 delivered bytes, frame padding and 640
rank-level rounded sums. Full recording captures direct GPU input
snapshots for every return. Reduced recording captures 356,608 bytes on
nine exchanges and checks the sums against terminal receive data for the
other 80. Individual loads at those 80 returns are unobserved.

Use the repository root with Python 3.10 or newer. Reading the CSV through
`retime.campaigns(reshape.DATA)` needs only the standard library.
For [egglog rewrites](projection_rules.py) and the [CP-SAT search](reshape.py)
use the following commands.

```sh
python -m pip install egglog==14.0.0 ortools==9.15.6755
python -m examples.v100_cc1_n3000_v1.reshape
```

The program rewrites each path between fixed broadcast boundaries.
Equivalence uses declared arithmetic and state contracts for these
inputs. The rules do not prove equivalence on a new checkpoint. The
price of each legal family at a site is the maximum over matching
training steps and ranks. Costs stay separate across clocks, recording
modes and shared mixer variants. Each selected price names a source
capture. CP-SAT minimizes the aligned period over eligible tuples with
a 31-frame limit per transfer, the mapped memory limits and a 16 ms
schedule limit. It gives no timing credit for absent hardware or an
unmeasured family. A new combination still needs a connected holdout.
`EXPERIMENTS` freezes training membership, wire choices and allowances.

The mask sums the following values. Bits 1 through 16 comprise the
previous bundle (31). The optimizer requires the full bundle.

| Value | Implementation |
| ---: | --- |
| 32 | Store only the high byte of eligible FP16 mixer weights |
| 64 | Combine collection and normalization |
| 128 | Fuse selection and the FFN gate |
| 256 | Three recurrent stages |
| 512 | Warp sparse QKV projection |
| 1024 | Separate warp FFN gate |
| 2048 | Paired FFN down projection |
| 4096 | Combined sparse softmax and output |
| 8192 | Scaled FFN digit decode |
| 16384 | Separate key and value tiles |
| 32768 | Recurrent half2 digit decode |
| 65536 | Coarse bins before exact position selection |
| 131072 | Parallel partial sums followed by RMS normalization |

**Input restrictions matter.** Bit 32 is lossless only when the low
weight bytes are zero. Bit 32768 uses scales of the form m/512 with
integer m from 1 to 8. Both hold for these synthetic banks. Disable
the respective rewrite when its contract does not hold. The next
example reproduces the measured selection, then searches with both
specializations disabled. The remaining measured training menu for that
case has only mask 31. Its compact calendar is a MODEL, not built.

```python
from examples.v100_cc1_n3000_v1 import reshape, retime

runs = retime.campaigns(reshape.DATA)
choice, observed = reshape.replay(runs, "run43")
print(choice["choice"], choice["period_ns"], observed)
training = {f"run{i}": runs[f"run{i}"] for i in reshape.FINAL}
alternative = reshape.search(
    training, guard_ns=1200, wires=list(retime.WIRE),
    allow_byte_weights=False, small_scales=False,
)
print(alternative["choice"], alternative["period_ns"])
```

## What would fit under 3.8 ms?

**MODEL, not built.** Take the fastest observed implementation for each
site independently, including incompatible combinations. Drop startup,
alignment, allowances, lead, drain and join. Even adding just the
0.400656 ms of active sender slots gives about 3.99 ms. This is a
diagnostic on this sample set with serial dependencies. It places no
limit on a graph with different work, overlap or communication.

The inverse solver can instead hold the actual compact wire, dispatch
and 1.2 µs allowance fixed. Using the three run 41 steps for this exact
binary, it allows 63.03% of the remaining duration in the three projection
families, a **36.97% reduction**. The result is 3.799758 ms. The six
run 43 steps scaled by that same hypothetical factor have a smallest
margin of 245 ns. With a 1.8 µs allowance the solver allows 61.49%.
These are design requirements. No such kernel has been measured.

```python
print(reshape.optimistic_envelope(runs))
for guard in (1200, 1800):
    fraction, budgets, period, starts, arms = retime.target(
        runs["run41"], runs["run43"][0], list(reshape.BITS), guard_ns=guard,
    )
    print(fraction, period)  # basis points retained, period in ns
```

The inverse example uses one complete binary for its per-rank dispatch
and duration pairs. The forward search uses matching sites across
multiple binaries. Keep the full search separate from this sensitivity
calculation. Reprice both producer and consumer if a rewrite changes
which values cross a broadcast or when they are available.
