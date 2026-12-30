# Eight-rank CC1 inference on V100 and N3000

The [image-specific timetable](STRICT.md) contains 478 measured restored
steps and egglog and CP-SAT replays on separate captures. The fastest
eligible campaign, run499, measured **3.7981545 ms** at the median across
six restored synthetic single-row steps with 89 live exchanges each. This is the interval
from the common card epoch to the last token receipt. The 2 ms target
remains open.

The historical [pipelined timetable](PIPELINE.md) measured **3.796832 ms** at the
median of eight restored synthetic steps with 89 live exchanges. The
minimum group margin was 137 ns. The model includes early releases,
physical reservations and a vertical eight-rank timeline.

The [per-layer GPU and FPGA timetable](GRAPH.md) reached a **4.890385 ms** median
over five live synthetic CC1 steps. It includes the updated
egglog and CP-SAT model, a firmware feasibility study and vertical resource
timelines for all eight ranks.

The [restructured CC1 timetable](RESHAPE.md) reached a **5.097039 ms**
median over six live synthetic steps with reduced recording. It prices
three projection families and the fitted eight-rank broadcast calendar.
Use [reshape.py](reshape.py) to rerun egglog and CP-SAT on these measurements.

The [previous GPU and broadcast timetable](RETIMED.md) reached **5.810533 ms**
at the median over five synthetic CC1 steps with reduced recording.
It includes eight-rank transfers and a replayable egglog and CP-SAT search.

For measured connected steps with GPU mixing and actual eight-rank transfers,
see the [live CC1 timetable](LIVE.md).

For the earlier GPU measurements and graph search, see the
[adaptive selector and 91-group timetable](TIMETABLE.md).

For the 512-lane timetable, see the [matched 258-entry GPU experiments](MATCHED.md)
and [V100 and N3000 component measurements](STAGING.md).

The largest opportunity that stays inside the preliminary memory budget
is a change to the weight layout. For a first firmware experiment,
**offload just the router**. The router uses fewer resources, avoids the
packed weight decoder and leaves 145 M20K blocks for other logic below
the 75% engineering target. Even this requires new RTL.

This example extends the [calibrated dispatch model](../v100_cc1_tpot_v1/RESULTS.md)
to eight ranks. One greedy Qwen4-35B-A3B decode row sees 16,384 positions
and selects 2,048. Each of the 40 layers contains a recurrent or sparse
attention block (30 and 10 respectively) and a feed-forward network
(FFN). Each GPU handles two attention heads and 64 channels of every
active expert. There are eight routed experts and one shared expert.
The output has 248,320 scores.

## Compare designs

**MODEL, not built.** Periods in ms per token. Only the FFN slots were
replayed on eight real devices. Firmware fit, thermal limits, timing
closure and full-token latency remain unverified. The archive columns
use the paired-head CC1 study supplied with the N3000 design, derived
from SimLLM at 5b12dd13. All totals in [results.json](results.json)
are in ns.

| Case | Mixer and routing | Original | FFN update only | With shared packet issue | With wider FFN slot |
| --- | --- | ---: | ---: | ---: | ---: |
| gpu | both on GPU | 5.344336 | 5.349456 | 5.365632 | 5.462912 |
| route | router on FPGA, 256 lanes at 200 MHz | 5.119056 | 5.124176 | 5.142272 | 5.239552 |
| packed | both on FPGA, packed Q4, 256 lanes at 200 MHz | n/a | 4.987072 | 5.005168 | 5.102448 |
| low_dec | both on FPGA, 512 lanes at 200 MHz | 4.490224 | 4.495344 | 4.513440 | 4.610720 |
| lean | both on FPGA, 1,024 lanes at 250 MHz | 4.131056 | 4.136176 | 4.154272 | 4.251552 |

The default calendar models one 6 ns issue port in front of four 25 Gb/s
planes. A cell reserves at least one header cycle plus its 64-byte beats.
A 66-byte low-vector packet occupies two beats. Each plane reserves 128 ns
per 256-byte payload. The four planes share issue capacity. The original
model allowed four unpadded simultaneous sends. The updated model still
assumes a nonblocking fabric, 1,030 ns propagation, 6 GB/s PCIe service,
256 ns per handoff, and a 64 ns reduction tail. It omits additional drain
time, switch contention, clock skew, visibility guards and backpressure.
Use the shared-port result as an optimistic scenario. The wider column
also substitutes a 26.640 µs FFN slot. None of these schedules reaches
2.8 ms.

## Run the optimizer

From the SimLLM repository root, use Python 3.10 or newer.

```sh
python -m examples.v100_cc1_n3000_v1.run --out build/eight
python -m examples.v100_cc1_n3000_v1.run --out build/eight-original --archive
python -m examples.v100_cc1_n3000_v1.run --out build/eight-wide --ffn-ns 26625
python -m examples.v100_cc1_n3000_v1.run --out build/packed --case packed --ddr-gbps 12
python -m examples.v100_cc1_n3000_v1.run --out build/proposal --case route --graph examples/v100_cc1_n3000_v1/graph.json
python -m examples.v100_cc1_n3000_v1.summary
python -m pytest -q tests/test_cc1_n3000_fabric.py tests/test_cc1_n3000_model.py
```

The run writes JSON totals and CSV files for every event and every weight
load. Absolute offsets are relative to the beginning of a token. CSV times
use 16 ns ticks. The event end includes release and work. A nonzero
`parallel_normalize` runs during the PLE gather, and the longer branch
sets the end. The measured FFN pair occupies one event with two entries.
The release column includes its internal launch. The single-bank load
calendar lists payload per physical DDR bank, retirement and the first
consumer. Each run recalculates placement, including weight stalls.

**Changing the graph.** Edit a copy of [graph.json](graph.json).
The example replaces the two GDN input projections and the FFN pair with
hypothetical kernels taking 9,500 and 18,000 ns of work. The modeled
routing-only period becomes 4.906272 ms. These are invented prices for
an example, not measurements. In each of `gdn`, `sparse` and `ffn`, list
the kernels in dependency order. Repeating a name repeats the work.
`overrides` maps names to positive integer body times in ns, excluding
launches. Existing names come from [gpu.json](gpu.json), with the
replicated router priced by the earlier calibrated dense profile.
Replacing the FFN fragment supersedes the pair calibration. Keep
the same producer and consumer shapes at the return cuts. A design that
streams outputs before kernel completion needs new dependency edges.

The dynamic program enumerates the GPU and FPGA placement of each
mixer and router after each of 80 sublayers. It tracks the residual
owner and whether the next GPU entry is local. Moving state costs
16,392 bytes. The first two returns retain GPU mixing for the PLE
dependency. Each return compares a direct exchange with scatter,
sum and multicast. The remaining GPU kernels use the archived winning
sequences unless explicitly replaced. SimLLM's selective-stage queue
replays the chosen path and checks the period and overlap. This is an
optimum within that menu. A resource violation is reported separately
so the user can still inspect an infeasible schedule.

## What the eight cards measured

**MEASURED, synthetic FFN fixtures.** Eight V100s at 1,005 MHz SM and
877 MHz HBM each had a paired FPGA. The FPGA dispatched pre-recorded
`ea64` (288 blocks of 512 threads) and `plus288c8` (64 blocks of 128
threads) from the supplied SM70 PTX, assembled with CUDA 12.9. There
was no CPU launch inside an arm. Each sample runs from a card's
scheduled release through its final receipt. Trials align by host barrier
before arming. Maxima compare local durations, without assuming a shared
GPU clock. First and last readbacks matched all 589,824 FP32 partials
and 2,048 FP16 outputs byte for byte on every rank and layer.

With one weight allocation and 500 trials after 25 warmups, median
slowest-rank service was 22.201 µs after a 64 MiB cache sweep and
22.638 µs after a preceding execution. The controls exclude sweep or
warmup time. The calendar replay instead gave each of 40 layers its
own weight allocation with identical contents. Four warmups and 100
retained trials per calendar used the actual relative FFN releases
rounded up to 6 ns. Other operators, peer traffic and FPGA arithmetic
were absent. The FFN outputs went to device memory. A late tag means
the receipt arrived after the modeled upload start. It does not establish
that a real consumer saw stale data.

**DERIVED.** Take the maximum of eight durations at each layer, sum 40
maxima per trial, then take the median. The original low_dec timetable
gave 968.0105 µs. Dividing by 40 and rounding up to 16 ns gives **24.208 µs**
including dispatch and receipt. The original slot was 24.080 µs
(15.584 + 3.696 + 2.864 + 1.936). Remove the two nominal launch charges
once when deriving work and apply the chosen dispatch policy once.
The receipt remains in the measured term. Adjusting launch prices is a
sensitivity calculation. The GPU-router variant changes the incoming
edge to a local launch. The 40-slot prediction of 968.320 µs differs
from the original lean replay median of 968.4255 µs by 0.011%.
This compares timetables on the same cards and kernels.

| MEASURED late receipts, any rank out of 4,000 layer slots | Original 24.080 µs | Updated 24.208 µs | Wider 26.640 µs |
| --- | ---: | ---: | ---: |
| low_dec | 2,318 | 1,899 | 0 |
| lean | 2,310 | 1,883 | 0 |
| route | n/a | 1,883 | 1 |

The larger trial uses the largest low_dec training observation rounded
up to 16 ns. A routing-only observation reached 26.823 µs. **No tested
value establishes a hard deadline.** The [measurements](measurements.json)
separate the original, updated and wider replays as slots, revised and
stress, with single-allocation controls under ffn. The empty subtraction
in the controls is diagnostic only. Pair quantiles are not token quantiles.
All remaining GPU body times are prior simulated inputs, including the
earlier 850 MHz memory assumption. The broad model is only partly calibrated.

## FPGA and memory assumptions

**DERIVED partial counts.** The reference is a fitted Arria 10 GT 1150
transport shell with 270,371 ALMs, 1,553 M20Ks and 148 DSPs needed per
the fitter. The network is already present. No separate network proxy
is added. The estimate for DDR4A and B plus bridges adds 3,400 ALMs
and 80 M20Ks once. A distinct vendor design with width adapters and
crossings used about 3,958 ALMs and 66 M20Ks for a comparable subset.
Neither is an incremental fit of these accelerators. Use
`fabric.capacity` to vary the shell, EMIF and other costs. The application
also needs six interface PLLs and board-specific clock and pin planning.

| Case | M20K total | DSP total | M20K left below 75% | DSP left below 75% | Generic codec LUT6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpu | 1,553 | 148 | 481 | 990 | 0 |
| route | 1,889 | 404 | 145 | 734 | 0 |
| packed | 2,009 | 532 | 25 | 606 | 44,800 |
| low_dec | 2,401 | 788 | −367 | 350 | 32,384 |
| lean | 2,401 | 1,300 | −367 | −162 | 45,696 |

The 75% target is an engineering screen. The device has 427,200 ALMs,
2,713 M20Ks and 1,518 DSPs. The reference shell had negative setup
slack on a retained route. Board operation does not establish timing
closure. With the two added interfaces, at most 46,628 more ALMs fit
the target using the fitter's needed count. Actual packing, codec ALMs,
steering, reduction trees, nonlinear units, clock crossings, PLLs,
power and timing must be resolved in an integrated fit. Generic LUT6
counts cannot be subtracted as ALMs.

**DDR4A and B hold the weights.** Four 256-bit ports at a modeled
266 MHz give 34.048 GB/s raw. The default assumes 24 GB/s delivered
in aggregate with balanced striping. A 128-weight input per cycle
caps compressed loads at 14.4 GB/s at 200 MHz and 18 GB/s at 250 MHz.
The default two mixer calendars require peaks of 12.69 and 12.68 GB/s
including the refill deadline after reserving 16 setup cycles. The
router-only peak is 2.34 GB/s. A mixer reads 327,680 bytes and a router
135,168 bytes. For 78 mixers and 40 routers this totals 30,965,760
bytes per rank per token. Two external memory banks feed one local
weight buffer. A new load starts at the beginning of the current
sublayer, after the previous buffer retires.

**Packed option, unbuilt.** A 524,288-weight main image expanded to
20 bits consumes 512 M20Ks. Keeping the Q4 blocks and their scales
packed instead requires 4,096 writes of 576 bits. Eight groups of
fifteen 512 × 40 memories hold them in 120 M20Ks. The read side must
supply two groups per cycle for 256 lanes and perform the exact
conversion on every lane. The example assumes nine additional cycles
per projection and full throughput after filling the pipeline. It
counts 149 + 26 generic LUT6 per lane from the supplied codec study.
The 128-block auxiliary store and 128-block operand reservation remain.
This design needs a new read path. The supplied single bank of
20-bit weights cannot implement it by changing a parameter.

To vary assumptions use `--ddr-gbps`, `--pcie-gbps`, `--flight-ns`,
`--mhz`, `--issue-gap`, `--conversion-stages`, `--ordered-ns` and
`--local-ns`. A two-cycle issue gap models additional per-cell spacing.
The example does not program hardware or certify a firmware image.

## Replay the observed layer variation

Use `--ffn-by-layer` with the original weight layout. This option selects
the 40 medians of the maximum rank duration at each position in the
original low_dec replay. It can also be supplied through the Python API
as `Config(ffn_ns=tuple_of_40_integer_ns)`. The prices include both native
launches. Layer one is the first element. Change the allocation, number
of channels, or FFN graph and these measurements may cease to apply.

**DERIVED, exploratory.** The heatmap of receipts showed that the same
layer positions were often slow across trials. On the original lean
schedule, the mean absolute difference from its 40 observed layer medians
fell from 255.29 ns with one 24.208 µs price to 76.44 ns with the rounded
per-layer prices. Across seven other calendars excluding the fit, the
corresponding differences were 264.02 and 62.40 ns. The comparison is
retrospective. All calendars share identical fixture contents and
allocation order. The [layer observations](layer_medians_ns.json) give
the medians of 100 trial maxima in ns. Their sum differs from the median
of trial sums. Keep the latter as the default for total period estimates.
