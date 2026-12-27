# Using measured V100 windows in CC1 exploration

For one-token projections, four-head sparse scoring and scheduled direct
transfers, load [profile.json](profile.json) once. The provider interpolates
in picoseconds without a GPU, a profiler or a network connection. It is
opt-in and does not change existing compute defaults.

## Quick start

From the repository root, try a projection with 161 outputs and width
1,792, a score over 3,584 keys and a 5 KiB transfer. These inputs all
fall between measured points.

```python
from simllm.compute.v100_timing import V100TimingProvider

model = V100TimingProvider.load("examples/v100_timing_v1/profile.json")
projection = model.projection(161, 1792)
scoring = model.score(3584)
transfer = model.transfer(5)
native = model.marker_train("native", 457, "gpu")
entry = model.launch("native_idle_1_sent_entry_est")
print(projection.duration_ps, projection.bound, projection.uncertainty)
```

**MODEL** The three window estimates are 6.173, 6.758 and 7.329 µs.
The example below feeds 40 projections and 10 scores to the existing
single-queue simulator. Each window has one transfer. The serial and fully
overlapped cases return **680.955 and 366.463 µs** respectively. The
integer totals must match the sum or maximum at each stage. These are
partial workloads. They exclude top-k, other model layers and serving.

```sh
PYTHONPATH=. python examples/v100_timing_v1/run_study.py \
  --outputs 161 --width 1792 --keys 3584 --groups 5 --backend native --exposed 0.25
```

The second result answers an independent scheduling question. If merging
ten pairs of kernels costs 5.440 µs of additional compute, what fraction
of the measured time for ten extra markers must stay on the critical path
for fusion to pay? Use `--extra-work-ps` to change the penalty. The
default exposure is one. An application must supply its own overlap
assumption. **Never add this launch term to the measured windows.**

## What a price includes

| Call | Captured work and support |
| --- | --- |
| `projection(outputs, width)` | One FP16 vector times a matrix, FP32 sums. One 256-thread block per output, 33 to 513 outputs, widths 512 to 4,096. |
| `score(keys)` | Four 128-wide FP16 queries, positive parts summed in FP32. 416 threads per block, 26 keys per block. 256 to 8,192 keys. Selection excluded. |
| `transfer(groups)` | 1 to 8 groups of 1 KiB. Two-direction mean from each scheduled transmit slot through the receiver DMA stamp. Includes serialization. |
| `marker_train(backend, entries, metric)` | Whole dependent marker train. Use `stream` or `graph` for 1 to 462 entries (GPU span starts at 4), and `graph_wait`, `graph_wait_publish` or `native` for 452 to 462 in 100 windows. |

For `estimate(kernel, gpu)` use the `V100_STREAM_HMMA_FP16` device
identity with `KernelSpec("project", 0, 0, CLOCKS + (("outputs", n), ("width", k)))`
or `KernelSpec("score", 0, 0, CLOCKS + (("keys", n),))`.
`CLOCKS` in the provider module declares 1,005 MHz SM and 877 MHz HBM.
The arithmetic here uses SIMT. The device identity does not imply tensor
core execution. Out-of-range requests, other GPU envelopes, clock changes
and unsupported kernel names raise errors. Interpolation represents
hypothetical implementations following the same blocking and arithmetic.
The capture used vector-aligned projection widths and even key counts.
This profile cannot predict a different implementation, occupancy policy,
cache regime, collective, or serving period. Use the
[separate CC1 layout study](../v100_cc1_v1/RESULTS.md) for whole router
and selection pairs.

## Validation

The [split](expectations.md) was fixed before acquisition. For each
retained shape, use the median of device medians from devices 0 to 5.
For the network use peers 1 to 5. Exclude entire output and input
coordinates, key counts and transfer sizes. Reserve devices and peers 6
and 7 even at known sizes. The baseline is the closest coordinate per
axis, breaking ties toward smaller values. The roofline control counts
distinct inputs once, the FP32 output and dot-product FLOPs at nameplate
peaks. It omits dispatch and reduction overhead.

**DERIVED** Absolute relative error against each observed device median
at sizes withheld from every device. Counts include devices 6 and 7.

| Family | Trials | Median | P95 | Max | Nearest median | Peak floor median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Projection | 208 | 3.00% | 6.54% | 9.59% | 6.10% | 89.82% |
| Sparse score | 24 | 1.96% | 3.30% | 3.45% | 6.61% | 88.68% |
| Transfer | 14 | 0.067% | 0.117% | 0.142% | 25.08% | n/a |

The 15% median prediction held for each family. Where both size and
device were withheld the medians were 2.72%, 2.48% and 0.079%.
[holdout.json](holdout.json) separates shape only, device only and both.
The unseen rows combine shape only and both. All combines the three
disjoint sets. Per-family uncertainty is the P95 relative error across
all excluded device and size combinations. It is an empirical summary
of median prediction error. It does not bound any single latency or
establish a deadline. After evaluation the distributed profile refits
all devices and sizes with piecewise linear interpolation along each
axis, rounding once in integer picoseconds.

The launch table's device holdout had 1.27% median and 5.88% P95 error
across 148 entries. The two largest errors were 37.5% for ten extra
markers with prearmed waits. An additional diagnostic removed both
128 and 256 markers from stream and plain graph calibration. On 32
observations per interval the median GPU, host and wall errors were
0.60%, 3.91% and 0.73%. The short 452 to 462 interval for the other
backends has no measured interior count.

## Acquisition and boundaries

The reduced captures cover eight V100s. Four warmups preceded 100
retained kernel replays or 200 launch replays per device. Timing columns
in the CSVs are nanoseconds. Each fitted price weights devices equally.
The median of device medians can differ from the pooled median.

- [shapes.csv](shapes.csv) uses consecutive completion timestamps in a
  queued run. Each replay averages three occurrences of each shape with
  different shapes between them. Input and weight buffers are private to
  each shape, with about 56 MiB of distinct weights per sweep. Cache
  residency was unmeasured. The final outputs of all 68 shapes per device
  matched independent CPU products. The 22 control intervals per replay
  are excluded from the fit.
- [fabric.csv](fabric.csv) contains 1,344 paired transfers over seven
  peers. Pairing cancels a fixed difference of clock epochs. Drift
  between directions can remain. The scheduled first-word read includes
  an intentional wait before the consumer. Use only the DMA interval
  for direct service. No earliest-safe-read, remote flush or multi-hop
  guarantee follows. The full payload comparison covered 10,838,016
  addressed bytes.
- [driver.csv](driver.csv) separates host issue, first-to-last GPU timer
  reads and submission through synchronized return. These overlap.
  Wait words are already satisfied. Publication writes were verified.
  Both flush variants returned CUDA error 801 on all devices and have
  no price. First-entry estimates depend on within-round clock alignment.
- [native.csv](native.csv) records a preloaded queue driven by an FPGA
  with no per-kernel host call. Terminal runs from first release to final
  completion. Isolated launches were spaced 24 µs apart. The fitted
  send-to-entry midpoint is **2.791 µs**. The early GPU timer read follows
  a short prologue. Its uncertainty uses half the clock interval plus
  one 1.024 µs timer step, excluding clock drift. The same-clock
  send-to-completion median of medians is **4.735 µs**. The send stamp
  records acceptance at the sending interface. It cannot establish the
  instant a write becomes GPU-visible.

**DERIVED** Paired first-to-last GPU span differences for 462 minus 452
markers are 22.528 µs on the native path and 16.896 µs for plain graphs
using device medians. For 5.440 µs of extra work the respective break-even
exposures are 24.15% and 32.20%. These comparisons use the paired deltas
in the tables. Subtracting aggregate train medians changes the estimator.

Run the command above with `--write build/v100-fit` to regenerate
`profile.json` and `holdout.json` from the four tables. The tests compare
the saved profile, validate the splits and reject unsupported queries.
