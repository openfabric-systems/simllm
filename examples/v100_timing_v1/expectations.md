# V100 timing provider. Expectations before capture

## Scope and split

Predict one-token FP16 projection and four-head sparse scoring windows
on a queued 1,005 MHz V100. Include the realized dependent launch and
completion cost exactly once. Model a direct, separately scheduled FPGA
transfer in 1 KiB groups. Keep stream submission, repeated graph, native
queue and isolated launch timing distinct.

Fit only devices 0 to 5. Reserve devices 6 and 7 for a device holdout.
For every device, exclude projections with 97 or 193 output rows or
input width 1,536 or 2,560. Exclude score counts 768, 2,560 and 5,120.
Use a bounded piecewise linear surface on the remaining observation
medians. Compare with an uncalibrated peak-bandwidth floor and the
nearest reference shape. Use absolute relative error against the
observed replay median per device and shape. Expect median error below
15 percent in each family and improvement over the uncalibrated floor.
Keep sparse scoring separate from the stable top-k selector.

Fit network service on observed group counts 1, 2, 4 and 8. Reserve 3
and 6. Use a piecewise linear estimate of the two-direction mean from a
scheduled transmit slot to the receiver DMA timestamp. Expect median
error under 15 percent for unseen counts. Test each of seven peers.
Do not count serialization twice or infer collective completion.

## Replay

Use both axes of the projection surface and a sweep of key counts and
service sizes. Check serialization and concurrency against the integer
sum and maximum. Preserve the unmodified default when disabled and never
silently extrapolate to unsupported clocks, shapes or implementations.
Explicitly mark estimates at unseen sizes. Report misses and hardware
limits with the results. No claim of a full serving period.
