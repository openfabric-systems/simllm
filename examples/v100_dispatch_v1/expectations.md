# V100 dependent dispatch replay checks

The board measurements and the order effect were known before this public
example. The checks on the data are retrospective. This commit freezes
the following simulation checks before the public replay implementation.

## Input and estimator

Use eight device pairs split evenly across two hosts. Per pair retain 100
primary replays and 200 rounds per longer comparison after discarding four
warm-up rounds. Keep the two orders on each release table separate.
Average their signed medians within each table, then compare the 100-window
difference with the sum over only the ten changed windows. Never treat
the shifted recording as the reverse order. Require both estimates to
agree within 20 ns per ten removed entries. Reject missing or duplicate
device and round keys.

## Serial and overlapped schedules

Model one stage that can execute local dependent entries while a transfer
runs. Keep the other work fixed. Take d from the measured store-to-empty
median and vary the number of extra dependent entries N over 0, 1 and 10.
Vary concurrent wire time W over 0, 5440 and 20000 ns. With picosecond
integer arithmetic the extra wall time over the same transfer alone is
max(0, N d − W). At zero wire time the cost scales linearly. Under full
overlap it vanishes. Counting the first submission again would break this
relation. A disabled profile must preserve the baseline.

In a separate sensitivity comparison, fusion adds 5440 ns of work in
exchange for removing ten entries. Model both alternatives on the same
stage and wire interval. At W = 0 the crossover is 544 ns per entry.
At W greater than both alternatives the two versions tie. Check the
boundary at 543, 544 and 545 ns and the two measured order-balanced
ten-entry estimates. This comparison carries no model throughput claim.
