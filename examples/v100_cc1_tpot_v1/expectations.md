# CC1 dispatch exposure at three V100 widths

## Predictions before the calibrated run

Recover the original 40 router and 10 sparse sites, 16,384 visible
and 2,048 selected positions. For one token at 32, 128 and 512 ranks
respectively, require 2,859.856, 2,774.576 and 2,758.400 µs with split
sparse selection, one 4 µs launch and zero later launch costs. Require
5.440 µs more with fused sparse selection. A flat 544 ns per additional
entry ties the two choices in the published scalar sensitivity.

Use the original 100 Gb/s nonblocking network with 1,030 ns propagation.
Reconstruct all scheduled permutation costs, the normalization fork
and the compiled PTX totals for locked sections without measurements.
Show direct FPGA transfer sensitivity separately. Use the measured
1,005 MHz dense median layout and launch prices. Account for each
launch once. Compare local queues and ordered external releases.

Reprice the winning schedule without dispatch and separately optimize
at zero price. Expect fusion, more than 95% exposed dispatch under
the serial dependencies and periods above 3 ms at all widths. Repeat
with the striped fixture. Check the CP-SAT optimum by separable minima
and replay through the SimLLM selective-stage simulator. These are
model predictions within the reconstructed menu, not measured serving
times or global optima.
