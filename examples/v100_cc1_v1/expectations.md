# CC1 calibration and choice of kernel layout

The hardware data were acquired before this example. The measured order
of the candidates and the 1 KiB delay are known. Freeze the public
replay checks here before implementing the optimizer example.

## Inputs

Use a one-token router over 256 experts plus the shared gate. Score 4,096
pooled keys and select 512. Retain 100 replay means on each of eight cards
for each of two numeric fixtures. Keep equal weights per device and count
each queued window once, including dispatch. Keep the independent FPGA
timings for a 1 KiB transfer in each direction between the root and
seven peers. Require eight trains of 16 rounds per peer. Reject incomplete,
duplicate or out-of-range keys.

## Predictions for the simulation

Enumerate all four combinations of fused and split router and sparse
selection. Compare serial and concurrent communication for 0, 1, 4 and
8 independent 1 KiB service intervals per stage. Sweep both fixtures and
both median and p95 replay-mean durations. Weight 40 routing stages and
10 sparse stages. Treat an entire two-direction mean as one service
interval. The service is an input to a sensitivity test, with no implied
route or collective implementation.

* Without transfers, expect fusion on both components to save 35 to 55 us
  over the split pair for the median fixture costs.
* Serial communication should add the same amount to every schedule.
  One concurrent transfer should fit under every measured operation.
* When overlap hides an entire component, retain both tied choices.
  With eight concurrent intervals expect a four-way tie for both inputs.
* Verify the simulator against a direct integer calculation and report
  ties, missed predictions and the limits of the timing boundaries.
