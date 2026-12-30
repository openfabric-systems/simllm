# Eight-rank CC1 with live transfers

The [restructured projection timetable](RESHAPE.md) reached **5.097039 ms**
at the median over six live synthetic CC1 steps with reduced recording.
It includes eight-rank transfers and a replayable egglog and CP-SAT search.

**MEASURED. The fastest complete campaign in this report took 7.209769 ms per
connected synthetic step at the median.** All six steps passed. The
slowest took 7.209905 ms. The 3.8 ms target remains open.

The [proposed mixer timetable](TIMETABLE.md) and this connected graph
answer different questions. The proposal uses a parallel FPGA mixer
and selector. The unified transport image used here has neither operator
on its live path. The V100s perform mixing, routing and selection and
wait for the actual projection results from all eight senders.

## Measurement boundary

One greedy decode step with synthetic weights, 16,384 visible positions
and 2,048 selected. The shape has 30 recurrent blocks, 10 sparse
attention blocks and 40 FFNs. Each of the eight V100s runs at 1005 MHz.
The cards schedule 91 GPU groups and 89 broadcasts over the live
network. Each GPU records the received inputs that its kernels used.
The last GPU tag follows token selection from 248,320 scores. There
are no host launches inside the interval. The measured interval starts
at the common scheduled epoch. It excludes clock alignment, recording,
reset, post-terminal snapshot reads and host rearm. This is a one-step
benchmark with controlled data. It cannot establish a serving rate or
the output quality of a checkpoint.

## New GX28 multicast image

The 166.667 MHz build used 55% of the logic, 53% of the RAM blocks and
1% of the DSP blocks. All four fast corners passed at 900 and 950 mV and
0 and 100 °C. Worst fast setup, hold and pulse slacks were +0.116,
+0.014 and +0.001 ns. Slow setup and pulse slacks reached -1.760 and
-0.031 ns. This is a development image for multicast. The graph performs
the reductions on the GPUs. The image cannot run the separate Q8 control.

Each completed step compared 31,813,888 application bytes with the
senders and GPU loads and checked every extra frame byte. It also checked
the exact reductions, routes, selection and recurrent status, and compared
the source vectors and all score bytes to the earlier same-input reference.
Trials alternate dense and tied historical index data starting with dense.

| Campaign | GPU nodes | Steps meeting all checks / attempted | Median last tag for complete passes (ms) | Minimum GPU slack (ns) |
| --- | ---: | ---: | ---: | ---: |
| run5, packed weights and fused collection plus sum | 620 | 3/3 | 8.135049 | 4,069 |
| run6, same kernels with tighter releases | 620 | 4/4 | 7.303017 | 309 |
| run7, also fuse normalization | 542 | 0/3 | | -3,075 |
| run8, separate collection | 700 | 3/3 | 7.605204 | 1,999 |
| run9, normalization fusion with its own budgets | 542 | 3/3 | 7.703196 | 2,354 |
| run10, select the return separately at each site | 663 | 0/6 | | -2,406 |
| run11, revised mixed budgets | 663 | 5/6 | | 696 on the five completed steps |
| **run12, fused collection plus sum, 1 KiB frames** | **620** | **6/6** | **7.209769** | **288** |

The 99 and 22 late groups in runs 7 and 10 still produced the right
data. Both runs are excluded from the timing CSV. Run 11 trial 5 stopped
in the first broadcast on one rank, after its GPU completed in 9,751 ns
against a 132,000 ns budget. The five intact steps are in the CSV for
diagnosis. Their median was 7.200132 ms. An interrupted campaign cannot
win. Run 12 restored the run 6 GPU plan, used one 1 KiB frame for that
first vector, increased the delivery allowance and shortened the join.
This comparison cannot isolate the cause of the stop.

### Where the time went

The six run 12 last tags ranged from 7.209571 to 7.209905 ms against
a 7.211544 ms programmed period. No extra bank gaps were used.
All 4,368 rank-level GPU receipts met their budgets. Summing the slowest
GPU interval separately at each group gives 5.607362 ms at the median.
This includes a median 5.869 microseconds summed across the 91
release-to-send maxima. That narrow interval measures the card issuing
a command. GPU startup and execution continue after send.

| Part of the live graph | Time (ms) |
| --- | ---: |
| 40 FFN groups, median sum | 2.656769 |
| 30 recurrent projection groups, median sum | 1.703234 |
| 10 sparse projection groups, median sum | 0.976022 |
| Scheduled broadcast lead | 0.448560 |
| Scheduled sender slots | 0.400656 |
| Scheduled drain | 0.397296 |
| Scheduled consumer joins | 0.034176 |

Each GPU row includes the preceding return when the selected implementation
combines them. Medians are independent. The remaining GPU groups and unused
budgets are available per trial in `summarize`. The four communication rows
sum to a fixed 1.280688 ms reservation. Dropping that entire reservation
would still leave more than 3.8 ms of GPU work on this serial graph.

## Earlier installed image

MEASURED on two four-rank systems. Every retained step checked all
31,813,888 application bytes across the eight destinations, including
each local copy, against both the sources and the GPU loads. Checks
also cover exact half sums, route replicas, selected indices,
recurrence status, finite scores and a CPU argmax. The dense repetitions
match in all source and logit bytes. An ignored padding byte can still
reveal a transport problem. No campaign on this image passed raw byte
comparison throughout.

| Capture and trial | Input | Last tag (ms) | Sum of slowest GPU intervals (ms) | Reserved for communication (ms) | Other scheduled time (ms) | Wrong padding bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| run3 0 | dense | 8.331887 | 6.108782 | 1.685592 | 0.537513 | 8 |
| run4 1 | tied | 8.004698 | 6.070196 | 1.525392 | 0.409110 | 16 |
| run4 2 | dense | 8.004938 | 6.086269 | 1.525392 | 0.393277 | 9 |

Six attempted periods are excluded from the calibration rows. The
first four distributed 104, 32, 40 and 32 incorrect application bytes.
The following experiments shifted the affected data within frames.
The second run3 attempt failed after the first GPU group took
126,171 ns against a 16,128 ns budget on one rank. Run4 allowed
132,000 ns for that group. Its first trial had one incorrect payload
byte and 24 route-replica differences. The final token alone would
have missed this failure. Run4 trial 2 was compared to the verified
run3 dense trial. Comparing it to the first run4 trial failed.

## Change the model

Run from the repository root with Python 3.10 or later.

```bash
python -m examples.v100_cc1_n3000_v1.live
```

The [CSV](live.csv) includes 27 payload-correct steps out of 43 attempts.
It contains relative times in ns, 6 ns network cycle counts, dimensions,
operator names and implementation choices. The packed layout mask uses
bits 0, 1 and 2 for the down, up and router weight layouts. A GPU cost is the maximum
over ranks of release through tag including dispatch, taken separately
at each group. The slowest rank can change. The reservation after the
producer includes lead, eight sender slots per frame group, drain and
the consumer join. It includes synchronization allowances. It includes more than
packet flight time. Other scheduled time is the
unused portion of GPU slots and rounding to the next clock edge.
The last tag uses measured execution of the last GPU group.

```python
from examples.v100_cc1_n3000_v1 import live

runs = live.captures()
dense = runs["run12", 0]
print(live.summarize(dense))
# Reproduce the winning period with earlier measured GPU costs.
budgets = live.price([runs["run5", i] for i in range(3)], worst=True)
print(live.replay(dense, budgets, startup_ns=132000, guard_ns=1800)[0])
print(live.sensitivity(dense, keys={"ffn_pair"}, basis_points=7500))
```

Run 5 had smaller frames on some short vectors. Run 12 tested transferring
these GPU costs to the new framing. For a new graph, preserve the release
dependencies and replace measured intervals only where work changes.
Use the following optional extraction with egglog 14.0.0 and OR-Tools
9.15.6755 to reproduce the candidate tested in run 10.

```python
training = [v for (run, _), v in runs.items() if run in {"run5", "run6", "run8", "run9"}]
forms, costs = live.choose_consumers(training)
print(sum(costs))  # 5732349 ns before guards and communication
```

Egglog restricts eligible implementations at each return. CP-SAT minimizes
the worst observed rank time across matching trials of each eligible
implementation. The fixed wire graph makes these choices independent in
the model. The 13 calibration steps select 55 separate groups, 35 combined
collections and sums, and one combined normalization. The run 10 misses
show that costs from isolated choices can shift when the neighbors change.
This selection alone does not qualify a mixed schedule for deployment.

**MODEL, not built.** With run 12 communication fixed, unused budgets
removed and all GPU groups scaled uniformly, the most restrictive of the
six traces needs at most 44.18% of the measured GPU time to go below
3.8 ms at basis-point precision. That would require a 55.82% reduction.
The best targets are the recurrent and FFN groups. Reprice the complete
consumer when moving the mixer. Adding its isolated cost to a group
that already includes it counts it twice. Changes to dependencies or
payloads also require a new communication calendar. The measurements
are empirical and do not provide a hard bound.
