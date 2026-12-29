# Image-specific CC1 capture replay

These tools describe one restored synthetic greedy decode step across eight
ranks, with 40 layers, 16,384 visible positions and 2,048 selected positions.
Each GPU interval includes dispatch and ends at that rank's tag. The step
ends at the final token receipt. A 2 ms line on the image-specific timeline
marks the optimization target. It carries no measured performance claim.

## Results from eight live ranks

**MEASURED** on two servers with one V100 and one N3000 per rank. The
workload is a restored synthetic, single-row Qwen4-35B-A3B-shaped decode.
The interval runs from the card epoch to the last GPU token receipt
across all ranks. Each step includes 89 exchanges. The harness alternates
dense and tied inputs. Restore, arming and collection outside that
interval mean that these timings cannot establish sustained TPOT or
throughput with trained weights.

## Joint pricing of kernels and senders

A sparse consumer can take different amounts of time after two different
FFN output layouts. To price that interaction, `delivery_search` keys each
observation by the site, the preceding GPU program, the incoming transfer,
the current GPU program and the outgoing transfer. It keeps the largest
observed time for that combination. The wires include their actual lead,
drain, start advance and physical shape. The search keeps the image,
clock, command layout, payload and framing fixed.

Egglog admits whole lowering choices, including paired FFN coefficient
loads, plane and tree state layouts, ordered sparse reads and vote
buckets. CP-SAT chooses the sequence and all 91 GPU reservations together.
Two neighboring choices must also have been seen together. A different
schedule can still change service. Replaying the output on all eight
ranks is the measurement. A discovery allowance is an empirical slot
size and provides no worst-case guarantee.

### Measured calibration and replay

All rows use image 4 at 1,380 MHz GPU clock. Each time in the last three
columns is the median over steps of the sum of slowest-rank service at
the corresponding sites. Those columns include GPU dispatch and output
stores. Discovery captures deliberately have wider calendars. Their
longer end-to-end times include the unused reservations.

| Capture | Steps | Median ms | Min margin ns | 40 FFN groups ns | 30 recurrent groups ns | 10 sparse groups ns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| run183 | 4 | 4.8492085 | 4893 | 1,662,459.5 | 1,041,930.0 | 655,874.5 |
| run190 | 6 | 4.2881420 | 284 | 1,661,349.5 | 1,041,134.0 | 655,202.0 |
| run214 | 4 | 5.0903210 | 4903 | 1,614,268.0 | 1,063,950.0 | 665,902.5 |
| run216 | 4 | 5.1583620 | 6309 | 1,654,734.0 | 1,061,308.5 | 661,488.5 |
| run217 | 4 | 4.6946375 | 3820 | 1,650,647.0 | 1,044,585.5 | 641,233.0 |
| run220 | 6 | 4.2680615 | 465 | 1,614,424.5 | 1,064,906.5 | 665,189.0 |
| run223 | 4 | 4.4689305 | 1679 | 1,614,081.5 | 1,046,348.5 | 648,299.0 |
| run227 | 4 | 4.6460000 | 4006 | 1,614,931.5 | 1,046,857.0 | 646,968.5 |
| run228 | 6 | 4.2305305 | 101 | 1,615,041.0 | 1,047,796.5 | 648,143.0 |
| run236 | 4 | 4.6915165 | 1012 | 1,512,445.5 | 1,039,072.0 | 662,750.0 |
| run239 | 4 | 4.8785270 | 1795 | 1,471,462.0 | 1,044,391.0 | 670,577.0 |
| run240 | 4 | 4.9890900 | 2590 | 1,431,874.5 | 1,048,767.5 | 655,116.0 |
| run241 | 6 | 4.1409180 | 134 | 1,511,921.5 | 1,038,552.5 | 661,797.5 |
| run247 | 4 | 4.2195765 | 2110 | 1,432,190.0 | 1,048,361.5 | 655,035.5 |
| run248 | 6 | 4.0731295 | 595 | 1,433,481.0 | 1,047,118.5 | 654,774.5 |
| run251 | 4 | 4.7318200 | 2583 | 1,486,451.0 | 1,077,409.0 | 661,881.0 |
| run252 | 4 | 4.4161760 | 2597 | 1,427,015.5 | 1,083,547.0 | 654,824.0 |
| run253 | 4 | 4.5094330 | 2380 | 1,451,033.5 | 1,071,767.0 | 683,706.0 |
| run261 | 4 | 4.3847100 | 1182 | 1,549,992.0 | 1,075,436.0 | 661,600.5 |
| run266 | 4 | 4.3649155 | 386 | 1,486,497.0 | 1,076,515.0 | 701,996.0 |
| run267 | 6 | 4.0526570 | 162 | 1,430,826.0 | 1,047,011.5 | 654,979.0 |
| run276 | 4 | 4.8638270 | 2701 | 1,448,814.0 | 1,047,278.0 | 654,305.0 |
| run278 | 4 | 4.8630555 | 2545 | 1,453,241.5 | 1,060,727.0 | 662,659.5 |
| run279 | 4 | 4.8526975 | 2681 | 1,464,512.0 | 1,063,297.5 | 654,553.5 |
| run280 | 4 | 4.8527195 | 2683 | 1,446,083.0 | 1,055,289.5 | 665,198.0 |
| run283 | 4 | 4.3468980 | 1045 | 1,457,834.5 | 1,073,089.0 | 659,615.0 |
| run286 | 4 | 4.4011650 | 3963 | 1,432,119.5 | 1,040,604.5 | 648,602.0 |
| run293 | 4 | 4.3423895 | 1069 | 1,458,229.0 | 1,049,091.0 | 681,053.5 |
| run297 | 4 | 4.6671920 | 4979 | 1,447,683.5 | 1,055,908.5 | 685,248.5 |
| run298 | 4 | 4.5544255 | 1599 | 1,442,378.5 | 1,059,845.5 | 703,843.0 |
| run299 | 4 | 4.3907045 | 4185 | 1,433,711.5 | 1,033,732.0 | 651,167.5 |
| run300 | 4 | 4.4518715 | 2821 | 1,446,787.0 | 1,054,319.5 | 679,056.0 |
| run301 | 6 | 4.0434360 | 48 | 1,430,307.5 | 1,030,490.0 | 646,385.5 |
| run305 | 4 | 4.4008015 | 2125 | 1,444,392.0 | 1,076,698.5 | 649,513.0 |
| run306 | 4 | 4.4006440 | 3034 | 1,441,167.0 | 1,068,001.0 | 652,778.5 |
| run307 | 4 | 4.5024310 | 3427 | 1,442,446.0 | 1,074,553.5 | 651,111.5 |
| run308 | 4 | 4.5430075 | 4340 | 1,427,507.5 | 1,055,216.5 | 651,148.5 |
| run320 | 4 | 4.3398155 | 2076 | 1,441,844.5 | 1,035,825.5 | 633,282.0 |
| run321 | 4 | 4.3399290 | 1950 | 1,441,982.5 | 1,023,089.5 | 628,150.5 |
| run322 | 4 | 4.3401370 | 2695 | 1,442,368.0 | 1,032,192.0 | 632,491.0 |
| run323 | 4 | 4.3398545 | 2601 | 1,438,967.0 | 1,036,280.0 | 632,337.5 |
| run326 | 6 | 4.0342865 | 508 | 1,438,591.0 | 1,022,366.5 | 627,721.0 |
| run335 | 4 | 4.6759385 | 5420 | 1,444,779.0 | 1,036,480.5 | 630,553.0 |
| run339 | 4 | 4.8250535 | 4775 | 1,433,077.0 | 1,014,239.5 | 634,624.5 |
| run340 | 4 | 4.8252110 | 4866 | 1,413,791.0 | 999,101.5 | 633,410.0 |
| run341 | 4 | 4.8251645 | 5043 | 1,438,718.5 | 1,035,845.5 | 628,930.5 |
| run343 | 4 | 4.6208275 | 1444 | 1,463,522.0 | 1,004,563.5 | 671,700.0 |
| run351 | 4 | 4.4821585 | 1792 | 1,429,405.5 | 1,039,020.0 | 658,160.5 |
| run352 | 4 | 4.5118960 | 2646 | 1,414,210.0 | 1,023,079.5 | 641,167.5 |
| run354 | 4 | 4.6207770 | 3174 | 1,394,396.5 | 1,003,027.0 | 686,315.0 |
| run358 | 6 | 4.0180085 | 332 | 1,415,885.0 | 1,024,251.5 | 640,178.5 |

Run214 used two-column FFN output stores, a packed recurrent page
and byte-striped sparse voting. Run216 changed the FFN block size,
the recurrent reduction tree and the sparse score layout. Run217 restored
the original recurrent page. Run223 combined the two-column store with
the original recurrent page and the revised sparse voting. Run227
measured the same graph with L2 reads for the short dependent grids.
Its command layout 22 is a separate pricing domain.

Run236 shares each activated pair across four FFN output columns and
uses the plane layout at the two early recurrent sites. Run239 extends
the output to eight columns. Run240 also carries the low eight bits
of each router score key into gate selection, preserving the full
tie comparison. The corresponding FFN totals show why the solver
prices the integrated group. A global-memory store in a standalone
kernel model cannot measure the live card's page write.

Runs251 to 253 changed recurrent writes and sparse projection placement.
Run251 also decoded output coefficients with a warp lookup. Run261
expanded gate coefficients into signed bytes. Run266 moved part of
the sparse input projection into the vote and selection kernels.
These experiments were slower in aggregate on the live workload.
Run267 uses the same kernels as run248.
Its tighter schedule takes the maximum service from runs247 and 248,
plus a 1,080 ns allowance per site and the independent sender minima.

Two independent sender reservations come from observed failures.
In run224 all GPU tags were on time at group 12, yet two ranks
missed the source beat. Run225 failed at group 5 after the first
reservation was enlarged. The joint search retains 59,154 ns for
the affected grouped FFN store at group 12 and 43,146 ns for group 5
on image 4 with command layout 21. Both are drawn from run217.
The original single-profile replay retains its historical timing rules.

Run243 met every tag deadline, but rank 2 used 127 incorrect sums
from exchange 12 on the third step. All raw returns were correct at
terminal. Run240 remains available for replay. Search excludes its
advanced release for that program. Run247 removed the 666-cycle
advance at exchange 12. The revised plan adds 3,996 ns of exposed
network time. The six held-out steps in run248 use that release.

Runs252 and 253 also used the affected sender and advance. They remain
available for inspection and cannot train the search. The order of the
training list does not change that exclusion.

Run215 recorded cross-domain drops. Runs222 and 237 missed deadlines.
The stopped runs224 and 225 produced no complete step. Run219 recorded
debug entry timestamps. None of these supply prices.

### Which changes translated to live gains?

The layout comparison keeps the image, input proportions and network
geometry fixed. It computes the median sum of group service per step and
subtracts the control median. A negative number means less time. An
unchanged group immediately following a changed one counts in the
successor column. The last column includes all 91 groups. The columns
are separate medians. The armed budgets and the release dates may
differ, so the comparison cannot isolate a single GPU instruction.

| Capture | Control | Layout | Changed ns | Successors ns | All groups ns |
| --- | --- | --- | ---: | ---: | ---: |
| run276 | run267 | First word, inline scaling | +17,291.5 | -24.0 | +17,000.5 |
| run278 | run267 | Signed, inline scaling | +44,623.5 | +20.5 | +44,711.5 |
| run279 | run267 | Signed, final scaling | +50,180.5 | -17.5 | +49,708.5 |
| run280 | run267 | First word, final scaling | +33,191.5 | +4.5 | +34,655.0 |
| run283 | run267 | Two winners per round | +27,365.0 | +32,777.0 | +58,896.0 |
| run286 | run267 | Sparse output scales folded into weights | -6,377.0 | -1,856.5 | -11,327.0 |
| run293 | run286 | Q4, deferred values and inline vote | +32,451.5 | +28,286.0 | +66,065.5 |
| run297 | run286 | Q4, deferred values and separate vote | +36,646.5 | +19,019.5 | +66,073.5 |
| run298 | run286 | Byte weights, deferred values and inline vote | +55,241.0 | +14,444.5 | +83,523.5 |
| run299 | run286 | Packed key and value reads only | +2,565.5 | +5,081.0 | -646.5 |
| run300 | run286 | Q4, deferred values, original readers | +30,454.0 | +16,517.5 | +57,902.5 |
| run301 | run267 | Retimed sparse output | -8,593.5 | -1,152.0 | -24,446.5 |
| run305 | run286 | Permuted Q4 input only | +911.0 | +807.5 | +49,003.5 |
| run306 | run286 | Vector rotary and vote only | +4,176.5 | -4,127.5 | +40,092.0 |
| run307 | run286 | Permuted Q4 and vector rotary | +2,509.5 | +222.5 | +45,469.5 |
| run308 | run286 | Separate vector rotation and vote | +2,546.5 | -7,678.5 | +12,361.0 |
| run320 | run301 | Two partitions | +5,335.5 | +8,023.5 | +1,683.5 |
| run321 | run301 | Four partitions, shared Q and K | -7,400.5 | +6,642.5 | -16,163.5 |
| run322 | run301 | Four partitions, early normalization | +1,702.0 | +9,546.0 | -1,971.0 |
| run323 | run301 | Four partitions, original normalization | +5,790.0 | +6,010.5 | -1,498.0 |
| run326 | run301 | Shared Q and K, retimed | -8,123.5 | +5,899.0 | -19,367.0 |
| run339 | run341 | One-row fused normalization | -20,497.5 | -111.0 | -19,113.0 |
| run340 | run341 | Two-row fused normalization | -57,930.5 | +46.5 | -55,707.0 |
| run351 | run335 | Reordered recurrent input and Up | +2,539.5 | -5,569.0 | +13,665.0 |
| run352 | run335 | Paired FFN decoder | -29,998.5 | -4,365.0 | -32,519.5 |
| run354 | run343 | Paired FFN decoder with selective fusion | -69,247.5 | +12,615.0 | -56,183.0 |
| run358 | run335 | Paired FFN decoder retimed | -27,435.0 | -7,570.5 | -33,571.5 |

The full mixer can use an independent three-bit layout in bits 32 to 34
of the physical ID. Bits 32 and 33 select the original split lower (0),
a complete time-major lower with five-bit (1) or byte (2) coefficients,
or byte coefficients with a separate root (3). Bit 34 selects the byte
upper in the existing consumer order. Bit 0 stays set precisely for the
two split layouts. A new lower keeps the original accumulation order
and half rounding. These encodings apply only to packed full mixers
with the original two-command normalization. The paired form requires
phase 2. The decoder rejects alternate upper layouts, merged normalization
and independent FFN stream layouts on this path. Each whole program,
including its physical ID, needs its own measurements for pricing.

The signed lower projection keeps the same chronological FP32 operations
on finite FP16 inputs. Its five-bit codes store signed integers instead of
the original offset. The first-word variant places six complete codes in
the earlier scalar load. The power-of-two scale can be applied at the end
because intermediate nonzero values stay normal in binary32 at both
scales. All four layouts lost time on the live graph. In the FFN, selecting
two experts per round increased time in both the FFN and its successors.

Run286 keeps the original sparse input and vote. It folds synthetic
output scales into signed coefficient bytes at recording time and uses
448 KiB more weights per sparse layer on each rank. This exact conversion
depends on the measured fixture's scale domain. Charge a separate bank
and a separate program for another representation. The later variants
change the activation layout, scheduling of value projection, vote and
cache reads. A split vote adds one command at each of ten groups.
The cost of that choice includes all dependencies through the last tag.

Runs271, 272 and 277 failed their application comparisons with an
incorrectly bound weight layout. The fixed recorder chooses the bank
from the selected operator. Run287 completed all six steps with correct
output but missed two deadlines by 253 ns and 62 ns. None of these four
campaigns supplies a price.

### Keeping recurrent state in registers

The four layouts partition the state update between lanes and relay
the partial dot products through warp shuffles. The emitters preserve
the sequence of rounded operations, update 262,144 bytes of state per
recurrent group and produce the same 4,096 bytes for the page kernel.
The layout IDs 20, 22, 21 and 23 in runs320 through 323 respectively
distinguish the four implementations. The commands per group and the
1,380 MHz GPU clock are held fixed across these choices.

**SIMULATED** on a single recurrent fixture, the two-partition form
was fastest for the three-kernel input, update and page sequence.
**MEASURED** on the full graph it cost 5,335.5 ns more than run301
across 30 recurrent groups. The form in run321 shared query and key
normalization work across paired rows. It saved 7,400.5 ns across
those groups, but the following groups took 6,642.5 ns longer. Use
the measured predecessor and consumer together when selecting a plan.

Run324 missed recurrent group 13 by 179 ns. Run325 missed FFN group 84
by 61 ns. Both matched the application on all six steps. Exclude both
from training. The subsequent empirical schedule raised the allowance
for each FFN group following a recurrent group from consumer 13 onwards
to at least 1,380 ns. The per-group floors are shown in the command
below. These changes were chosen after examining earlier misses.

**MEASURED** run326 completed six restored steps in 4.034099 to
4.034606 ms with median **4.0342865 ms**. The minimum observed
margin was 508 ns. The nearest-rank p99 is the maximum.
Each step returned one identical token. Logits, routes, reductions,
payload and mutable state matched the control. Its 4,035,990 ns
calendar has no worst-case guarantee.

**DERIVED** the median release-to-send sum was 7,796.0 ns within
GPU service. Scheduled net wire time was 517,776 ns. With those wire
costs and no unused time, keeping everything outside groups 12 through
89 fixed would require their average to reach
16.053 µs. The median required speedup is
2.46 times. This scenario is not built.

### Which fusions merit a shorter schedule?

The two-row kernel normalizes the residual and computes partial
lower projections in one grid. Other warps publish normalized values
for the following Up stage. A separate root operator preserves the
addition and rounding order. This removes one command per affected
group. The paired FFN decoder converts two four-bit coefficients to
binary16 at once before the original ordered FP32 accumulation.

Run330 failed to complete the final exchange. Beginning with run335's
control, this series budgets 1,264 clocks for that drain and waits
through the full final return. This adds 6,702 ns to network exposure
relative to run326. The optimizer prices the two geometries separately.
Run332 met all deadlines, yet its indexed reader observed wrong sums
while the final raw receive bytes matched. Run333 stopped at group 4.
Neither issued a valid complete campaign. Run342 missed the sparse
source at 47 after a change to the preceding FFN. Neither the missing
trials nor the completed portions of these failures supply prices.

**MEASURED** against run341 with the same dates and full central
returns, the two-row layout in run340 reduced the median sum of slowest
rank service by 55,707 ns. It saved 49,910 to 61,520 ns across the
four paired steps. The one-row alternative in run339 saved 19,113 ns
across the medians. All three calendars reserved the same end time,
so neither number represents an end-to-end saving. These trials use
629 commands with fusion and 707 without it.

Run343 uses the two-row layout on 67 FFN and recurrent groups, with
the original sparse and vocabulary readers. The two-row readers advance
by at most 485 ticks, 400 after a sparse group and zero at group 12.
Group 8 also keeps zero and group 5 keeps its existing 666 ticks.
Run354 keeps these same dates and changes the FFN decoder. Median
total service fell by 56,183 ns. The network exposure of 597,240 ns in
these two runs remains a cost of that profile. The measured graph has
640 commands. Each accepted step matched the reference including
mutable state and all output and return comparisons.

Run355 stopped on the first step at group 11. Run356 missed groups 19
and 71. These attempts supplied failure evidence for the local
allowances and no performance prices.

### Which timetable was fastest?

**MEASURED** run358 used the paired FFN decoder and the original
normalization grid. It used the reordered recurrent input at group 5 only.
All six restored steps passed with a median of
**4.0180085 ms**, a range of 4.017915 to 4.018289 ms and
minimum margin 332 ns. The maximum is the nearest-rank
p99 in this small sample. It retained 707 commands. All ranks emitted
one identical token per trial and matched the complete reference.
The calendar is empirical. Its 4,019,838 ns scheduled period
includes 524,478 ns of exposed network time after overlap. The
release-to-send sum had median 7,802 ns within GPU service.

The solver took prices from runs335, 351 and 352. Run352 reduced
service by 29,998.5 ns across the 39 changed FFN groups against 335.
Across all 40 FFN groups the saving was 30,569 ns. The recurrent
input change in 351 cost 2,539.5 ns on the changed groups. A 485-clock
advance on the two-row fused reader costs more exposed time than its
GPU savings here. Treat a change to the first read, output order or
command count as a new program when measuring delivery.

**DERIVED** under the same wire exposure, even eliminating every unused
calendar interval would still require removing
1,793,490 to 1,862,185 ns
from the 80 projection groups for 2 ms. Keeping the GPU service outside
groups 12 through 89 fixed instead requires the 78 groups to average
15.897 µs at the median, requiring a
2.47-fold speedup. These are sensitivity estimates, not built.

### Reproduce held-out calendars

Run the following from the repository root. The first command reproduces
the schedule used before the two new sender reservations. The other
commands use the joint search. Each holdout must match all operator
choices, releases, arms, budgets and delivery shapes.

```sh
python -m examples.v100_cc1_n3000_v1.strict_search --training run214 --guard-ns 1410 --observed-edges --holdout run220
python -m examples.v100_cc1_n3000_v1.delivery_search --training run223 --guard-ns 1420 --holdout run228
python -m examples.v100_cc1_n3000_v1.delivery_search --training run236 --guard-ns 1460 --holdout run241
python -m examples.v100_cc1_n3000_v1.delivery_search --training run247 --guard-ns 1460 --holdout run248 --out plan248.json
python -m examples.v100_cc1_n3000_v1.delivery_search --training run247 run248 --guard-ns 1080 --holdout run267 --out plan267.json
python -m examples.v100_cc1_n3000_v1.delivery_search --training run247 run248 run267 run286 --guard-ns 1000 --site-guard 10 1460 --site-guard 14 1460 --site-guard 79 1460 --holdout run301 --out plan301.json
python -m examples.v100_cc1_n3000_v1.delivery_search --training run335 run351 run352 --guard-ns 1000 --edge-guard 13 gdn_project ffn_pair 1380 --site-guard 10 1460 --site-guard 14 1460 --site-guard 79 1460 --site-guard 13 1880 --site-guard 17 1460 --site-guard 20 1460 --site-guard 78 1650 --site-guard 84 1650 --site-guard 30 1460 --site-guard 4 11500 --site-guard 11 5600 --site-guard 12 2600 --site-guard 19 2280 --site-guard 71 2480 --site-guard 33 1460 --site-guard 72 1460 --site-guard 51 1460 --site-guard 14 1880 --holdout run358 --out plan358.json
python -m examples.v100_cc1_n3000_v1.layout_cost run341 run339 run340 --matched
python -m examples.v100_cc1_n3000_v1.layout_cost run343 run354 --matched
python -m examples.v100_cc1_n3000_v1.delivery_search --training run247 run248 run267 run286 run301 run321 --guard-ns 1000 --edge-guard 13 gdn_project ffn_pair 1380 --site-guard 10 1460 --site-guard 14 1460 --site-guard 79 1460 --site-guard 13 1880 --site-guard 17 1460 --site-guard 20 1460 --site-guard 78 1650 --site-guard 84 1650 --site-guard 30 1460 --holdout run326 --out plan326.json
python -m examples.v100_cc1_n3000_v1.layout_cost run301 run320 run321 run322 run323 run326
python -m examples.v100_cc1_n3000_v1.layout_cost run286 run293 run297 run299 run300
python -m examples.v100_cc1_n3000_v1.target_cost run358
python -m examples.v100_cc1_n3000_v1.timeline timetable.html --strict examples/v100_cc1_n3000_v1/strict.csv --default run358
```

### Remaining time to the 2 ms target

**MEASURED** run301 completed six restored steps in 4.043314 to
4.043503 ms, with a median of 4.043436 ms and a minimum margin
of 48 ns. The nearest-rank p99 is the maximum here. Each trial returned
one token and matched all 248,320 logits, routes, payloads, reductions and
mutable state. The solver allocated 4,045,206 ns. Its 1,000 ns discovery
allowance rose to 1,460 ns at groups 10, 14 and 79 following two
misses and one 17 ns margin on run287. This empirical schedule has
no worst-case guarantee.

**DERIVED** the median sum from release to command send was 7,605.5 ns.
It lies within GPU service and does not measure the time to the first
GPU instruction. Of the 836,784 ns reserved for exchanges, 319,008 ns
overlaps GPU budgets, leaving 517,776 ns exposed. At those same network
and non-projection costs, eliminating unused calendar time would still
require a reduction of 1,807,637 to 1,879,804 ns in the 80 projection groups.

A second sensitivity holds everything outside groups 12 through 89
fixed. With no unused time, the median available per group is
16.016 µs. Those 78 complete groups would need a median speedup of
2.48 times. The target cost tool accepts an alternative exposed wire
time in nanoseconds to evaluate other scenarios. This is a model
calculation, not built.

## What changed in the second campaign

The same restored row now uses an ordered sparse key layout, striped
reads of sparse values and a recurrent state layout with a separate
plane for each component. The projection and reduction orders stay
fixed. The solver learns the time from an entire group, including
the output writes and the final rank's completion. A shorter simulated
kernel can still make that group slower.

| MEASURED capture | Training captures | Allowance ns | Steps | Median ms | Minimum margin ns |
| --- | --- | ---: | ---: | ---: | ---: |
| run159 | run154 | 1520 | 4 | 4.6342645 | 611 |
| run180 | run136, run176, run177 | 1670 | 6 | 4.540083 | 786 |
| run185 | run182 | 1610 | 6 | 4.324049 | 538 |
| run190 | run183 | 1290 | 6 | 4.288142 | 284 |

Run180 keeps the original forward command layout. Run185 uses the
experimental childinvalidate layout. It retains the hardware grid
dependency and the child data cache invalidation, and omits the extra
parent L1 memory barrier. The external completions are unchanged.
These comparisons include different armed budgets. They do not isolate
the latency of a single command or establish memory ordering on other
workloads or devices. Captures with a different command layout cannot
supply a measured price.

The text-prefetch layout uses the original group 5 reservation of
43,938 ns on image 4. Run158 starved that source despite on-time GPU
receipts. Runs178 and 179 missed deadlines by 102 and 488 ns. Run187
missed a recurrent deadline by up to 1,462 ns. None supply training
prices. The failures also motivate requiring a previously observed
ordered pair of neighboring programs at each edge. This condition
does not guarantee that the complete sequence has been measured.

From the repository root, reproduce the selected calendars with

```sh
python -m examples.v100_cc1_n3000_v1.strict_search --training run154 --guard-ns 1520 --holdout run159
python -m examples.v100_cc1_n3000_v1.strict_search --training run136 run176 run177 --guard-ns 1670 --observed-edges --holdout run180
python -m examples.v100_cc1_n3000_v1.strict_search --training run182 --guard-ns 1610 --observed-edges --holdout run185
python -m examples.v100_cc1_n3000_v1.strict_search --training run183 --guard-ns 1290 --observed-edges --holdout run190 --out plan190.json
python -m examples.v100_cc1_n3000_v1.timeline timetable.html --strict examples/v100_cc1_n3000_v1/strict.csv --default run190
```

With a holdout, the JSON output includes all 91 budgets, releases and
arm times, the measured interval and one sensitivity calculation per
step. For each step, subtract the exposed broadcast reservation and
all non-projection service from 2 ms. The result is the budget available
for the 40 FFN, 30 recurrent and 10 sparse groups if *all* remaining
allowances vanished. Dispatch is inside service. Per-step sums reconcile
to the last tag, although separately computed medians need not add up.

## Earlier run190 projection budget

**MEASURED** run190 also uses childinvalidate. Its six trials range from
4.288016 to 4.288202 ms. The largest observation is also the nearest-rank
p99 in this small sample. There were no missed deadlines. All recorded
commands, arm times and deadlines match the solver plan trained on run183.

**DERIVED** using run190. At the median, the 91 group maxima add to
3.5741545 ms. The release to send component within those groups is
7.8545 microseconds. Broadcasts reserve 836.784 microseconds and overlap
323.004 microseconds, leaving 513.780 microseconds exposed. Even with
all unused time removed, the projections must collectively save
2.037393 to 2.152975 ms across the six trials to reach the target
at the same network and non-projection cost.

| Projection group | Groups per step | Dense median sum in ns | Tied median sum in ns |
| --- | ---: | ---: | ---: |
| FFN | 40 | 1,668,396 | 1,654,329 |
| Recurrent | 30 | 1,047,695 | 1,036,675 |
| Sparse | 10 | 690,165 | 620,794 |

**MEASURED** runs189 and 191 move three levels of the normalization
tree into the recurrent state writer. Each page reader requires the
corresponding private partials. Codes 10, 11 and 12 bind that pair with
8, 16 and 32 output bytes per warp. In run189 the median change in
group service against the same sites in run183 was +8,167 ns across
nine 8-byte sites and +5,250 ns across nine 16-byte sites. For 28
32-byte sites in run191 the median change was -47 ns. These are
differences of site medians on complete groups. They include all
changes in the program and cannot isolate PCIe latency.

Run193 reads each activated pair once for two FFN output columns.
The median sum of FFN group times was 1,618,809 ns across two steps,
compared with 1,662,459.5 ns in the four-step run183. The new layout
uses a distinct coefficient bank and has its own measured price. Run193
used wider discovery budgets and took 5.0585045 ms end to end at the
median. Full timing and all eight ranks are available for each of
the first 96 recorded steps in 24 campaigns.

## First six captures

| Image 4 capture | Steps | Median ms | Minimum margin ns | Use |
| --- | ---: | ---: | ---: | --- |
| run129 | 2 | 6.080718 | 4320 | Full return before use |
| run131 | 4 | 4.658586 | 874 | Replay only, stale reads in another run |
| run136 | 4 | 4.648708 | 838 | Training, 4.648661 to 4.648740 ms |
| run137 | 2 | 5.670107 | 3798 | Training, alternate kernels with wider windows |
| run139 | 4 | 4.765042 | 243 | Independent replay, 4.764996 to 4.765103 ms |
| run145 | 4 | 5.239033 | 1732 | Mixer lookup, sparse selection and coalesced value reads |

Each exported step passed recorded deadlines, raw payloads, padding,
consumer checks and exact reference comparisons of transmitted bytes,
routes, logits and recurrent state. All rows here use a 1380 MHz clock
and ASU-issued commands. Selected compiled bodies have at most 64 registers,
no local spills and no barrier or fence instructions. The sparse vote
uses a global integer atomic add to count histogram entries and allocate
bucket positions. It never polls for another worker. The earlier
3.796832 ms pipeline result remains a historical observation. That binary
used synchronization instructions and exceeded the current register limit.

**DERIVED** from run136, the fixed broadcast reservations total 836,784 ns.
Earlier consumer releases overlap 323,004 ns, leaving 513,780 ns charged
to the timetable. The median sum of card release to command send is
7,869.5 ns. This is one part of dispatch, already included in the measured
interval. It excludes the GPU's subsequent command processing. Removing
the entire exposed broadcast reservation alone would still leave more
than 4.13 ms in this trace.

## Reproduce the original held-out schedule

Install the optional egglog and OR-Tools dependencies, then run from the
repository root.

```sh
python -m examples.v100_cc1_n3000_v1.strict_search --holdout run139 --out timetable.json
python -m examples.v100_cc1_n3000_v1.timeline timeline.html --strict examples/v100_cc1_n3000_v1/strict.csv --default run136
```

**MODEL** trained on run136 and run137. Egglog represents the measured
ordered trees, vote and gate fusions, selector, loading and post layouts.
CP-SAT chooses a complete observed implementation at each group and
minimizes the final aligned deadline. Prices include both input classes
and all ranks. A 14,500 ns startup floor and 2,500 ns empirical allowance
per group reproduce all 91 choices, releases, arms and budgets of run139.
The resulting 4,767,720 ns deadline includes the terminal allowance. The
median receipt was 2,678.5 ns earlier. This tests schedule reconstruction.
The final receipt follows a fixed release, so close agreement alone cannot
establish a bound on unseen kernel service times. These are bring-up
calendars. No worst-case guarantee or 2 ms result is claimed.

**MEASURED exclusions.** No failed step is priced. Run127 encountered
an exchange refusal and run128 missed group 8. Runs 130 and 132 had
stale consumer reads despite correct final payloads. The extractor
excludes the affected early returns on image 4, including run131,
and caps sparse advances at 400 ticks. The 1,340 ns allowance in run138
missed group 69 by 631 ns. Run143 missed group 79 after a mixer change.
Runs 147 and 148 respectively encountered an exchange refusal and a
group 39 miss. This shows why recombinations need live confirmation
even when every component has a measured price. Paired sends and a
4 KiB appended sum are supported by the schema. Image 4 sends serially
and has no appended sums or savings attributed to them.


## Capture format

Keep the previous pipeline.csv and its training and holdout sets intact.
Use a separate CSV with the same column names followed by four integers.
The original schema remains readable by live.captures.

| Field | Meaning |
| --- | --- |
| image_id | Stable positive identifier of the tested FPGA image. Zero denotes the older schema. |
| paired | One for an outgoing exchange with simultaneous senders and an appended sum, zero for serial or local groups. |
| append_bytes | Bytes of the additional result per receiver. Exactly 4,096 when paired and zero otherwise. |
| variant_id | Stable ID for the physical implementation at this site, including launch choices beyond site_mask. |

Use the same IDs across captures. Changing the physical implementation
requires a new site mask or variant ID. The HTML stores IDs and large
masks as decimal strings. Input classes remain in the tied column. Keep
the same trial numbers, eight measured rank intervals and recorded
release, arm, lead, drain, join and advance fields as in the raw export.

## Timing

Each sender occupies one 17-tick slot per wave. Each tick is 6 ns.
The image and paired flag determine the schedule together. Image 9
with `paired=1` denotes the 76-tick schedule exclusively. Its serial
exchanges retain the ordinary rank order.

| Schedule | Ranks in successive slots | Start ticks within wave | Ticks between waves | Elapsed ticks for 4 / 8 waves |
| --- | --- | --- | ---: | ---: |
| Serial | 0 through 7 individually | 0 through 119 in steps of 17 | 136 | 544 / 1,088 |
| Earlier paired | (0,2), (1,3), (4,6), (5,7) | 0, 17, 64, 81 | 128 | 482 / 994 |
| Image 9 paired, MODEL | (0,1,2,3), (4,5,6,7) | 0, 17 | 76 | 262 / 566 |

Elapsed time ends at the last slot's exclusive end. A single sender
owns 68 or 136 ticks for four or eight waves respectively. Summing all
eight senders would overcount simultaneous slots. The HTML and PDF
use the same per-rank offsets and leave the gaps visible.

Charge the full recorded drain once. It includes delivery of the additional
sum. The append adds no frame to the raw broadcast. Each window reserves
lead, elapsed sender phase, drain and join. Net broadcast time deducts
early arming and the consumer's advance once each. A displayed overlap
refers to aligned schedule budgets. The CSV does not measure packet
arrival times or the duration of the append alone. The account reports
each component's median separately. For exact per-trial arithmetic, call
live.summarize on one row.

### Image 9 projection at unchanged GPU budgets

**MODEL, not built.** The projection uses the restored eight-rank CC1
calendar of run267. It replaces 78 posted broadcasts at sites 11 through
88, retains the lead and join and assumes drains of 985 and 1,193 ticks
for four and eight waves. It leaves the other exchanges unchanged and
gives no GPU saving to the new consumers. The resulting exposed network
time is 835,248 ns, up from 517,776 ns. The scheduled period increases
from 4,054,422 ns to 4,371,894 ns. Losing overlap costs more than the
shorter sender phase saves.

```python
from examples.v100_cc1_n3000_v1 import fold, strict

print(fold.wave9(strict.campaigns()["run267"][0]))
```

This calculation supplies no training prices. For image 9, both searches
require zero advance for each appended sum and full returns at sites 8
and 12. Raw sparse advances retain the 400-tick cap. An appended sum
requires a posted source and a matching reader. Future captures must
supply their own drain and both input classes to price a schedule.
No image 9 timing has been measured in this dataset.

## Measured pricing

The following commands take an identified-image CSV, an existing capture
name and its trial number. Run them from the repository root.

```sh
python -m examples.v100_cc1_n3000_v1.strict "$CSV" --capture "$RUN"
python -m examples.v100_cc1_n3000_v1.timeline timeline.html --strict "$CSV" --default "$RUN"
python examples/v100_cc1_n3000_v1/vertical_pdf.py "$CSV" "$RUN" "$TRIAL" timeline.pdf
```

The PDF requires ReportLab. The interactive HTML is self-contained.

```python
from pathlib import Path
from examples.v100_cc1_n3000_v1 import pipeline, strict

def prices(path, names):
    data = strict.campaigns(Path(path))
    training = {name: data[name] for name in names}
    return strict.price(training), {k: pipeline.account(v) for k, v in training.items()}
```

Each of the 91 returned menus maps a measured (site_mask, variant_id)
pair to the largest rank time in nanoseconds and the capture that supplied
it. Every training capture must cover both dense and tied inputs and pass
its recorded timetable. Prices stay within one image, clock, launch
profile, return layout, framing and release advance vector. One changed
sender can change the next consumer's cost. Unmeasured variants have no
price. A schedule that recombines measured sites remains a model until
replayed end to end on hardware. The earlier fold.screen estimates stay
separate from the measured menus.

## Image 8 with exact FPGA sums

**MEASURED** on the same eight live ranks and 40-layer restored CC1
workload, with both synthetic input classes. The 6 ns development image
passed setup, hold, recovery, removal, pulse width, skew and delay checks
at all four fast corners. Slow setup reached -2.018 ns and slow pulse
width reached -0.031 ns. The results apply to this development image.

The raw path keeps eight 17-tick slots per wave. In the paired path
ranks 0 and 2 start together, followed by 1 and 3, 4 and 6, and 5 and 7.
Their starts are 0, 17, 64 and 81 ticks. The last frame ends at tick 98.
Successive waves begin 128 ticks apart. The drain takes 755 ticks.
The receiver keeps all raw frames. It sums eight or sixteen half values
exactly before rounding once to binary16. The receiver then delivers the
4,096-byte vector after the raw return. Each of the 78 paired transfers
still includes all raw bytes. The audit checks 31,813,888 raw bytes plus
2,555,904 summed bytes over all destinations in each paired step.

### What does the FPGA save?

Use this matched comparison to separate the change in group service
from the network and unused reservations.

```sh
python -m examples.v100_cc1_n3000_v1.layout_cost run360 run361 --delivery
```

Both experiments keep the full return at every group. The 78 affected
readers took 46,860 ns less on the dense trial and 32,101 ns less on the
tied trial. The additional 21,060 ns of wire reservation leaves a median
saving of 18,420.5 ns for those readers and their incoming transfers.
The full steps actually finished 117,988 and 118,005 ns later because of
the larger provisional reservations. The timing comparison uses complete
group service and charges each incoming wire once.

| Capture | Change | Steps | Median service of groups 12 to 89 in ns |
| --- | --- | ---: | ---: |
| run360 | Raw with full returns | 2 | 3,064,563.5 |
| run361 | FPGA sums, residual and normalization in separate commands | 2 | 3,025,083 |
| run364 | One warp per branch for residual and normalization | 2 | 3,410,749 |
| run365 | Pack residuals, fuse normalization with two lower rows | 2 | 2,915,912.5 |
| run373 | Separate commands, advance by 363 ticks | 2 | 3,027,274.5 |
| run374 | Two-row fusion, advance by 363 ticks | 4 | 2,915,714.5 |

Service is the sum of the slowest rank at each site, then the median
over the steps. Dispatch is already included. The single-warp approach
in run364 and the two-row layout in run365 each remove 78 commands.
Their costs differ by almost half a millisecond. Against run361 the
two-row layout saved 109,170.5 ns on those groups. All paired transfers
in that comparison had zero advance. Earlier raw transfers in run365
separately reduced exposed time by 24,366 ns. The first application
collector did not recognize the three-command prefix. Replaying that
step's original arrays with the explicit prefix registered passed the
same sum and reference comparisons.

### Releasing the next reader

Runs363 and 373 use the two-command residual and normalization reader
with 240 and 363 ticks of advance respectively. Run374 uses the fused
two-row reader with 363 ticks. Groups 8 and 12 always keep the complete
return. The terminal vocabulary transfer retains the longer 1,264-tick
drain. The solver keeps the producer and reader together on advanced
returns. The 363-tick advance saves 167,706 ns over 77 paired transfers.
It leaves 669,564 ns of exposed wire time over all 89 transfers, compared
with 524,478 ns for run362's earlier raw reader. A faster reduction alone
does not establish a faster terminal receipt.

Run375 failed at group 5 with a scheduled source unavailable even though
every GPU tag met the 34,200 ns reservation. The largest GPU interval
there was 31,873 ns. Both search paths now use a minimum 43,146 ns
reservation for that sender. Historical trials keep their actual dates.
Run381 missed groups 44 and 48 by 41 and 17 ns. Run384 missed groups
49 and 42 by 209 and 83 ns. None of these campaigns supplies prices.

The seven additional packed FFN alternatives in runs369 to 371 vary
scale reuse across two or four panels and the location of the widening
to FP32. The widening happens inside the gate, in the router or at the
mixer output after binary16 rounding. Each term includes its matching
writer and reader. Across the changed FFN sites each new layout cost
more than the control on this workload. A merged key and value read
in run372 instead saved 9,207.5 ns across the ten sparse site medians
against run362. This is a local comparison across two and four steps
respectively. Total GPU service increased by 10,135 ns at the median.

### Reproduce the run380 holdout

**MEASURED** run380 completed six restored synthetic CC1 steps on
image 8 with a median of **3.995573 ms**, range 3.995541 to 3.995604 ms.
The minimum observed group margin was 82 ns. The nearest-rank p99 is
the maximum for this sample. All eight ranks agreed on one token per
step and passed the full payload, appended sum, route, logit and state
comparisons. The graph issues 629 GPU commands and 89 live exchanges.
This measurement excludes restore, host arming and terminal collection.

```sh
python -m examples.v100_cc1_n3000_v1.delivery_search \
    --training run374 --holdout run380 --guard-ns 1000 \
    --site-guard 4 11500 --site-guard 11 5600 --site-guard 12 2600 \
    --site-guard 19 2280 --site-guard 71 2480 --site-guard 33 1460 \
    --site-guard 72 1460 --site-guard 51 1460 --site-guard 14 1880 \
    --site-guard 10 1460 --site-guard 79 1460 --site-guard 13 1880 \
    --site-guard 17 1460 --site-guard 20 1460 --site-guard 78 1650 \
    --site-guard 84 1650 --site-guard 30 1460 --out holdout.json
```

**MODEL** the schedule from run374 totals 3,996,756 ns. The allowances
are empirical. **DERIVED** in the separate run380 holdout, the median
sum of rank maxima was 3,126,369 ns, including 7,798.5 ns for the
median sum of release to command send. The exposed network cost was
669,564 ns. Median unused reservation to the final token was 199,656 ns.
At the same network exposure, even with all unused time removed, a 2 ms
step would need GPU service to fall to 1,330,436 ns or less. That
scenario is not built. The new measurements do not bound future steps.

## How early can the GPU consume the FPGA result?

**MEASURED** on image 8, run407 took **3.863916 ms** at the median of
six restored single-row steps, with range 3.863824 to 3.864046 ms. The
sample p99 is its maximum. The smallest observed margin was 37 ns.
All ranks returned token 220042 on each step. The same 91 groups, 629
commands, 89 live exchanges and 78 exact FPGA sums were required.
Each step retained 31,813,888 raw delivery bytes, 2,555,904 sum bytes,
66,060,288 mutable bytes and 248,320 logits across eight ranks.
Restoring the two synthetic inputs and rearming are outside the interval.
The 2 ms goal remains open.

| Training | Holdout | Advance on 77 sums, ticks | Normalization writer | Scheduled ns | Measured median ns | Min margin ns |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| run389 | run401 | 432 | Projection leaf | 3,957,522 | 3,956,422 | 8 |
| run402 | run403 | 432 | Following root | 3,944,232 | 3,942,352.5 | 207 |
| run406 | run407 | 560 | Following root | 3,865,734 | 3,863,916 | 37 |

At 432 clocks the release aligns with the modeled final sum write. At
560 the GPU command starts its dispatch 768 ns earlier. This is a change
to the scheduled release. The actual first load was uninstrumented.
Keep both programs and their exact delivery together. Groups 8 and 12
retain their full return. With 688 clocks of advance, run405 met every
deadline and all eight ranks still chose the same token. In both steps
the transmitted vectors first diverged from the reference at group 14.
The final canonical sums matched the actual incoming payloads. Neither
step can supply a price. Run398 also failed at group 84 and is excluded.

The two-row projection first used the leaf to publish normalized
activations. Run393 moves that write to 32 independent warps in the
following root grid. Run392 instead reduces the first two levels of
the square tree early, and run394 does both. All three keep the same
rounded partials and the same order of additions. The column layouts
in runs396 and 397 keep four or two partials per warp in the sparse
value path. Run395 supplies the corresponding original-order state
comparison. The joint sparse reader in runs391 and 399 has a distinct
advance profile. A measured choice for one layout cannot price another.

Holding the full paired return fixed, larger blocks increased service
in all four trials. **MEASURED** over two steps per layout, these
numbers sum the slowest rank at each group before taking the median.
The median includes the other groups in the same step.

| Capture | Threads per leaf block | Blocks per leaf | Median GPU service ns |
| --- | ---: | ---: | ---: |
| run393 | 32 | 1,040 | 3,108,133.5 |
| run423 | 64 | 520 | 3,124,222 |
| run421 | 128 | 260 | 3,121,108 |
| run422 | 256 | 130 | 3,215,623 |
| run424 | 512 | 65 | 3,158,149 |

### Replay the run407 holdout

Egglog retains the ordered lowering at every site. CP-SAT selects the
minimum timetable on run406 prices with these empirical allowances.
Only the holdout supplies the six new measurements.

```sh
python -m examples.v100_cc1_n3000_v1.delivery_search \
    --training run406 --holdout run407 --guard-ns 1000 \
    --site-guard 4 11500 --site-guard 11 5600 --site-guard 12 2600 \
    --site-guard 19 2280 --site-guard 71 2480 --site-guard 33 1460 \
    --site-guard 72 1460 --site-guard 51 1460 --site-guard 14 1880 \
    --site-guard 10 1460 --site-guard 79 1460 --site-guard 13 1880 \
    --site-guard 17 1460 --site-guard 20 1460 --site-guard 78 1650 \
    --site-guard 30 1460 --site-guard 27 1350 --site-guard 67 1280 \
    --site-guard 38 1280 --site-guard 86 1210 --site-guard 84 3480 \
    --site-guard 44 1670 --site-guard 48 1670 --site-guard 49 1670 \
    --site-guard 42 1670 --site-guard 18 1710 --site-guard 90 1860 \
    --site-guard 43 1360 --site-guard 36 1360 --site-guard 77 1360 \
    --site-guard 68 1360 --site-guard 29 1360 --out holdout.json
python -m examples.v100_cc1_n3000_v1.target_cost run407 --first 0 --last 90 --family gdn_project --wire-ns 0
```

**DERIVED** from those six steps, the median sum of group maxima was
3,108,766 ns. This includes a median 7,949 ns from card release to
command send, which excludes the rest of dispatch and device startup.
The 861,636 ns exchange reservation overlapped 283,086 ns of other
work, leaving 578,550 ns exposed. Median unused reservation to the
last tag was 176,673 ns. Compute medians independently.

**MODEL, not built.** Even with zero network cost, no unused time,
and all 30 recurrent groups free, the busiest rank in each step still
needs 2,112,150 to 2,169,184 ns at unchanged service for the rest.
The family calculation takes the maximum of eight per-rank sums and
allows rank overlap. With the measured exposed wire and all other
groups fixed, the three projection families together would have
1,208,143 ns at the median. These are sensitivities to the selected
work, without any claim of worst-case timing or sustained TPOT.

## Output conversion and fusion on image 8

**MEASURED** run449 took **3.828863 ms** at the median of six
independently restored synthetic CC1 steps. The range was 3.828826 to
3.829673 ms. All 4,368 rank intervals met their deadlines. The smallest
margin was 100 ns. The full comparison included all 248,320 scores,
state, routing, every original transport byte and the additional sums.
The scope and input alternation are the same as run407.

The post kernel converts two packed coefficients through biased FP32
operands and cancels each bias with a fused multiply-add. The original
rounding of the input to binary16 remains in place. This changes 39
expert groups. The first FFN uses its original reader. Run439 supplies
the observations for a 560-clock advance at 77 sends. The earlier values
in runs437 and 438 carry their own measurements.

**MEASURED** service differences below are in ns. For each step, sum
the eight-rank maximum at each selected group, then take the median
over steps. Subtract the control median from the alternative median.
These are separate two-step captures with the same return profile.
The final column includes the whole chain. The other columns need
not add to that value. Small differences may reflect run variation.

| Control | Alternative | Change | Changed groups | Following groups | All groups |
| --- | --- | --- | ---: | ---: | ---: |
| run393 | run434 | Hint expert output | -9,311 | 6,129.5 | -3,126.5 |
| run393 | run435 | Bias conversion | -51,001.5 | 9,580 | -42,868 |
| run393 | run452 | Bias and expanded inputs | -33,243 | -6,264 | -40,665 |
| run393 | run453 | Hint and bias | -23,496 | 27,249.5 | 1,616 |
| run400 | run437 | Bias at 363 clocks | -51,271 | 11,830 | -40,686.5 |
| run402 | run438 | Bias at 432 clocks | -51,192 | 14,258.5 | -36,793 |
| run406 | run439 | Bias at 560 clocks | -50,685.5 | 11,101.5 | -40,911 |
| run393 | run454 | Recurrent weight hint | 29,627 | 10,759.5 | 50,654 |
| run393 | run455 | Recurrent input conversion | 72,170.5 | 33,862 | 121,685.5 |
| run393 | run456 | Recurrent page conversion | 155 | 16,617 | 26,788 |
| run365 | run471 | Fused root and four upper rows | 286,533.5 | -164 | 287,832.5 |
| run365 | run472 | Fused root and two upper rows | 248,779 | -88 | 250,846 |
| run365 | run473 | Fused root and one upper row | 300,501.5 | -257 | 302,105.5 |

The last three alternatives remove 78 launches and repeat the lower
reduction in each consuming warp. The 551-command programs all cost
more than the control. The recurrent series excludes runs431, 433
and 451, where the emitted chain did not establish the requested
layout. Only the corrected programs above contribute observations.

**MODEL** on run439 alone, egglog and CP-SAT reserve 3,830,742 ns.
The replay uses the following empirical allowances. Run449 contributes
no service prices to this solve.

```sh
python -m examples.v100_cc1_n3000_v1.delivery_search \
    --training run439 --holdout run449 --guard-ns 1000 \
    --site-guard 4 11500 --site-guard 11 5600 --site-guard 12 2600 \
    --site-guard 19 2280 --site-guard 71 2480 --site-guard 33 1460 \
    --site-guard 72 1460 --site-guard 51 1460 --site-guard 14 1880 \
    --site-guard 10 1460 --site-guard 79 1460 --site-guard 13 1880 \
    --site-guard 17 1460 --site-guard 20 1460 --site-guard 78 1650 \
    --site-guard 30 1460 --site-guard 27 1350 --site-guard 67 1280 \
    --site-guard 38 1280 --site-guard 86 1210 --site-guard 84 3480 \
    --site-guard 44 1670 --site-guard 48 1670 --site-guard 49 1670 \
    --site-guard 42 1670 --site-guard 18 1710 --site-guard 90 1860 \
    --site-guard 43 1360 --site-guard 36 1360 --site-guard 77 1580 \
    --site-guard 68 1360 --site-guard 29 1360 \
    --site-guard 88 1390 --site-guard 56 1320 --site-guard 21 1290 --out holdout.json
```

**DERIVED** from run449, the median sum of the slowest rank in each
group is 3,067,919 ns. The release-to-send interval accounts for
7,935.5 ns at the median and measures only the first part of dispatch.
The 861,636 ns exchange reservation overlaps 283,086 ns of work,
leaving 578,550 ns exposed. Unused reservation up to the last receipt
has a median of 182,782 ns. Medians are independent.

**MODEL, not built.** With the same measured service, even removing
all exposed exchange and unused time would leave 1,067,919 ns above
the 2 ms objective at the median. A launch count by itself cannot
price a change to the dependent kernels.

## Signed coefficients, shared inputs and the FFN selector

A lower projection warp builds the 32 possible signed five-bit values,
one FP32 value per lane. An indexed shuffle returns the value for
each code, including codes crossing a packed word boundary. All 32
updates remain in order. The output uses the original scaling. The
lookup leaves the first command that reads the sum unchanged. The
search nevertheless requires fresh measurements at every offset.

**MEASURED** differences in median service, in ns, for the same
restored input pair and accounting as the conversion table. The first
three candidates prefetch 80, 160 or 320 blocks of the upper weights.
The lower prefetches request either the first word of every record
or the whole bank. The two-row upper alternatives share an input
vector across adjacent outputs. The gate partitions leave the final
ordered sum and activation to the output warp.

| Control | Alternative | Change | Changed groups | Following groups | All groups |
| --- | --- | --- | ---: | ---: | ---: |
| run435 | run484 | Upper quarter | 3,751.5 | 86.5 | 4,657.5 |
| run435 | run485 | Upper half | 675.5 | 34 | 866.5 |
| run435 | run483 | Upper full | 2,612.5 | 145.5 | 5,642.5 |
| run435 | run492 | Lower first words | -3,070.5 | 10 | -3,417 |
| run435 | run493 | Lower full | 3,729.5 | -97 | 3,762.5 |
| run435 | run491 | Signed lookup | -45,585 | 77.5 | -45,462 |
| run437 | run494 | Lookup at 363 clocks | -46,213 | 70 | -44,494 |
| run438 | run495 | Lookup at 432 clocks | -45,651.5 | -104.5 | -47,165.5 |
| run439 | run496 | Lookup at 560 clocks | -45,226 | -99 | -42,178 |
| run435 | run501 | One upper row, 64 threads | 31,537 | 331.5 | 34,528.5 |
| run435 | run504 | Two upper rows, 32 threads | 111,607 | -74 | 112,843 |
| run435 | run503 | Two upper rows, 128 threads | 49,153.5 | -57.5 | 51,275 |
| run435 | run511 | Whole gate with ordinal selector | -11,215 | -4,564 | -14,151 |
| run435 | run512 | Two gate partitions | 105,594.5 | -7,294.5 | 100,528 |
| run435 | run513 | Four gate partitions | 232,111.5 | -7,855 | 224,343 |

To estimate how much service remains even with free communication,
use the [independent site calculation](SITE_RELAXATION.md). It lets
each group take its fastest observed value without imposing any
compatibility with adjacent groups. This gives an optimistic lower
limit on recombining existing prices. A new kernel or network
partition can change the inputs to this calculation.

Run514 combines the lookup and the ordinal selector. Against run491,
the 39 changed groups saved 4,052.5 ns and the following groups took
10,374 ns more. Total median service rose by 6,033 ns. A search
pricing only the changed operators would miss this interaction.
The combined choice has a distinct identity and no early release.

## Six-step timetable below 3.8 ms

**MEASURED** run499 completed six restored synthetic CC1 steps on
image 8 at 1,380 MHz. The interval from card epoch to the last token
receipt ranged from 3,798,098 to 3,798,388 ns, with a median of
**3,798,154.5 ns**. Each step issued 629 recorded commands per GPU
and 89 live exchanges. The 78 paired exchanges preserved all raw
payloads and appended a sum for the next group. All 4,368 rank
intervals met their deadlines. The smallest margin was 190 ns.
The dense and tied comparisons matched state, payloads, sums, routes,
selected positions, every logit and the winning token. These are
restored steps. Sustained TPOT and worst-case timing remain unverified.

**DERIVED** from those steps, the median sum of group maxima was
3,021,728.5 ns including dispatch. Release to command send accounted
for 7,867.5 ns at the median, before device startup. Of 861,636 ns
of exchange, 283,086 ns overlapped other work and 578,550 ns remained
exposed. The remaining unused reservation to the last receipt had a
median of 197,846.5 ns. Medians are computed separately.

**MODEL** using only run496 service prices, the timetable reserved
3,799,974 ns. The allowances reflect earlier failures. Run497 missed
group 57 by 9 ns. Run498 missed group 81 by 179 ns and group 63 by
353 ns. Both matched the reference, but neither contributes prices.
The run499 holdout is separate from training and allowance selection.

```sh
python -m examples.v100_cc1_n3000_v1.delivery_search \
    --training run496 --holdout run499 --guard-ns 1000 \
    --site-guard 4 11500 --site-guard 11 5600 --site-guard 12 2600 \
    --site-guard 19 2280 --site-guard 71 2480 --site-guard 33 1460 \
    --site-guard 72 1460 --site-guard 51 1460 --site-guard 14 1880 \
    --site-guard 10 1460 --site-guard 79 1460 --site-guard 13 1880 \
    --site-guard 17 1460 --site-guard 20 1460 --site-guard 78 1650 \
    --site-guard 30 1460 --site-guard 27 1350 --site-guard 67 1280 \
    --site-guard 38 1560 --site-guard 86 1210 --site-guard 84 3480 \
    --site-guard 44 1670 --site-guard 48 1670 --site-guard 49 1670 \
    --site-guard 42 1670 --site-guard 18 1710 --site-guard 90 1860 \
    --site-guard 43 1360 --site-guard 36 1360 --site-guard 77 1580 \
    --site-guard 68 1360 --site-guard 29 1360 --site-guard 88 1390 \
    --site-guard 56 1320 --site-guard 21 1660 --site-guard 57 1660 \
    --site-guard 28 1450 --site-guard 89 1280 --site-guard 23 1270 \
    --site-guard 45 1220 --site-guard 63 1990 --site-guard 81 1860 \
    --site-guard 50 1650 --site-guard 40 1460 --site-guard 54 1460 \
    --site-guard 9 1340 \
    --out holdout.json
python -m examples.v100_cc1_n3000_v1.timeline timetable.html --strict examples/v100_cc1_n3000_v1/strict.csv --default run499
python -m examples.v100_cc1_n3000_v1.vertical_pdf examples/v100_cc1_n3000_v1/strict.csv run499 0 timetable.pdf
```

**DERIVED** across the 142 captures in PR 276, selecting the
fastest individual rank independently at each site gives 2,874,825 ns
with all exposed network and unused time removed. Taking a slowest
rank at each site before selecting gives 2,944,215 ns. Even the first
scenario still requires a 32.75% service reduction in the three
projection families if all other groups stay fixed. The 2 ms objective
therefore requires new measurements or a change in the graph. These
relaxations are neither executable schedules nor physical bounds.

## Repeating the schedule and changing the entry kernels

MEASURED on the same restored eight-rank synthetic CC1 workload and
1,380 MHz clocks. The six run499 steps in PR 276 remain the only
qualification for that timetable. A separate 12-step attempt,
run540, produced nine sets of receipts before a retirement fault
during the second exchange of the next step. In run545, extending
that exchange by 256 clocks and removing its 485-clock advance
moved the stop one exchange later, on the eleventh step. A GPU
deadline in group 34 also missed by 12 ns. Exclude both entire
campaigns from the model. No sustained 3.8 ms claim is supported.

The following discovery trials each used one dense and one tied
step. Each step ran 40 layers, 89 live exchanges and 78 appended
returns on image 8. They used the same longer second exchange and
no advance. The measured interval starts at the common epoch and
ends at the last token receipt. These discovery reservations include
extra time for the new code. They exclude restoration and rearming.

| Capture | Entry implementation | Commands per rank | Median sum of group maxima including dispatch (ns) | Median last token (ns) |
|---|---|---:|---:|---:|
| run585 | Original | 629 | 3,019,711 | 4,561,074.5 |
| run551 | Fused | 617 | 3,063,994.5 | 4,563,861.5 |
| run561 | Fused with aligned buffers | 617 | 3,066,591 | 4,563,588.5 |
| run571 | Fused with relocated kernels | 617 | 3,072,326 | 4,563,553 |
| run581 | Both changes | 617 | 3,079,277.5 | 4,563,542 |

DERIVED from matched group receipts, run551 saved 20,046 and
20,294 ns on the first twelve groups against run585. The rest of
the graph cost an extra 63,442 and 65,465 ns. Give each entry
layout separate measured prices including the unchanged suffix.
Shortening the chain alone does not establish a schedule benefit.

The four-row mixer alternatives in runs521, 522 and 523 added
10,231.5, 28,589 and 59,533.5 ns of median group service against
run491. The root-only L2 reader in run530 used 3,020,024 ns with
no advance. The wider L2 reader trials 531 and 532 stopped and
supply no price. Runs591 and 592 met the deadlines but returned
different outputs. Their normalization index was wrong. Neither
is admitted. The sparse scaled-activation trial run603 matched
the reference. Against run491 the ten changed groups added 49,560
ns and total group service increased by 116,638.5 ns at the median.
These are observations over the two inputs. Unchanged groups can
also move with code and data placement.

## Resident kernel set and launch timing

**MEASURED** with the original full-return commands, run587 in the
expanded compilation had 3,088,971 ns median group service. The same
work in run585 took 3,019,711 ns. Both steps of both captures returned
the reference token and state. The 69,260 ns difference means the
expanded build needs its own calibration even for unchanged groups.
The model separates the expanded bank (31), the additional projection
entries (32) and the FFN recoding bank (33). This comparison alone
cannot attribute the difference to any individual cache or compiler
mechanism.

The two corrected lower projections in runs594 and 595 matched the
reference. Their group service medians were 3,047,869 and 3,033,478.5
ns. Run606 for the joint scaled recurrent and sparse input took
3,187,600.5 ns. The FFN post and gate replacements in runs611 and 612
took 3,105,665.5 and 3,120,857 ns. Each median covers one restored
dense and one tied step on the same 40-layer row and includes
dispatch. Different compiled banks limit direct kernel comparisons.

Compiling only the selected entries produced 49 entries in layout 29
and 44 in layout 30, including the unused blank entry. Run621 with
the 629 original commands had 3,017,543.5 ns median group service.
Run631 used 617 commands and took 3,004,860 ns. Their different
discovery reservations gave last receipts of 4,560,978 and
4,600,907.5 ns at the median. The layout-30 reader trials in runs632
and 633 advanced 77 paired readers by 363 and 432 clocks respectively,
keeping group 12 at full return. Their terminal medians were
4,147,558.5 and 4,054,149.5 ns. The model charges the full schedule
including the second exchange's 888-clock retirement.

## Twelve restored steps on the compact entry graph

**MEASURED** on two hosts with eight V100 and N3000 pairs. Each step
restored one synthetic 40-layer CC1 row with 16,384 visible positions
and 2,048 selected. Six dense and six tied inputs alternated. The
clock was 1,380 MHz. The ASU dispatched 617 recorded GPU commands
per rank. Each step included all 89 live exchanges, 78 of them with
an appended result. The terminal was the last of the eight GPU token
receipts. All steps returned the reference state and token. Each
rank met all 91 deadlines on every step. The smallest observed
margin was 23 ns, at FFN group 26.

| Run | Steps | Median (ns) | Minimum (ns) | Maximum and nearest-rank p99 (ns) |
|---|---:|---:|---:|---:|
| run638 | 12 | 3,766,999 | 3,766,890 | 3,767,300 |

The interval excludes restoration and rearming. It measures one
step at a time. Sustained generation, trained weights and a worst-case
time bound remain unverified. Earlier measurements describe the inputs
to an empirical timetable. A 23 ns observation does not establish a
guaranteed margin.

**MODEL** using run634 alone for service times. At the 560-clock
advance, the signed two-row lookup uses a distinct entry bank and
retains the full return at group 12. The CP-SAT end is 3,768,720 ns.
The observed median receipt precedes that reservation by 1,721 ns.
These allowances came from previous trials, including unsuccessful
ones. The holdout compares the resulting plan with a separate run
of that plan. Reproduce it from the repository root with

```sh
python -m examples.v100_cc1_n3000_v1.delivery_search --training run634 --guard-ns 1000 \
  --site-guard 4 11500 \
  --site-guard 11 5600 \
  --site-guard 12 2600 \
  --site-guard 19 2280 \
  --site-guard 71 2480 \
  --site-guard 33 1460 \
  --site-guard 72 1460 \
  --site-guard 51 1460 \
  --site-guard 14 1880 \
  --site-guard 10 1460 \
  --site-guard 79 1460 \
  --site-guard 13 1880 \
  --site-guard 17 1460 \
  --site-guard 20 1460 \
  --site-guard 78 1650 \
  --site-guard 30 1460 \
  --site-guard 27 1350 \
  --site-guard 67 1280 \
  --site-guard 38 1560 \
  --site-guard 86 1210 \
  --site-guard 84 3480 \
  --site-guard 44 1670 \
  --site-guard 48 1670 \
  --site-guard 49 1670 \
  --site-guard 42 1670 \
  --site-guard 18 1710 \
  --site-guard 90 1860 \
  --site-guard 43 1360 \
  --site-guard 36 1360 \
  --site-guard 77 1580 \
  --site-guard 68 1360 \
  --site-guard 29 1360 \
  --site-guard 88 1390 \
  --site-guard 56 1320 \
  --site-guard 21 1660 \
  --site-guard 57 1660 \
  --site-guard 28 1450 \
  --site-guard 89 1280 \
  --site-guard 23 1270 \
  --site-guard 45 1220 \
  --site-guard 63 1990 \
  --site-guard 81 1860 \
  --site-guard 50 1650 \
  --site-guard 40 1460 \
  --site-guard 54 1460 \
  --site-guard 9 1340 \
  --site-guard 34 1520 \
  --holdout run638 --out holdout.json
```

**DERIVED** from run638. The sum of the slowest rank per group has
a median of 3,000,286 ns. Release through command send contributes
7,949.5 ns at the median inside that sum. Later dispatch work remains
inside GPU service. A total of 283,086 ns of the 863,172 ns broadcast
reservation overlapped work, leaving 580,086 ns exposed. The median
unused time through the final receipt was 186,753.5 ns. Medians taken
independently need not add up.

With unchanged network exposure and all unused reservation removed,
the median reduction needed from the projection groups would be
1,580,372 ns. Even removing all network exposure leaves a median
service gap of 1,000,286 ns. Recomputing `site_relaxation` across
166 captures and 536 steps gives 2,832,285 ns with independent
best-rank choices and 2,899,464 ns with per-site slowest ranks.
These deliberately optimistic combinations ignore compatibility
and timing. The 2 ms objective remains open.

### Exclusions and clock alignment

Run635 completed six steps with matching outputs, but the local
collection script reported a syntax error after saving the transport
record. It had been modified while running. Omit the entire campaign.
Run636 extended the six short entrance returns and stopped on rank 7
at the fifth exchange of step nine. Run637 used a rate derived across
sessions. It missed a deadline and stopped at the fifth exchange
of step three. Both campaigns are excluded. Each session restores
its clock settings, so a rate that includes the intervening idle
time need not represent the clock during active operation.

Run638 applied a fixed relative correction per rank before each
restored start. The rates in parts per billion were
`[0, -5, -13, 34, -33, -171, -2, 148]`, the per-rank medians of
active clock fits from runs 621, 631 through 635 and 641. The
reference epoch was the first start in the new session. This
aligns starts without changing group intervals or adding a host
operation between start and terminal. The observation does not
establish the cause of every earlier stop.

### Sparse key placement

**MEASURED** on the same dense and tied pair, with zero advance on the paired returns. The
alternate sparse layout changed the key addressing and kept the
original score order. The ten sparse groups took 625,348.5 ns at
the median for run641 and 611,515.5 ns for run662. The corresponding
runs 491 and 631 took 605,283 and 607,821.5 ns. The compact trial
added 4,143 ns to the median sum of all groups relative to run631.
These numbers include dispatch. The two new banks retain separate
prices and inherit no early reader qualification.

## Selecting a whole recorded program

The command bank determines the compiled kernels and how the GPU
finds them. Its timing can change even if the mathematical operations
and payloads are identical. `bank_search` partitions observations by
command bank on the same physical image and workload. It runs the
ordered egglog and CP-SAT search once for each partition and takes
the best complete plan. The solver cannot borrow a fast FFN from
one partition and a fast recurrent site from another. Each bank
must provide both input classes. Costs within a partition use the
slowest observed rank and step for each matching transition.

### GPU assignments with full returns

**MEASURED** on the same restored 40-layer synthetic CC1 row on eight
ranks at 1,380 MHz. Each run covers one dense and one tied input.
All 89 exchanges finish before their dependent group starts. The
sum of the slowest rank per group includes the recorded launches.

| Run | Physical change from run631 | Median sum of group maxima (ns) | Median last token (ns) |
|---|---|---:|---:|
| run631 | Two lower rows per warp, 32 threads per block | 3,004,860 | 4,600,907.5 |
| run671 | One lower row per warp, 128 threads | 3,027,447 | 4,625,034.5 |
| run673 | Two lower rows per warp, 128 threads | 3,020,119 | 4,544,610.5 |
| run675 | One lower row per warp, 32 threads | 3,091,429 | 4,914,054.5 |
| run677 | One lower row per warp, 64 threads | 3,020,356.5 | 4,721,151 |
| run681 | Place the frequently used kernel code together | 3,025,421.5 | 4,564,842 |
| run691 | Permute channels across the FFN upper, router and gate | 3,018,663.5 | 4,544,956 |
| run711 | Indexed warp lookup for the upper projection | 2,998,775 | 4,566,639 |

Each experiment reserved a different amount of unused time, so
comparing just the final token receipts would give a different
ranking. In run691, 39 FFNs use the new channel order along with
the matching coefficient permutation. The first FFN retains its
original entry layout. Run711 keeps each original accumulation
tree. An upper coefficient with five-bit code k is (k − 8) / 128.
Each of the 32 lanes supplies one exactly representable table value.
The lower projection uses its original signed lookup table.

Reuse the group allowances from run638 to compare all eight full
return programs. The search in this example consumes no measurements
from later experiments with earlier readers.

```sh
python -m examples.v100_cc1_n3000_v1.bank_search \
  run631 run671 run673 run675 run677 run681 run691 run711 \
  --guard-ns 1000 \
  --site-guard 4 11500 \
  --site-guard 11 5600 \
  --site-guard 12 2600 \
  --site-guard 19 2280 \
  --site-guard 71 2480 \
  --site-guard 33 1460 \
  --site-guard 72 1460 \
  --site-guard 51 1460 \
  --site-guard 14 1880 \
  --site-guard 10 1460 \
  --site-guard 79 1460 \
  --site-guard 13 1880 \
  --site-guard 17 1460 \
  --site-guard 20 1460 \
  --site-guard 78 1650 \
  --site-guard 30 1460 \
  --site-guard 27 1350 \
  --site-guard 67 1280 \
  --site-guard 38 1560 \
  --site-guard 86 1210 \
  --site-guard 84 3480 \
  --site-guard 44 1670 \
  --site-guard 48 1670 \
  --site-guard 49 1670 \
  --site-guard 42 1670 \
  --site-guard 18 1710 \
  --site-guard 90 1860 \
  --site-guard 43 1360 \
  --site-guard 36 1360 \
  --site-guard 77 1580 \
  --site-guard 68 1360 \
  --site-guard 29 1360 \
  --site-guard 88 1390 \
  --site-guard 56 1320 \
  --site-guard 21 1660 \
  --site-guard 57 1660 \
  --site-guard 28 1450 \
  --site-guard 89 1280 \
  --site-guard 23 1270 \
  --site-guard 45 1220 \
  --site-guard 63 1990 \
  --site-guard 81 1860 \
  --site-guard 50 1650 \
  --site-guard 40 1460 \
  --site-guard 54 1460 \
  --site-guard 9 1340 \
  --site-guard 34 1520
```

**MODEL** with 863,172 ns exposed for every candidate. Run711 gives
the shortest reservation at 4,046,082 ns, compared with 4,054,914 ns
for run631. The 8,832 ns modeled difference includes alignment and
the worst of both measurements. It is distinct from the 6,085 ns
difference of the measured group service medians.

### Lookup with earlier returns

**MEASURED** on the same dense and tied inputs. The clock advances
apply to 77 of the 78 paired returns. The first such FFN output
at group 12 keeps a full return.

| Capture | Paired advance (6 ns clocks) | Median sum of group maxima (ns) | Median last token (ns) | Minimum margin (ns) |
|---|---:|---:|---:|---:|
| run712 | 363 | 2,999,919 | 4,138,735.5 | 3,791 |
| run713 | 432 | 3,003,802 | 4,045,903.5 | 2,470 |
| run714 | 560 | 3,004,812.5 | 4,001,030.5 | 3,043 |

**MODEL** using the same search and allowances as above, with
runs 632, 633, 634, 712, 713 and 714 as inputs. The two complete
bank schedules are 3,767,718 ns for the upper lookup and 3,773,364 ns
for the compact control. The control here uses three captures. The
earlier schedule for run638 used run634 alone. A matched site keeps
the slowest observation, so the two estimates can differ even at
the same selected advance.

**MEASURED** in the later twelve-step campaigns. Run715 missed
the FFN group 60 deadline by 117 ns. After increasing the allowances
at groups 60, 87 and 35, run716 missed the initial normalization
at group 2 by 537 ns. A revision at groups 2, 37, 53 and 55 in run717
left misses of 61, 57 and 40 ns at groups 16, 76 and 6. Exclude
all three captures from training. No price is recovered from the
other groups of a failed step or from the other steps of that run.

Run718 kept the larger allowances of earlier experiments and increased
the minimum to 1,430 ns. The seven additional per-site allowances
are at groups 60 (1,420 ns), 87 (1,200), 35 (1,180), 2 (1,900),
37 (1,340), 53 (1,280) and 55 (1,240). The minimum supersedes all
but group 2 in this list. To reproduce the holdout, use the run638
command above with `--training run714 run713 run712`, replace
`--guard-ns 1000` with `--guard-ns 1430 --site-guard 2 1900` and
replace `--holdout run638` with `--holdout run718`.

**MODEL** using the three upper lookup observations, the resulting
reservation is 3,787,692 ns. **MEASURED** on 12 restored steps from
epoch through last token, the median was 3,785,806.5 ns. The minimum
was 3,785,762 ns and the maximum and nearest-rank p99 were 3,786,484 ns.
The minimum margin across 8,736 deadlines was 193 ns. All output and
state comparisons passed. The median sum of group maxima including
dispatch was 3,001,093 ns. Despite the full-return result, this bank
did not improve on run638's measured median. Neither result establishes
a bound for long or continuously served sequences.

### Reducing duplicated work per warp

**MEASURED** on the restored full-return dense and tied pair at
1,380 MHz. All changes below retain 617 commands per rank and all
89 live transfers. Each row changes one warp assignment. The
affected groups include all work and dispatch within those groups.
Compare each to the corresponding subset of run631. Every candidate
matched the output, mutable state and transport reference.

| Run | Changed work | Groups | Median change in those groups (ns) | Median sum of group maxima (ns) | Median step (ns) |
|---|---|---:|---:|---:|---:|
| run721 | Four adjacent lanes read consecutive half4 values | 10 sparse | +7,670.5 | 3,010,755.5 | 4,563,482.5 |
| run731 | Two channels share one routing election and activation stream | 39 FFN | +41,165 | 3,057,327.5 | 4,546,059 |
| run741 | Four recurrent rows share the query and key normalization | 30 recurrent | +3,074 | 3,006,863.5 | 4,611,186.5 |

The sparse value grid uses 512 warps in place of 1,024. It performs
the first two levels of the reduction locally. The paired gate uses
289 warps including the route writer, compared with 577 before.
The recurrent grid uses two 16-term relays and 128 warps, compared
with four 8-term relays and 256 warps before. All three retain the
original operand order and use no more than 64 registers per thread.
Reducing repeated work also reduces parallelism. The timings alone
cannot isolate the cause of a slowdown.

**MODEL** adding `run721 run731 run741` to the eight full-return
inputs above gives respective reservations of 4,059,858, 4,104,972
and 4,053,234 ns. The upper lookup remains the minimum. Pricing
one complete bank at a time keeps a useful result on a subset of
sites from being mistaken for a gain on the complete workload.

### Changing how consecutive kernels share work

**MEASURED** on image 8b with eight V100s at 1,380 MHz. These are
restored synthetic 40-layer greedy steps on one dense and one tied
input each. All 89 exchanges complete before the corresponding
reader. Each comparison uses the same 617 commands per rank and the
same logical data as run631, with distinct compiled programs and
separately fitted reservations. The service columns use the slowest
rank at each group. A positive change means more time elapsed.

| Run | Changed computation | Affected groups | Change in affected service (ns) | Total service median (ns) | Last receipt median (ns) |
|---|---|---:|---:|---:|---:|
| run753 | Compute and reuse normalized values in the first command | 78 folded | +127,242 | 3,129,742 | 4,729,868.5 |
| run762 | Compute three causal history terms before the upper projection | 28 recurrent | +8,639 | 3,021,201 | 4,771,324 |
| run772 | Reuse four rotated queries over two sets of eight keys | 10 sparse | +7,870 | 3,008,107 | 4,737,485.5 |
| run801 | Request the next lower weights before broadcast | 78 folded readers | +1,413.5 | 3,007,492.5 | 4,746,560.5 |

Run753 removes repeated half rounding in the lower projection by
recomputing the inverse independently in each writer. Run762 passes
the ordered prefix and fourth coefficient in an extra 8 KiB buffer
per affected site. The remaining mixer roots use the same compiled
program with a null history argument. Run772 halves query normalization
work but also halves the number of warps computing scores. In run801
each of 78 producers requests the first KiB of each of 260 immutable
coefficient rows for its successor. The folded subtotal covers the
readers. The total includes the issuing commands as well. The whole
step and the changed groups can move by different amounts. Run752
failed the transport counter requirement and supplies no data.

**MODEL** adding these four captures and runs721, 731 and 741 to the
eight full-return inputs in the bank search above gives 4,175,748 ns,
4,071,630 ns, 4,053,378 ns and 4,054,038 ns for the four new programs
in table order.
The lowest reservation among the fifteen programs remains 4,046,082 ns
for run711. Only the full-return paths are qualified by this comparison.

### Measuring the mixer before changing the partition

**MEASURED, diagnostic only** in run782 on the same two restored
inputs and eight ranks. One thread in the first block of each kernel
sampled its local GPU timer. Across the 78 repeated groups, the median
of the 16 rank and step totals from residual entry to upper projection
entry was 697,856 ns. Including the upper projection through entry to
the next kernel gave 1,048,576 ns. These entry differences include
instrumentation, vary in units of 1,024 ns and cannot be subtracted
from an uninstrumented end-to-end result as an offload benefit.
Both run782 and the unfinished diagnostic run781 stay out of the
price table.

### Retiming the 617 commands

**MEASURED** on eight V100s at 1,380 MHz and eight N3000s on image 8b.
Run795 alternated six dense and six tied restored synthetic CC1 steps.
Each used 40 layers, 16,384 visible and 2,048 selected positions.
From the common epoch to the last GPU token receipt the range was
3,765,040 to 3,765,351 ns, with a median of **3,765,162.5 ns**.
The minimum margin across 8,736 rank deadlines was 46 ns. The 89
broadcasts per step retained all 31,813,888 raw bytes and 78 appended
sums per rank. Restoring inputs and collecting outputs took place
outside the interval. This experiment establishes neither sustained
TPOT nor an absolute bound.

Egglog constrains the incoming and outgoing implementations. CP-SAT
selects among the observed edges in runs638 and 634 at the same
front end. Retain the 6 ns clock, sender floors and all group guards.
The per-rank epoch corrections in parts per billion were
`[0, -42, -16, 105, -71, -164, 7, 198]`. Replay matches each budget,
release, arm and the scheduled 3,766,800 ns period on all 12 steps.

```sh
python -m examples.v100_cc1_n3000_v1.delivery_search --training run638 run634 --guard-ns 780 \
  --site-guard 4 11500 \
  --site-guard 11 5600 \
  --site-guard 12 1650 \
  --site-guard 5 1450 \
  --site-guard 8 1650 \
  --site-guard 2 1280 \
  --site-guard 90 1260 \
  --site-guard 89 1750 \
  --site-guard 49 1430 \
  --site-guard 48 1100 \
  --site-guard 24 1030 \
  --site-guard 43 1030 \
  --site-guard 37 990 \
  --site-guard 58 890 \
  --site-guard 34 890 \
  --site-guard 81 1220 \
  --site-guard 68 1220 \
  --site-guard 80 1450 \
  --site-guard 45 1090 \
  --site-guard 57 1090 \
  --site-guard 65 1090 \
  --site-guard 38 950 \
  --site-guard 27 1350 \
  --site-guard 41 1350 \
  --site-guard 70 1100 \
  --site-guard 61 990 \
  --site-guard 33 990 \
  --site-guard 59 1320 \
  --site-guard 60 2230 \
  --holdout run795 --out holdout.json
```

Runs791, 792 and 793 had one, two and two late groups respectively.
The largest misses were 286, 56 and 210 ns. Run794 stopped during
the sixth step at group 60. None supplies a cost. Their failures
informed the empirical guards used for run795.

**DERIVED** from the 12 steps, with medians taken separately.
The sum of the slowest rank per group was 3,005,756 ns. It includes
7,898.5 ns from card release to command send. Later dispatch work is
part of the GPU intervals. The network reservation was 863,172 ns,
including 283,086 ns of overlap, leaving **580,086 ns exposed**.
Unused reservation through the last receipt was 179,399 ns.
The 1,836.5 ns improvement over run638 came from a shorter timetable.
Median GPU service actually rose by 5,470 ns.

The 2 ms objective remains open. Even with every unused interval and
all communication removed, run795 would need to save 1,005,756 ns
of service at the median. Across 185 captures and 594 steps,
`site_relaxation` gives 2,824,882 ns with independent fastest ranks
or 2,893,206 ns using the slowest rank of each chosen group.
These optimistic sums ignore compatibility and all network exposure.
They show why the current menu needs new implementations.
