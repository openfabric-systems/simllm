# Eight V100s with all 40 output projections

For the latest GPU measurements and graph search, use the
[adaptive selector and 91-group timetable](TIMETABLE.md).

**MODEL, combined design unbuilt.** Use `matched_bulk` to replay this earlier placement.
Its period is **4.372816 ms** for one greedy Qwen4-35B-A3B decode row
with 16,384 visible positions and 2,048 selected. The model charges all 258
GPU entries, including launches, in 91 groups. Each of the 30 GDN and
10 sparse layers selects the bulk output kernel. The median-based schedule
missed at least one GPU deadline in every independent trial.

**MEASURED GPU deadlines.** For an experimental guard use `guard_1280`
at **4.588736 ms** (model, combined design unbuilt). All **27,300**
windows met their deadlines over three independent captures. The
smallest observed margin was 99 ns. A tighter 4.560272 ms schedule
missed one FFN deadline by 36 ns in 9,100 fresh windows.

## Reproduce the choice

From the repository root, run the following with Python 3.10+ and NumPy.

```sh
python -m examples.v100_cc1_n3000_v1.matched
python -m examples.v100_cc1_n3000_v1.calibrated --profile matched_mixed --out build/mixed
python -m examples.v100_cc1_n3000_v1.calibrated --profile matched_bulk --sensitivity
python -m examples.v100_cc1_n3000_v1.calibrated --profile guard_1280 --out build/guard
```

The [acquisition report](matched.py) reads [per-trial timings](matched_trials.csv)
and [frozen windows](matched_windows.csv). The [selector](projection.py)
learns prices **only** from the `matched` rows. The [replay](staging.py)
retimes the same dependencies as the [earlier staging model](STAGING.md).
It uses 12 GB/s per rank, zero staging lead, measured N3000 full-input router
and top-eight service, and waits for the whole projection before transfer.
Each schedule exports 5,432 packet reservations per rank across four planes.
Live traffic, the general mixer, remote visibility and full token execution
remain unverified.

### MEASURED on eight V100s

We used synthetic inputs with fixed 1,005 MHz SM and 877 MHz memory clocks.
One rank on each card ran the same schedule. Each hardware session ran
autonomously from its start to its final tag. Host preparation, verification
and re-arming between trials are outside the measured interval.

The two arms share all 91 release times from the 4.381728 ms reference,
combining each projection with its preceding group. Each arm ran four
warmups, then 100 retained trials in 50 four-trial blocks. Each block was
peer/bulk/bulk/peer or the reverse, chosen with Python Random seed 261.

* **Bulk** uses the supplied `s2p4096`, 1,024 blocks of 128 threads.
* **Peer** uses `peer_nvrtc`, a reconstruction with 4,096 blocks of 32 threads.
  It reuses the signed Q4 evaluator, rotates weights and scales so that the
  local destination comes last, and restores destination order on store.
  The original `peer1f1p0` PTX was unavailable. Its performance is unknown.

In both arms the projection consumes the actual preceding recurrence or
attention output. All 64,000 retained projection results in the matched
capture agreed byte-for-byte with a CPU reference and the corresponding
site's baseline, including input agreement. Other group inputs are fixtures.
This tests the producer-to-projection link. It does not establish full model
correctness or early visibility of individual cells.

For each group, take the maximum release-to-final-tag duration over eight
ranks. Sum the 91 maxima per trial. The peer arm added **228.187 µs**
on average across paired block means (standard error 2.347 µs). It was
slower in all 50 blocks, with differences from 197.834 to 258.174 µs.
This statistic excludes gaps and may select different slowest ranks.

### MODEL, combined design unbuilt

For each group occurrence, take the median of 100 maxima and round up
to a 16 ns tick. `matched_mixed` compares both projection choices at
each site and keeps the bulk arm for all shared controls. With fixed
publication at completion and serial sites, minimizing each rounded
duration independently minimizes the period. Ties favor bulk. The
selection is limited to these two implementations and this placement.
The peer-only comparison uses its own controls.

| Profile | Model period, ms | Price source |
| --- | ---: | --- |
| `matched_bulk`, `matched_mixed` | 4.372816 | All 40 sites bulk |
| `matched_peer_nvrtc` | 4.599856 | All 40 sites reconstructed peer |
| `bulk_repeat` | 4.336544 | 36 matched bulk trials repeating the plan |
| `bulk_switch` | 4.381648 | 64 matched bulk trials switching plans |
| `mixed_guard` | 4.540688 | Each selected group's observed maximum + 752 ns |
| `guard_960` | 4.559760 | Same maxima + 960 ns |
| `guard_1280` | 4.588736 | Same maxima + 1,280 ns |
| `guard_focused` | 4.560272 | 960 ns guard with 512 ns more for vocabulary selection |

The conditional profiles are sensitivity cases. Price each group once.
The 40 output projections, their local transitions and dispatch are
already in `gdn_project` and `sparse_project`. Adding the earlier proxy
again double counts them. Use `calibrated.parameters` to change a price
or remove it with `None` before substituting a new graph.

Reducing inclusive service by 10% in one family at a time saves 98.512 µs
for the FFN pairs, 89.520 µs for the GDN groups and 87.696 µs for the
sparse groups. Applied to all three together, a 21% reduction gives
3.804352 ms and 22% gives 3.785232 ms. These are model scenarios on
the unbuilt design. Launch-inclusive improvements require more than
the same percentage improvement in a kernel body alone.

## Hardware deadlines

Every row covers 100 retained trials, 91 windows each, on all eight ranks.
The timetable column is **MODEL, combined design unbuilt**. Other columns
are **MEASURED GPU**. The final column is the smallest deadline minus
observed finish across the entire row. A negative margin is a miss.
For each trial the finish is the release rounded up to a 6 ns hardware
slot plus the maximum of the eight durations. A finish on the deadline
counts as on time. The 218-entry controls exclude the 40 projections
from the physical windows and keep their modeled costs in the timetable.

| Capture | Arm | Model ms | Late groups / 9,100 | Trials late / 100 | Min margin ns |
| --- | --- | ---: | ---: | ---: | ---: |
| Cross, 218 entries | Peak | 4.491888 | 66 | 41 | −1,042 |
| Cross, 218 entries | Peak + 752 ns | 4.560304 | 1 | 1 | −119 |
| Solo, 218 entries | Peak + 752 ns | 4.560304 | 0 | 0 | 98 |
| Matched | Bulk | 4.381728 | 3,935 | 100 | −3,291 |
| Matched | Reconstructed peer | 4.381728 | 6,569 | 100 | −8,848 |
| Retimed | Bulk | 4.372816 | 4,507 | 100 | −2,795 |
| Retimed | Reconstructed peer | 4.599856 | 4,327 | 100 | −2,353 |
| Mixed | Optimized, all bulk | 4.372816 | 2,599 | 100 | −3,134 |
| Mixed | Guarded | 4.540688 | 4 | 4 | −121 |
| Twin | Copy A | 4.540688 | 2 | 2 | −791 |
| Twin | Copy B | 4.540688 | 7 | 6 | −429 |
| Steady | One guarded plan | 4.540688 | 0 | 0 | 296 |
| Margin | Near | 4.559760 | 0 | 0 | 189 |
| Margin | Wide | 4.588736 | 0 | 0 | 99 |
| Reverse | Wide | 4.588736 | 0 | 0 | 346 |
| Reverse | Near | 4.559760 | 2 | 2 | −351 |
| Target | Wide | 4.588736 | 0 | 0 | 591 |
| Target | Focused | 4.560272 | 1 | 1 | −36 |

The first margin comparison registered the near plan first. Reverse
registered the wide plan first while preserving warmup and trial order.
The near plan's two misses were both in `vocab_pick`. The target run
therefore gave that group 512 ns extra in `guard_focused`, with all
other prices unchanged from `guard_960`. This fits 32 ns inside the
original 4.560304 ms timetable. The target capture warmed and registered
the wide arm first. Its trials were held out from the adjustment. All
these margins are empirical and cannot establish a worst-case bound.

## Why consecutive trials alternate

The original mirrored trial order confounded parity with plan reuse.
For both crossover experiments we shuffled 25 copies each of AA, AB,
BA and BB with seed 261. The experiment retained acquisition order
and the hardware's warm-reuse flag. This separates three binary factors
with observations in all eight combinations. For each factor we average
the four within-stratum differences, weighting the other two factors'
combinations equally. The outcome is summed maximum GPU group time.

| MEASURED contrast in µs | Switch minus repeat | Global even minus odd | Within-arm even minus odd |
| --- | ---: | ---: | ---: |
| Cross, guarded | 24.843 | 0.269 | 0.652 |
| Cross, peak | 35.620 | 0.042 | 1.335 |
| Twin A | 40.436 | −0.524 | 0.409 |
| Twin B | 44.487 | −2.965 | 3.318 |

The two twin plans used the same kernels, addresses and releases under
different plan identities. Switching was still associated with longer
service. Reversing registration in the margin experiment left the large
gap between the two arms intact. The hardware mechanism remains open.
Use the repeat and switch profiles to explore this sensitivity. The
model applies no fixed even/odd correction.

The aggregate predictions can be close while individual windows miss.
For example, the retimed bulk arm has a 2,969.416 µs total snapped budget
and a 2,974.703 µs median measured sum, a 0.18% shortfall. Every trial
had misses. The mixed arm uses the same bulk timetable and a different
neighboring plan. Its median measured sum is 2,944.915 µs and it still
has misses in every trial. Keep the experimental context when comparing
alternative schedules.
