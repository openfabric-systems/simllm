# How much faster must a new program be?

`site_relaxation` asks whether rearranging the recorded prices of the
same 91 serial groups could possibly reach a target. It uses complete
eight-rank, 40-layer synthetic CC1 traces with 89 live exchanges, 16,384
visible positions and 2,048 selected. Each group is charged from release
through its tag, including dispatch. The calculation sets exposed exchange
time, alignment and unused reservation to zero. These are DERIVED
sensitivities. They do not measure a step or set a hardware speed limit.

```bash
python -m examples.v100_cc1_n3000_v1.site_relaxation
python -m examples.v100_cc1_n3000_v1.site_relaxation run136 run407 --target-ns 2000000
```

The default uses all complete captures in `strict.csv`. Pass capture names
to restrict the set. Each site can use its cheapest observation across
images and command layouts, ignoring compatibility with its neighbors.
Historical observations may include profiles since excluded from scheduling.
This relaxation never exports prices or an executable calendar.

| Scenario | Minimum taken separately at each site |
| --- | --- |
| `single_rank` | Fastest individual rank in any recorded step |
| `rank_max` | Fastest step after taking the slowest of eight ranks |
| `capture_max` | Cheapest capture after taking its worst rank and trial |

Sum the minima to get `service_ns`. If even `single_rank` exceeds the target,
rearranging the existing observations at those boundaries cannot suffice.
New programs, a different partition or a faster measurement can change the result.

Each family holds every other group at the same optimistic price. Divide
the total deficit by that family's service to obtain `required_cut_pct`.
A value above 100 means the target remains out of reach even if that
family costs zero. The remaining deficit is `shortfall_if_free_ns`.
Each projection family includes the mixer in its group where present.
`all_projections` combines the FFN, recurrent and sparse groups. The
other groups include the vocabulary and token commit. The combined
rows are separate scenarios and should never be added to the family rows.

## Worked sensitivity

Run `python -m examples.v100_cc1_n3000_v1.site_relaxation run407` to
restrict the calculation to one historical capture. Its `single_rank`
sum is 2,997,875 ns. Even after removing the entire exchange charge
and all unused time, that leaves 997,875 ns to cut for a 2 ms target.

| Only groups allowed to improve | DERIVED service ns | Required cut | Shortfall if free, ns |
| --- | ---: | ---: | ---: |
| FFN | 1,290,045 | 77.35% | 0 |
| Recurrent | 921,864 | 108.25% | 76,011 |
| Sparse | 580,238 | 171.98% | 417,637 |
| All three projections | 2,792,147 | 35.74% | 0 |
| All groups | 2,997,875 | 33.29% | 0 |
