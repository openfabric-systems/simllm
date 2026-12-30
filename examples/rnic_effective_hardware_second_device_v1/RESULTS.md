# Results: Second-Device and Endpoint-Identity Effective-Hardware Snapshot (`rnic_effective_hardware_second_device_v1`)

## Verdict and Provenance

- **Verdict**: `PASS` (`void: false`, `calibration_claim: false`)
- **Governing task**: `BACK-50` (`Completeness; P1; M`) in `docs/modules/backends.md`
- **Pre-registration freeze commit**: `c96570548f0c6520ab3550a9e9f2068df5a7e720`
  (committed before implementation and before `run1`)
- **Frozen `expectations.json` SHA-256**:
  `198de521d8b3fd76f569817b441647d3f187e0f0fc220ccec5392656202dd7e4`
- **Scored execution (`run2`)**: commit `f0b267c2dd98317c3f02d508c15c0aa91e3c2851`,
  tracked `results.json` SHA-256
  `74c1cecba336894e3c282f82a39d7acd88279b02c2c5ae9cfd6eb85b159d568f`

### Attempt Chronology Disclosure

1. **`run1` (`VOID`, preserved untouched outside the repository)**: executed at
   commit `0ca5ba982ee8d5d62647e552aa95e00fc50bb0e0` (`results.json` SHA-256
   `56b7abd0dff9f63b2e5148429d07ad1300f4ee9203249aa26bae8c045ceacd79`). Fatal
   guard `G5` failed (`5/6` fatal guards) solely because the study driver
   invoked `examples/rnic_gpu_endpoint_v1/run_study.py --check` without its
   required `--out` directory argument and `SIMLLM_WAVE17_RUN_ROOT` environment
   variable. All `4/4` exact-oracle rows, `7/7` prospective behavioral
   instances, and `30/30` prospective malformed-block rejection mutations
   already passed in `run1`.
2. **`run2` (`PASS`)**: commit `f0b267c2dd98317c3f02d508c15c0aa91e3c2851`
   passed `--out` and `SIMLLM_WAVE17_RUN_ROOT` to the `BACK-46` `--check`
   subcommand with zero edits to library or schema code and zero changes to
   `expectations.json`. Every hash and evaluation in `run2` reproduced `run1`
   exactly while satisfying `6/6` fatal guards (`11/11` native CTest and `35/35`
   `rnic_gpu_endpoint_v1 --check` rows).

## Evidence Classes (Reported Strictly Separately, Never Summed)

| Evidence class | Passed / Total | Status |
|---|---:|---|
| Fatal guards (`G1..G6`, unscored) | `6 / 6` | Held |
| Exact-oracle rows (`E1..E4`) | `4 / 4` | Pass |
| Prospective behavioral instances (`B1..B7` across `BF1..BF3`) | `7 / 7` | Pass |
| Prospective malformed-block rejection mutations (`M01..M30`) | `30 / 30` | Pass |

### 1. Fatal Guards (`G1..G6`, `6/6` Held, Unscored)

- **`G1`**: `expectations.json` matched frozen SHA-256
  `198de521d8b3fd76f569817b441647d3f187e0f0fc220ccec5392656202dd7e4`, and
  freeze commit `c96570548f0c6520ab3550a9e9f2068df5a7e720` was verified as an
  ancestor of `run_commit`.
- **`G2`**: Every unattributed `v1`, `v2`, `v3`, and `bypass` effective-hardware
  and session-config digest plus `examples/rnic_gpu_endpoint_v1/results.csv` and
  `examples/rnic_session_records_v1/results.json` remained byte-for-byte
  identical to its frozen baseline.
- **`G3`**: All `100` existing `examples/rnic_records_v3` rejection-corpus rows
  (`N001..N100`) were rejected by both the C++ and Python validators with `0`
  unexpected accepts and `0` parity disagreements.
- **`G4`**: All `8` valid attributed and shared-fabric `GpuDevice` fixtures
  (`v1_attributed_rnic_only`, `v1_attributed_shared_gpu_nomem`,
  `v1_attributed_shared_gpu_owned_mem`, `v3_host_bounce_ungranted`,
  `v3_host_bounce_granted`, `v3_gpu_direct_ungranted`, `v3_gpu_direct_granted`,
  and `v3_bidirectional_grants_two_gpus`) passed native C++ validation and
  round-tripped through `rnic_session_config_from_json` into recursively
  immutable `MappingProxyType` and `tuple` trees matching the emitted JSON
  exactly.
- **`G5`**: All `11/11` native `simllm/backends/rnic` CTest targets compiled
  under `-Wall -Wextra -Wpedantic -Werror` and passed, and
  `examples/rnic_gpu_endpoint_v1/run_study.py --check` reproduced all `35`
  `BACK-46` rows (`10/10` scored relation instances).
- **`G6`**: Clean git worktree before and after execution with zero writes
  outside `--output-dir`.

### 2. Exact-Oracle Rows (`E1..E4`, `4/4` Pass)

- **`E1` (Unattributed byte-identity)**:
  - `v1_structural_effective_sha256`:
    `a9732c130d2ed0075668c7ee1f77c742492ca059f1c50b1ca35c078799deaa9c`
  - `v1_structural_config_sha256`:
    `69f20997fede3a9a00b386a5a0412f948dba5bc1b6eb0c7e93d6d6dd85e01d0c`
  - `bypass_config_sha256`:
    `c750be3ba90023987478e6ecd111ee70ad90c02f669470e547ef252e047afc2b`
  - `v2_effective_sha256`:
    `4a94c6ec23c0af9a18524d33dbb3127dd1d4cde4dcfced7e972fdb1dda5dfebf`
  - `v3_host_effective_sha256`:
    `4ffabebbb9c6f5aace706f241af030b95c286c607a6e4f9e39a146e5065dfa17`
  - `v3_proxy_effective_sha256`:
    `a9cc2fa1df269f75d6c8d48ba27bff81dd5c65f086ea9c4fe3f3eaadb264cee3`
  - `v3_gpu_effective_sha256`:
    `cd4da0c3635006ce3a02f1a19b1ecd1700ca92fa6758ee87a77bccca6f15c4ad`
- **`E2` (`rnic_records_v3` corpus)**: `100` mutations, `0` unexpected accepts,
  `0` C++ and Python parity differences.
- **`E3` (Native-to-Python round-trip)**: `8/8` valid attributed and
  second-device fixtures accepted natively, recursively frozen in Python, and
  equal field for field.
- **`E4` (`BACK-46` arm projections)**: `v3_gpu_direct_granted` projected
  `dma.gpu_devices[0].memory.allocations[0].endpoint == "gpu_memory"` and
  `peer_read_grants == [920]`, `v3_host_bounce_granted` projected
  `"host_pinned_memory"`, and `v3_gpu_direct_ungranted` omitted
  `peer_read_grants` rather than emitting an empty array.

### 3. Prospective Behavioral Instances (`B1..B7` across `BF1..BF3`, `7/7` Pass)

- **`BF1` (Endpoint identity hash discrimination)**:
  - **`B1`**: Changing `PcieFabricConfig::host_endpoint_id` (`4000 -> 4010`)
    moved `hardware_config_sha256` from
    `3e5d024f38ed5fe3118b77b2130dc03beccf4fbdd65abf9e7054363573e570ab` to
    `8c59dbdbd9e182236b2a4304d77f2eaaa18eb4ee23f12d57322dbe6087c4eac1`.
  - **`B2`**: Changing `RnicDmaConfig::fabric_endpoint_id` (`4001 -> 4011` vs
    unattributed `0`) produced three distinct digests (`3e5d024f...`,
    `0c966df5...`, `02dfab8f...`).
  - **`B3`**: Changing `GpuDeviceConfig::endpoint_id` (`4002 -> 4012`) moved the
    digest to `2d005fbaf9a51c3d99842e7b3b4544ad49890decd79b091274658abbb161e0df`.
- **`BF2` (Peer-grant WQE legality discrimination and canonical order)**:
  - **`B4`**: Granting vs withholding `peer_read_grants` on `BACK-46`
    `host_bounce` (`adc307bf...` vs `2b3331c2...`) and `gpu_direct`
    (`f8eba5e5...` vs `3e5d024f...`) separated every legal/illegal pair in
    `hardware_config_sha256`.
  - **`B5`**: Permuting unsorted `peer_read_grants` sets produced identical
    canonical sorted arrays and digests on both GPU (`c3e3cce7...`) and RNIC
    (`89e55343...`) memory owners while distinguishing distinct grant sets.
- **`BF3` (Shared-fabric `GpuDevice` composition and lifecycle)**:
  - **`B6`**: Mutating each of `gpu_id`, `requester_id`, `endpoint_id`,
    `ordering_domain`, `memory.device_owner_id`, region `mkey`, and
    `memory_scope` (`shared -> owned`), as well as `memory.enabled`
    (`false -> true`), produced pairwise-distinct `hardware_config_sha256`
    values across all axes.
  - **`B7`**: Attaching two `GpuDevice`s (`endpoint_id` `4002` and `4003`) in
    forward vs reverse construction order produced identical canonical JSON and
    SHA-256 (`be65fb3d6a66e331daf980c7d7558bbca83bce60b2427ed3a06cfcc91085571c`),
    and destroying an attached `GpuDevice` restored the pre-attachment RNIC
    digest (`7c1846f7470087e3fdd8c6e4cf9aa405b330fa9f76eab39d77641219126aa5fe`).

### 4. Prospective Malformed-Block Rejection Mutations (`M01..M30`, `30/30` Pass)

All `30` canonical JSON mutations covering zero or overflowing endpoint IDs,
missing or colliding `host_endpoint_id`, RNIC ownership of `gpu_memory`,
empty/zero/self/unsorted/overflowing `peer_read_grants`, empty or non-shared or
unattributed `dma.gpu_devices`, unsorted or colliding GPU `endpoint_id` and
`ordering_domain` values, malformed GPU memory blocks and non-`data_region`
allocations, shared-registry mismatches, `device_owner_id` and `allocation_id`
collisions across a shared `VirtualHostMemory`, disabled memory-path
allocations, and stale `hardware_config_sha256` envelopes were rejected by both
`validateRnicSessionConfigRecord` and `rnic_session_config_from_json`
(`a_native == 0` and `a_python == 0` on `30/30` rows, `0` parity diffs).

## Reproduction

```bash
python3 examples/rnic_effective_hardware_second_device_v1/run_study.py \
  --output-dir "${SIMLLM_DATA_ROOT:?set SIMLLM_DATA_ROOT}/back50_runs/repro"
```
