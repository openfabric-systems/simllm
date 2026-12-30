# Pre-registered expectations: RNIC golden C-model DPI-C boundary and stimulus trace replay (`BACK-59`)

Study ID: `rnic_cmodel_dpic_replay_v1`
Tasks: `BACK-59`
Calibration claim: `false` (RTL UVM reference boundary, DPI-C import package, and transaction-by-transaction trace replay and counter comparator over the existing golden C model; no new silicon campaign is claimed).

## Scope

1. **SystemVerilog DPI-C import declarations and zero-padding C shim (`BACK-59`):** provide an IEEE 1800-2017 SystemVerilog DPI-C import header (`rnic_cmodel_dpi.svh`) paired 1-to-1 with an ISO C11 and C++17 `extern "C"` shim (`rnic_cmodel_dpi.h` and `rnic_cmodel_dpi.cpp`) using only portable DPI-C types (`chandle` mapped to `void*`, `string` mapped to `const char*`, `int` mapped to `int32_t`, `int unsigned` mapped to `uint32_t`, `longint unsigned` mapped to `uint64_t`, and explicitly padded flat structs with zero unpacked arrays), leaving every existing ABI v1 struct size, field offset, and `rnic_cm_trace` byte in `rnic_cmodel_c.h` unchanged.
2. **Append-only stimulus trace reader and transaction-by-transaction comparator (`BACK-59`):** replay recorded facade traces through the DPI-C boundary, comparing picosecond timestamps, observed transition payloads, and all 68 hardware and pipeline counters (`25` in `rnic_cm_counter_set` plus `43` in `rnic_cm_nic_counter_set`) transaction by transaction, localizing any timestamp, field, transition, or counter divergence to the exact 1-based first differing line, preserving prefix-compatible append-only trace semantics, and running in the native CTest gate from a strict ISO C11 driver without requiring a SystemVerilog simulator.

## Registered evidence classes

All quantitative expectations, fatal guards (`G1..G6`), exact oracles (`E1..E5`), prospective behavioral instances (`B1..B4`), and fail-closed refusal controls (`R1..R6`) are frozen in [expectations.json](expectations.json) prior to implementation and execution, and scored in separate classes without summing across classes.
