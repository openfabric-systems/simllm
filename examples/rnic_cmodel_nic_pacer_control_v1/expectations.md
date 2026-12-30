# Pre-registered expectations: RNIC C-facade control events and multi-QP NIC pacer (`BACK-55`, `BACK-56`)

Study ID: `rnic_cmodel_nic_pacer_control_v1`
Tasks: `BACK-55`, `BACK-56`
Calibration claim: `false` (mechanism completeness and evidence-class restatement against existing `cx5_100g` and `cx7_400g` profiles; no new silicon campaign is claimed).

## Scope

1. **`BACK-55` (remaining half):** route control-event kinds (`RNIC_CM_EVENT_RATE_UPDATED`, `RNIC_CM_EVENT_PFC_PAUSED`, `RNIC_CM_EVENT_PFC_RESUMED` on `rnic_cm_event`, plus `RNIC_CM_PACKET_CNP` and `RNIC_CM_PACKET_PFC` on `rnic_cm_rx_packet`) to the transmit rate-control and pause gates under the picosecond trace-determinism contract, keeping `RNIC_CM_EVENT_ECN_MARKED` refused (`ANOM-07`, `ANOM-16`), `pfc_enabled == 0` profiles failing closed (`ANOM-08`), and every ABI v1 struct size and offset unchanged.
2. **`BACK-56` (remaining half):** add shared per-NIC transmit pacer arbitration (`RnicNicPacer` / `rnic_cm_nic_pacer` + `rnic_cm_create_on_nic`) across multiple QPs of one endpoint with round-robin fairness, caller-order independence, zero `late_releases`, and work-conserving idle-capacity borrowing, and restate `kConnectX5_100G.evidence.rx_pps_per_nic` (`9,650,000` pps) from `calibrated-opaque` to `declared` while demonstrating both `tx_pps_per_nic` (`16.70 Mpps`) and `rx_pps_per_nic` (`9.65 Mpps`) binding across multi-QP cells where no per-QP ceiling binds.

## Registered evidence classes

All quantitative expectations, exact closed-form timestamps, fatal guards (`G1..G6`), exact oracles (`E1..E5`), prospective behavioral instances (`B1..B6`), and fail-closed refusal controls (`R1..R6`) are frozen in [expectations.json](expectations.json) prior to implementation and execution, and scored in separate classes without summing across classes.
