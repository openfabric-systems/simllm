"""Run GOAL schedules on the packet-level RNIC profiles and parse results.

``htsim_rnic`` (built from the htsim submodule) executes a binary GOAL over
one of the wired fidelity profiles: ``rnic-nn`` (packetized null-network
manifold), ``rnic-nn-fluid`` (continuous fluid manifold), ``rnic-cn``
(explicit-rate collective network over a two-tier ns-tm3 Clos). A run is
valid only if the simulator reports ``physical_quiescence=verified``.

Binary discovery order: ``SIMLLM_HTSIM_RNIC`` environment variable, then
the single- or multi-configuration ``build/htsim`` CMake layout under the
repo root, then ``PATH``.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from simllm._native import cmake_binary_candidates, find_native_binary
from simllm.backends._child_process import (
    prepare_owned_child_runtime,
    run_owned_process,
)
from simllm.core import (
    PrecisionConfig,
    check_precision_selection,
    network_level_for_profile,
)

RNIC_PROFILES = ("rnic-nn", "rnic-nn-fluid", "rnic-cn")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_BUILD_ROOT = _REPO_ROOT / "build" / "htsim"
_GOAL_FINISH_RE = re.compile(r"^Maximum finishing time at host \d+: (\d+)(?:\s|$)")


def find_htsim_rnic() -> Path | None:
    return find_native_binary(
        "SIMLLM_HTSIM_RNIC",
        "htsim_rnic",
        cmake_binary_candidates(
            _DEFAULT_BUILD_ROOT, "htsim_rnic", subdirectory="datacenter"
        ),
    )


@dataclass
class HtsimRnicConfig:
    """Arguments for one ``htsim_rnic`` GOAL run."""

    goal_bin: Path
    profile: str
    #: endpoint link capacity in bits per second (htsim_rnic convention)
    linkspeed_bps: int
    completion_csv: Path | None = None
    #: two-tier Clos topology file (rnic-cn only; omitted = generated Clos)
    topology: Path | None = None
    #: extra raw flags, e.g. {"-rnic_cn_margin_ppm": "900000"}
    extra_flags: dict[str, str] = field(default_factory=dict)
    #: regression-only negative control; production runs must retain False
    unsafe_disable_child_lifetime_binding: bool = False
    #: optional explicit fidelity surface checked against the profile spelling
    precision: PrecisionConfig | None = None
    #: control admission protection on rnic-cn; none preserves the pinned command
    control_recovery: Literal["none", "headroom"] = "none"
    #: physical deadline probes for missing DATA; none preserves legacy retries
    data_recovery: Literal["none", "deadline", "exponential"] = "none"
    #: control windows after a retry's serialization end before its next probe
    retry_probe_windows: int = 4
    #: optional pre-grant wire budget, paired with a declared pool fan-in bound
    initial_window_bytes: int | None = None
    initial_window_fan_in: int | None = None
    #: the seams this configuration selects; set by validation, never by a caller
    selected_precision_levels: dict[str, object] = field(
        init=False,
        repr=False,
        compare=False,
        default_factory=dict,
    )

    def __post_init__(self) -> None:
        if self.profile not in RNIC_PROFILES:
            raise ValueError(f"profile must be one of {RNIC_PROFILES}")
        if type(self.unsafe_disable_child_lifetime_binding) is not bool:
            raise TypeError("unsafe_disable_child_lifetime_binding must be a boolean")
        if self.control_recovery not in ("none", "headroom"):
            raise ValueError("control_recovery must be none or headroom")
        if self.control_recovery != "none" and self.profile != "rnic-cn":
            raise ValueError("control_recovery requires rnic-cn")
        if "-rnic_cn_control_recovery" in self.extra_flags:
            raise ValueError("use typed control_recovery instead of extra_flags")
        if self.data_recovery not in ("none", "deadline", "exponential"):
            raise ValueError("data_recovery must be none, deadline or exponential")
        if type(self.retry_probe_windows) is not int:
            raise TypeError("retry_probe_windows must be an integer")
        if not 1 <= self.retry_probe_windows <= 2**32 - 1:
            raise ValueError("retry_probe_windows must be a positive uint32")
        if self.data_recovery == "none" and self.retry_probe_windows != 4:
            raise ValueError("nondefault retry_probe_windows requires enabled data recovery")
        for name, minimum in (("initial_window_bytes", 0), ("initial_window_fan_in", 1)):
            value = getattr(self, name)
            if value is not None:
                if type(value) is not int:
                    raise TypeError(f"{name} must be an integer or None")
                if not minimum <= value <= 2**64 - 1:
                    raise ValueError(f"{name} must fit uint64 and be at least {minimum}")
        if (self.initial_window_bytes is None) != (self.initial_window_fan_in is None):
            raise ValueError("initial_window_bytes and initial_window_fan_in require each other")
        if (self.data_recovery != "none" or self.initial_window_bytes is not None
                ) and self.profile != "rnic-cn":
            raise ValueError("data recovery and initial window require rnic-cn")
        for name in ("data_recovery", "retry_probe_windows", "initial_window_bytes",
                     "initial_window_fan_in"):
            if f"-rnic_cn_{name}" in self.extra_flags:
                raise ValueError(f"use typed {name} instead of extra_flags")
        self.selected_precision_levels = check_precision_selection(
            self.precision,
            network=network_level_for_profile(self.profile),
            selection_source="HtsimRnicConfig",
        )


def build_htsim_rnic_command(binary: Path, cfg: HtsimRnicConfig) -> list[str]:
    argv = [
        str(binary),
        "-goal", str(cfg.goal_bin),
        "-linkspeed_bps", str(cfg.linkspeed_bps),
        "-rnic_profile", cfg.profile,
    ]
    if cfg.completion_csv is not None:
        argv += ["-completion_csv", str(cfg.completion_csv)]
    if cfg.topology is not None:
        argv += ["-topo", str(cfg.topology)]
    if cfg.control_recovery != "none":
        argv += ["-rnic_cn_control_recovery", cfg.control_recovery]
    if cfg.data_recovery != "none":
        argv += ["-rnic_cn_data_recovery", cfg.data_recovery,
                 "-rnic_cn_retry_probe_windows", str(cfg.retry_probe_windows)]
    if cfg.initial_window_bytes is not None:
        argv += ["-rnic_cn_initial_window_bytes", str(cfg.initial_window_bytes),
                 "-rnic_cn_initial_window_fan_in", str(cfg.initial_window_fan_in)]
    for flag, value in cfg.extra_flags.items():
        argv += [flag, value]
    return argv


@dataclass(frozen=True)
class FlowCompletion:
    """One WQE-level row of the completion CSV.

    Queue and transport fields are optional so old backend outputs remain
    readable. New HTSIM outputs append them after the stable flow prefix.
    """

    profile: str
    flow_id: int
    source: int
    destination: int
    tag: int
    payload_bytes: int
    start_time_ps: int
    completion_time_ps: int
    fct_ps: int
    wqe_id: int | None = None
    sq_id: int | None = None
    rq_id: int | None = None
    cq_id: int | None = None
    sq_post_sequence: int | None = None
    sq_dispatch_sequence: int | None = None
    cq_post_sequence: int | None = None
    cq_consume_sequence: int | None = None
    transport_kind: str | None = None
    transport_object_id: int | None = None


@dataclass
class RnicRunResult:
    flows: list[FlowCompletion]
    manifest: list[str]
    quiescent: bool
    goal_completion_time_ps: int | None = None
    control_recovery: dict[str, str | int] = field(default_factory=dict)
    data_recovery: dict[str, str | int] = field(default_factory=dict)

    def job_completion_time_ps(self) -> int:
        """Completion of all represented schedule work released at time zero."""
        candidates = [flow.completion_time_ps for flow in self.flows]
        if self.goal_completion_time_ps is not None:
            candidates.append(self.goal_completion_time_ps)
        if candidates:
            return max(candidates)
        raise ValueError("run produced neither flows nor a GOAL completion time")


def parse_control_recovery_manifest(manifest: list[str]) -> dict[str, str | int]:
    """Read the native control protection record, retaining absent legacy fields."""

    prefix = "rnic_cn_control_"
    record: dict[str, str | int] = {}
    for line in manifest:
        for token in line.split():
            key, separator, value = token.partition("=")
            if separator and key.startswith(prefix):
                name = key.removeprefix(prefix)
                parsed = value if name in {"recovery", "sizing"} else int(value)
                if isinstance(parsed, int) and parsed < 0:
                    raise ValueError("negative control recovery counter or sizing value")
                if name in record and record[name] != parsed:
                    raise ValueError(f"conflicting control recovery manifest field: {name}")
                record[name] = parsed
    return record


def parse_data_recovery_manifest(manifest: list[str]) -> dict[str, str | int]:
    """Read explicit DATA recovery fields without inventing legacy defaults."""

    prefixes = ("rnic_cn_data_", "rnic_cn_retry_", "rnic_cn_initial_", "rnic_cn_recovery_",
                "rnic_cn_probe_", "rnic_cn_terminal_")
    text_fields = {"data_recovery", "initial_window", "initial_sizing", "recovery_release",
                   "probe_epoch", "probe_backoff", "terminal_retry"}
    counters = {"rnic_cn_tail_probes", "rnic_cn_tail_probe_wire_bytes",
                "rnic_cn_late_retry_admissions", "rnic_cn_deterministic_retransmissions",
                "rnic_cn_deterministic_retransmission_wire_bytes"}
    record: dict[str, str | int] = {}
    for line in manifest:
        for token in line.split():
            key, separator, value = token.partition("=")
            if not separator or not (key.startswith(prefixes) or key in counters):
                continue
            name = key.removeprefix("rnic_cn_")
            if name in text_fields:
                if not value:
                    raise ValueError(f"empty data recovery manifest field: {name}")
                parsed: str | int = value
            else:
                if not value.isascii() or not value.isdecimal():
                    raise ValueError(f"invalid data recovery counter or sizing value: {name}")
                parsed = int(value)
                if parsed > 2**64 - 1:
                    raise ValueError(f"overflowed data recovery manifest field: {name}")
            if name in record and record[name] != parsed:
                raise ValueError(f"conflicting data recovery manifest field: {name}")
            record[name] = parsed
    if "data_recovery" in record and record["data_recovery"] not in ("none", "deadline", "exponential"):
        raise ValueError("invalid native data_recovery selection")
    if "probe_backoff" in record and record["probe_backoff"] not in ("none", "constant", "exponential"):
        raise ValueError("invalid native probe_backoff selection")
    if "terminal_retry" in record and record["terminal_retry"] != "legacy-timeout":
        raise ValueError("invalid native terminal_retry selection")
    if "initial_window" in record and record["initial_window"] not in ("none", "bounded"):
        raise ValueError("invalid native initial_window selection")
    return record


def _parse_goal_completion_time_ps(stdout: str) -> int | None:
    """Parse LogGOPSim's whole-nanosecond schedule completion summary."""

    finishing_ns = [
        int(match.group(1))
        for line in stdout.splitlines()
        if (match := _GOAL_FINISH_RE.match(line)) is not None
    ]
    return max(finishing_ns) * 1000 if finishing_ns else None


def parse_completion_csv(path: str | Path) -> list[FlowCompletion]:
    def optional_int(row: dict[str, str], field_name: str) -> int | None:
        value = row.get(field_name)
        return None if value in (None, "") else int(value)

    flows = []
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            flows.append(FlowCompletion(
                profile=row["profile"],
                flow_id=int(row["flow_id"]),
                source=int(row["source"]),
                destination=int(row["destination"]),
                tag=int(row["tag"]),
                payload_bytes=int(row["payload_bytes"]),
                start_time_ps=int(row["start_time_ps"]),
                completion_time_ps=int(row["completion_time_ps"]),
                fct_ps=int(row["fct_ps"]),
                wqe_id=optional_int(row, "wqe_id"),
                sq_id=optional_int(row, "sq_id"),
                rq_id=optional_int(row, "rq_id"),
                cq_id=optional_int(row, "cq_id"),
                sq_post_sequence=optional_int(row, "sq_post_sequence"),
                sq_dispatch_sequence=optional_int(row, "sq_dispatch_sequence"),
                cq_post_sequence=optional_int(row, "cq_post_sequence"),
                cq_consume_sequence=optional_int(row, "cq_consume_sequence"),
                transport_kind=row.get("transport_kind") or None,
                transport_object_id=optional_int(row, "transport_object_id"),
            ))
    return flows


def run_htsim_rnic(cfg: HtsimRnicConfig, binary: Path | None = None,
                   timeout_s: int = 600) -> RnicRunResult:
    binary = binary or find_htsim_rnic()
    if binary is None:
        raise FileNotFoundError(
            "htsim_rnic not found: set SIMLLM_HTSIM_RNIC or build the htsim "
            "submodule (see README)"
        )
    result = run_owned_process(
        build_htsim_rnic_command(binary, cfg),
        timeout_s=timeout_s,
        unsafe_unmanaged=cfg.unsafe_disable_child_lifetime_binding,
    )
    manifest = [l for l in result.stdout.splitlines() if l.startswith("[RNIC manifest]")]
    quiescent = any("physical_quiescence=verified" in l for l in manifest)
    if result.returncode != 0:
        raise RuntimeError(
            f"htsim_rnic exit {result.returncode}: {result.stderr.strip() or result.stdout.strip()}"
        )
    if not quiescent:
        raise RuntimeError("htsim_rnic finished without physical_quiescence=verified")
    flows = (
        parse_completion_csv(cfg.completion_csv)
        if cfg.completion_csv is not None and Path(cfg.completion_csv).is_file()
        else []
    )
    return RnicRunResult(
        flows=flows,
        manifest=manifest,
        quiescent=quiescent,
        goal_completion_time_ps=_parse_goal_completion_time_ps(result.stdout),
        control_recovery=parse_control_recovery_manifest(manifest),
        data_recovery=parse_data_recovery_manifest(manifest),
    )


def prepare_htsim_child_lifetime() -> None:
    """Install the main-thread cleanup boundary before prepared workers run."""

    prepare_owned_child_runtime()
