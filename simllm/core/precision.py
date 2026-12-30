"""Validated run-wide precision selection and provenance.

The public configuration names the eight seams in the repository fidelity
matrix. Operational objects such as providers, placement manifests and backend
profiles remain the mechanism selectors. Their owning modules resolve those
legacy spellings to these levels and reject an explicit disagreement before
execution.
"""

from __future__ import annotations

import enum
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from simllm.core._wire import _array, _enum_value, _fields, _object, _string

PRECISION_CONFIG_SCHEMA = "simllm-precision-config-v1"
RUN_PROVENANCE_SCHEMA = "simllm-run-provenance-v1"
RUN_PROVENANCE_V2_SCHEMA = "simllm-run-provenance-v2"
EXECUTION_GRAPH_SOURCE_SCHEMA = "simllm-execution-graph-v1"

PRECISION_SEAMS = (
    "workload",
    "request_outcome",
    "framework",
    "compute",
    "dependency",
    "locality",
    "network",
    "rnic_hardware",
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


class WorkloadLevel(str, enum.Enum):
    """How request arrivals and lengths enter the run."""

    FIXED_TRACE = "fixed-trace"
    POISSON_ARRIVALS = "poisson-arrivals"


class RequestOutcomeLevel(str, enum.Enum):
    """How token identity, output length and stop reason are fixed."""

    FABRICATED = "fabricated"
    PREPLAY_ORACLE = "preplay-oracle"
    FRAMEWORK_CPU_ORACLE = "framework-cpu-oracle"


class FrameworkLevel(str, enum.Enum):
    """Where framework scheduling crosses into SimLLM."""

    RECORDED_STEPS = "recorded-steps"
    EXECUTOR_RPC = "executor-rpc"
    MODEL_RUNNER = "model-runner"


class ComputeLevel(str, enum.Enum):
    """How GPU service duration is selected."""

    FIXED = "fixed"
    ROOFLINE = "roofline"
    PROFILE_TABLE = "profile-table"


class DependencyLevel(str, enum.Enum):
    """How operation dependencies are obtained."""

    SERIAL = "serial"
    OBSERVED_FRAMEWORK_SCHEDULE = "observed-framework-schedule"


class LocalityLevel(str, enum.Enum):
    """How intra-node and fabric traffic are distinguished."""

    ALL_REMOTE = "all-remote"
    ANALYTIC_NVLINK = "analytic-nvlink"
    PACKET_NVLINK = "packet-nvlink"


class NetworkLevel(str, enum.Enum):
    """How network completion is modeled."""

    RNIC_NN_FLUID = "rnic-nn-fluid"
    LOGGOPSIM_IDEAL = "loggopsim-ideal"
    PACKET_LEVEL = "packet-level"


class RnicHardwareLevel(str, enum.Enum):
    """Whether the run uses the timing-neutral or structural RNIC path."""

    TIMING_NEUTRAL_BYPASS = "timing-neutral-bypass"
    COMPOSED_NATIVE = "composed-native"


_LEVEL_TYPES = {
    "workload": WorkloadLevel,
    "request_outcome": RequestOutcomeLevel,
    "framework": FrameworkLevel,
    "compute": ComputeLevel,
    "dependency": DependencyLevel,
    "locality": LocalityLevel,
    "network": NetworkLevel,
    "rnic_hardware": RnicHardwareLevel,
}

#: class attribute a :class:`~simllm.compute.ComputeProvider` may declare to
#: name the level it implements. A provider that omits it stays unresolved
#: rather than being assumed to be any particular level.
COMPUTE_LEVEL_ATTRIBUTE = "precision_compute_level"

#: class attribute an arrival provider may declare to name its workload level
WORKLOAD_ARRIVAL_LEVEL_ATTRIBUTE = "precision_workload_level"

#: class attribute a length sampler may declare ("deterministic" or "sampled")
WORKLOAD_LENGTH_MODE_ATTRIBUTE = "precision_length_mode"

#: class attribute a framework entry surface may declare to name its seam level
FRAMEWORK_LEVEL_ATTRIBUTE = "precision_framework_level"

#: attribute or zero-argument method returning a component's observed seam map
SELECTED_PRECISION_LEVELS_ATTRIBUTE = "selected_precision_levels"

_KNOWN_LENGTH_MODES = frozenset({"deterministic", "sampled"})

#: backend profile spelling to the network level it selects
PROFILE_NETWORK_LEVELS = {
    "rnic-nn-fluid": NetworkLevel.RNIC_NN_FLUID,
    "rnic-nn": NetworkLevel.PACKET_LEVEL,
    "rnic-cn": NetworkLevel.PACKET_LEVEL,
    "dcqcn": NetworkLevel.PACKET_LEVEL,
}

#: authority-mode spelling to the RNIC hardware level it selects
AUTHORITY_MODE_RNIC_LEVELS = {
    "bypass": RnicHardwareLevel.TIMING_NEUTRAL_BYPASS,
    "structural": RnicHardwareLevel.COMPOSED_NATIVE,
}


@dataclass(frozen=True, kw_only=True)
class PrecisionConfig:
    """One validated precision level for every fidelity seam."""

    workload: WorkloadLevel
    request_outcome: RequestOutcomeLevel
    framework: FrameworkLevel
    compute: ComputeLevel
    dependency: DependencyLevel
    locality: LocalityLevel
    network: NetworkLevel
    rnic_hardware: RnicHardwareLevel

    def __post_init__(self) -> None:
        for name, expected_type in _LEVEL_TYPES.items():
            value = getattr(self, name)
            if not isinstance(value, expected_type):
                raise TypeError(
                    f"precision.{name}: expected {expected_type.__name__}, "
                    f"got {type(value).__name__}"
                )
        if (
            self.network
            in {NetworkLevel.RNIC_NN_FLUID, NetworkLevel.LOGGOPSIM_IDEAL}
            and self.rnic_hardware is RnicHardwareLevel.COMPOSED_NATIVE
        ):
            raise ValueError(
                "precision.rnic_hardware='composed-native' is incompatible with "
                f"precision.network={self.network.value!r}; select "
                "rnic_hardware='timing-neutral-bypass' or network='packet-level'"
            )

    @classmethod
    def compatibility(cls) -> PrecisionConfig:
        """Return the byte-locked compatibility level at every seam."""

        return cls(
            workload=WorkloadLevel.FIXED_TRACE,
            request_outcome=RequestOutcomeLevel.FABRICATED,
            framework=FrameworkLevel.RECORDED_STEPS,
            compute=ComputeLevel.FIXED,
            dependency=DependencyLevel.SERIAL,
            locality=LocalityLevel.ALL_REMOTE,
            network=NetworkLevel.RNIC_NN_FLUID,
            rnic_hardware=RnicHardwareLevel.TIMING_NEUTRAL_BYPASS,
        )

    def stamp(self, *, source_schema: str, source_sha256: str) -> RunProvenance:
        """Bind this resolved selection to one source artifact identity."""

        return RunProvenance(
            source_schema=source_schema,
            source_sha256=source_sha256,
            precision=self,
        )


def _validate_precision(value: PrecisionConfig) -> None:
    if not isinstance(value, PrecisionConfig):
        raise TypeError("precision: expected PrecisionConfig")
    value.__post_init__()


def precision_config_to_json(value: PrecisionConfig) -> dict[str, str]:
    """Return the strict JSON object for one complete precision selection."""

    _validate_precision(value)
    return {
        "schema": PRECISION_CONFIG_SCHEMA,
        **{name: getattr(value, name).value for name in PRECISION_SEAMS},
    }


def precision_config_from_json(value: object) -> PrecisionConfig:
    """Parse and validate one strict precision configuration object."""

    payload = _object(value, "precision")
    _fields(payload, "precision", required={"schema", *PRECISION_SEAMS})
    schema = _string(payload["schema"], "precision.schema")
    if schema != PRECISION_CONFIG_SCHEMA:
        raise ValueError(
            "precision.schema: unsupported schema "
            f"{schema!r}; expected {PRECISION_CONFIG_SCHEMA!r}"
        )
    arguments = {
        name: _enum_value(level_type, payload[name], f"precision.{name}")
        for name, level_type in _LEVEL_TYPES.items()
    }
    return PrecisionConfig(**arguments)


def precision_config_to_bytes(value: PrecisionConfig) -> bytes:
    """Return canonical UTF-8 bytes used by the precision stamp hash."""

    return _canonical_json(precision_config_to_json(value))


def precision_config_sha256(value: PrecisionConfig) -> str:
    """Return the canonical content identity of a precision configuration."""

    return hashlib.sha256(precision_config_to_bytes(value)).hexdigest()


@dataclass(frozen=True, kw_only=True)
class RunProvenance:
    """One source schema and hash stamped with its resolved precision."""

    source_schema: str
    source_sha256: str
    precision: PrecisionConfig
    schema: str = RUN_PROVENANCE_SCHEMA
    precision_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if self.schema != RUN_PROVENANCE_SCHEMA:
            raise ValueError(
                "run_provenance.schema: unsupported schema "
                f"{self.schema!r}; expected {RUN_PROVENANCE_SCHEMA!r}"
            )
        source_schema = _string(
            self.source_schema,
            "run_provenance.source_schema",
        )
        if source_schema != self.source_schema:
            raise AssertionError("validated source schema changed unexpectedly")
        source_sha256 = _string(
            self.source_sha256,
            "run_provenance.source_sha256",
        )
        if _SHA256_RE.fullmatch(source_sha256) is None:
            raise ValueError(
                "run_provenance.source_sha256: expected 64 lowercase "
                "hexadecimal digits"
            )
        _validate_precision(self.precision)
        object.__setattr__(
            self,
            "precision_sha256",
            precision_config_sha256(self.precision),
        )

    @classmethod
    def from_source_bytes(
        cls,
        *,
        source_schema: str,
        source_bytes: bytes,
        precision: PrecisionConfig,
    ) -> RunProvenance:
        """Hash source bytes and bind their schema to a precision selection."""

        if not isinstance(source_bytes, bytes):
            raise TypeError("source_bytes: expected bytes")
        return cls(
            source_schema=source_schema,
            source_sha256=hashlib.sha256(source_bytes).hexdigest(),
            precision=precision,
        )


def run_provenance_to_json(value: RunProvenance) -> dict[str, Any]:
    """Return the strict JSON object for one stamped run provenance."""

    if not isinstance(value, RunProvenance):
        raise TypeError("run_provenance: expected RunProvenance")
    value.__post_init__()
    return {
        "schema": value.schema,
        "source_schema": value.source_schema,
        "source_sha256": value.source_sha256,
        "precision": precision_config_to_json(value.precision),
        "precision_sha256": value.precision_sha256,
    }


def run_provenance_from_json(value: object) -> RunProvenance:
    """Parse and validate one strict run provenance object."""

    payload = _object(value, "run_provenance")
    _fields(
        payload,
        "run_provenance",
        required={
            "schema",
            "source_schema",
            "source_sha256",
            "precision",
            "precision_sha256",
        },
    )
    schema = _string(payload["schema"], "run_provenance.schema")
    precision = precision_config_from_json(payload["precision"])
    record = RunProvenance(
        schema=schema,
        source_schema=_string(
            payload["source_schema"],
            "run_provenance.source_schema",
        ),
        source_sha256=_string(
            payload["source_sha256"],
            "run_provenance.source_sha256",
        ),
        precision=precision,
    )
    observed_hash = _string(
        payload["precision_sha256"],
        "run_provenance.precision_sha256",
    )
    if _SHA256_RE.fullmatch(observed_hash) is None:
        raise ValueError(
            "run_provenance.precision_sha256: expected 64 lowercase "
            "hexadecimal digits"
        )
    if observed_hash != record.precision_sha256:
        raise ValueError("run_provenance.precision_sha256: digest mismatch")
    return record


def run_provenance_to_bytes(value: RunProvenance) -> bytes:
    """Return canonical newline-terminated UTF-8 provenance bytes."""

    return _canonical_json(run_provenance_to_json(value)) + b"\n"


def run_provenance_from_bytes(value: bytes) -> RunProvenance:
    """Parse one UTF-8 JSON run provenance payload."""

    if not isinstance(value, bytes):
        raise TypeError("run_provenance_bytes: expected bytes")
    try:
        payload = json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("run_provenance_bytes: invalid UTF-8 JSON") from exc
    return run_provenance_from_json(payload)


def write_run_provenance(
    value: RunProvenance,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write one canonical provenance object with protective creation."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if overwrite else "xb"
    with target.open(mode) as stream:
        stream.write(run_provenance_to_bytes(value))
    return target


def read_run_provenance(path: str | Path) -> RunProvenance:
    """Read one strict run provenance object."""

    return run_provenance_from_bytes(Path(path).read_bytes())


class ProvenanceAcceptanceStatus(str, enum.Enum):
    """Closed acceptance-status wire vocabulary for v2 provenance tuples."""

    CANDIDATE = "candidate"
    VALIDATED = "validated"


class ProvenanceTargetBasis(str, enum.Enum):
    """Closed target-basis wire vocabulary for v2 provenance tuples."""

    TARGET_SILICON = "target-silicon"
    ARCHITECTURE_DERIVED = "architecture-derived"


def _require_sha256_field(value: object, path: str) -> str:
    digest = _string(value, path)
    if _SHA256_RE.fullmatch(digest) is None:
        raise ValueError(f"{path}: expected 64 lowercase hexadecimal digits")
    return digest


@dataclass(frozen=True, kw_only=True)
class DeviceModelProvenanceEntry:
    """One selected compact device model bound to a concrete device instance."""

    device_instance_id: str
    device_model_id: str
    device_model_sha256: str
    acceptance_status: ProvenanceAcceptanceStatus
    target_basis: ProvenanceTargetBasis
    operating_envelope_sha256: str

    def __post_init__(self) -> None:
        _string(
            self.device_instance_id,
            "device_model_provenance.device_instance_id",
        )
        _string(self.device_model_id, "device_model_provenance.device_model_id")
        _require_sha256_field(
            self.device_model_sha256,
            "device_model_provenance.device_model_sha256",
        )
        if not isinstance(self.acceptance_status, ProvenanceAcceptanceStatus):
            raise TypeError(
                "device_model_provenance.acceptance_status: expected "
                "ProvenanceAcceptanceStatus"
            )
        if not isinstance(self.target_basis, ProvenanceTargetBasis):
            raise TypeError(
                "device_model_provenance.target_basis: expected "
                "ProvenanceTargetBasis"
            )
        if (
            self.target_basis is ProvenanceTargetBasis.ARCHITECTURE_DERIVED
            and self.acceptance_status is not ProvenanceAcceptanceStatus.CANDIDATE
        ):
            raise ValueError(
                "device_model_provenance: architecture-derived device models "
                "must remain candidate"
            )
        _require_sha256_field(
            self.operating_envelope_sha256,
            "device_model_provenance.operating_envelope_sha256",
        )


def _device_model_entry_to_json(entry: DeviceModelProvenanceEntry) -> dict[str, str]:
    if not isinstance(entry, DeviceModelProvenanceEntry):
        raise TypeError("device_models entry: expected DeviceModelProvenanceEntry")
    entry.__post_init__()
    return {
        "device_instance_id": entry.device_instance_id,
        "device_model_id": entry.device_model_id,
        "device_model_sha256": entry.device_model_sha256,
        "acceptance_status": entry.acceptance_status.value,
        "target_basis": entry.target_basis.value,
        "operating_envelope_sha256": entry.operating_envelope_sha256,
    }


def _device_model_entry_from_json(
    value: object,
    path: str,
) -> DeviceModelProvenanceEntry:
    payload = _object(value, path)
    _fields(
        payload,
        path,
        required={
            "device_instance_id",
            "device_model_id",
            "device_model_sha256",
            "acceptance_status",
            "target_basis",
            "operating_envelope_sha256",
        },
    )
    return DeviceModelProvenanceEntry(
        device_instance_id=_string(
            payload["device_instance_id"],
            f"{path}.device_instance_id",
        ),
        device_model_id=_string(
            payload["device_model_id"],
            f"{path}.device_model_id",
        ),
        device_model_sha256=_require_sha256_field(
            payload["device_model_sha256"],
            f"{path}.device_model_sha256",
        ),
        acceptance_status=_enum_value(
            ProvenanceAcceptanceStatus,
            payload["acceptance_status"],
            f"{path}.acceptance_status",
        ),
        target_basis=_enum_value(
            ProvenanceTargetBasis,
            payload["target_basis"],
            f"{path}.target_basis",
        ),
        operating_envelope_sha256=_require_sha256_field(
            payload["operating_envelope_sha256"],
            f"{path}.operating_envelope_sha256",
        ),
    )


@dataclass(frozen=True, kw_only=True)
class RunProvenanceV2:
    """Compact-device live run provenance bound to graph, precision, and closure."""

    source_schema: str
    source_sha256: str
    precision: PrecisionConfig
    instance_graph_sha256: str
    resolved_device_binding_closure_sha256: str
    device_models: tuple[DeviceModelProvenanceEntry, ...]
    schema: str = RUN_PROVENANCE_V2_SCHEMA
    precision_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if self.schema != RUN_PROVENANCE_V2_SCHEMA:
            raise ValueError(
                "run_provenance_v2.schema: unsupported schema "
                f"{self.schema!r}; expected {RUN_PROVENANCE_V2_SCHEMA!r}"
            )
        source_schema = _string(
            self.source_schema,
            "run_provenance_v2.source_schema",
        )
        if source_schema != EXECUTION_GRAPH_SOURCE_SCHEMA:
            raise ValueError(
                "run_provenance_v2.source_schema: expected "
                f"{EXECUTION_GRAPH_SOURCE_SCHEMA!r}, got {source_schema!r}"
            )
        source_sha = _require_sha256_field(
            self.source_sha256,
            "run_provenance_v2.source_sha256",
        )
        graph_sha = _require_sha256_field(
            self.instance_graph_sha256,
            "run_provenance_v2.instance_graph_sha256",
        )
        if source_sha != graph_sha:
            raise ValueError(
                "run_provenance_v2: source_sha256 must equal instance_graph_sha256"
            )
        _require_sha256_field(
            self.resolved_device_binding_closure_sha256,
            "run_provenance_v2.resolved_device_binding_closure_sha256",
        )
        _validate_precision(self.precision)
        if not isinstance(self.device_models, tuple):
            raise TypeError("run_provenance_v2.device_models: expected a tuple")
        if not self.device_models:
            raise ValueError("run_provenance_v2.device_models: must not be empty")
        instance_ids: list[str] = []
        for index, item in enumerate(self.device_models):
            if not isinstance(item, DeviceModelProvenanceEntry):
                raise TypeError(
                    f"run_provenance_v2.device_models[{index}]: expected "
                    "DeviceModelProvenanceEntry"
                )
            item.__post_init__()
            instance_ids.append(item.device_instance_id)
        if len(set(instance_ids)) != len(instance_ids):
            raise ValueError(
                "run_provenance_v2.device_models: duplicate device_instance_id"
            )
        if tuple(instance_ids) != tuple(sorted(instance_ids)):
            raise ValueError(
                "run_provenance_v2.device_models: must be sorted by device_instance_id"
            )
        object.__setattr__(
            self,
            "precision_sha256",
            precision_config_sha256(self.precision),
        )


def run_provenance_v2_to_json(value: RunProvenanceV2) -> dict[str, Any]:
    """Return the strict JSON object for one v2 device-model provenance record."""

    if not isinstance(value, RunProvenanceV2):
        raise TypeError("run_provenance_v2: expected RunProvenanceV2")
    value.__post_init__()
    return {
        "schema": value.schema,
        "source_schema": value.source_schema,
        "source_sha256": value.source_sha256,
        "precision": precision_config_to_json(value.precision),
        "precision_sha256": value.precision_sha256,
        "instance_graph_sha256": value.instance_graph_sha256,
        "resolved_device_binding_closure_sha256": (
            value.resolved_device_binding_closure_sha256
        ),
        "device_models": [
            _device_model_entry_to_json(item) for item in value.device_models
        ],
    }


def run_provenance_v2_from_json(value: object) -> RunProvenanceV2:
    """Parse and validate one strict v2 device-model provenance object."""

    payload = _object(value, "run_provenance_v2")
    _fields(
        payload,
        "run_provenance_v2",
        required={
            "schema",
            "source_schema",
            "source_sha256",
            "precision",
            "precision_sha256",
            "instance_graph_sha256",
            "resolved_device_binding_closure_sha256",
            "device_models",
        },
    )
    schema = _string(payload["schema"], "run_provenance_v2.schema")
    precision = precision_config_from_json(payload["precision"])
    raw_models = _array(payload["device_models"], "run_provenance_v2.device_models")
    models = tuple(
        _device_model_entry_from_json(
            entry,
            f"run_provenance_v2.device_models[{index}]",
        )
        for index, entry in enumerate(raw_models)
    )
    record = RunProvenanceV2(
        schema=schema,
        source_schema=_string(
            payload["source_schema"],
            "run_provenance_v2.source_schema",
        ),
        source_sha256=_string(
            payload["source_sha256"],
            "run_provenance_v2.source_sha256",
        ),
        precision=precision,
        instance_graph_sha256=_string(
            payload["instance_graph_sha256"],
            "run_provenance_v2.instance_graph_sha256",
        ),
        resolved_device_binding_closure_sha256=_string(
            payload["resolved_device_binding_closure_sha256"],
            "run_provenance_v2.resolved_device_binding_closure_sha256",
        ),
        device_models=models,
    )
    observed_hash = _require_sha256_field(
        payload["precision_sha256"],
        "run_provenance_v2.precision_sha256",
    )
    if observed_hash != record.precision_sha256:
        raise ValueError("run_provenance_v2.precision_sha256: digest mismatch")
    return record


def run_provenance_v2_to_bytes(value: RunProvenanceV2) -> bytes:
    """Return canonical compact UTF-8 JSON followed by exact single LF."""

    return _canonical_json(run_provenance_v2_to_json(value)) + b"\n"


def run_provenance_v2_sha256(value: RunProvenanceV2) -> str:
    """Return SHA-256 over canonical v2 provenance bytes including terminal LF."""

    return hashlib.sha256(run_provenance_v2_to_bytes(value)).hexdigest()


def run_provenance_v2_from_bytes(value: bytes) -> RunProvenanceV2:
    """Parse canonical newline-terminated UTF-8 v2 provenance bytes."""

    if not isinstance(value, bytes):
        raise TypeError("run_provenance_v2_bytes: expected bytes")
    if not value.endswith(b"\n") or value.endswith(b"\n\n"):
        raise ValueError(
            "run_provenance_v2_bytes: expected compact UTF-8 JSON terminated by exact single LF"
        )
    try:
        payload = json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("run_provenance_v2_bytes: invalid UTF-8 JSON") from exc
    record = run_provenance_v2_from_json(payload)
    if run_provenance_v2_to_bytes(record) != value:
        raise ValueError("run_provenance_v2_bytes: non-canonical byte layout")
    return record


def verify_canonical_run_provenance_v2_bytes(
    raw: bytes,
    expected_sha256: str,
) -> RunProvenanceV2:
    """Verify canonical v2 provenance bytes (including LF) match expected_sha256."""

    expected = _require_sha256_field(expected_sha256, "run_provenance_ref.sha256")
    record = run_provenance_v2_from_bytes(raw)
    observed = hashlib.sha256(raw).hexdigest()
    if observed != expected:
        raise ValueError(
            "run_provenance_ref.sha256: provenance digest disagreement "
            f"({observed} != {expected})"
        )
    return record


def write_run_provenance_v2(
    value: RunProvenanceV2,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write one canonical v2 provenance record with protective creation."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if overwrite else "xb"
    with target.open(mode) as stream:
        stream.write(run_provenance_v2_to_bytes(value))
    return target


def read_run_provenance_v2(path: str | Path) -> RunProvenanceV2:
    """Read one strict canonical v2 provenance record."""

    return run_provenance_v2_from_bytes(Path(path).read_bytes())


def assert_compatible_provenance_v2(
    records: Sequence[RunProvenanceV2],
) -> tuple[str, tuple[DeviceModelProvenanceEntry, ...]]:
    """Require compatible precision and full heterogeneous device-model tuples."""

    if not records:
        raise ValueError("records must not be empty")
    for index, record in enumerate(records):
        if not isinstance(record, RunProvenanceV2):
            raise TypeError(f"records[{index}]: expected RunProvenanceV2")
        record.__post_init__()
    anchor = (records[0].precision_sha256, records[0].device_models)
    for index, record in enumerate(records[1:], start=1):
        candidate = (record.precision_sha256, record.device_models)
        if candidate != anchor:
            raise ValueError(
                f"records[{index}] disagrees with anchor provenance envelope or "
                "device-model selection tuple; group compatible runs explicitly"
            )
    return anchor


def group_compatible_provenance_v2(
    records: Sequence[RunProvenanceV2],
) -> tuple[tuple[RunProvenanceV2, ...], ...]:
    """Group runs by compatible precision and heterogeneous device-model tuples."""

    if not records:
        raise ValueError("records must not be empty")
    buckets: dict[
        tuple[str, tuple[DeviceModelProvenanceEntry, ...]],
        list[RunProvenanceV2],
    ] = {}
    for index, record in enumerate(records):
        if not isinstance(record, RunProvenanceV2):
            raise TypeError(f"records[{index}]: expected RunProvenanceV2")
        record.__post_init__()
        key = (record.precision_sha256, record.device_models)
        buckets.setdefault(key, []).append(record)
    return tuple(tuple(group) for group in buckets.values())


def network_level_for_profile(profile: str) -> NetworkLevel:
    """Return the network level the backend profile spelling selects."""

    name = _string(profile, "profile")
    try:
        return PROFILE_NETWORK_LEVELS[name]
    except KeyError:
        choices = ", ".join(sorted(PROFILE_NETWORK_LEVELS))
        raise ValueError(
            f"profile: {name!r} selects no known network level; expected one "
            f"of {choices}"
        ) from None


def rnic_hardware_level_for_authority_mode(mode: object) -> RnicHardwareLevel:
    """Return the RNIC hardware level the WQE authority mode selects."""

    name = _string(mode, "authority_mode")
    try:
        return AUTHORITY_MODE_RNIC_LEVELS[name]
    except KeyError:
        choices = ", ".join(sorted(AUTHORITY_MODE_RNIC_LEVELS))
        raise ValueError(
            f"authority_mode: {name!r} selects no known RNIC hardware level; "
            f"expected one of {choices}"
        ) from None


def locality_level_for_placement(placement_manifest: object | None) -> LocalityLevel:
    """Return the locality level the placement-manifest spelling selects."""

    if placement_manifest is None:
        return LocalityLevel.ALL_REMOTE
    return LocalityLevel.ANALYTIC_NVLINK


def dependency_level_for_observations(observations: object | None) -> DependencyLevel:
    """Return the dependency level the observation-supply spelling selects."""

    if observations is None:
        return DependencyLevel.SERIAL
    return DependencyLevel.OBSERVED_FRAMEWORK_SCHEDULE


def compute_level_for_provider(provider: object) -> ComputeLevel | None:
    """Return the level a compute provider declares, or ``None`` if it does not.

    Providers name their own level through the
    :data:`COMPUTE_LEVEL_ATTRIBUTE` class attribute. A caller-defined provider
    that declares nothing resolves to ``None``: the surface records that the
    legacy spelling constrains nothing here rather than guessing a level.
    """

    declared = getattr(provider, COMPUTE_LEVEL_ATTRIBUTE, None)
    if declared is None:
        return None
    if isinstance(declared, ComputeLevel):
        return declared
    return _enum_value(
        ComputeLevel,
        declared,
        f"provider.{COMPUTE_LEVEL_ATTRIBUTE}",
    )


def workload_level_for_sources(
    arrivals: object,
    prompt_lengths: object | None = None,
    output_lengths: object | None = None,
) -> WorkloadLevel | None:
    """Return the combined workload level declared by arrival and length sources.

    Callers may pass either ``(arrivals, prompt_lengths, output_lengths)`` or a
    single combined selector carrying ``arrivals``, ``prompt_lengths`` and
    ``output_lengths`` attributes (such as :class:`~simllm.workload.WorkloadSpec`).
    Any custom arrival or length source that omits its precision attribute
    leaves the seam unresolved (``None``) rather than guessing a level. Pairing
    deterministic ``'fixed-trace'`` arrivals with a ``'sampled'`` length
    distribution raises :class:`ValueError`.
    """

    if (
        prompt_lengths is None
        and output_lengths is None
        and hasattr(arrivals, "arrivals")
        and hasattr(arrivals, "prompt_lengths")
        and hasattr(arrivals, "output_lengths")
    ):
        spec = arrivals
        arrivals = spec.arrivals
        prompt_lengths = spec.prompt_lengths
        output_lengths = spec.output_lengths

    arrival_declared = getattr(arrivals, WORKLOAD_ARRIVAL_LEVEL_ATTRIBUTE, None)
    if arrival_declared is None:
        return None
    arrival_level = (
        arrival_declared
        if isinstance(arrival_declared, WorkloadLevel)
        else _enum_value(
            WorkloadLevel,
            arrival_declared,
            f"arrivals.{WORKLOAD_ARRIVAL_LEVEL_ATTRIBUTE}",
        )
    )
    if prompt_lengths is None or output_lengths is None:
        return None

    modes: list[str] = []
    for label, sampler in (
        ("prompt_lengths", prompt_lengths),
        ("output_lengths", output_lengths),
    ):
        mode = getattr(sampler, WORKLOAD_LENGTH_MODE_ATTRIBUTE, None)
        if mode is None:
            return None
        mode_str = _string(mode, f"{label}.{WORKLOAD_LENGTH_MODE_ATTRIBUTE}")
        if mode_str not in _KNOWN_LENGTH_MODES:
            choices = ", ".join(sorted(_KNOWN_LENGTH_MODES))
            raise ValueError(
                f"{label}.{WORKLOAD_LENGTH_MODE_ATTRIBUTE}: unsupported mode "
                f"{mode_str!r}; expected one of {choices}"
            )
        modes.append(mode_str)

    if arrival_level is WorkloadLevel.FIXED_TRACE:
        if any(mode != "deterministic" for mode in modes):
            raise ValueError(
                "workload: deterministic 'fixed-trace' arrivals cannot combine "
                "with sampled length distributions; use deterministic lengths or "
                "'poisson-arrivals'"
            )
        return WorkloadLevel.FIXED_TRACE
    return WorkloadLevel.POISSON_ARRIVALS


def framework_level_for_surface(surface: object) -> FrameworkLevel | None:
    """Return the framework level an entry surface declares, or ``None``."""

    declared = getattr(surface, FRAMEWORK_LEVEL_ATTRIBUTE, None)
    if declared is None:
        return None
    if isinstance(declared, FrameworkLevel):
        return declared
    return _enum_value(
        FrameworkLevel,
        declared,
        f"surface.{FRAMEWORK_LEVEL_ATTRIBUTE}",
    )


def check_precision_selection(
    precision: PrecisionConfig | None = None,
    *,
    workload: WorkloadLevel | None = None,
    request_outcome: RequestOutcomeLevel | None = None,
    framework: FrameworkLevel | None = None,
    compute: ComputeLevel | None = None,
    dependency: DependencyLevel | None = None,
    locality: LocalityLevel | None = None,
    network: NetworkLevel | None = None,
    rnic_hardware: RnicHardwareLevel | None = None,
    selection_source: str = "legacy selection",
) -> dict[str, Any]:
    """Return the observed seam levels, refusing an explicit disagreement.

    A component observes only the seams its own spellings select. This
    function reports exactly those and never invents a level for a seam the
    caller could not see, so a partial view can neither claim nor be refused
    on a seam it does not own. When an explicit configuration is supplied,
    every observed level must equal the configured one; the conflict names
    the component through ``selection_source``.
    """

    source = _string(selection_source, "selection_source")
    selected = {
        "workload": workload,
        "request_outcome": request_outcome,
        "framework": framework,
        "compute": compute,
        "dependency": dependency,
        "locality": locality,
        "network": network,
        "rnic_hardware": rnic_hardware,
    }
    for name, value in selected.items():
        if value is not None and not isinstance(value, _LEVEL_TYPES[name]):
            raise TypeError(
                f"{source}.{name}: expected {_LEVEL_TYPES[name].__name__}, "
                f"got {type(value).__name__}"
            )
    observed = {name: value for name, value in selected.items() if value is not None}
    if precision is None:
        return observed
    _validate_precision(precision)
    for name, selected_level in observed.items():
        configured = getattr(precision, name)
        if configured is not selected_level:
            raise ValueError(
                f"precision.{name}={configured.value!r} conflicts with {source}, "
                f"which selects {selected_level.value!r}"
            )
    return observed


def resolve_precision_config(
    precision: PrecisionConfig | None = None,
    *,
    workload: WorkloadLevel | None = None,
    request_outcome: RequestOutcomeLevel | None = None,
    framework: FrameworkLevel | None = None,
    compute: ComputeLevel | None = None,
    dependency: DependencyLevel | None = None,
    locality: LocalityLevel | None = None,
    network: NetworkLevel | None = None,
    rnic_hardware: RnicHardwareLevel | None = None,
    selection_source: str = "legacy selection",
) -> PrecisionConfig:
    """Compose one complete run configuration from the observed levels.

    This is the run-level composer, not the per-component check: the caller
    asserts a complete run, so a seam no observation names takes its
    compatibility level and the result is validated as a whole. A completion
    that pairs incompatible levels is refused rather than degraded, which is
    why a component that observes a single seam calls
    :func:`check_precision_selection` instead. When an explicit configuration
    is supplied it is returned unchanged after every observed level agrees.
    """

    observed = check_precision_selection(
        precision,
        workload=workload,
        request_outcome=request_outcome,
        framework=framework,
        compute=compute,
        dependency=dependency,
        locality=locality,
        network=network,
        rnic_hardware=rnic_hardware,
        selection_source=selection_source,
    )
    if precision is None:
        return replace(PrecisionConfig.compatibility(), **observed)
    return precision


def _component_name(component: object) -> str:
    if isinstance(component, type):
        return component.__name__
    return type(component).__name__


def _extract_component_levels(component: object) -> dict[str, Any]:
    name = _component_name(component)
    observed: dict[str, Any] = {}
    selected_attr = getattr(component, SELECTED_PRECISION_LEVELS_ATTRIBUTE, None)
    if isinstance(selected_attr, Mapping):
        observed.update(selected_attr)
    elif callable(selected_attr) and not (
        isinstance(component, type) and not hasattr(selected_attr, "__self__")
    ):
        result = selected_attr()
        if not isinstance(result, Mapping):
            raise TypeError(
                f"{name}.{SELECTED_PRECISION_LEVELS_ATTRIBUTE} must return a mapping"
            )
        observed.update(result)
    elif isinstance(component, type) and callable(
        getattr(component, "selected_framework_precision_levels", None)
    ):
        observed.update(component.selected_framework_precision_levels())

    fw_level = framework_level_for_surface(component)
    if fw_level is not None:
        existing_fw = observed.get("framework")
        if existing_fw is not None and existing_fw is not fw_level:
            raise ValueError(
                f"{name}: declared framework level {fw_level.value!r} conflicts "
                f"with selected {getattr(existing_fw, 'value', existing_fw)!r}"
            )
        observed["framework"] = fw_level

    if (
        "workload" not in observed
        and hasattr(component, "arrivals")
        and hasattr(component, "prompt_lengths")
        and hasattr(component, "output_lengths")
    ):
        wl_level = workload_level_for_sources(component)
        if wl_level is not None:
            observed["workload"] = wl_level

    if "request_outcome" not in observed:
        ro_declared = getattr(component, "precision_request_outcome_level", None)
        if ro_declared is not None and not isinstance(ro_declared, property):
            observed["request_outcome"] = (
                ro_declared
                if isinstance(ro_declared, RequestOutcomeLevel)
                else _enum_value(
                    RequestOutcomeLevel,
                    ro_declared,
                    f"{name}.precision_request_outcome_level",
                )
            )

    if "compute" not in observed:
        comp_level = compute_level_for_provider(component)
        if comp_level is not None:
            observed["compute"] = comp_level

    if "locality" not in observed and name == "PlacementManifest":
        observed["locality"] = locality_level_for_placement(component)

    if "dependency" not in observed and name == "ExecutionObservations":
        observed["dependency"] = dependency_level_for_observations(component)

    return observed


def observe_component_precision(
    *components: object,
    precision: PrecisionConfig | None = None,
) -> dict[str, Any]:
    """Return the union of seams observed across ``components``, refusing conflicts."""

    merged: dict[str, Any] = {}
    owners: dict[str, str] = {}
    for component in components:
        if component is None:
            continue
        name = _component_name(component)
        comp_observed = _extract_component_levels(component)
        checked = check_precision_selection(
            precision,
            **comp_observed,
            selection_source=name,
        )
        for seam, level in checked.items():
            if seam in merged and merged[seam] is not level:
                raise ValueError(
                    f"component precision conflict on {seam}: {owners[seam]} "
                    f"selects {merged[seam].value!r}, while {name} selects "
                    f"{level.value!r}"
                )
            merged[seam] = level
            owners[seam] = name
    if precision is not None and not merged:
        _validate_precision(precision)
    return merged


def resolve_precision_from_components(
    *components: object,
    precision: PrecisionConfig | None = None,
) -> PrecisionConfig:
    """Derive and validate a complete :class:`PrecisionConfig` from run components."""

    observed = observe_component_precision(*components, precision=precision)
    return resolve_precision_config(
        precision,
        **observed,
        selection_source="component composition",
    )


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


__all__ = [
    "AUTHORITY_MODE_RNIC_LEVELS",
    "COMPUTE_LEVEL_ATTRIBUTE",
    "EXECUTION_GRAPH_SOURCE_SCHEMA",
    "FRAMEWORK_LEVEL_ATTRIBUTE",
    "PRECISION_CONFIG_SCHEMA",
    "PRECISION_SEAMS",
    "PROFILE_NETWORK_LEVELS",
    "RUN_PROVENANCE_SCHEMA",
    "RUN_PROVENANCE_V2_SCHEMA",
    "SELECTED_PRECISION_LEVELS_ATTRIBUTE",
    "WORKLOAD_ARRIVAL_LEVEL_ATTRIBUTE",
    "WORKLOAD_LENGTH_MODE_ATTRIBUTE",
    "ComputeLevel",
    "DependencyLevel",
    "DeviceModelProvenanceEntry",
    "FrameworkLevel",
    "LocalityLevel",
    "NetworkLevel",
    "PrecisionConfig",
    "ProvenanceAcceptanceStatus",
    "ProvenanceTargetBasis",
    "RequestOutcomeLevel",
    "RnicHardwareLevel",
    "RunProvenance",
    "RunProvenanceV2",
    "WorkloadLevel",
    "assert_compatible_provenance_v2",
    "check_precision_selection",
    "compute_level_for_provider",
    "dependency_level_for_observations",
    "framework_level_for_surface",
    "group_compatible_provenance_v2",
    "locality_level_for_placement",
    "network_level_for_profile",
    "observe_component_precision",
    "precision_config_from_json",
    "precision_config_sha256",
    "precision_config_to_bytes",
    "precision_config_to_json",
    "read_run_provenance",
    "read_run_provenance_v2",
    "resolve_precision_config",
    "resolve_precision_from_components",
    "rnic_hardware_level_for_authority_mode",
    "run_provenance_from_bytes",
    "run_provenance_from_json",
    "run_provenance_to_bytes",
    "run_provenance_to_json",
    "run_provenance_v2_from_bytes",
    "run_provenance_v2_from_json",
    "run_provenance_v2_sha256",
    "run_provenance_v2_to_bytes",
    "run_provenance_v2_to_json",
    "verify_canonical_run_provenance_v2_bytes",
    "workload_level_for_sources",
    "write_run_provenance",
    "write_run_provenance_v2",
]
