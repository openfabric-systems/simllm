"""Eight-rank permutation timing and partial FPGA budgets.

The transport is a model of a nonblocking fabric. Each offset maps source s to
(s + offset) mod ranks. The default issues one packet per plane in parallel.
The scalar issue option is a feasibility sensitivity. Both omit congestion,
clock skew, PCIe service and any additional setup or drain guard.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

TICK_PS = 16_000
HEADER_BYTES = 64


def _ceil(n: int, d: int) -> int:
    return (n + d - 1) // d


def _integer(value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class Cell:
    shift: int
    plane: int
    offset: int
    payload: int
    padded: int
    start_ns: int
    finish_ps: int


def cells(
    payload_bytes: int,
    *,
    serialized: bool = False,
    propagation_ns: int = 1030,
    padding: bool = False,
    planes: int = 4,
    plane_slot_ns: int = 128,
    beat_bytes: int = 64,
    core_ns: int = 6,
    issue_gap: int = 1,
    cell_bytes: int = 256,
    ranks: int = 8,
    plane_gbps: int = 25,
) -> tuple[Cell, ...]:
    """One source's cells for a transfer of payload_bytes to **each** peer.

    Each plane reserves at least plane_slot_ns between launches. A scalar
    sequencer also reserves a header beat and the data beats on its shared
    issue port. Round scalar launches to core cycles. Only the final completion
    is rounded to a model tick. The link rate is in gigabits per second.
    """
    for x in (payload_bytes, planes, plane_slot_ns, beat_bytes, core_ns, cell_bytes, plane_gbps):
        _integer(x)
    _integer(propagation_ns, 0)
    _integer(issue_gap)
    _integer(ranks, 2)
    if padding and cell_bytes % beat_bytes:
        raise ValueError("a padded cell must contain a whole number of beats")

    ready = [0] * planes
    issue = 0
    result = []
    for off in range(0, payload_bytes, cell_bytes):
        raw = min(cell_bytes, payload_bytes - off)
        beats = _ceil(raw, beat_bytes)
        size = beats * beat_bytes if padding else raw
        frame = HEADER_BYTES + size
        slot = max(plane_slot_ns, _ceil(frame * 8, plane_gbps))
        # One full cell in the pipeline, then the actual framed message.
        latency_ps = 1000 * propagation_ns + _ceil(
            (cell_bytes + HEADER_BYTES + frame) * 8000, plane_gbps
        )
        for shift in range(1, ranks):
            plane = len(result) % planes
            start = ready[plane]
            if serialized:
                start = core_ns * _ceil(max(start, issue), core_ns)
                issue = start + (max(issue_gap, _ceil(HEADER_BYTES, beat_bytes)) + beats) * core_ns
            ready[plane] = start + slot
            result.append(Cell(shift, plane, off, raw, size, start, start * 1000 + latency_ps))
    return tuple(result)


@lru_cache(maxsize=256, typed=True)
def wire_ticks(payload_bytes: int, **options) -> int:
    """Last receive time in 16 ns ticks. Options are forwarded to cells()."""
    return _ceil(max(c.finish_ps for c in cells(payload_bytes, **options)), TICK_PS)


@dataclass(frozen=True)
class Resources:
    alm: int = 0
    m20k: int = 0
    dsp: int = 0

    def __add__(self, rhs: Resources) -> Resources:
        return Resources(self.alm + rhs.alm, self.m20k + rhs.m20k, self.dsp + rhs.dsp)

    def __sub__(self, rhs: Resources) -> Resources:
        return Resources(self.alm - rhs.alm, self.m20k - rhs.m20k, self.dsp - rhs.dsp)


DEVICE = Resources(427_200, 2713, 1518)
# Fitted shell including its network. No additional proxy network is charged.
REFERENCE_SHELL = Resources(270_371, 1553, 148)
# Optional scenario for two additional controller interfaces. Replace with
# incremental fitted costs when integrating the shell.
DDR_AB_ESTIMATE = Resources(3400, 80, 0)
# Largest integer strictly below 75% for each component.
LIMIT75 = Resources(*((3 * n - 1) // 4 for n in (DEVICE.alm, DEVICE.m20k, DEVICE.dsp)))


@dataclass(frozen=True)
class Capacity:
    shell: Resources
    emif: Resources
    other: Resources
    matrix_m20k: int
    side_m20k: int
    operand_m20k: int
    codec_lut6: int
    increment: Resources
    total: Resources
    headroom: Resources
    margin75: Resources
    raw_gbps: float
    delivered_gbps: float
    converter_gbps: float | None
    effective_gbps: float


def capacity(
    lanes: int = 512,
    *,
    shell: Resources = REFERENCE_SHELL,
    emif: Resources = Resources(),
    other: Resources = Resources(),
    mixer: bool = True,
    router: bool = True,
    banks: int = 1,
    decoders: int = 128,
    freq_mhz: float = 200,
    delivered_gbps: float = 24.0,
    ddr_ports: int = 4,
    port_bits: int = 256,
    ddr_mhz: float = 266,
    side_lanes: int = 256,
    fmt: str = "q20",
) -> Capacity:
    """Count a proposed addition to the shell. All memory rates use decimal GB/s.

    DDR4 A and B together expose four modeled controller ports. The count
    of local buffering copies (banks) is independent. The default delivered
    bandwidth is an assumption, capped by port and conversion bandwidth.
    The router alone reads FP16 weights directly and bypasses Q4 conversion.

    Include fitted DDR interface costs in emif and known glue or codec costs
    in other. Both default to zero. Generic LUT6 counts remain separate
    from ALMs. Positive margins alone cannot certify placement or timing.
    """
    for item in (shell, emif, other):
        for value in (item.alm, item.m20k, item.dsp):
            _integer(value, 0)
    for value in (banks, ddr_ports, port_bits, side_lanes):
        _integer(value)
    _integer(lanes, int(mixer or router))
    compressed = mixer and fmt == "q20"
    _integer(decoders, int(compressed))
    if fmt not in ("q20", "fp32", "packed"):
        raise ValueError("expected q20, packed or fp32 mixer weights")
    if any(not isfinite(x) or x <= 0 for x in (freq_mhz, delivered_gbps, ddr_mhz)):
        raise ValueError("clocks and bandwidth must be finite and positive")
    side = min(lanes, side_lanes)
    if (mixer or router) and side % 2:
        raise ValueError("side lanes must be paired for 40-bit RAM words")

    # 524,288 weights per image. An M20K holds either two 20-bit
    # encodings or one 32-bit weight at each of its 512 addresses.
    matrix = banks * (512 if compressed else 1024) if mixer else 0
    # Optional read-side conversion. Each write carries four Q4_0 blocks
    # (576 bits). Fifteen 40-bit RAMs in parallel by eight groups of 512
    # words hold 4096 records. Replicate the converters across read lanes.
    if fmt == "packed" and mixer:
        if decoders != 128 or lanes not in (256, 512, 1024):
            raise ValueError(
                "packed layout requires 128 incoming weights and 256, 512 or 1024 lanes"
            )
        matrix = 120 * banks
    halves = 16_384 * mixer + 67_584 * router
    aux = banks * (side // 2) * _ceil(halves, 512 * side) if halves else 0
    operand = 128 if halves else 0
    dsp = lanes + 128 if mixer else side if router else 0
    codec = decoders * 149 + lanes * 26 if compressed else 0
    if fmt == "packed" and mixer:
        codec = lanes * (149 + 26)
    increment = Resources(m20k=matrix + aux + operand, dsp=dsp) + emif + other
    total = shell + increment

    raw = ddr_ports * port_bits * ddr_mhz / 8000
    delivered = min(raw, delivered_gbps)
    # A Q4_0 block contains 32 weights in 18 B, including its scale.
    conversion = decoders * freq_mhz * 18 / 32_000 if mixer and fmt in ("q20", "packed") else None
    effective = min(delivered, conversion) if compressed else delivered
    return Capacity(
        shell,
        emif,
        other,
        matrix,
        aux,
        operand,
        codec,
        increment,
        total,
        DEVICE - total,
        LIMIT75 - total,
        raw,
        delivered,
        conversion,
        effective,
    )


def refill_gbps(bytes_: int, ticks: int, *, setup_ticks: int = 5) -> float:
    """Required delivered GB/s from first allowed load through the need time.

    Use five setup ticks for 16 cycles at 200 MHz or four at 250 MHz.
    """
    _integer(bytes_, 0)
    _integer(ticks)
    _integer(setup_ticks, 0)
    if ticks <= setup_ticks:
        raise ValueError("no data cycles remain after setup")
    return bytes_ * 1000 / ((ticks - setup_ticks) * TICK_PS)


# Final post-route entity counts, Arria 10 GT 1150, Quartus Pro 26.1.
# Round ALMs up by entity and use the fitter's DSP Blocks Needed column.
# The traffic generator, JTAG, diagnostic PCIe and top wrapper are excluded.
# The channel totals include the asynchronous command and response FIFOs.
# Charge all four even for a router-only build.
FITTED_AB = Resources(47, 8, 0) + Resources(1650, 60, 0)
FITTED_ROUTER = Resources(17956, 208, 288) + Resources(1321, 2, 2)
FITTED_STAGING = Resources(24915, 538, 576)


def subsystem_resources(
    *,
    shell: Resources = REFERENCE_SHELL,
    router: bool = True,
    staging: bool = True,
    other: Resources = Resources(),
) -> Resources:
    """Sum the shell and selected component fits, excluding integration and missing logic.

    Staging includes two Q20 matrices, a converter, auxiliary memory and 512 MAC
    lanes with scalar broadcast. The remaining global mixer is unpriced. Router
    includes the local projection, logit RAM and 256-way selection. Each build
    that fetches weights pays for the same four ports once. This separate
    estimate must not be added to the analytic estimates from capacity().
    """
    for item in (shell, other):
        for count in (item.alm, item.m20k, item.dsp):
            _integer(count, 0)
    total = shell + other
    if router or staging:
        total += FITTED_AB
    if router:
        total += FITTED_ROUTER
    if staging:
        total += FITTED_STAGING
    return total
