"""Independent checks on the lead3 timing model and calibration boundaries."""

from itertools import pairwise
from math import ceil

import pytest

from examples.v100_cc1_n3000_v1.staging import replay


@pytest.mark.parametrize(
    "lead,period",
    [
        (0, 3854224),
        (992, 3825472),
        (2000, 3796240),
        (2256, 3788800),
        (2496, 3786496),
        (3008, 3786496),
        (4000, 3786496),
    ],
)
def test_lookahead_sweep(lead, period):
    r = replay(release_ns=1936, stream=True, lead_ns=lead)
    assert r.period_ns == period
    assert len(r.sites) == 82
    assert len(r.events) == 6554
    assert sum(len(e.parents) for e in r.events) == 11541
    assert len(r.packets) * 8 == 43456
    assert sum(p.bytes for p in r.packets) == 1107218
    assert sum(p.wire_payload for p in r.packets) == 1141504
    assert sum(e.bytes for e in r.events if e.kind == "DDR") == 30965760
    assert sum(e.kind == "GPU" for e in r.events) == 258
    assert sum(e.end - e.body for e in r.events if e.kind.startswith("GPU")) * 16 == 1976384
    assert (sum(e.body - e.start for e in r.events) + r.events[0].end) * 16 == 508768


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"stream": True, "release_ns": 1936},
        {"ddr_gbps": 3.7, "flight_ns": 1950, "issue_gap": 5, "bridge_gbps": 4.5},
        {
            "stream": True,
            "lead_ns": 1000000,
            "io_setup_ns": 0,
            "local_ns": 1000,
            "fpga_ns": {"Norm, gate, down": 500, "Router weights": 10000, "Up finish 768": 8000},
        },
    ],
)
def test_resource_and_precedence_constraints(options):
    r = replay(**options)
    assert all(a.end == b.begin for a, b in pairwise(r.sites))
    by_site = {s.site: {} for s in r.sites}
    for e in r.events:
        assert e.start <= e.body < e.end <= r.sites[e.site + 1].end
        assert all(j < e.id and r.events[j].end <= e.start for j in e.parents)
        by_site[e.site][e.label] = e
    for kind in ["IO", "DDR", "ASU", "Sigmoid", "GPU"]:
        assert all(
            a.end <= b.start for a, b in pairwise(e for e in r.events if e.kind.startswith(kind))
        )
    for site in range(4, 80, 2):
        prev = by_site[site - 1]
        now = by_site[site]
        assert now["Norm, gate, down"].start >= prev["Low B"].end
        assert now["Up weights"].start >= prev["Finish mix"].end
    last = 0
    ports = [0] * 4
    for p in r.packets:
        e = r.events[p.id]
        assert e.kind == "RNIC" and e.site == p.site and e.end >= p.deadline
        assert p.issue_ns % 6 == 0
        assert p.issue_ns >= max(last, ports[p.plane], e.start * 16)
        last = p.issue_ns + 6 * (options.get("issue_gap", 1) + ceil(p.bytes / 64))
        ports[p.plane] = p.issue_ns + 128
        finish = (p.issue_ns + options.get("flight_ns", 1030)) * 1000 + (384 + p.wire_payload) * 320
        assert (p.deadline - 1) * 16000 < finish <= p.deadline * 16000


def test_conservative_projection_default_and_visibility():
    r = replay()
    assert r.period_ns == 3911328
    assert not any(e.kind == "GPU tail" for e in r.events)
    proj = next(e for e in r.events if e.key == "peer1f1p0")
    dma = next(e for e in r.events if e.key == "cell")
    assert proj.end == dma.start
    assert replay(release_ns=1936).period_ns == 3836416
    assert replay(stream=True).period_ns == 3861408


def test_receipts_replace_launch_and_body_exactly_once():
    # Replacing full slots by their nominal duration must preserve the calendar.
    slots = {"ffn_pair": 22400, "gdn": 16576, "stwoPipe1664": 13968}
    predicted = replay(release_ns=1936, stream=True)
    paired = replay(receipt_ns=slots, stream=True, release_ns=4000)
    assert paired.period_ns == predicted.period_ns
    assert paired.sites == predicted.sites
    assert not any(
        e.key in ("mov", "reduce_plus288c8_256", "spair32768", "recc5") for e in paired.events
    )
    assert all(e.start == e.body for e in paired.events if e.key in slots)
    bulk = replay(receipt_ns={"gdn_project": 23344, "sparse_project": 68016, "ffn_pair": 22400})
    assert bulk.sites == replay(release_ns=1936).sites
    initial = replay(receipt_ns={"eight/core/core_lookup": 5568})
    assert initial.events[0].start == 0
    assert initial.sites == replay().sites


def test_per_occurrence_and_fpga_service():
    ffn = [24500.5 + 8 * i for i in range(40)]
    r = replay(
        receipt_ns={"ffn_pair": ffn, "sparse": 60800},
        gpu_ns={"recc5": 6500},
        fpga_ns={"router_project": 1545, "Top 8 and softmax": 1610, "Load weights": 12412},
    )
    pairs = [e for e in r.events if e.key == "ffn_pair"]
    assert [e.end - e.start for e in pairs] == [ceil(x / 16) for x in ffn]
    assert sum(e.key == "sparse" for e in r.events) == 10
    recc = [e for e in r.events if e.key == "recc5"]
    assert len(recc) == 30
    assert all(e.body - e.start == 121 and e.end - e.body == 407 for e in recc)
    assert sum(e.label == "router_project" for e in r.events) == 40
    assert not any(e.key == "router" for e in r.events)
    for e in r.events:
        if e.label == "router_project":
            assert e.end - e.start == 97
            if e.site > 0:
                assert sum(r.events[j].key == "mixed" for j in e.parents) == 4
        if e.label == "Top 8 and softmax":
            assert e.end - e.start == 101
        if e.label == "Load weights":
            assert e.end - e.start == 776


@pytest.mark.parametrize(
    "bad",
    [
        {"release_ns": -1},
        {"lead_ns": True},
        {"local_ns": 1.5},
        {"stream": "on"},
        {"bridge_gbps": 0},
        {"ddr_gbps": float("inf")},
        {"issue_gap": 0},
        {"stream": True, "gpu_ns": {"peer1f1p0": 5000}},
        {"stream": True, "receipt_ns": {"sparse_project": 60000}},
        {"receipt_ns": {"gdn": 1000, "spair32768": 100}},
        {"receipt_ns": {"gdn_project": 1000, "peer1f1p0": 100}},
        {"gpu_ns": {"recc5": 30}, "receipt_ns": {"gdn": 1000}},
        {"fpga_ns": {"router_project": 2000, "Logits local": 150}},
        {"receipt_ns": {"ffn_pair": [1000] * 39}},
        {"gpu_ns": {"mov": [250] * 41}},
        {"gpu_ns": {"recc5": float("nan")}},
        {"receipt_ns": {"sparse": 0}},
        {"fpga_ns": {"invalid": 100}},
    ],
)
def test_reject_ambiguous_or_invalid_calibration(bad):
    with pytest.raises(ValueError):
        replay(**bad)


@pytest.mark.parametrize(
    "gdn,qkv",
    [("spair32768", "stwo1664"), ("stwoPipe768", "stwoPipe1664"), ("stwoPack768", "stwoPack1664")],
)
def test_alternative_kernels_replace_only_matching_fragments(gdn, qkv):
    prices = {gdn: [13219.0] * 30, qkv: 14542.0, "ffn_pair": 25000}
    r = replay(receipt_ns=prices)
    for name, n, ticks in [(gdn, 30, 827), (qkv, 10, 909), ("ffn_pair", 40, 1563)]:
        rows = [e for e in r.events if e.key == name]
        assert len(rows) == n
        assert all(e.body == e.start and e.end - e.start == ticks for e in rows)
    assert sum(e.key == "recc5" for e in r.events) == 30


def test_fusion_replaces_both_operations_and_projection_is_explicit():
    for projection in ("s2p4096", "peer_rebuilt", "peer4f0p0"):
        r = replay(gpu_ns={"joint": 18000, projection: 7328})
        assert not any(e.key in ("spair32768", "recc5", "peer1f1p0") for e in r.events)
        assert sum(e.key == "joint" and e.end - e.body == 1125 for e in r.events) == 30
        assert sum(e.key == projection and e.end - e.body == 458 for e in r.events) == 40
    # The variant selection must not leak into a later experiment.
    assert replay().period_ns == 3911328


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gpu_ns": {"joint": 1111}, "receipt_ns": {"gdn": 1555}},
        {"gpu_ns": {"joint": 1111}, "receipt_ns": {"recc5": 1555}},
        {"receipt_ns": {"gdn": 17310, "stwoPack768": 14050}},
        {"gpu_ns": {"stwoPipe768": 100, "spair32768": 99}},
        {"receipt_ns": {"peer_rebuilt": 500, "s2p4096": 800}},
        {"receipt_ns": {"sparse_project": 9000, "s2p4096": 1000}},
        {"stream": True, "receipt_ns": {"peer_rebuilt": 500}},
    ],
)
def test_ambiguous_variant(kwargs):
    with pytest.raises(ValueError):
        replay(**kwargs)


def test_91_receipts_replace_218_entries_and_leave_40_output_projections():
    # Durations from the original simulated 16 ns calendar including launches.
    slots = {
        "lookup": 5568,
        "expand_ple": 14064,
        "normalize": 4800,
        "initial": 7456,
        "up": [6192] * 3,
        "keep": 9248,
        "inject_dense_post": 27024,
        "gdn": [16576] * 30,
        "sparse": [61248] * 10,
        "ffn_pair": [22400] * 40,
        "vocab_pick": 117472,
        "commit": 4464,
    }
    baseline = replay(release_ns=1936, stream=True)
    groups = replay(receipt_ns=slots, stream=True)
    assert groups.sites == baseline.sites
    assert groups.period_ns == 3786496
    assert not any(e.kind == "Launch" for e in groups.events)
    measured = [e for e in groups.events if e.kind == "GPU" and e.key in slots]
    assert len(measured) == 91
    assert all(e.start == e.body for e in measured)
    remaining = [e for e in groups.events if e.kind == "GPU" and e.key not in slots]
    assert len(remaining) == 40
    assert all(e.key == "peer1f1p0" and e.body - e.start == 121 for e in remaining)
    assert sum(e.kind == "GPU" for e in baseline.events) - len(remaining) == 218
    assert [e.site for e in measured if e.key == "up"] == [-1, 0, 1]
    # Repricing uncovered launches only affects the local output projections.
    local = replay(receipt_ns=slots, release_ns=9000, local_ns=1999)
    assert [e.body - e.start for e in local.events if e.key == "peer1f1p0"] == [125] * 40
    assert all(e.start == e.body for e in local.events if e.key in slots)


def test_alias_and_canonical_keys_are_equivalent():
    aliases = {
        "lookup": 6001,
        "normalize": 5300,
        "initial": 7400,
        "up": [6012, 6102, 6201],
        "keep": 9500,
        "commit": 4444,
    }
    canonical = dict(
        zip(
            [
                "eight/core/core_lookup",
                "res/n1024_0",
                "eight/gr/initial",
                "eight/core/b0",
                "eight/grplus/keep",
                "eight/core/end32",
            ],
            aliases.values(),
            strict=True,
        )
    )
    for option in ("gpu_ns", "receipt_ns"):
        x = replay(**{option: aliases})
        y = replay(**{option: canonical})
        assert x.sites == y.sites
        assert [(e.start, e.body, e.end) for e in x.events] == [
            (e.start, e.body, e.end) for e in y.events
        ]


@pytest.mark.parametrize(
    "bad",
    [
        {"gpu_ns": {"vocab_pick": 1000}},
        {"gpu_ns": {"gdn": 3000}},
        {"gpu_ns": {"inject_dense_post": 4400}},
        {"gpu_ns": {"expand_ple": 900}},
        {"receipt_ns": {"lookup": 3000, "eight/core/core_lookup": 3300}},
        {"receipt_ns": {"up": [5300, 5400]}},
        {"receipt_ns": {"expand_ple": 15500}, "gpu_ns": {"eight/core/ple8": 3000}},
        {"receipt_ns": {"vocab_pick": 112000, "digit2_7760": 27800}},
        {"receipt_ns": {"inject_dense_post": 29000, "inject": 5000}},
    ],
)
def test_reject_conflicting_endcap_prices(bad):
    with pytest.raises(ValueError):
        replay(**bad)
