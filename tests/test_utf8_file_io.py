"""Regression tests for explicit UTF-8 file I/O across non-UTF-8 locales."""

from __future__ import annotations

import json
from pathlib import Path

from simllm.backends.htsim_rnic import parse_completion_csv
from simllm.compute.provider import PROFILE_TABLE_SCHEMA, ProfileTableProvider
from simllm.core.step import (
    RequestPhase,
    ScheduledRequest,
    StepRecord,
    StepRecordStream,
    step_records_from_jsonl,
    write_step_records,
)
from simllm.goal.emitter import GoalTrace
from simllm.placement.manifest import (
    FABRIC_SCHEMA,
    PLACEMENT_SCHEMA,
    FabricTopologyManifest,
    PlacementManifest,
)


def test_placement_manifest_load_reads_utf8_non_ascii(tmp_path: Path) -> None:
    payload = {
        "schema": PLACEMENT_SCHEMA,
        "source": "declared",
        "framework": "vllm — 東京",
        "framework_version": "0.1.0",
        "ranks": [
            {
                "global_rank": 0,
                "hostname": "node-α",
                "local_rank": 0,
            }
        ],
    }
    manifest_path = tmp_path / "placement.json"
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    loaded = PlacementManifest.load(manifest_path)
    assert loaded.framework == "vllm — 東京"
    assert loaded.ranks[0].hostname == "node-α"


def test_fabric_topology_manifest_load_reads_utf8_non_ascii(tmp_path: Path) -> None:
    payload = {
        "schema": FABRIC_SCHEMA,
        "nodes": [
            {
                "node_id": "rack-α—01",
                "pool_role": "prefill",
                "gpus": [],
                "nics": [],
            }
        ],
    }
    fabric_path = tmp_path / "fabric.json"
    fabric_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    loaded = FabricTopologyManifest.load(fabric_path)
    assert loaded.nodes[0].node_id == "rack-α—01"


def test_profile_table_provider_load_reads_utf8_non_ascii(tmp_path: Path) -> None:
    payload = {
        "schema": PROFILE_TABLE_SCHEMA,
        "provenance": {
            "source": "cuda_events (μs) — 東京",
            "version": "1.0",
            "gpu": "H100 — α",
            "created": "2026-12-30T00:00:00Z",
        },
        "entries": [],
    }
    table_path = tmp_path / "profile.json"
    table_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    loaded = ProfileTableProvider.load(table_path)
    assert loaded.provenance is not None
    assert loaded.provenance.gpu == "H100 — α"
    assert loaded.provenance.source == "cuda_events (μs) — 東京"


def test_step_records_jsonl_reads_utf8_non_ascii(tmp_path: Path) -> None:
    record = StepRecord(
        step_index=0,
        virtual_time_ps=1000,
        scheduled=[
            ScheduledRequest(
                request_id="req-α—東京",
                phase=RequestPhase.PREFILL,
                num_new_tokens=16,
            )
        ],
    )
    jsonl_path = tmp_path / "steps.jsonl"
    write_step_records([record], jsonl_path)
    # Also verify reading raw UTF-8 (ensure_ascii=False) JSONL lines.
    raw_line = json.dumps(
        json.loads(jsonl_path.read_text(encoding="utf-8").splitlines()[0]),
        ensure_ascii=False,
    )
    jsonl_path.write_text(raw_line + "\n", encoding="utf-8")

    loaded = step_records_from_jsonl(jsonl_path)
    assert len(loaded) == 1
    assert loaded[0].scheduled[0].request_id == "req-α—東京"

    stream_path = tmp_path / "stream.jsonl"
    stream = StepRecordStream(stream_path)
    stream.append(record)
    assert step_records_from_jsonl(stream_path)[0].scheduled[0].request_id == "req-α—東京"


def test_goal_trace_write_utf8(tmp_path: Path) -> None:
    schedule = GoalTrace(num_ranks=2)
    out = schedule.write(tmp_path / "schedule.goal")
    assert out.read_text(encoding="utf-8").startswith("num_ranks 2\n")


def test_parse_completion_csv_reads_utf8_non_ascii(tmp_path: Path) -> None:
    csv_path = tmp_path / "completions.csv"
    csv_path.write_text(
        "profile,flow_id,source,destination,tag,payload_bytes,"
        "start_time_ps,completion_time_ps,fct_ps\n"
        "profile-α—東京,1,0,1,7,4096,0,1000,1000\n",
        encoding="utf-8",
    )
    flows = parse_completion_csv(csv_path)
    assert len(flows) == 1
    assert flows[0].profile == "profile-α—東京"
