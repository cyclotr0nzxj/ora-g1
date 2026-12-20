"""Unit tests for scripts/analyze_mcap.py diagnostics and JSON output."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from mcap.writer import Writer

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYZE_SCRIPT = REPO_ROOT / "scripts" / "analyze_mcap.py"


def _write_synthetic_mcap(path: Path) -> None:
    with path.open("wb") as fh:
        w = Writer(fh)
        w.start()
        sc = w.register_schema(name="json", encoding="jsonschema", data=b"{}")
        ch_ep = w.register_channel(topic="/episode", message_encoding="json", schema_id=sc)
        ch_ex = w.register_channel(topic="/execution", message_encoding="json", schema_id=sc)
        ch_po = w.register_channel(topic="/policy/observation", message_encoding="json", schema_id=sc)
        ch_pa = w.register_channel(topic="/policy/action", message_encoding="json", schema_id=sc)
        ch_pr = w.register_channel(topic="/policy/reasoning", message_encoding="json", schema_id=sc)

        t0 = 1_000_000_000
        w.add_message(
            ch_ep,
            log_time=t0,
            publish_time=t0,
            data=json.dumps({"event": "start", "data": {"station": "Galbot G1 Real (track2, live)"}}).encode(),
        )
        w.add_message(
            ch_ep,
            log_time=t0 + 10_000_000,
            publish_time=t0 + 10_000_000,
            data=json.dumps({"event": "start_episode", "data": {"prompt": "put two blocks in the tray"}}).encode(),
        )
        w.add_message(
            ch_pr,
            log_time=t0 + 50_000_000,
            publish_time=t0 + 50_000_000,
            data=json.dumps({"turn_id": 0, "observation_seq": 0, "text": "I see two red blocks."}).encode(),
        )

        # 4 synthetic chunks: server=200ms, e2e=400ms (net=200ms), UI speed=1.0x, actual chunk=666.7ms (0.25x)
        for i in range(4):
            obs_ns = t0 + (i + 1) * 700_000_000
            act_ns = obs_ns + 400_000_000
            cid = 100.0 + i
            w.add_message(
                ch_po,
                log_time=obs_ns,
                publish_time=obs_ns,
                data=json.dumps({"observation_seq": i + 1, "received_monotonic_ns": obs_ns}).encode(),
            )
            w.add_message(
                ch_ep,
                log_time=act_ns,
                publish_time=act_ns,
                data=json.dumps(
                    {
                        "event": "action_chunk",
                        "data": {
                            "observation_seq": i + 1,
                            "received_monotonic_ns": act_ns,
                            "timing": {
                                "prepare_ms": 5.0,
                                "generate_ms": 185.0,
                                "decode_ms": 10.0,
                                "total_ms": 200.0,
                            },
                        },
                    }
                ).encode(),
            )
            w.add_message(
                ch_pa,
                log_time=act_ns + 5_000_000,
                publish_time=act_ns + 5_000_000,
                data=json.dumps({"observation_seq": i + 1, "speed": 1.0, "pipeline": 85}).encode(),
            )
            w.add_message(
                ch_ex,
                log_time=act_ns + 10_000_000,
                publish_time=act_ns + 10_000_000,
                data=json.dumps({"event": "chunk_start", "chunk": cid}).encode(),
            )
            w.add_message(
                ch_ex,
                log_time=act_ns + 676_666_667,
                publish_time=act_ns + 676_666_667,
                data=json.dumps(
                    {
                        "event": "chunk_done",
                        "chunk": cid,
                        "metrics": {
                            "track": "track2",
                            "batch": False,
                            "underflows": i + 1 if i < 2 else 2,
                            "faults": 0,
                            "camera_fps": [29.5, 29.0, 28.8],
                        },
                    }
                ).encode(),
            )
        w.finish()


def test_analyze_mcap_json_and_text(tmp_path: Path) -> None:
    mcap_path = tmp_path / "synthetic.mcap"
    _write_synthetic_mcap(mcap_path)

    # JSON mode
    proc = subprocess.run(
        [sys.executable, str(ANALYZE_SCRIPT), "--json", str(mcap_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    reports = json.loads(proc.stdout)
    assert len(reports) == 1
    rep = reports[0]
    assert rep["track"] == "track2"
    assert rep["action_chunks"] == 4
    assert rep["reasoning_count"] == 1
    assert rep["error_events"] == 0
    assert rep["final_faults"] == 0
    assert rep["latency_ms"]["server_total"]["p50"] == pytest.approx(200.0, abs=0.5)
    assert rep["latency_ms"]["e2e_obs_to_action"]["p50"] == pytest.approx(400.0, abs=0.5)
    assert rep["latency_ms"]["network_overhead"]["p50"] == pytest.approx(200.0, abs=0.5)
    assert rep["latency_ms"]["chunk_exec"]["p50"] == pytest.approx(666.7, abs=1.0)
    assert rep["speed"]["ui_requested_median"] == pytest.approx(1.0)
    assert rep["speed"]["effective_inferred"] == pytest.approx(0.25, abs=0.01)
    assert rep["speed"]["silent_speed_cap"] is True
    assert rep["speed"]["underflows"] == 2
    assert rep["speed"]["underflow_ratio"] == pytest.approx(0.5)
    assert rep["speed"]["recommended_p50"] == pytest.approx(0.25)

    # Text mode
    proc_txt = subprocess.run(
        [sys.executable, str(ANALYZE_SCRIPT), str(mcap_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Silent speed cap detected!" in proc_txt.stdout
    assert "put two blocks in the tray" in proc_txt.stdout
