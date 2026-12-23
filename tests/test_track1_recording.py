"""Offline round trip through the streamed station and the production MCAP writer."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import msgpack
import numpy as np
from mcap.reader import make_reader

from g1_ora.adapters.galbot_g1_sim import Job
from ora.playground.recording import Recorder
from ora.playground.station_server import StationServer, _nd
from scripts.analyze_mcap import analyze_file


def test_rejected_chunk_mcap_roundtrip(tmp_path):
    path = tmp_path / "rejected.mcap"
    rows = np.arange(100, dtype=np.float32).reshape(5, 20) / 100
    replies = []

    async def send(data):
        replies.append(msgpack.unpackb(data))

    def submit(actions, speed, pipeline):
        assert speed == 0.25 and not pipeline
        if actions.shape == (1, 20):
            job = Job(2.0, np.zeros((1, 16)), np.zeros(2, bool))
            job.plan_diagnostics = {"track": "track1", "speed": .25,
                                    "z_corrections": [{"row": 0, "side": "left", "dz_m": .002}]}
            job.done.set_exception(RuntimeError("execution failed"))
            return job
        if actions.shape == (2, 20):
            job = Job(0., skipped=True)
            job.done.set_result({"skipped": "stale Track 1 anchor", "anchor_diagnostics": {"drift_mm": 44.5}})
            return job
        exc = RuntimeError("row=4 u=0.43:left:z_floor_violation")
        exc.plan_diagnostics = {"z_floor_m": 0.7656}
        raise exc

    async def record(pool):
        server = StationServer(SimpleNamespace(submit=submit, joints=lambda: np.zeros(14)), 10, 1, pool)
        server.rec = Recorder(path, {})
        try:
            for i, a in enumerate((rows, rows[:, :19], rows[:1], rows[:2])):
                m = dict(id=i, observation_seq=23, turn_id=2, actions=_nd(a), speed=0.25)
                await server._execute_streamed(SimpleNamespace(send=send), m, asyncio.get_running_loop(),
                                               [None], asyncio.Event())
        finally:
            result = server.rec.close()
            assert not result.get("error") and not result.get("dropped"), result

    with ThreadPoolExecutor(1) as pool:
        asyncio.run(record(pool))
    with path.open("rb") as f:
        records = [(ch.topic, json.loads(msg.data)) for _, ch, msg in make_reader(f).iter_messages() if ch.message_encoding == "json"]
    policy = [d for topic, d in records if topic == "/policy/action"]
    assert len(policy) == 4
    rejected, invalid, accepted, skipped = policy
    assert rejected["rejected"] and rejected["reason"] == replies[0]["error"]
    assert (rejected["id"], rejected["turn_id"], rejected["observation_seq"]) == (0, 2, 23)
    assert rejected["diagnostics"]["z_floor_m"] == 0.7656
    np.testing.assert_array_equal([rejected["eef"][f"step_{i}"] for i in range(5)], rows)
    assert invalid["invalid_shape"] == [5, 19] and not invalid["eef"]
    assert not accepted.get("rejected")
    assert skipped["skipped"] and not skipped.get("rejected")
    plan, = [d for topic, d in records if topic == "/action"]
    assert plan["id"] == 2 and len(plan["joint_names"]) == 16
    assert [(d["id"], d["event"], d.get("phase")) for topic, d in records if topic == "/execution"] == [
        (0, "error", "submit"), (1, "error", "submit"), (2, "error", "execute"), (3, "chunk_done", None)]
    report = analyze_file(path)
    assert report["action_chunks"] == 4 and report["track"] == "track1"
    assert len(report["rejected_actions"]) == 2 and report["error_events"] == 3
    assert report["skipped_actions"][0]["diagnostics"]["drift_mm"] == 44.5
    assert report["corrected_actions"][0]["corrections"][0]["dz_m"] == .002
    assert report["speed"]["planned_median"] == .25
