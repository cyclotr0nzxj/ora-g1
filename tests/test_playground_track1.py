"""Exercise the Playground relay with a simulated station, model and browser."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import msgpack
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Ora"))
from ora.playground.server import Pilot  # noqa: E402


class Socket:
    def __init__(self):
        self.sent = []

    async def send(self, data):
        self.sent.append(msgpack.unpackb(data))


async def reasoning(hw):
    pilot = Pilot()
    pilot.station, pilot.model, pilot.browser_model = Socket(), Socket(), Socket()
    hello = await pilot.station_down(msgpack.packb({"type": "station_hello", "hardware_status": hw, "pipeline": True}))
    await pilot.model_down(msgpack.packb({"type": "server_hello", "replan_stride": 5, "action_start_offset_steps": 5}))
    await pilot.model_up(msgpack.packb({"type": "pilot", "on": True, "speed": 0.15, "capture": 85}))
    await pilot.model_up(msgpack.packb({"type": "observation", "observation_seq": 0, "state": [1], "images": [b"old"]}))
    await pilot.model_down(msgpack.packb({"type": "route", "route": "text", "observation_seq": 0, "turn_id": 0}))
    return pilot, msgpack.unpackb(hello)


DONE = msgpack.packb({"type": "text_done", "turn_id": 0})
LIVE = {"track": "track1", "readonly": False}


async def begin_refresh(pilot):
    task = asyncio.create_task(pilot.model_down(DONE))
    await asyncio.sleep(0)
    assert not pilot.model.sent
    capture, = pilot.station.sent
    assert capture["type"] == "capture" and capture["quality"] == 85
    return task, {"type": "reply", "id": capture["id"], "capture_seq": 2, "shapes": [[1, 1, 3]],
                  "images": [b"new"], "display": [b"preview"], "state": [2]}


def test_track1_reasoning_refreshes_images_state_and_action_anchor():
    async def run():
        p, hello = await reasoning(LIVE)
        assert hello["fresh_after_reasoning"]
        task, reply = await begin_refresh(p)
        p.recording = True
        display = msgpack.unpackb(await p.station_down(msgpack.packb(reply)))
        assert await task is None
        assert display["type"] == "capture" and display["pilot"] and display["images"] == [b"preview"]
        obs, = p.model.sent
        assert obs["images"] == [b"new"] and obs["state"] == [2] and obs["observation_seq"] == 1
        assert p.browser_model.sent[-1]["frame_ref"] == display["frame_ref"]
        assert p.station.sent[-1]["event"]["capture_seq"] == 2
        await p.model_down(msgpack.packb({"type": "route", "route": "action", "turn_id": 1, "observation_seq": 1}))
        await p.model_down(msgpack.packb({"type": "action_chunk", "turn_id": 1, "observation_seq": 1, "actions": []}))
        execute = p.station.sent[-1]
        assert execute["type"] == "execute" and execute["anchor"] == obs["state"] and execute["pipeline"] == 85

    asyncio.run(run())


@pytest.mark.parametrize("event", ["error", "incomplete", "pause", "home", "reset"])
def test_interrupted_refresh_never_acts_on_cached_frame(event):
    async def run():
        p, _ = await reasoning(LIVE)
        task, reply = await begin_refresh(p)
        failed = event in ("error", "incomplete")
        if failed:
            if event == "error":
                reply = {"type": "reply", "id": reply["id"], "error": "camera offline"}
            else:
                reply.pop("state")
            assert await p.station_down(msgpack.packb(reply)) is None
        else:
            if event == "pause":
                await p.model_up(msgpack.packb({"type": "pilot", "on": False}))
            else:
                await p.station_up(msgpack.packb({"type": event}))
        assert await asyncio.wait_for(task, 1) is None and not p.pending and not p.on
        assert not p.model.sent and len(p.station.sent) == 1
        stops = [x for x in p.browser_model.sent if x["type"] == "pilot_stopped"]
        assert len(stops) == int(failed)
        # Even after a new start, a duplicate or late refresh cannot pump the model.
        await p.model_up(msgpack.packb({"type": "pilot", "on": True}))
        assert await p.station_down(msgpack.packb(reply)) is None
        assert not p.model.sent

    asyncio.run(run())


@pytest.mark.parametrize("hw", [None, {"track": "track1", "readonly": True}, {"track": "track2", "readonly": False}])
def test_other_stations_keep_reasoning_replay(hw):
    async def run():
        p, hello = await reasoning(hw)
        assert not hello.get("fresh_after_reasoning")
        assert await p.model_down(DONE) is None
        assert not p.station.sent and p.model.sent[0]["images"] == [b"old"]

    asyncio.run(run())
