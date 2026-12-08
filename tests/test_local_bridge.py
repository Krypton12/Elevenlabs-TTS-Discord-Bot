"""Local DM bridge tests: HTTP API, filtering, coalescing, playback queue, skip.

No audio device, no network: the TTS engine is the in-memory fake, the MP3
decoder is a stub and the sound output is a controllable fake.
"""

import asyncio
import shutil
import subprocess
import sys

import httpx
import pytest
from fakes import FakeEngine

from config_manager import ConfigManager
from local_bridge import (
    AudioDecodeError,
    DMBridge,
    LocalPlayer,
    create_app,
    decode_mp3,
)

DELAY = 0.05  # coalesce delay used in these tests


class FakeOutput:
    """Mimics SoundDeviceOutput: play() blocks until finish()/stop()."""

    samplerate = 48000
    channels = 2

    def __init__(self):
        self.played: list[bytes] = []
        self._done: asyncio.Event | None = None

    @property
    def is_playing(self):
        return self._done is not None

    async def play(self, pcm):
        assert self._done is None, "overlapping playback!"
        self.played.append(pcm)
        self._done = asyncio.Event()
        try:
            await self._done.wait()
        finally:
            self._done = None

    def stop(self):
        if self._done is None:
            return False
        self._done.set()
        return True

    finish = stop


def fake_decoder(mp3, samplerate, channels):
    assert (samplerate, channels) == (48000, 2)
    if mp3.endswith(b"undecodable"):
        raise AudioDecodeError("bad mp3")
    return b"pcm:" + mp3


async def settle(n=10):
    for _ in range(n):
        await asyncio.sleep(0)


@pytest.fixture
def cm(tmp_path):
    cm = ConfigManager(tmp_path / "config.json")
    cm.config.coalesce_delay = DELAY
    cm.add_target("111")
    return cm


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def output():
    return FakeOutput()


@pytest.fixture
async def bridge(cm, engine, output):
    b = DMBridge(cm, engine, LocalPlayer(engine, output, decoder=fake_decoder))
    yield b
    output.stop()
    await b.close()


@pytest.fixture
async def client(bridge):
    app = create_app(bridge, enable_hotkey=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as c:
        yield c


def dm(content, user_id="111", **extra):
    return {"user_id": user_id, "username": "Friend", "content": content, "channel_type": "dm"} | (
        extra
    )


async def wait_until(predicate, limit=1.0):
    async with asyncio.timeout(limit):
        while not predicate():  # noqa: ASYNC110 (polling test helper)
            await asyncio.sleep(0.005)


# ==================================================================== health


async def test_health(client, cm):
    cm.add_target("222")
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "targets": ["111", "222"]}


# ===================================================================== speak


async def test_speak_target_is_buffered_then_played(client, output, engine):
    r = await client.post("/speak", json=dm("hello there"))
    assert r.json() == {"status": "buffered", "reason": None}
    assert output.played == []
    await wait_until(lambda: output.played)
    assert output.played == [b"pcm:JBFqnCBsd6RMkjVDRZzb:hello there"]


async def test_rapid_messages_are_coalesced(client, output, engine):
    for text in ("hey", "wait", "look at this"):
        await client.post("/speak", json=dm(text))
    await wait_until(lambda: output.played)
    assert [t for t, _ in engine.synth_calls] == ["hey. wait. look at this"]


async def test_different_users_not_merged(client, cm, output, engine):
    cm.add_target("222")
    await client.post("/speak", json=dm("from one"))
    await client.post("/speak", json=dm("from two", user_id="222"))
    await wait_until(lambda: len(engine.synth_calls) == 2)
    assert sorted(t for t, _ in engine.synth_calls) == ["from one", "from two"]


async def test_cache_hit_plays_immediately(client, output, engine):
    engine.cached.add(("ok", "JBFqnCBsd6RMkjVDRZzb"))
    r = await client.post("/speak", json=dm("ok"))
    assert r.json()["status"] == "immediate"
    await settle()
    assert output.played == [b"pcm:JBFqnCBsd6RMkjVDRZzb:ok"]


async def test_user_voice_and_emotion_applied(client, cm, engine, output):
    cm.set_voice("111", "id-anna", "Anna")
    cm.set_emotion("111", "cheerful")
    await client.post("/speak", json=dm("hi <@42>", names={"42": "Max"}))
    await wait_until(lambda: engine.synth_calls)
    assert engine.synth_calls == [("[cheerful] hi Max", "id-anna")]


async def test_numeric_user_id_accepted(client, engine):
    r = await client.post("/speak", json=dm("hi", user_id=111))
    assert r.json()["status"] == "buffered"


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (dm("hello", user_id="999"), "not_target"),
        (dm("// secret"), "filtered"),
        (dm("  //shh"), "filtered"),
        (dm("https://example.com"), "filtered"),
        (dm(""), "filtered"),
        (dm("hi", channel_type="guild_text"), "not_dm"),
    ],
)
async def test_ignored_messages(client, output, engine, payload, reason):
    r = await client.post("/speak", json=payload)
    assert r.status_code == 200
    assert r.json() == {"status": "ignored", "reason": reason}
    await asyncio.sleep(DELAY * 2)
    assert engine.synth_calls == []
    assert output.played == []


async def test_group_dm_accepted(client):
    r = await client.post("/speak", json=dm("hi all", channel_type="group_dm"))
    assert r.json()["status"] == "buffered"


async def test_invalid_payload_rejected(client):
    r = await client.post("/speak", json={"content": "no user"})
    assert r.status_code == 422


async def test_target_changes_apply_without_restart(client, cm):
    cm.remove_target("111")
    r = await client.post("/speak", json=dm("hi"))
    assert r.json()["reason"] == "not_target"


# ==================================================================== player


async def test_clips_play_in_order_without_overlap(bridge, output, engine):
    bridge.player.enqueue("one", "v")
    bridge.player.enqueue("two", "v")
    await wait_until(lambda: output.played)
    await settle()
    assert output.played == [b"pcm:v:one"]
    assert [t for t, _ in engine.synth_calls] == ["one", "two"]  # pipelined
    output.finish()
    await wait_until(lambda: len(output.played) == 2)
    assert output.played[1] == b"pcm:v:two"


async def test_tts_and_decode_errors_do_not_stop_queue(bridge, output, engine):
    engine.fail_on.add("bad")
    bridge.player.enqueue("bad", "v")
    bridge.player.enqueue("undecodable", "v")
    bridge.player.enqueue("good", "v")
    await wait_until(lambda: output.played)
    assert output.played == [b"pcm:v:good"]


async def test_queue_limit(cm, engine, output):
    player = LocalPlayer(engine, output, decoder=fake_decoder, max_queue=1)
    assert player.enqueue("a", "v")
    assert player.enqueue("b", "v") is None
    await player.close()


# ====================================================================== skip


async def test_skip_stops_current_and_plays_next(client, bridge, output):
    bridge.player.enqueue("one", "v")
    bridge.player.enqueue("two", "v")
    await wait_until(lambda: output.is_playing)
    r = await client.post("/skip")
    assert r.json() == {"skipped": True}
    await wait_until(lambda: len(output.played) == 2)
    assert output.played == [b"pcm:v:one", b"pcm:v:two"]


async def test_skip_with_nothing_playing(client):
    r = await client.post("/skip")
    assert r.json() == {"skipped": False}


async def test_skip_cancels_pending_generation(client, bridge, output, engine):
    engine.gate = asyncio.Event()  # synthesis hangs until released
    job = bridge.player.enqueue("slow", "v")
    await settle()
    assert bridge.player.current is job
    r = await client.post("/skip")
    assert r.json() == {"skipped": True}
    await settle()
    assert job.audio.cancelled()
    assert output.played == []
    assert bridge.player.current is None


async def test_skip_clear_drops_queue_and_buffers(client, bridge, output, engine):
    bridge.player.enqueue("one", "v")
    bridge.player.enqueue("two", "v")
    await client.post("/speak", json=dm("still typing"))
    await wait_until(lambda: output.is_playing)
    r = await client.post("/skip", json={"clear": True})
    assert r.json() == {"skipped": True, "dropped": 2}  # "two" + the buffered message
    await asyncio.sleep(DELAY * 3)
    assert output.played == [b"pcm:v:one"]
    assert [t for t, _ in engine.synth_calls] == ["one", "two"]


# ====================================================================== CORS


@pytest.mark.parametrize(
    "origin",
    ["https://discord.com", "https://ptb.discord.com", "https://canary.discord.com"],
)
async def test_cors_preflight_allows_discord(client, origin):
    r = await client.options(
        "/speak",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == origin
    assert r.headers["access-control-allow-private-network"] == "true"


async def test_cors_header_on_actual_request(client):
    r = await client.get("/health", headers={"Origin": "https://discord.com"})
    assert r.headers["access-control-allow-origin"] == "https://discord.com"


async def test_other_websites_are_blocked(client, engine):
    r = await client.post("/speak", json=dm("pwned"), headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    r = await client.post("/skip", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    r = await client.post("/skip", headers={"Origin": "null"})  # sandboxed iframe
    assert r.status_code == 403
    await asyncio.sleep(DELAY * 2)
    assert engine.synth_calls == []


# ==================================================================== hotkey


async def test_hotkey_failure_is_graceful(bridge, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "pynput", None)  # import -> ImportError
    assert bridge.start_hotkey(asyncio.get_running_loop()) is False
    assert "hotkey" in caplog.text.lower()


async def test_hotkey_disabled_by_empty_config(bridge, cm):
    cm.config.skip_hotkey = ""
    assert bridge.start_hotkey(asyncio.get_running_loop()) is False


async def test_hotkey_triggers_skip(bridge, output, monkeypatch):
    captured = {}

    class FakeHotKeys:
        def __init__(self, mapping):
            captured.update(mapping)

        def start(self):
            pass

        def stop(self):
            captured["stopped"] = True

    import pynput.keyboard

    monkeypatch.setattr(pynput.keyboard, "GlobalHotKeys", FakeHotKeys)
    assert bridge.start_hotkey(asyncio.get_running_loop())
    bridge.player.enqueue("one", "v")
    await wait_until(lambda: output.is_playing)
    captured["<f9>"]()  # as if called from the listener thread
    await wait_until(lambda: not output.is_playing)
    bridge.stop_hotkey()
    assert captured["stopped"]


# ==================================================================== decode


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg not installed")
def test_decode_mp3_with_real_ffmpeg():
    mp3 = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
         "-i", "sine=frequency=440:duration=0.5", "-f", "mp3", "pipe:1"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    pcm = decode_mp3(mp3, 48000, 2)
    seconds = len(pcm) / (48000 * 2 * 2)
    assert 0.45 < seconds < 0.6


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg not installed")
def test_decode_garbage_raises():
    with pytest.raises(AudioDecodeError):
        decode_mp3(b"definitely not an mp3", 48000, 2)


async def test_dns_rebinding_host_rejected(client):
    r = await client.get("/health", headers={"Host": "evil.example:8765"})
    assert r.status_code == 400
    r = await client.get("/health", headers={"Host": "localhost:8765"})
    assert r.status_code == 200
