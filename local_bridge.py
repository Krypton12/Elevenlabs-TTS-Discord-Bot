"""Local DM bridge: speaks Discord DMs out loud on *this* computer.

Discord bots cannot join DM / group DM calls, so the BetterDiscord plugin
(``DiscordDMVoice.plugin.js``) forwards DM messages to this FastAPI server on
``127.0.0.1``. Flow for each message::

    POST /speak -> filters (target user, not "//") -> sanitize()
      -> MessageCoalescer (cache hit: play now; else wait 1.2 s to merge bursts)
      -> LocalPlayer.enqueue (ElevenLabs synthesis + FFmpeg MP3 -> PCM decode start now)
      -> worker plays clips one after another through sounddevice

To make the other people in the call hear it, point ``local_audio_device`` at a
virtual audio cable whose other end is your Discord microphone (or just let it
play on your speakers if you only want to hear it yourself).

``POST /skip`` or the global hotkey (``F9`` by default) stops the current clip.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import subprocess
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from coalescer import MessageCoalescer
from config_manager import ConfigManager
from sanitizer import sanitize
from tts_engine import TTSError

log = logging.getLogger(__name__)

# Origins of the Discord desktop/web clients (where the BetterDiscord plugin runs).
# "null" is deliberately excluded: any website can send it from a sandboxed frame.
ALLOWED_ORIGINS = (
    "https://discord.com",
    "https://ptb.discord.com",
    "https://canary.discord.com",
)
DM_CHANNEL_TYPES = {"dm", "group_dm"}

SAMPLE_WIDTH = 2  # int16 PCM
DEFAULT_CHANNELS = 2
DECODE_TIMEOUT = 30.0


# ================================================================= audio I/O


class AudioDecodeError(RuntimeError):
    """FFmpeg is missing or could not decode the MP3."""


def decode_mp3(mp3: bytes, samplerate: int, channels: int = DEFAULT_CHANNELS) -> bytes:
    """Decode MP3 bytes to interleaved signed 16-bit PCM with FFmpeg (blocking).

    Resampling to the output device's native rate here avoids PortAudio
    "invalid sample rate" errors on devices that don't run at 44.1 kHz.
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "mp3", "-i", "pipe:0",
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-ac", str(channels), "-ar", str(samplerate),
        "pipe:1",
    ]  # fmt: skip
    try:
        proc = subprocess.run(
            cmd,
            input=mp3,
            capture_output=True,
            timeout=DECODE_TIMEOUT,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # no console flash
        )
    except FileNotFoundError as exc:
        raise AudioDecodeError("FFmpeg was not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("FFmpeg timed out while decoding") from exc
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace").strip()
        raise AudioDecodeError(f"FFmpeg failed ({proc.returncode}): {err[:300]}")
    return proc.stdout


class AudioOutput(Protocol):
    samplerate: int
    channels: int

    async def play(self, pcm: bytes) -> None: ...

    def stop(self) -> bool: ...


class SoundDeviceOutput:
    """Plays int16 PCM through a PortAudio device; ``stop()`` aborts instantly."""

    def __init__(self, device: int | str | None = None, *, channels: int = DEFAULT_CHANNELS):
        import sounddevice as sd  # imported lazily: tests never touch real audio

        self._sd = sd
        try:
            info = sd.query_devices(device, "output")
        except (ValueError, sd.PortAudioError) as exc:
            raise RuntimeError(
                f"Audio output device {device!r} is not available ({exc}). "
                "Run `uv run python main.py --list-devices` and set `local_audio_device` "
                "in config.json."
            ) from exc
        self.device = device
        self.name: str = info["name"]
        self.samplerate = int(info["default_samplerate"])
        self.channels = max(1, min(channels, int(info["max_output_channels"])))
        self._stream: Any = None

    async def play(self, pcm: bytes) -> None:
        sd = self._sd
        loop = asyncio.get_running_loop()
        done = asyncio.Event()
        data = memoryview(pcm)
        pos = 0

        def callback(outdata: Any, frames: int, time_info: Any, status: Any) -> None:
            nonlocal pos
            n = len(outdata)
            chunk = data[pos : pos + n]
            pos += len(chunk)
            outdata[: len(chunk)] = chunk
            if len(chunk) < n:
                outdata[len(chunk) :] = b"\x00" * (n - len(chunk))
                raise sd.CallbackStop

        def finished() -> None:  # PortAudio thread, after drain *or* abort
            with contextlib.suppress(RuntimeError):  # loop already closed
                loop.call_soon_threadsafe(done.set)

        stream = sd.RawOutputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            dtype="int16",
            device=self.device,
            callback=callback,
            finished_callback=finished,
        )
        self._stream = stream
        try:
            stream.start()
            await done.wait()
        finally:
            self._stream = None
            stream.close(ignore_errors=True)  # aborts if still running (e.g. cancelled)

    def stop(self) -> bool:
        stream = self._stream
        if stream is None:
            return False
        stream.abort(ignore_errors=True)  # -> finished callback -> play() returns
        return True


# ==================================================================== player


@dataclass
class LocalJob:
    text: str
    voice_id: str
    audio: asyncio.Task[bytes] = field(repr=False)  # decoded PCM
    skipped: bool = False


class LocalPlayer:
    """Sequential local playback queue with pipelined synthesis + decoding.

    Mirrors :class:`bot.GuildPlayer`: the next clip is generated and decoded
    while the current one plays, so back-to-back messages have no gap.
    """

    def __init__(
        self,
        engine: Any,
        output: AudioOutput,
        *,
        decoder: Callable[[bytes, int, int], bytes] = decode_mp3,
        max_queue: int = 20,
    ) -> None:
        self.engine = engine
        self.output = output
        self.queue: asyncio.Queue[LocalJob] = asyncio.Queue()
        self.current: LocalJob | None = None
        self.max_queue = max_queue
        self._decoder = decoder
        self._worker: asyncio.Task[None] | None = None

    def enqueue(self, text: str, voice_id: str) -> LocalJob | None:
        if self.queue.qsize() >= self.max_queue:
            log.warning("Local TTS queue full, dropping %r", text[:40])
            return None
        task = asyncio.create_task(self._prepare(text, voice_id))
        task.add_done_callback(_consume_task_exception)
        job = LocalJob(text, voice_id, task)
        self.queue.put_nowait(job)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="tts-local-player")
        return job

    async def _prepare(self, text: str, voice_id: str) -> bytes:
        mp3 = await self.engine.synthesize(text, voice_id)
        out = self.output
        return await asyncio.to_thread(self._decoder, mp3, out.samplerate, out.channels)

    def skip(self) -> bool:
        """Stop the current clip, or cancel its synthesis if it isn't ready yet."""
        job = self.current
        if job is None:
            return False
        job.skipped = True
        if not job.audio.done():
            job.audio.cancel()
        self.output.stop()
        return True

    def clear(self) -> int:
        """Drop every queued clip and stop the current one. Returns clips dropped."""
        dropped = 0
        while not self.queue.empty():
            job = self.queue.get_nowait()
            job.audio.cancel()
            self.queue.task_done()
            dropped += 1
        self.skip()
        return dropped

    @property
    def pending(self) -> int:
        return self.queue.qsize() + (self.current is not None)

    async def close(self) -> None:
        self.clear()
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    async def _run(self) -> None:
        while True:
            job = await self.queue.get()
            self.current = job
            try:
                await self._play(job)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Local playback failed")
            finally:
                self.current = None
                self.queue.task_done()

    async def _play(self, job: LocalJob) -> None:
        try:
            pcm = await job.audio
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if job.audio.cancelled() and not (current and current.cancelling()):
                return  # skipped/cleared before it was ready
            raise
        except TTSError as exc:
            log.warning("Local TTS failed: %s", exc)
            return
        except AudioDecodeError as exc:
            log.error("Could not decode audio: %s", exc)
            return
        if job.skipped:
            return
        await self.output.play(pcm)


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    # Avoid "Task exception was never retrieved" for clips dropped before playback.
    if not task.cancelled():
        task.exception()


# ==================================================================== bridge


class DMBridge:
    """Glue between HTTP requests, the coalescer and the local player."""

    def __init__(self, config: ConfigManager, engine: Any, player: LocalPlayer) -> None:
        self.cm = config
        self.engine = engine
        self.player = player
        cfg = config.config
        self.coalescer = MessageCoalescer(
            lambda _key, text, voice_id: self.player.enqueue(text, voice_id),
            engine.is_cached,
            delay=cfg.coalesce_delay,
            max_wait=cfg.coalesce_max_wait,
            max_chars=cfg.max_chars,
        )
        self._hotkey: Any = None

    def speak(
        self, user_id: str, content: str, names: dict[str, str] | None = None
    ) -> tuple[str, str | None]:
        """Returns ``(status, reason)``; status is immediate / buffered / ignored."""
        if not self.cm.is_target(user_id):
            return "ignored", "not_target"
        cfg = self.cm.config
        result = sanitize(
            content,
            names=names,
            max_chars=cfg.max_chars,
            skip_overlong=cfg.skip_overlong,
            custom_emoji_mode=cfg.custom_emoji_mode,
            allow_tag_only=cfg.allow_tag_only,
            expand_abbreviations=cfg.expand_abbreviations,
            custom_abbreviations=cfg.custom_abbreviations,
        )  # "//" silent messages, link-only, emoji-only etc. return None
        if result is None:
            return "ignored", "filtered"
        user = self.cm.get_user(user_id)
        status = self.coalescer.submit(
            ("dm", user_id), result.text, user.voice_id or cfg.default_voice_id, user.emotion
        )
        return status, None

    def skip(self, *, clear: bool = False) -> dict[str, Any]:
        if clear:
            dropped_buffers = self.coalescer.cancel_all()
            dropped = self.player.clear()
            return {"skipped": True, "dropped": dropped + dropped_buffers}
        return {"skipped": self.player.skip()}

    # ------------------------------------------------------------- hotkey
    def start_hotkey(self, loop: asyncio.AbstractEventLoop) -> bool:
        combo = self.cm.config.skip_hotkey
        if not combo:
            return False

        def on_hotkey() -> None:  # pynput listener thread
            with contextlib.suppress(RuntimeError):  # loop closed during shutdown
                loop.call_soon_threadsafe(self.skip)

        try:
            from pynput import keyboard

            listener = keyboard.GlobalHotKeys({combo: on_hotkey})
            listener.start()
        except Exception as exc:  # missing backend, bad combo, no permission...
            log.warning("Global skip hotkey %s unavailable (%s); use POST /skip.", combo, exc)
            return False
        self._hotkey = listener
        log.info("Press %s to skip the current DM message", combo)
        return True

    def stop_hotkey(self) -> None:
        if self._hotkey is not None:
            with contextlib.suppress(Exception):
                self._hotkey.stop()
            self._hotkey = None

    async def close(self) -> None:
        self.stop_hotkey()
        self.coalescer.cancel_all()
        await self.player.close()


# ======================================================================= API


class SpeakRequest(BaseModel):
    model_config = ConfigDict(coerce_numbers_to_str=True)

    user_id: str = Field(min_length=1, max_length=32)
    username: str = ""
    content: str = Field(default="", max_length=8000)
    channel_type: str = "dm"
    # Optional snowflake -> display name map so "<@123>" is read as a name.
    names: dict[str, str] = Field(default_factory=dict)


class SpeakResponse(BaseModel):
    status: Literal["immediate", "buffered", "ignored"]
    reason: str | None = None


class SkipRequest(BaseModel):
    clear: bool = False  # also drop queued clips and buffered messages


def create_app(bridge: DMBridge, *, enable_hotkey: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        if enable_hotkey:
            bridge.start_hotkey(asyncio.get_running_loop())
        try:
            yield
        finally:
            await bridge.close()

    app = FastAPI(title="Discord DM Voice bridge", lifespan=lifespan, docs_url=None)
    app.state.bridge = bridge

    # Reject requests whose Host isn't loopback: blocks DNS-rebinding pages, which
    # would otherwise be "same-origin" and could e.g. read /health without an Origin.
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=sorted({"127.0.0.1", "localhost", "[::1]", bridge.cm.config.bridge_host}),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_ORIGINS),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        # Chrome "Private Network Access": https://discord.com -> 127.0.0.1 preflights
        # carry Access-Control-Request-Private-Network and are rejected without this.
        allow_private_network=True,
        max_age=600,
    )

    # Registered after CORS, so it runs *before* it (outermost).
    @app.middleware("http")
    async def guard_origin(request: Request, call_next):  # type: ignore[no-untyped-def]
        origin = request.headers.get("origin")
        # Browsers always send Origin on cross-site POSTs: block other websites from
        # driving the bridge. Local tools (curl, scripts) send no Origin and pass.
        if origin is not None and origin not in ALLOWED_ORIGINS:
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        return await call_next(request)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "targets": list(bridge.cm.config.targets)}

    @app.post("/speak")
    async def speak(req: SpeakRequest) -> SpeakResponse:
        if req.channel_type not in DM_CHANNEL_TYPES:
            return SpeakResponse(status="ignored", reason="not_dm")
        status, reason = bridge.speak(req.user_id, req.content, req.names)
        if status != "ignored":
            log.info("DM from %s (%s): %s", req.username or "?", req.user_id, status)
        return SpeakResponse(status=status, reason=reason)  # type: ignore[arg-type]

    @app.post("/skip")
    async def skip(req: SkipRequest | None = None) -> dict[str, Any]:
        return bridge.skip(clear=bool(req and req.clear))

    return app


def build_bridge(config: ConfigManager, engine: Any) -> DMBridge:
    """Bridge with real audio output (raises RuntimeError if the device is unusable)."""
    output = SoundDeviceOutput(config.config.local_audio_device)
    log.info("DM audio output: %s @ %d Hz", output.name, output.samplerate)
    return DMBridge(config, engine, LocalPlayer(engine, output))


async def serve_bridge(bridge: DMBridge, host: str, port: int) -> None:
    """Run the HTTP server until cancelled / Ctrl+C (used by ``main.py``)."""
    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(
            create_app(bridge),
            host=host,
            port=port,
            log_config=None,  # keep main.py's logging setup
            log_level="warning",
            lifespan="on",
        )
    )
    log.info("DM bridge listening on http://%s:%d", host, port)
    await server.serve()
