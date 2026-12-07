"""Discord server bot: reads configured users' messages aloud in a voice channel.

Flow for each guild message::

    on_message -> filters (bound channel, target user, not "//") -> sanitize()
      -> MessageCoalescer   (cache hit: queue now; else wait 1.2 s to merge bursts)
      -> GuildPlayer.enqueue (starts ElevenLabs synthesis immediately)
      -> worker plays clips one after another via FFmpeg

Requirements: ``discord.py[voice]`` + ``davey`` (DAVE E2EE, avoids close code 4017),
FFmpeg on PATH, and the privileged *Message Content* intent enabled in the
Discord Developer Portal.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import discord
from discord import app_commands

from config_manager import AppConfig, ConfigManager
from sanitizer import KNOWN_TAGS, apply_default_emotion, sanitize
from tts_engine import TTSEngine, TTSError

log = logging.getLogger(__name__)

FFMPEG_BEFORE_OPTIONS = "-hide_banner -loglevel error"
FFMPEG_OPTIONS = "-vn"
PLAYBACK_TIMEOUT = 300.0  # safety net if FFmpeg never calls `after`
ERROR_NOTICE_COOLDOWN = 60.0


def ffmpeg_source(audio: bytes) -> discord.AudioSource:
    """Decode in-memory MP3 bytes with FFmpeg (stdin pipe) into PCM for Discord."""
    return discord.FFmpegPCMAudio(
        io.BytesIO(audio),
        pipe=True,
        before_options=FFMPEG_BEFORE_OPTIONS,
        options=FFMPEG_OPTIONS,
    )


def engine_from_config(cfg: AppConfig, api_key: str | None) -> TTSEngine:
    return TTSEngine(
        api_key=api_key,
        model_id=cfg.model_id,
        language_code=cfg.language_code,
        cache_max_chars=cfg.cache_max_chars,
    )


# =============================================================== coalescer

CoalesceKey = tuple[int, int]  # (guild_id, user_id)
FlushCallback = Callable[[CoalesceKey, str, str], None]  # (key, final_text, voice_id)

_TERMINAL_PUNCTUATION = (".", "!", "?", "…", ",", ";", ":")


def merge_parts(parts: list[str]) -> str:
    """Join consecutive messages into one utterance with natural pauses.

    ``["hey", "how are you"]`` -> ``"hey. how are you"``
    """
    cleaned = [p.strip() for p in parts if p.strip()]
    out = [
        p if i == len(cleaned) - 1 or p.endswith(_TERMINAL_PUNCTUATION) else f"{p}."
        for i, p in enumerate(cleaned)
    ]
    return " ".join(out)


@dataclass
class _Pending:
    parts: list[str]
    voice_id: str
    default_emotion: str | None
    started: float
    handle: asyncio.TimerHandle | None = None


class MessageCoalescer:
    """Per-user debouncer that merges message bursts into one TTS request.

    * A message whose final text is already in the disk cache is emitted
      **immediately** (zero latency, zero credits). Any older buffered text from
      the same user is flushed first so playback order is preserved.
    * Otherwise the message is buffered; the buffer is flushed ``delay`` seconds
      after the user's *last* message, but never later than ``max_wait`` seconds
      after the first one, and early if merging would exceed ``max_chars``.
    * The user's default emotion is applied once to the merged text (not per part).
    """

    def __init__(
        self,
        on_flush: FlushCallback,
        is_cached: Callable[[str, str], bool],
        *,
        delay: float = 1.2,
        max_wait: float = 3.0,
        max_chars: int = 180,
    ) -> None:
        self._on_flush = on_flush
        self._is_cached = is_cached
        self.delay = delay
        self.max_wait = max_wait
        self.max_chars = max_chars
        self._pending: dict[CoalesceKey, _Pending] = {}

    def has_pending(self, key: CoalesceKey) -> bool:
        return key in self._pending

    def submit(
        self,
        key: CoalesceKey,
        text: str,
        voice_id: str,
        default_emotion: str | None = None,
    ) -> str:
        """Add a sanitized message. Returns ``"immediate"`` or ``"buffered"``."""
        loop = asyncio.get_running_loop()

        single = apply_default_emotion(text, default_emotion)
        if self._is_cached(single, voice_id):
            self.flush(key)  # keep order: older buffered text plays first
            self._emit(key, single, voice_id)
            return "immediate"

        pending = self._pending.get(key)
        if pending is not None and (
            pending.voice_id != voice_id
            or pending.default_emotion != default_emotion
            or len(merge_parts([*pending.parts, text])) > self.max_chars
        ):
            self.flush(key)
            pending = None

        now = loop.time()
        if pending is None:
            pending = _Pending([text], voice_id, default_emotion, started=now)
            self._pending[key] = pending
        else:
            pending.parts.append(text)
            if pending.handle:
                pending.handle.cancel()

        wait = min(self.delay, max(0.0, pending.started + self.max_wait - now))
        pending.handle = loop.call_later(wait, self.flush, key)
        return "buffered"

    def flush(self, key: CoalesceKey) -> bool:
        """Emit the user's buffered text now. Returns False if nothing was pending."""
        pending = self._pending.pop(key, None)
        if pending is None:
            return False
        if pending.handle:
            pending.handle.cancel()
        text = apply_default_emotion(merge_parts(pending.parts), pending.default_emotion)
        self._emit(key, text, pending.voice_id)
        return True

    def cancel_guild(self, guild_id: int) -> int:
        """Drop (without speaking) all buffered text for a guild."""
        keys = [k for k in self._pending if k[0] == guild_id]
        for key in keys:
            pending = self._pending.pop(key)
            if pending.handle:
                pending.handle.cancel()
        return len(keys)

    def _emit(self, key: CoalesceKey, text: str, voice_id: str) -> None:
        try:
            self._on_flush(key, text, voice_id)
        except Exception:
            log.exception("Coalescer flush callback failed")


# ================================================================== player


@dataclass
class PlaybackJob:
    text: str
    voice_id: str
    audio: asyncio.Task[bytes] = field(repr=False)


class GuildPlayer:
    """Sequential audio queue for one guild.

    Synthesis starts as soon as a job is enqueued (pipelining: the next clip is
    generated while the current one plays); playback is strictly in order.
    """

    def __init__(
        self,
        guild_id: int,
        engine: Any,
        *,
        source_factory: Callable[[bytes], Any] = ffmpeg_source,
        on_error: Callable[[Exception], None] | None = None,
        max_queue: int = 20,
    ) -> None:
        self.guild_id = guild_id
        self.engine = engine
        self.voice_client: Any = None
        self.queue: asyncio.Queue[PlaybackJob] = asyncio.Queue()
        self.current: PlaybackJob | None = None
        self.max_queue = max_queue
        self._source_factory = source_factory
        self._on_error = on_error
        self._worker: asyncio.Task[None] | None = None

    def enqueue(self, text: str, voice_id: str) -> PlaybackJob | None:
        if self.queue.qsize() >= self.max_queue:
            log.warning("Guild %s: TTS queue full, dropping %r", self.guild_id, text[:40])
            return None
        task = asyncio.create_task(self.engine.synthesize(text, voice_id))
        task.add_done_callback(_consume_task_exception)
        job = PlaybackJob(text, voice_id, task)
        self.queue.put_nowait(job)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name=f"tts-player-{self.guild_id}")
        return job

    def skip(self) -> bool:
        """Stop the current clip (or cancel its pending synthesis)."""
        vc = self.voice_client
        if vc is not None and (vc.is_playing() or vc.is_paused()):
            vc.stop()  # triggers `after` -> worker moves on
            return True
        if self.current is not None and not self.current.audio.done():
            self.current.audio.cancel()
            return True
        return False

    def clear(self) -> int:
        """Drop all queued clips and stop the current one. Returns clips dropped."""
        dropped = 0
        while not self.queue.empty():
            job = self.queue.get_nowait()
            job.audio.cancel()
            self.queue.task_done()
            dropped += 1
        if self.current is not None:
            self.current.audio.cancel()
        self.skip()
        return dropped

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
                log.exception("Guild %s: playback failed", self.guild_id)
            finally:
                self.current = None
                self.queue.task_done()

    async def _play(self, job: PlaybackJob) -> None:
        try:
            audio = await job.audio
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if job.audio.cancelled() and not (current and current.cancelling()):
                return  # job was skipped/cleared, not the worker itself
            raise
        except TTSError as exc:
            log.warning("Guild %s: TTS failed: %s", self.guild_id, exc)
            if self._on_error:
                self._on_error(exc)
            return

        vc = self.voice_client
        if vc is None or not vc.is_connected():
            return

        loop = asyncio.get_running_loop()
        done = asyncio.Event()

        def after(error: Exception | None) -> None:  # called from discord's player thread
            if error:
                log.error("Guild %s: player error: %s", self.guild_id, error)
            loop.call_soon_threadsafe(done.set)

        try:
            vc.play(self._source_factory(audio), after=after)
        except discord.ClientException as exc:
            log.warning("Guild %s: could not play: %s", self.guild_id, exc)
            return
        try:
            await asyncio.wait_for(done.wait(), PLAYBACK_TIMEOUT)
        except TimeoutError:
            log.warning("Guild %s: playback timed out, stopping", self.guild_id)
            vc.stop()


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    # Avoid "Task exception was never retrieved" for clips dropped before playback.
    if not task.cancelled():
        task.exception()


# ===================================================================== bot


class TTSBot(discord.Client):
    def __init__(
        self,
        config: ConfigManager,
        engine: Any,
        *,
        dev_guild_id: int | None = None,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True  # privileged: enable in the Developer Portal
        super().__init__(intents=intents)
        self.cm = config
        self.engine = engine
        self.dev_guild_id = dev_guild_id
        self.tree = app_commands.CommandTree(self)
        self.tree.add_command(build_tts_group(self))
        self.tree.on_error = self._on_app_command_error
        self.players: dict[int, GuildPlayer] = {}
        self.bound_channels: dict[int, int] = {}  # guild_id -> text channel id
        self._last_error_notice: dict[int, float] = {}
        self._background: set[asyncio.Task[Any]] = set()
        cfg = config.config
        self.coalescer = MessageCoalescer(
            self._on_coalesced,
            engine.is_cached,
            delay=cfg.coalesce_delay,
            max_wait=cfg.coalesce_max_wait,
            max_chars=cfg.max_chars,
        )

    # ------------------------------------------------------------ lifecycle
    async def setup_hook(self) -> None:
        if self.dev_guild_id:
            guild = discord.Object(id=self.dev_guild_id)
            self.tree.copy_global_to(guild=guild)
            synced = await self.tree.sync(guild=guild)
            log.info("Synced %d commands to guild %s (instant)", len(synced), self.dev_guild_id)
        else:
            synced = await self.tree.sync()
            log.info("Synced %d global commands (may take a while to appear)", len(synced))
        self._spawn(self._warm_voice_cache())

    async def on_ready(self) -> None:
        log.info("Logged in as %s (id=%s)", self.user, getattr(self.user, "id", "?"))

    async def _warm_voice_cache(self) -> None:
        try:
            voices = await self.engine.list_voices()
            log.info("Loaded %d ElevenLabs voices", len(voices))
        except TTSError as exc:
            log.warning("Could not load ElevenLabs voices: %s", exc)

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    # -------------------------------------------------------------- players
    def get_player(self, guild_id: int) -> GuildPlayer:
        player = self.players.get(guild_id)
        if player is None:
            player = GuildPlayer(
                guild_id, self.engine, on_error=lambda exc: self._report_error(guild_id, exc)
            )
            self.players[guild_id] = player
        return player

    async def cleanup_guild(self, guild_id: int) -> None:
        self.coalescer.cancel_guild(guild_id)
        self.bound_channels.pop(guild_id, None)
        player = self.players.pop(guild_id, None)
        if player is not None:
            await player.close()

    def _on_coalesced(self, key: CoalesceKey, text: str, voice_id: str) -> None:
        player = self.players.get(key[0])
        if player is None or player.voice_client is None:
            return
        player.enqueue(text, voice_id)

    def _report_error(self, guild_id: int, exc: Exception) -> None:
        now = time.monotonic()
        if now - self._last_error_notice.get(guild_id, -1e9) < ERROR_NOTICE_COOLDOWN:
            return
        self._last_error_notice[guild_id] = now
        channel_id = self.bound_channels.get(guild_id)
        channel = self.get_channel(channel_id) if channel_id else None
        if isinstance(channel, discord.abc.Messageable):
            self._spawn(channel.send(f"⚠️ TTS failed: {exc}"))

    # -------------------------------------------------------------- events
    def should_read(self, message: Any) -> bool:
        if message.author.bot or message.guild is None:
            return False
        bound = self.bound_channels.get(message.guild.id)
        if bound is None:
            return False
        allowed = {bound}
        vc = message.guild.voice_client
        if vc is not None and getattr(vc, "channel", None) is not None:
            allowed.add(vc.channel.id)  # the voice channel's built-in text chat
        if message.channel.id not in allowed:
            return False
        return self.cm.is_target(message.author.id)

    async def on_message(self, message: discord.Message) -> None:
        if not self.should_read(message):
            return
        cfg = self.cm.config
        result = sanitize(
            message.content,
            names=mention_names(message),
            max_chars=cfg.max_chars,
            skip_overlong=cfg.skip_overlong,
            custom_emoji_mode=cfg.custom_emoji_mode,
            allow_tag_only=cfg.allow_tag_only,
        )  # "//" silent messages, link-only, emoji-only etc. return None
        if result is None:
            return
        user = self.cm.get_user(message.author.id)
        assert message.guild is not None
        self.coalescer.submit(
            (message.guild.id, message.author.id),
            result.text,
            user.voice_id or cfg.default_voice_id,
            user.emotion,
        )

    async def on_voice_state_update(
        self, member: discord.Member, before: discord.VoiceState, after: discord.VoiceState
    ) -> None:
        if self.user is not None and member.id == self.user.id and after.channel is None:
            log.info("Disconnected from voice in guild %s", member.guild.id)
            await self.cleanup_guild(member.guild.id)

    async def _on_app_command_error(
        self, interaction: discord.Interaction, error: app_commands.AppCommandError
    ) -> None:
        log.exception("Slash command failed", exc_info=error)
        original = getattr(error, "original", error)
        await reply(interaction, f"❌ Something went wrong: {original}")


def mention_names(message: Any) -> dict[str, str]:
    """Snowflake -> display name for user, role and channel mentions."""
    names: dict[str, str] = {}
    for user in getattr(message, "mentions", []):
        names[str(user.id)] = getattr(user, "display_name", None) or user.name
    for role in getattr(message, "role_mentions", []):
        names[str(role.id)] = role.name
    for channel in getattr(message, "channel_mentions", []):
        names[str(channel.id)] = channel.name
    return names


async def reply(
    interaction: discord.Interaction,
    content: str | None = None,
    *,
    embed: discord.Embed | None = None,
    ephemeral: bool = True,
) -> None:
    """Respond whether or not the interaction was already deferred/answered."""
    kwargs: dict[str, Any] = {"ephemeral": ephemeral}
    if content is not None:
        kwargs["content"] = content
    if embed is not None:
        kwargs["embed"] = embed
    if interaction.response.is_done():
        await interaction.followup.send(**kwargs)
    else:
        await interaction.response.send_message(**kwargs)


# ============================================================ slash commands


def build_tts_group(bot: TTSBot) -> app_commands.Group:
    """Build the ``/tts`` command group bound to ``bot``."""
    tts = app_commands.Group(
        name="tts", description="Read messages aloud with ElevenLabs", guild_only=True
    )
    target = app_commands.Group(
        name="target", description="Manage whose messages are read aloud", parent=tts
    )

    # ----------------------------------------------------------- autocomplete
    async def voice_autocomplete(
        interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        voices = bot.engine.cached_voices
        if not voices:
            try:  # autocomplete must answer within 3 s
                voices = await asyncio.wait_for(bot.engine.list_voices(), 2.5)
            except (TTSError, TimeoutError):
                return []
        q = current.casefold().strip()
        matches = [v for v in voices if q in v.name.casefold() or v.voice_id == current.strip()]
        return [app_commands.Choice(name=v.label()[:100], value=v.voice_id) for v in matches[:25]]

    async def emotion_autocomplete(
        interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        q = current.casefold().strip("[] ")
        options = ["none", *KNOWN_TAGS]
        return [app_commands.Choice(name=o, value=o) for o in options if q in o][:25]

    async def resolve_voice_or_reply(interaction: discord.Interaction, query: str) -> Any:
        try:
            voice = await bot.engine.resolve_voice(query)
        except TTSError as exc:
            await reply(interaction, f"❌ {exc}")
            return None
        if voice is None:
            await reply(interaction, f"❌ No voice matches `{query}`. Try `/tts voices`.")
        return voice

    # ------------------------------------------------------------ join/leave
    @tts.command(name="join", description="Join your voice channel and read targets here")
    async def join(interaction: discord.Interaction) -> None:
        voice_state = getattr(interaction.user, "voice", None)
        channel = getattr(voice_state, "channel", None)
        if interaction.guild is None or channel is None:
            await reply(interaction, "❌ Join a voice channel first.")
            return
        await interaction.response.defer(thinking=True)
        vc = interaction.guild.voice_client
        try:
            if vc is not None and vc.is_connected():
                if vc.channel.id != channel.id:
                    await vc.move_to(channel)
            else:
                vc = await channel.connect(self_deaf=True, timeout=20.0)
        except (discord.ClientException, TimeoutError) as exc:
            await reply(interaction, f"❌ Could not connect: {exc}")
            return

        player = bot.get_player(interaction.guild.id)
        player.voice_client = vc
        bot.bound_channels[interaction.guild.id] = interaction.channel_id
        n = len(bot.cm.config.targets)
        await reply(
            interaction,
            f"🔊 Joined **{channel.name}**. Reading {n} target user(s) from "
            f"<#{interaction.channel_id}> (and the voice channel chat). "
            "Start a message with `//` to stay silent.",
            ephemeral=False,
        )

    @tts.command(name="leave", description="Stop reading, clear the queue and disconnect")
    async def leave(interaction: discord.Interaction) -> None:
        guild = interaction.guild
        vc = guild.voice_client if guild else None
        if guild is None or vc is None:
            await reply(interaction, "I'm not in a voice channel.")
            return
        await bot.cleanup_guild(guild.id)
        await vc.disconnect(force=False)
        await reply(interaction, "👋 Left the voice channel.", ephemeral=False)

    @tts.command(name="skip", description="Stop the current message and play the next one")
    async def skip(interaction: discord.Interaction) -> None:
        player = bot.players.get(interaction.guild_id or 0)
        if player is not None and player.skip():
            await reply(interaction, "⏭️ Skipped.", ephemeral=False)
        else:
            await reply(interaction, "Nothing is playing.")

    # --------------------------------------------------------------- targets
    @target.command(name="add", description="Read this user's messages aloud")
    @app_commands.describe(user="Who to read aloud", voice="ElevenLabs voice (optional)")
    @app_commands.autocomplete(voice=voice_autocomplete)
    async def target_add(
        interaction: discord.Interaction, user: discord.User, voice: str | None = None
    ) -> None:
        voice_info = None
        if voice:
            await interaction.response.defer()
            voice_info = await resolve_voice_or_reply(interaction, voice)
            if voice_info is None:
                return
        added = bot.cm.add_target(
            user.id,
            voice_id=voice_info.voice_id if voice_info else None,
            voice_name=voice_info.name if voice_info else None,
        )
        voice_note = f" with voice **{voice_info.name}**" if voice_info else ""
        verb = "Now reading" if added else "Already reading"
        await reply(interaction, f"✅ {verb} **{user.display_name}**{voice_note}.", ephemeral=False)

    @target.command(name="remove", description="Stop reading this user's messages")
    async def target_remove(interaction: discord.Interaction, user: discord.User) -> None:
        if bot.cm.remove_target(user.id):
            await reply(
                interaction, f"✅ Stopped reading **{user.display_name}**.", ephemeral=False
            )
        else:
            await reply(interaction, f"**{user.display_name}** is not a target.")

    @target.command(name="list", description="Show whose messages are read aloud")
    async def target_list(interaction: discord.Interaction) -> None:
        targets = bot.cm.list_targets()
        if not targets:
            await reply(interaction, "No target users yet. Add one with `/tts target add`.")
            return
        lines = []
        for uid, s in targets:
            voice = s.voice_name or s.voice_id or "default voice"
            emotion = f" · {s.emotion}" if s.emotion else ""
            lines.append(f"• <@{uid}> — {voice}{emotion}")
        embed = discord.Embed(title="TTS targets", description="\n".join(lines)[:4000])
        await reply(interaction, embed=embed)

    # ---------------------------------------------------------- voice/emotion
    @tts.command(name="voice", description="Assign an ElevenLabs voice to a user")
    @app_commands.describe(user="Whose voice to change", voice="Voice name or ID")
    @app_commands.autocomplete(voice=voice_autocomplete)
    async def voice_cmd(interaction: discord.Interaction, user: discord.User, voice: str) -> None:
        await interaction.response.defer()
        voice_info = await resolve_voice_or_reply(interaction, voice)
        if voice_info is None:
            return
        bot.cm.set_voice(user.id, voice_info.voice_id, voice_info.name)
        await reply(
            interaction,
            f"🎙️ **{user.display_name}** now speaks with **{voice_info.name}**.",
            ephemeral=False,
        )

    @tts.command(name="emotion", description="Set or clear a user's default emotion tag")
    @app_commands.describe(user="Whose default emotion", emotion="e.g. cheerful, or 'none'")
    @app_commands.autocomplete(emotion=emotion_autocomplete)
    async def emotion_cmd(
        interaction: discord.Interaction, user: discord.User, emotion: str
    ) -> None:
        try:
            tag = bot.cm.set_emotion(user.id, emotion)
        except ValueError as exc:
            await reply(interaction, f"❌ {exc}")
            return
        if tag:
            msg = f"🎭 Default emotion for **{user.display_name}** is now `{tag}`."
        else:
            msg = f"🎭 Cleared the default emotion for **{user.display_name}**."
        await reply(interaction, msg, ephemeral=False)

    # ------------------------------------------------------------ info cmds
    @tts.command(name="voices", description="List voices in the ElevenLabs account")
    async def voices_cmd(interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=True)
        try:
            voices = await bot.engine.list_voices(force=True)
        except TTSError as exc:
            await reply(interaction, f"❌ {exc}")
            return
        if not voices:
            await reply(interaction, "No voices found in the ElevenLabs account.")
            return
        lines, size = [], 0
        for v in voices:
            line = f"• **{v.name}**{f' ({v.category})' if v.category else ''} — `{v.voice_id}`"
            if size + len(line) + 1 > 3900:
                lines.append(f"…and {len(voices) - len(lines)} more")
                break
            lines.append(line)
            size += len(line) + 1
        embed = discord.Embed(
            title=f"ElevenLabs voices ({len(voices)})", description="\n".join(lines)
        )
        await reply(interaction, embed=embed)

    @tts.command(name="quota", description="Show remaining ElevenLabs characters")
    async def quota_cmd(interaction: discord.Interaction) -> None:
        await interaction.response.defer(ephemeral=True)
        try:
            q = await bot.engine.get_quota()
        except TTSError as exc:
            await reply(interaction, f"❌ {exc}")
            return
        pct = 100 * q.remaining / q.limit if q.limit else 0
        reset = f" Resets <t:{q.reset_unix}:R>." if q.reset_unix else ""
        await reply(
            interaction,
            f"📊 **{q.remaining:,}** of {q.limit:,} characters left ({pct:.0f}%), "
            f"{q.used:,} used.{reset}",
        )

    return tts


# ==================================================================== main


async def run_bot(config: ConfigManager, engine: TTSEngine, token: str) -> None:
    """Run the bot until cancelled (used by ``main.py`` for --mode bot/both)."""
    guild_env = os.getenv("DISCORD_GUILD_ID", "").strip()
    bot = TTSBot(config, engine, dev_guild_id=int(guild_env) if guild_env else None)
    async with bot:
        await bot.start(token)


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    discord.utils.setup_logging(level=logging.INFO)
    token = os.getenv("DISCORD_TOKEN")
    if not token:
        raise SystemExit("DISCORD_TOKEN is not set (see .env.example)")
    cm = ConfigManager()
    engine = engine_from_config(cm.config, os.getenv("ELEVENLABS_API_KEY"))
    asyncio.run(run_bot(cm, engine, token))


if __name__ == "__main__":
    main()
