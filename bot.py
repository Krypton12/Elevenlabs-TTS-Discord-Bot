"""Discord server bot: reads configured users' messages aloud in a voice channel.

Flow for each guild message::

    on_message -> filters (bound channel, target user, not "//") -> sanitize()
      -> MessageCoalescer   (cache hit: queue now; else wait 1.2 s to merge bursts)
      -> GuildPlayer.enqueue (starts ElevenLabs synthesis immediately)
      -> worker plays clips one after another via FFmpeg

Voice state changes drive auto-join (follow ``auto_join_users`` into voice) and
auto-leave (disconnect once no target user is left in the channel).

Requirements: ``discord.py[voice]`` + ``davey`` (DAVE E2EE, avoids close code 4017),
FFmpeg on PATH, and the privileged *Message Content* and *Server Members* intents
enabled in the Discord Developer Portal.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import discord
from discord import app_commands

from coalescer import MessageCoalescer
from config_manager import AppConfig, ConfigManager
from sanitizer import KNOWN_TAGS, sanitize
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
        intents.members = True  # privileged too; keeps `channel.members` accurate
        intents.voice_states = True
        super().__init__(intents=intents)
        self.cm = config
        self.engine = engine
        self.dev_guild_id = dev_guild_id
        # Discord application owner (or team members); filled in setup_hook.
        self.owner_ids: set[int] = set()
        self.tree = app_commands.CommandTree(self)
        self.tree.add_command(build_tts_group(self))
        self.tree.on_error = self._on_app_command_error
        self.players: dict[int, GuildPlayer] = {}
        self.bound_channels: dict[int, int] = {}  # guild_id -> text channel id
        # Guilds where only the bound channel is read (not the voice channel's chat).
        self.channel_only: set[int] = set()
        self._last_error_notice: dict[int, float] = {}
        self._background: set[asyncio.Task[Any]] = set()
        # Serializes connect/move/disconnect per guild.
        self._voice_locks: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._leave_timers: dict[int, asyncio.Task[None]] = {}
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
        await self._load_owner_ids()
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

    async def _load_owner_ids(self) -> None:
        try:
            app = self.application or await self.application_info()
        except discord.HTTPException as exc:
            log.warning("Could not fetch application owner: %s", exc)
            return
        if app.team:
            self.owner_ids = {m.id for m in app.team.members}
        elif app.owner:
            self.owner_ids = {app.owner.id}
        log.info("Bot owner id(s): %s", ", ".join(map(str, self.owner_ids)) or "none")

    def is_admin(self, interaction: discord.Interaction) -> bool:
        """Server admin (Manage Server in this channel) or the bot's owner."""
        if interaction.user.id in self.owner_ids:
            return True
        perms = getattr(interaction, "permissions", None)
        return getattr(perms, "manage_guild", False) is True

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
        self.cancel_auto_leave(guild_id)
        self.coalescer.cancel_guild(guild_id)
        self.bound_channels.pop(guild_id, None)
        self.channel_only.discard(guild_id)
        player = self.players.pop(guild_id, None)
        if player is not None:
            await player.close()

    def _on_coalesced(self, key: tuple[int, int], text: str, voice_id: str) -> None:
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
            self._spawn(
                channel.send(
                    f"⚠️ TTS failed: {exc}", allowed_mentions=discord.AllowedMentions.none()
                )
            )

    # -------------------------------------------------------------- events
    def should_read(self, message: Any) -> bool:
        if message.author.bot or message.guild is None:
            return False
        bound = self.bound_channels.get(message.guild.id)
        if bound is None:
            return False
        allowed = {bound}
        vc = message.guild.voice_client
        if (
            message.guild.id not in self.channel_only
            and vc is not None
            and getattr(vc, "channel", None) is not None
        ):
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
            expand_abbreviations=cfg.expand_abbreviations,
            custom_abbreviations=cfg.custom_abbreviations,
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
        if self.user is not None and member.id == self.user.id:
            await self._on_own_voice_state(member.guild, before, after)
            return
        if member.bot or before.channel == after.channel:  # mute/deafen/stream toggles
            return
        guild = member.guild
        async with self._voice_locks[guild.id]:
            if after.channel is not None and self.cm.is_target(member.id):
                if self.cm.is_auto_join(member.id):
                    await self._follow(member, after.channel)
                current = voice_channel(guild)
                if current is not None and current.id == after.channel.id:
                    self.cancel_auto_leave(guild.id)
            current = voice_channel(guild)
            if current and before.channel is not None and before.channel.id == current.id:
                self.check_auto_leave(guild)

    async def _on_own_voice_state(self, guild: Any, before: Any, after: Any) -> None:
        if after.channel is None:
            async with self._voice_locks[guild.id]:
                vc = guild.voice_client
                if vc is not None and vc.is_connected():
                    return  # late event: we have already reconnected
                log.info("Disconnected from voice in guild %s", guild.id)
                await self.cleanup_guild(guild.id)
        elif before.channel is not None and before.channel != after.channel:
            self._rebind_voice_chat(guild.id, before.channel.id, after.channel.id)

    # ------------------------------------------------- auto-join / auto-leave
    def _rebind_voice_chat(self, guild_id: int, old_id: int, new_id: int) -> None:
        """Move the binding along if it pointed at the old voice channel's chat.

        A regular text channel (``/tts join``) or a ``/tts channel`` pin stays put.
        """
        if guild_id not in self.channel_only and self.bound_channels.get(guild_id) == old_id:
            self.bound_channels[guild_id] = new_id

    def _has_targets(self, channel: Any) -> bool:
        return any(not m.bot and self.cm.is_target(m.id) for m in channel.members)

    async def _follow(self, member: Any, channel: Any) -> None:
        """Connect or move to an auto-join user. Caller holds the guild's voice lock."""
        # While waiting for the lock the user may have moved on; a later event handles that.
        current = getattr(member.voice, "channel", None)
        if current is None or current.id != channel.id:
            return
        guild = member.guild
        vc = guild.voice_client
        try:
            if vc is not None and vc.is_connected():
                old = vc.channel
                if old.id != channel.id:
                    if self._has_targets(old):
                        return  # don't abandon a target who is still being read
                    await vc.move_to(channel)
                    if vc.channel.id != channel.id:  # move_to only logs its timeouts
                        log.warning("Guild %s: could not move to %s", guild.id, channel.id)
                        return
                    self._rebind_voice_chat(guild.id, old.id, channel.id)
            else:
                if vc is not None:  # stale client would make connect() fail
                    await vc.disconnect(force=True)
                vc = await channel.connect(self_deaf=True, timeout=20.0)
                self.bound_channels[guild.id] = channel.id
                self.channel_only.discard(guild.id)
        except (discord.DiscordException, TimeoutError) as exc:
            log.warning("Guild %s: auto-join failed: %s", guild.id, exc)
            return
        self.get_player(guild.id).voice_client = vc
        self.bound_channels.setdefault(guild.id, channel.id)

    def check_auto_leave(self, guild: Any) -> None:
        """Start the leave timer if no target user is in the bot's voice channel."""
        vc = guild.voice_client
        channel = voice_channel(guild)
        if vc is None or not vc.is_connected() or channel is None or self._has_targets(channel):
            return
        if guild.id not in self._leave_timers:
            self._leave_timers[guild.id] = asyncio.create_task(self._auto_leave(guild))

    def cancel_auto_leave(self, guild_id: int) -> None:
        task = self._leave_timers.pop(guild_id, None)
        if task is not None:
            task.cancel()

    async def _auto_leave(self, guild: Any) -> None:
        await asyncio.sleep(max(0.0, self.cm.config.auto_leave_delay))
        async with self._voice_locks[guild.id]:
            # Unregister first so cleanup_guild() doesn't cancel this very task.
            self._leave_timers.pop(guild.id, None)
            vc = guild.voice_client
            if vc is None or not vc.is_connected() or self._has_targets(vc.channel):
                return
            log.info("Guild %s: no target users left in voice, leaving", guild.id)
            try:
                await self.cleanup_guild(guild.id)
                await vc.disconnect(force=False)
            except Exception:
                log.exception("Guild %s: auto-leave failed", guild.id)

    async def _on_app_command_error(
        self, interaction: discord.Interaction, error: app_commands.AppCommandError
    ) -> None:
        log.exception("Slash command failed", exc_info=error)
        original = getattr(error, "original", error)
        await reply(interaction, f"❌ Something went wrong: {original}")


def voice_channel(guild: Any) -> Any:
    """The voice channel the bot is in, or None."""
    return getattr(guild.voice_client, "channel", None)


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
    # Never ping anyone: display names and voice names are user-controlled.
    kwargs: dict[str, Any] = {
        "ephemeral": ephemeral,
        "allowed_mentions": discord.AllowedMentions.none(),
    }
    if content is not None:
        kwargs["content"] = content
    if embed is not None:
        kwargs["embed"] = embed
    if interaction.response.is_done():
        await interaction.followup.send(**kwargs)
    else:
        await interaction.response.send_message(**kwargs)


def display(user: Any) -> str:
    """A user's display name, safe to embed in bold markdown."""
    return discord.utils.escape_markdown(user.display_name)


ADMIN_ONLY = "🔒 Only server admins (Manage Server) or the bot owner can do that."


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

    async def settings_target_or_reply(
        interaction: discord.Interaction, user: discord.User | None
    ) -> Any:
        """Whose settings to change, or None (after replying) if not allowed.

        Targets may change their own voice/emotion/auto-join; anything else needs admin.
        """
        subject = user or interaction.user
        if bot.is_admin(interaction):
            return subject
        if subject.id != interaction.user.id:
            await reply(interaction, "🔒 Only server admins can change another user's settings.")
            return None
        if not bot.cm.is_target(subject.id):
            await reply(
                interaction,
                "🔒 Only users whose messages are read aloud can do that. "
                "Ask an admin to add you with `/tts target add`.",
            )
            return None
        return subject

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
        guild_id = interaction.guild.id
        async with bot._voice_locks[guild_id]:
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

            bot.cancel_auto_leave(guild_id)
            bot.get_player(guild_id).voice_client = vc
            bot.bound_channels[guild_id] = interaction.channel_id
            bot.channel_only.discard(guild_id)
        n = len(bot.cm.config.targets)
        await reply(
            interaction,
            f"🔊 Joined **{channel.name}**. Reading {n} target user(s) from "
            f"<#{interaction.channel_id}> (and the voice channel chat). "
            "Start a message with `//` to stay silent.",
            ephemeral=False,
        )

    @tts.command(name="channel", description="Read target users only in this channel")
    async def channel_cmd(interaction: discord.Interaction) -> None:
        guild_id = interaction.guild_id
        if guild_id is None or guild_id not in bot.bound_channels:
            await reply(interaction, "❌ I'm not in a voice channel. Use `/tts join` first.")
            return
        bot.bound_channels[guild_id] = interaction.channel_id
        bot.channel_only.add(guild_id)
        await reply(
            interaction,
            f"📌 Now reading target users **only** in <#{interaction.channel_id}>. "
            "Use `/tts join` again to also read the voice channel chat.",
            ephemeral=False,
        )

    @tts.command(name="leave", description="Stop reading, clear the queue and disconnect")
    async def leave(interaction: discord.Interaction) -> None:
        guild = interaction.guild
        if guild is None:
            await reply(interaction, "I'm not in a voice channel.")
            return
        lock = bot._voice_locks[guild.id]
        if lock.locked():  # an auto-join may take longer than the 3 s reply window
            await interaction.response.defer()
        async with lock:
            vc = guild.voice_client
            if vc is None:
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
        if not bot.is_admin(interaction):
            await reply(interaction, ADMIN_ONLY)
            return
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
        await reply(interaction, f"✅ {verb} **{display(user)}**{voice_note}.", ephemeral=False)

    @target.command(name="remove", description="Stop reading this user's messages")
    async def target_remove(interaction: discord.Interaction, user: discord.User) -> None:
        if not bot.is_admin(interaction):
            await reply(interaction, ADMIN_ONLY)
            return
        if not bot.cm.remove_target(user.id):
            await reply(interaction, f"**{display(user)}** is not a target.")
            return
        guild = interaction.guild
        channel = voice_channel(guild) if guild else None
        if channel is not None and any(m.id == user.id for m in channel.members):
            bot.check_auto_leave(guild)
        await reply(interaction, f"✅ Stopped reading **{display(user)}**.", ephemeral=False)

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
    @tts.command(name="voice", description="Set your (or, as admin, someone's) TTS voice")
    @app_commands.describe(voice="Voice name or ID", user="Whose voice to change (default: you)")
    @app_commands.autocomplete(voice=voice_autocomplete)
    async def voice_cmd(
        interaction: discord.Interaction, voice: str, user: discord.User | None = None
    ) -> None:
        user = await settings_target_or_reply(interaction, user)
        if user is None:
            return
        await interaction.response.defer()
        voice_info = await resolve_voice_or_reply(interaction, voice)
        if voice_info is None:
            return
        bot.cm.set_voice(user.id, voice_info.voice_id, voice_info.name)
        await reply(
            interaction,
            f"🎙️ **{display(user)}** now speaks with **{voice_info.name}**.",
            ephemeral=False,
        )

    @tts.command(name="emotion", description="Set or clear your default emotion tag")
    @app_commands.describe(
        emotion="e.g. cheerful, or 'none'", user="Whose default emotion (default: you)"
    )
    @app_commands.autocomplete(emotion=emotion_autocomplete)
    async def emotion_cmd(
        interaction: discord.Interaction, emotion: str, user: discord.User | None = None
    ) -> None:
        user = await settings_target_or_reply(interaction, user)
        if user is None:
            return
        try:
            tag = bot.cm.set_emotion(user.id, emotion)
        except ValueError as exc:
            await reply(interaction, f"❌ {exc}")
            return
        if tag:
            msg = f"🎭 Default emotion for **{display(user)}** is now `{tag}`."
        else:
            msg = f"🎭 Cleared the default emotion for **{display(user)}**."
        await reply(interaction, msg, ephemeral=False)

    # -------------------------------------------------------------- auto-join
    @tts.command(name="autojoin", description="Follow a target user into voice channels")
    @app_commands.describe(
        action="on, off, or list who is followed", user="Who to follow (default: you)"
    )
    async def autojoin_cmd(
        interaction: discord.Interaction,
        action: Literal["on", "off", "list"],
        user: discord.User | None = None,
    ) -> None:
        if action == "list":
            lines = [f"• <@{uid}>" for uid in bot.cm.list_auto_join()]
            if not lines:
                await reply(interaction, "Auto-join is off for everyone.")
                return
            embed = discord.Embed(title="TTS auto-join", description="\n".join(lines)[:4000])
            await reply(interaction, embed=embed)
            return
        user = await settings_target_or_reply(interaction, user)
        if user is None:
            return
        enable = action == "on"
        if enable and not bot.cm.is_target(user.id):
            await reply(
                interaction,
                f"❌ **{display(user)}** isn't read aloud yet. "
                "Add them with `/tts target add` first.",
            )
            return
        bot.cm.set_auto_join(user.id, enable)
        if enable:
            msg = (
                f"🧲 Auto-join is **on** for **{display(user)}**. "
                "I'll follow the next time they join or switch voice channels."
            )
        else:
            msg = f"🧲 Auto-join is **off** for **{display(user)}**."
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
        if not bot.is_admin(interaction):
            await reply(interaction, ADMIN_ONLY)
            return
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
