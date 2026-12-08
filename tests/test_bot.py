"""Bot tests: coalescer, player queue, message filtering, slash commands.

Discord is never contacted: interactions, messages and voice clients are fakes,
and the TTS engine is an in-memory stub.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fakes import FakeEngine

from bot import GuildPlayer, TTSBot
from coalescer import MessageCoalescer, merge_parts
from config_manager import DEFAULT_VOICE_ID, ConfigManager

KEY = (100, 1)  # (guild_id, user_id)


# ===================================================================== fakes


class FakeVoiceClient:
    """Mimics discord.VoiceClient: play() runs until finish()/stop() calls `after`."""

    def __init__(self, channel_id=555):
        self.played: list[bytes] = []
        self.channel = SimpleNamespace(id=channel_id)
        self.connected = True
        self._after = None
        self.disconnect = AsyncMock()
        self.move_to = AsyncMock()

    def is_connected(self):
        return self.connected

    def is_playing(self):
        return self._after is not None

    def is_paused(self):
        return False

    def play(self, source, after):
        assert self._after is None, "overlapping playback!"
        self.played.append(source)
        self._after = after

    def finish(self):
        after, self._after = self._after, None
        if after:
            after(None)

    stop = finish


async def settle(n=5):
    for _ in range(n):
        await asyncio.sleep(0)


# ================================================================ coalescer


def make_coalescer(engine=None, **kw):
    engine = engine or FakeEngine()
    flushed: list[tuple] = []
    params = {"delay": 0.05, "max_wait": 1.0, "max_chars": 180, **kw}
    c = MessageCoalescer(lambda k, t, v: flushed.append((k, t, v)), engine.is_cached, **params)
    return c, flushed, engine


def test_merge_parts():
    assert merge_parts(["hey", "how are you"]) == "hey. how are you"
    assert merge_parts(["wait!", "what?"]) == "wait! what?"
    assert merge_parts(["one"]) == "one"


async def test_consecutive_messages_merged_after_delay():
    c, flushed, _ = make_coalescer()
    assert c.submit(KEY, "hey", "v") == "buffered"
    assert c.submit(KEY, "how are you", "v") == "buffered"
    assert flushed == []
    await asyncio.sleep(0.12)
    assert flushed == [(KEY, "hey. how are you", "v")]


async def test_debounce_timer_resets_on_each_message():
    c, flushed, _ = make_coalescer(delay=0.1)
    c.submit(KEY, "a", "v")
    await asyncio.sleep(0.06)
    c.submit(KEY, "b", "v")
    await asyncio.sleep(0.06)  # 0.12 s after first, 0.06 s after last
    assert flushed == []
    await asyncio.sleep(0.1)
    assert flushed == [(KEY, "a. b", "v")]


async def test_cache_hit_is_queued_immediately():
    c, flushed, engine = make_coalescer()
    engine.cached.add(("ok", "v"))
    assert c.submit(KEY, "ok", "v") == "immediate"
    assert flushed == [(KEY, "ok", "v")]
    assert not c.has_pending(KEY)


async def test_cache_hit_flushes_older_pending_text_first():
    c, flushed, engine = make_coalescer(delay=10)
    engine.cached.add(("ok", "v"))
    c.submit(KEY, "hey there", "v")
    c.submit(KEY, "ok", "v")
    assert flushed == [(KEY, "hey there", "v"), (KEY, "ok", "v")]


async def test_cache_check_includes_default_emotion():
    c, flushed, engine = make_coalescer()
    engine.cached.add(("[cheerful] ok", "v"))
    assert c.submit(KEY, "ok", "v", "[cheerful]") == "immediate"
    assert flushed == [(KEY, "[cheerful] ok", "v")]


async def test_default_emotion_applied_once_to_merged_text():
    c, flushed, _ = make_coalescer()
    c.submit(KEY, "hey", "v", "[cheerful]")
    c.submit(KEY, "you", "v", "[cheerful]")
    await asyncio.sleep(0.12)
    assert flushed == [(KEY, "[cheerful] hey. you", "v")]


async def test_different_users_not_merged():
    c, flushed, _ = make_coalescer()
    c.submit((100, 1), "from one", "v")
    c.submit((100, 2), "from two", "v")
    await asyncio.sleep(0.12)
    assert sorted(t for _, t, _ in flushed) == ["from one", "from two"]


async def test_overflowing_max_chars_flushes_earlier_buffer():
    c, flushed, _ = make_coalescer(max_chars=20, delay=10)
    c.submit(KEY, "a" * 15, "v")
    c.submit(KEY, "b" * 10, "v")
    assert flushed == [(KEY, "a" * 15, "v")]
    assert c.has_pending(KEY)


async def test_voice_change_flushes_pending():
    c, flushed, _ = make_coalescer(delay=10)
    c.submit(KEY, "first", "v1")
    c.submit(KEY, "second", "v2")
    assert flushed == [(KEY, "first", "v1")]


async def test_max_wait_caps_total_delay():
    c, flushed, _ = make_coalescer(delay=0.1, max_wait=0.2)
    for _ in range(5):  # keeps typing every 0.08 s -> would never flush without the cap
        c.submit(KEY, "more", "v")
        await asyncio.sleep(0.08)
    assert flushed, "max_wait should have forced a flush while the user kept typing"


async def test_cancel_guild_drops_without_speaking():
    c, flushed, _ = make_coalescer()
    c.submit((100, 1), "x", "v")
    c.submit((200, 1), "y", "v")
    assert c.cancel_guild(100) == 1
    await asyncio.sleep(0.12)
    assert flushed == [((200, 1), "y", "v")]


# =================================================================== player


def make_player(engine=None, **kw):
    engine = engine or FakeEngine()
    player = GuildPlayer(100, engine, source_factory=lambda audio: audio, **kw)
    player.voice_client = FakeVoiceClient()
    return player, engine


async def test_clips_play_sequentially_without_cutting_off():
    player, _ = make_player()
    player.enqueue("one", "v")
    player.enqueue("two", "v")
    await settle()
    vc = player.voice_client
    assert vc.played == [b"v:one"]  # second waits for the first
    vc.finish()
    await settle()
    assert vc.played == [b"v:one", b"v:two"]
    vc.finish()
    await player.close()


async def test_synthesis_is_pipelined():
    player, engine = make_player()
    player.enqueue("one", "v")
    player.enqueue("two", "v")
    await settle()
    # "two" was synthesized while "one" is still playing.
    assert [t for t, _ in engine.synth_calls] == ["one", "two"]
    await player.close()


async def test_skip_moves_to_next_clip():
    player, _ = make_player()
    player.enqueue("one", "v")
    player.enqueue("two", "v")
    await settle()
    assert player.skip()
    await settle()
    assert player.voice_client.played == [b"v:one", b"v:two"]
    await player.close()


async def test_skip_with_nothing_playing():
    player, _ = make_player()
    assert not player.skip()


async def test_clear_drops_queue():
    player, _ = make_player()
    for t in ("one", "two", "three"):
        player.enqueue(t, "v")
    await settle()
    assert player.clear() == 2
    await settle()
    assert player.voice_client.played == [b"v:one"]
    assert player.queue.empty()
    await player.close()


async def test_tts_error_reported_and_queue_continues():
    errors = []
    engine = FakeEngine()
    engine.fail_on.add("bad")
    player, _ = make_player(engine, on_error=errors.append)
    player.enqueue("bad", "v")
    player.enqueue("good", "v")
    await settle()
    assert len(errors) == 1
    assert player.voice_client.played == [b"v:good"]
    await player.close()


async def test_queue_limit():
    player, _ = make_player(max_queue=2)
    assert player.enqueue("a", "v")
    assert player.enqueue("b", "v")
    assert player.enqueue("c", "v") is None
    await player.close()


# ====================================================== bot message filtering


@pytest.fixture
def cm(tmp_path):
    return ConfigManager(tmp_path / "config.json")


@pytest.fixture
async def bot(cm):
    b = TTSBot(cm, FakeEngine())
    b.bound_channels[100] = 10
    cm.add_target(1)
    b.coalescer.submit = MagicMock(return_value="buffered")
    yield b
    for player in list(b.players.values()):
        await player.close()


def make_message(content, *, author_id=1, channel_id=10, guild_id=100, is_bot=False, **kw):
    return SimpleNamespace(
        content=content,
        author=SimpleNamespace(id=author_id, bot=is_bot),
        guild=SimpleNamespace(id=guild_id, voice_client=kw.get("voice_client")),
        channel=SimpleNamespace(id=channel_id),
        mentions=kw.get("mentions", []),
        role_mentions=[],
        channel_mentions=[],
    )


async def test_target_message_is_submitted(bot):
    await bot.on_message(make_message("hello there"))
    bot.coalescer.submit.assert_called_once_with((100, 1), "hello there", DEFAULT_VOICE_ID, None)


@pytest.mark.parametrize("content", ["// secret note", "  //shh", "//"])
async def test_silent_prefix_not_read(bot, content):
    await bot.on_message(make_message(content))
    bot.coalescer.submit.assert_not_called()


@pytest.mark.parametrize(
    "message",
    [
        make_message("hi", author_id=2),  # not a target
        make_message("hi", channel_id=11),  # not the bound channel
        make_message("hi", guild_id=999),  # guild not joined
        make_message("hi", is_bot=True),
        make_message("😂"),  # emoji-only
        make_message("https://example.com"),  # link-only
    ],
)
async def test_messages_ignored(bot, message):
    await bot.on_message(message)
    bot.coalescer.submit.assert_not_called()


async def test_voice_channel_chat_is_also_read(bot):
    vc = FakeVoiceClient(channel_id=555)
    await bot.on_message(make_message("hi", channel_id=555, voice_client=vc))
    bot.coalescer.submit.assert_called_once()


async def test_mentions_and_user_settings_applied(bot, cm):
    cm.set_voice(1, "id-anna", "Anna")
    cm.set_emotion(1, "cheerful")
    mention = SimpleNamespace(id=42, display_name="Max", name="max")
    await bot.on_message(make_message("<@42> komm", mentions=[mention]))
    bot.coalescer.submit.assert_called_once_with((100, 1), "Max komm", "id-anna", "[cheerful]")


async def test_coalesced_text_reaches_player(cm):
    b = TTSBot(cm, FakeEngine())
    player = b.get_player(100)
    player.voice_client = FakeVoiceClient()
    player._source_factory = lambda audio: audio
    b._on_coalesced((100, 1), "hello", "v")
    await settle()
    assert player.voice_client.played == [b"v:hello"]
    await player.close()


# ============================================================ slash commands


def make_interaction(*, guild_id=100, channel_id=10, user=None, voice_client=None, admin=False):
    interaction = MagicMock()
    state = {"done": False}

    def mark_done(*args, **kwargs):
        state["done"] = True

    interaction.response.is_done = lambda: state["done"]
    interaction.response.send_message = AsyncMock(side_effect=mark_done)
    interaction.response.defer = AsyncMock(side_effect=mark_done)
    interaction.followup.send = AsyncMock()
    interaction.guild = SimpleNamespace(id=guild_id, voice_client=voice_client)
    interaction.guild_id = guild_id
    interaction.channel_id = channel_id
    interaction.user = user or SimpleNamespace(id=5, display_name="Caller", voice=None)
    interaction.permissions = SimpleNamespace(manage_guild=admin)
    return interaction


def admin_interaction(**kw):
    return make_interaction(admin=True, **kw)


def replies(interaction) -> str:
    calls = interaction.response.send_message.call_args_list + (
        interaction.followup.send.call_args_list
    )
    out = []
    for call in calls:
        out.append(call.kwargs.get("content") or "")
        if embed := call.kwargs.get("embed"):
            out.append(f"{embed.title}\n{embed.description}")
    return "\n".join(out)


def command(bot, *path):
    cmd = bot.tree.get_command("tts")
    for name in path:
        cmd = cmd.get_command(name)
    return cmd


def member(uid=1, name="Friend"):
    return SimpleNamespace(id=uid, display_name=name, mention=f"<@{uid}>")


def test_command_tree_structure(cm):
    b = TTSBot(cm, FakeEngine())
    tts = b.tree.get_command("tts")
    assert {c.name for c in tts.commands} == {
        "join", "channel", "leave", "skip", "target", "voice", "emotion", "voices", "quota",
    }  # fmt: skip
    assert {c.name for c in tts.get_command("target").commands} == {"add", "remove", "list"}


@pytest.fixture
def plain_bot(cm):
    return TTSBot(cm, FakeEngine())


async def test_target_add_with_voice(plain_bot, cm):
    i = admin_interaction()
    await command(plain_bot, "target", "add").callback(i, member(7, "Lena"), "anna")
    assert cm.is_target(7)
    assert cm.voice_for(7) == "id-anna"
    assert "Now reading **Lena** with voice **Anna**" in replies(i)


async def test_target_add_unknown_voice_does_not_add(plain_bot, cm):
    i = admin_interaction()
    await command(plain_bot, "target", "add").callback(i, member(7), "nope")
    assert not cm.is_target(7)
    assert "No voice matches" in replies(i)


async def test_target_add_twice(plain_bot):
    add = command(plain_bot, "target", "add").callback
    await add(admin_interaction(), member(7), None)
    i = admin_interaction()
    await add(i, member(7), None)
    assert "Already reading" in replies(i)


async def test_target_remove_and_list(plain_bot, cm):
    cm.add_target(7, "id-bob", "Bob")
    cm.add_target(8)
    i = make_interaction()
    await command(plain_bot, "target", "list").callback(i)
    text = replies(i)
    assert "<@7> — Bob" in text
    assert "<@8> — default voice" in text

    i = admin_interaction()
    await command(plain_bot, "target", "remove").callback(i, member(7, "Lena"))
    assert not cm.is_target(7)
    assert "Stopped reading **Lena**" in replies(i)

    i = admin_interaction()
    await command(plain_bot, "target", "remove").callback(i, member(7, "Lena"))
    assert "is not a target" in replies(i)


async def test_voice_command_updates_config(plain_bot, cm):
    i = admin_interaction()
    await command(plain_bot, "voice").callback(i, "Bob", member(7, "Lena"))
    assert cm.voice_for(7) == "id-bob"
    assert cm.get_user(7).voice_name == "Bob"
    assert "now speaks with **Bob**" in replies(i)


@pytest.mark.parametrize(
    ("given", "stored"), [("cheerful", "[cheerful]"), ("[Whispers]", "[whispers]")]
)
async def test_emotion_command_sets_tag(plain_bot, cm, given, stored):
    i = admin_interaction()
    await command(plain_bot, "emotion").callback(i, given, member(7))
    assert cm.get_user(7).emotion == stored
    assert stored in replies(i)


async def test_emotion_command_clears_and_rejects_invalid(plain_bot, cm):
    cm.set_emotion(7, "sad")
    i = admin_interaction()
    await command(plain_bot, "emotion").callback(i, "none", member(7))
    assert cm.get_user(7).emotion is None
    assert "Cleared" in replies(i)

    i = admin_interaction()
    await command(plain_bot, "emotion").callback(i, "<bad>", member(7))
    assert "Invalid audio tag" in replies(i)


async def test_voice_autocomplete(plain_bot):
    cmd = command(plain_bot, "voice")
    choices = await cmd._params["voice"].autocomplete(make_interaction(), "an")
    assert [(c.name, c.value) for c in choices] == [("Anna (cloned)", "id-anna")]


async def test_voices_and_quota(plain_bot):
    i = make_interaction()
    await command(plain_bot, "voices").callback(i)
    assert "**Anna** (cloned) — `id-anna`" in replies(i)

    i = admin_interaction()
    await command(plain_bot, "quota").callback(i)
    assert "**8,500** of 10,000 characters left (85%)" in replies(i)


async def test_join_requires_voice_channel(plain_bot):
    i = make_interaction()
    await command(plain_bot, "join").callback(i)
    assert "Join a voice channel first" in replies(i)
    assert 100 not in plain_bot.bound_channels


async def test_join_connects_and_binds_channel(plain_bot):
    vc = FakeVoiceClient()
    channel = SimpleNamespace(id=555, name="General", connect=AsyncMock(return_value=vc))
    user = SimpleNamespace(id=5, display_name="Caller", voice=SimpleNamespace(channel=channel))
    i = make_interaction(user=user, channel_id=10)
    await command(plain_bot, "join").callback(i)
    channel.connect.assert_awaited_once_with(self_deaf=True, timeout=20.0)
    assert plain_bot.bound_channels[100] == 10
    assert plain_bot.players[100].voice_client is vc
    assert "Joined **General**" in replies(i)


async def test_skip_command(plain_bot):
    i = make_interaction()
    await command(plain_bot, "skip").callback(i)
    assert "Nothing is playing" in replies(i)

    player = plain_bot.get_player(100)
    player.voice_client = FakeVoiceClient()
    player._source_factory = lambda audio: audio
    player.enqueue("one", "v")
    await settle()
    i = make_interaction()
    await command(plain_bot, "skip").callback(i)
    assert "Skipped" in replies(i)
    await player.close()


async def test_leave_cleans_up(plain_bot):
    vc = FakeVoiceClient()
    plain_bot.get_player(100).voice_client = vc
    plain_bot.bound_channels[100] = 10
    i = make_interaction(voice_client=vc)
    await command(plain_bot, "leave").callback(i)
    vc.disconnect.assert_awaited_once()
    assert 100 not in plain_bot.players
    assert 100 not in plain_bot.bound_channels
    assert "Left" in replies(i)


# ================================================================ permissions


@pytest.mark.parametrize(
    ("path", "args"),
    [
        (("target", "add"), (member(7), None)),
        (("target", "remove"), (member(1),)),
        (("quota",), ()),
    ],
)
async def test_admin_commands_refused_for_regular_members(plain_bot, cm, path, args):
    cm.add_target(1)
    i = make_interaction()
    await command(plain_bot, *path).callback(i, *args)
    assert "Only server admins" in replies(i)
    assert cm.list_targets() == [("1", cm.get_user(1))]  # unchanged


async def test_bot_owner_can_use_admin_commands(plain_bot, cm):
    plain_bot.owner_ids = {5}
    i = make_interaction()  # caller id 5, no Manage Server permission
    await command(plain_bot, "target", "add").callback(i, member(7), None)
    assert cm.is_target(7)


@pytest.mark.parametrize(
    "path", [("join",), ("channel",), ("leave",), ("skip",), ("voices",), ("target", "list")]
)
async def test_public_commands_have_no_admin_check(plain_bot, path):
    i = make_interaction()
    await command(plain_bot, *path).callback(i)
    assert "Only server admins" not in replies(i)


def caller(uid=5, name="Caller"):
    return SimpleNamespace(id=uid, display_name=name, voice=None)


async def test_target_can_change_own_voice_and_emotion(plain_bot, cm):
    cm.add_target(5)
    i = make_interaction(user=caller())
    await command(plain_bot, "voice").callback(i, "Anna")  # user defaults to the caller
    assert cm.voice_for(5) == "id-anna"
    assert "**Caller** now speaks with **Anna**" in replies(i)

    i = make_interaction(user=caller())
    await command(plain_bot, "emotion").callback(i, "sad", caller())  # explicit self is fine
    assert cm.get_user(5).emotion == "[sad]"


async def test_non_target_cannot_change_own_settings(plain_bot, cm):
    i = make_interaction(user=caller())
    await command(plain_bot, "voice").callback(i, "Anna")
    assert "Only users whose messages are read aloud" in replies(i)
    i = make_interaction(user=caller())
    await command(plain_bot, "emotion").callback(i, "sad")
    assert cm.get_user(5).emotion is None


async def test_target_cannot_change_other_users_settings(plain_bot, cm):
    cm.add_target(5)
    cm.add_target(7)
    i = make_interaction(user=caller())
    await command(plain_bot, "voice").callback(i, "Anna", member(7))
    assert "another user's settings" in replies(i)
    assert cm.voice_for(7) == DEFAULT_VOICE_ID
    i = make_interaction(user=caller())
    await command(plain_bot, "emotion").callback(i, "sad", member(7))
    assert cm.get_user(7).emotion is None


async def test_admin_can_change_non_target_settings(plain_bot, cm):
    i = admin_interaction()
    await command(plain_bot, "emotion").callback(i, "sad", member(9))
    assert cm.get_user(9).emotion == "[sad]"


async def test_replies_never_ping(plain_bot):
    i = admin_interaction()
    await command(plain_bot, "target", "add").callback(i, member(7, "@everyone"), None)
    kwargs = i.response.send_message.call_args.kwargs
    assert kwargs["allowed_mentions"].everyone is False
    assert kwargs["allowed_mentions"].users is False


# ============================================================ /tts channel


async def test_channel_requires_join(plain_bot):
    i = make_interaction()
    await command(plain_bot, "channel").callback(i)
    assert "Use `/tts join` first" in replies(i)
    assert 100 not in plain_bot.bound_channels


async def test_channel_restricts_reading_to_this_channel(bot):
    vc = FakeVoiceClient(channel_id=555)
    i = make_interaction(channel_id=20)
    await command(bot, "channel").callback(i)
    assert bot.bound_channels[100] == 20
    assert "only** in <#20>" in replies(i)

    await bot.on_message(make_message("old channel", channel_id=10, voice_client=vc))
    await bot.on_message(make_message("vc chat", channel_id=555, voice_client=vc))
    bot.coalescer.submit.assert_not_called()
    await bot.on_message(make_message("here", channel_id=20, voice_client=vc))
    bot.coalescer.submit.assert_called_once()


async def test_join_resets_channel_only_mode(plain_bot):
    plain_bot.bound_channels[100] = 10
    plain_bot.channel_only.add(100)
    vc = FakeVoiceClient()
    channel = SimpleNamespace(id=555, name="General", connect=AsyncMock(return_value=vc))
    user = SimpleNamespace(id=5, display_name="Caller", voice=SimpleNamespace(channel=channel))
    await command(plain_bot, "join").callback(make_interaction(user=user, channel_id=30))
    assert plain_bot.bound_channels[100] == 30
    assert 100 not in plain_bot.channel_only


async def test_leave_clears_channel_only_mode(plain_bot):
    vc = FakeVoiceClient()
    plain_bot.get_player(100).voice_client = vc
    plain_bot.bound_channels[100] = 10
    plain_bot.channel_only.add(100)
    await command(plain_bot, "leave").callback(make_interaction(voice_client=vc))
    assert 100 not in plain_bot.channel_only
