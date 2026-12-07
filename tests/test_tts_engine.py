"""TTSEngine tests against a fake ElevenLabs client (no network, no credits)."""

import asyncio
from types import SimpleNamespace

import pytest
from elevenlabs.core.api_error import ApiError

from tts_engine import TTSEngine, TTSError, VoiceInfo


class FakeTextToSpeech:
    def __init__(self, delay: float = 0.0, error: Exception | None = None):
        self.calls: list[tuple[str, dict]] = []
        self.delay = delay
        self.error = error

    async def convert(self, voice_id, **kwargs):
        # Mirrors the SDK: an async generator yielding byte chunks.
        self.calls.append((voice_id, kwargs))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        yield b"ID3"
        yield f"{voice_id}:{kwargs['text']}".encode()


def make_voice(voice_id, name, category="premade"):
    return SimpleNamespace(voice_id=voice_id, name=name, category=category)


class FakeVoices:
    def __init__(self, pages):
        self.pages = pages
        self.calls = 0

    async def search(self, page_size=None, next_page_token=None):
        idx = int(next_page_token or 0)
        self.calls += 1
        voices = self.pages[idx]
        has_more = idx + 1 < len(self.pages)
        return SimpleNamespace(
            voices=voices,
            has_more=has_more,
            next_page_token=str(idx + 1) if has_more else None,
        )


class FakeSubscription:
    async def get(self):
        return SimpleNamespace(
            character_count=1200, character_limit=10000, next_character_count_reset_unix=1
        )


def make_engine(tmp_path, tts=None, voices=None, **kw):
    client = SimpleNamespace(
        text_to_speech=tts or FakeTextToSpeech(),
        voices=voices or FakeVoices([[]]),
        user=SimpleNamespace(subscription=FakeSubscription()),
    )
    return TTSEngine(client=client, cache_dir=tmp_path / "cache", **kw)


# ---------------------------------------------------------------- synthesis


async def test_passes_model_and_tags_through(tmp_path):
    engine = make_engine(tmp_path)
    audio = await engine.synthesize("[whispers] don't tell them", "voice1")
    assert audio.startswith(b"ID3")
    voice_id, kwargs = engine.client.text_to_speech.calls[0]
    assert voice_id == "voice1"
    assert kwargs["model_id"] == "eleven_v4_turbo"
    assert kwargs["text"] == "[whispers] don't tell them"
    assert "language_code" not in kwargs  # auto-detect for DE/EN code-switching


async def test_language_code_sent_when_configured(tmp_path):
    engine = make_engine(tmp_path, language_code="de")
    await engine.synthesize("hallo", "v")
    assert engine.client.text_to_speech.calls[0][1]["language_code"] == "de"


async def test_short_text_cached_on_disk(tmp_path):
    engine = make_engine(tmp_path)
    first = await engine.synthesize("ok!", "v1")
    second = await engine.synthesize("OK!!!", "v1")  # normalizes to the same key
    assert first == second
    assert len(engine.client.text_to_speech.calls) == 1
    assert len(list((tmp_path / "cache").glob("*.mp3"))) == 1

    # A fresh engine (e.g. after restart) also hits the disk cache.
    engine2 = make_engine(tmp_path)
    assert await engine2.synthesize("ok!", "v1") == first
    assert engine2.client.text_to_speech.calls == []


async def test_cache_is_per_voice(tmp_path):
    engine = make_engine(tmp_path)
    await engine.synthesize("ja", "v1")
    await engine.synthesize("ja", "v2")
    assert len(engine.client.text_to_speech.calls) == 2


async def test_cache_is_per_model(tmp_path):
    a = make_engine(tmp_path)
    b = make_engine(tmp_path, model_id="eleven_flash_v2_5")
    assert a.cache_key("ok", "v") != b.cache_key("ok", "v")


async def test_long_text_not_cached(tmp_path):
    engine = make_engine(tmp_path)
    text = "this message is definitely longer than fifty characters, right?"
    await engine.synthesize(text, "v1")
    await engine.synthesize(text, "v1")
    assert len(engine.client.text_to_speech.calls) == 2
    assert list((tmp_path / "cache").glob("*")) == []


async def test_concurrent_identical_requests_deduplicated(tmp_path):
    engine = make_engine(tmp_path, tts=FakeTextToSpeech(delay=0.05))
    results = await asyncio.gather(*(engine.synthesize("brb", "v1") for _ in range(5)))
    assert len(set(results)) == 1
    assert len(engine.client.text_to_speech.calls) == 1


async def test_api_error_wrapped_and_not_cached(tmp_path):
    err = ApiError(status_code=402, body={"detail": {"message": "quota exceeded"}})
    engine = make_engine(tmp_path, tts=FakeTextToSpeech(error=err))
    with pytest.raises(TTSError) as info:
        await engine.synthesize("ok", "v1")
    assert info.value.status_code == 402
    assert "out of credits" in str(info.value)
    assert list((tmp_path / "cache").glob("*")) == []


async def test_concurrent_waiters_receive_error(tmp_path):
    err = ApiError(status_code=500, body="boom")
    engine = make_engine(tmp_path, tts=FakeTextToSpeech(delay=0.02, error=err))
    results = await asyncio.gather(
        *(engine.synthesize("ok", "v1") for _ in range(3)), return_exceptions=True
    )
    assert all(isinstance(r, TTSError) for r in results)


async def test_empty_text_rejected(tmp_path):
    engine = make_engine(tmp_path)
    with pytest.raises(ValueError):
        await engine.synthesize("   ", "v1")


def test_requires_api_key(tmp_path):
    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        TTSEngine(api_key=None, cache_dir=tmp_path)


# ------------------------------------------------------------------- voices

PAGES = [
    [make_voice("id-george", "George"), make_voice("id-anna", "Anna", "cloned")],
    [make_voice("id-annika", "Annika"), make_voice("id-bella", "Bella")],
]


async def test_list_voices_paginates_sorts_and_caches(tmp_path):
    voices = FakeVoices(PAGES)
    engine = make_engine(tmp_path, voices=voices)
    result = await engine.list_voices()
    assert [v.name for v in result] == ["Anna", "Annika", "Bella", "George"]
    assert voices.calls == 2
    await engine.list_voices()
    assert voices.calls == 2  # served from TTL cache
    assert engine.cached_voices == result
    assert result[0].label() == "Anna (cloned)"


@pytest.mark.parametrize(
    ("query", "expected_id"),
    [
        ("id-bella", "id-bella"),  # exact id
        ("george", "id-george"),  # case-insensitive exact name
        ("anna", "id-anna"),  # exact name beats prefix match with Annika
        ("bel", "id-bella"),  # unique prefix
        ("ann", None),  # ambiguous prefix
        ("nobody", None),
        ("AbCdEfGhIjKlMnOpQrSt", "AbCdEfGhIjKlMnOpQrSt"),  # raw library voice id
    ],
)
async def test_resolve_voice(tmp_path, query, expected_id):
    engine = make_engine(tmp_path, voices=FakeVoices(PAGES))
    result = await engine.resolve_voice(query)
    assert (result.voice_id if result else None) == expected_id


# -------------------------------------------------------------------- quota


async def test_quota(tmp_path):
    engine = make_engine(tmp_path)
    quota = await engine.get_quota()
    assert quota.remaining == 8800
    assert quota.limit == 10000


def test_voice_info_label_without_category():
    assert VoiceInfo("x", "Name").label() == "Name"


async def test_is_cached_reflects_disk_and_normalization(tmp_path):
    engine = make_engine(tmp_path)
    assert not engine.is_cached("noooo", "v1")
    await engine.synthesize("noooo", "v1")
    assert engine.is_cached("NOOOOOOO", "v1")  # stretched variant hits the same entry
    assert not engine.is_cached("noooo", "v2")
    assert not engine.is_cached("x" * 60, "v1")  # too long to ever be cached
