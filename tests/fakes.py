"""Test doubles shared by the bot and local bridge tests."""

import asyncio

from tts_engine import Quota, TTSError, VoiceInfo


class FakeEngine:
    def __init__(self):
        self.cached: set[tuple[str, str]] = set()
        self.synth_calls: list[tuple[str, str]] = []
        self.fail_on: set[str] = set()
        self.gate: asyncio.Event | None = None  # set -> synthesis blocks until released
        self.voices = [VoiceInfo("id-anna", "Anna", "cloned"), VoiceInfo("id-bob", "Bob")]

    def is_cached(self, text, voice_id):
        return (text, voice_id) in self.cached

    async def synthesize(self, text, voice_id):
        self.synth_calls.append((text, voice_id))
        await asyncio.sleep(0)
        if self.gate is not None:
            await self.gate.wait()
        if text in self.fail_on:
            raise TTSError("boom", 500)
        return f"{voice_id}:{text}".encode()

    @property
    def cached_voices(self):
        return list(self.voices)

    async def list_voices(self, force=False):
        return list(self.voices)

    async def resolve_voice(self, query):
        q = query.casefold()
        return next((v for v in self.voices if q in (v.voice_id, v.name.casefold())), None)

    async def get_quota(self):
        return Quota(used=1500, limit=10000, reset_unix=1700000000)
