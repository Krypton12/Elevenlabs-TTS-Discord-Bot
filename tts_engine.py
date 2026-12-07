"""Shared ElevenLabs TTS engine (async) with an on-disk MP3 cache.

Used by both the Discord bot (FFmpeg playback) and the local DM bridge
(sounddevice playback). Text is expected to be already sanitized by
:mod:`sanitizer`; inline ElevenLabs audio tags such as ``[whispers]`` are
passed straight through to the model, which performs them.

Cost optimization: messages shorter than ``cache_max_chars`` (normalized) are
stored in ``cache/<sha256>.mp3`` keyed by ``(model_id, voice_id, normalized_text)``
so common reactions ("ok", "ja", "lol", "brb") cost zero credits after the first time.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from elevenlabs.client import AsyncElevenLabs
from elevenlabs.core.api_error import ApiError

from sanitizer import normalize_for_cache

log = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "eleven_v4_turbo"
DEFAULT_OUTPUT_FORMAT = "mp3_44100_128"
_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9]{20}$")


class TTSError(RuntimeError):
    """Raised when audio could not be generated (API, network or quota error)."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class VoiceInfo:
    voice_id: str
    name: str
    category: str | None = None

    def label(self) -> str:
        return f"{self.name} ({self.category})" if self.category else self.name


@dataclass(frozen=True)
class Quota:
    used: int
    limit: int
    reset_unix: int | None = None

    @property
    def remaining(self) -> int:
        return max(self.limit - self.used, 0)


class TTSEngine:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        client: Any | None = None,
        model_id: str = DEFAULT_MODEL_ID,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        language_code: str | None = None,
        cache_dir: str | os.PathLike[str] = "cache",
        cache_max_chars: int = 50,
        voices_ttl: float = 600.0,
        max_concurrency: int = 2,
    ) -> None:
        if client is None:
            if not api_key:
                raise ValueError("ELEVENLABS_API_KEY is not set")
            client = AsyncElevenLabs(api_key=api_key)
        self.client = client
        self.model_id = model_id
        self.output_format = output_format
        self.language_code = language_code
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_max_chars = cache_max_chars
        self.voices_ttl = voices_ttl
        # Free/Starter ElevenLabs tiers allow only a few concurrent requests.
        self._api_sem = asyncio.Semaphore(max_concurrency)

        self._voices: list[VoiceInfo] = []
        self._voices_fetched_at = 0.0
        self._voices_lock = asyncio.Lock()
        # key -> future of an in-progress generation, so concurrent identical
        # short messages trigger only one API call.
        self._inflight: dict[str, asyncio.Future[bytes]] = {}

    # ------------------------------------------------------------- caching
    def cache_key(self, text: str, voice_id: str) -> str | None:
        """Return the cache key, or ``None`` if the text is too long to cache."""
        normalized = normalize_for_cache(text)
        if not normalized or len(normalized) >= self.cache_max_chars:
            return None
        raw = f"{self.model_id}\0{voice_id}\0{normalized}".encode()
        return hashlib.sha256(raw).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.mp3"

    def is_cached(self, text: str, voice_id: str) -> bool:
        """True if ``text`` would be served from disk with zero API cost."""
        key = self.cache_key(text.strip(), voice_id)
        return key is not None and self._cache_path(key).is_file()

    def _read_cache(self, key: str) -> bytes | None:
        try:
            data = self._cache_path(key).read_bytes()
        except FileNotFoundError:
            return None
        return data or None

    def _write_cache(self, key: str, audio: bytes) -> None:
        path = self._cache_path(key)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(audio)
        os.replace(tmp, path)  # atomic: readers never see a partial file

    # ---------------------------------------------------------- synthesis
    async def synthesize(self, text: str, voice_id: str) -> bytes:
        """Return MP3 bytes for ``text`` (served from cache when possible)."""
        text = text.strip()
        if not text:
            raise ValueError("Cannot synthesize empty text")

        key = self.cache_key(text, voice_id)
        if key is None:
            return await self._generate(text, voice_id)

        if (cached := await asyncio.to_thread(self._read_cache, key)) is not None:
            log.debug("TTS cache hit: %r", text)
            return cached

        if (pending := self._inflight.get(key)) is not None:
            return await asyncio.shield(pending)

        fut: asyncio.Future[bytes] = asyncio.get_running_loop().create_future()
        self._inflight[key] = fut
        try:
            audio = await self._generate(text, voice_id)
            await asyncio.to_thread(self._write_cache, key, audio)
            fut.set_result(audio)
            return audio
        except asyncio.CancelledError:
            fut.cancel()
            raise
        except Exception as exc:
            fut.set_exception(exc)
            fut.exception()  # mark retrieved: avoid "never retrieved" warning if no waiters
            raise
        finally:
            self._inflight.pop(key, None)

    async def _generate(self, text: str, voice_id: str) -> bytes:
        kwargs: dict[str, Any] = {
            "text": text,
            "model_id": self.model_id,
            "output_format": self.output_format,
        }
        if self.language_code:
            kwargs["language_code"] = self.language_code

        started = time.perf_counter()
        chunks: list[bytes] = []
        try:
            async with self._api_sem:
                # SDK: AsyncTextToSpeechClient.convert is an async generator of byte chunks.
                async for chunk in self.client.text_to_speech.convert(voice_id, **kwargs):
                    if chunk:
                        chunks.append(chunk)
        except ApiError as exc:
            raise TTSError(_describe_api_error(exc), exc.status_code) from exc
        except httpx.HTTPError as exc:
            raise TTSError(f"Network error talking to ElevenLabs: {exc}") from exc

        audio = b"".join(chunks)
        if not audio:
            raise TTSError("ElevenLabs returned no audio")
        log.info(
            "TTS generated %d chars -> %d bytes in %.0f ms",
            len(text),
            len(audio),
            (time.perf_counter() - started) * 1000,
        )
        return audio

    # -------------------------------------------------------------- voices
    @property
    def cached_voices(self) -> list[VoiceInfo]:
        """Last fetched voice list (sync; for slash-command autocomplete)."""
        return list(self._voices)

    async def list_voices(self, *, force: bool = False) -> list[VoiceInfo]:
        """All voices in the account, cached for ``voices_ttl`` seconds."""
        async with self._voices_lock:
            fresh = time.monotonic() - self._voices_fetched_at < self.voices_ttl
            if self._voices and fresh and not force:
                return list(self._voices)

            voices: list[VoiceInfo] = []
            token: str | None = None
            try:
                while True:
                    resp = await self.client.voices.search(page_size=100, next_page_token=token)
                    voices.extend(
                        VoiceInfo(
                            v.voice_id,
                            v.name or v.voice_id,
                            str(v.category) if v.category else None,
                        )
                        for v in resp.voices
                    )
                    token = resp.next_page_token
                    if not resp.has_more or not token:
                        break
            except ApiError as exc:
                raise TTSError(_describe_api_error(exc), exc.status_code) from exc
            except httpx.HTTPError as exc:
                raise TTSError(f"Network error talking to ElevenLabs: {exc}") from exc

            voices.sort(key=lambda v: v.name.casefold())
            self._voices = voices
            self._voices_fetched_at = time.monotonic()
            return list(voices)

    async def resolve_voice(self, name_or_id: str) -> VoiceInfo | None:
        """Find a voice by exact ID, exact name, or unique name prefix (case-insensitive).

        A string that looks like a raw voice ID but is not in the account (e.g. a
        Voice Library voice) is returned as-is so it can still be used.
        """
        query = name_or_id.strip()
        if not query:
            return None
        voices = await self.list_voices()
        for v in voices:
            if v.voice_id == query:
                return v
        q = query.casefold()
        exact = [v for v in voices if v.name.casefold() == q]
        if exact:
            return exact[0]
        prefix = [v for v in voices if v.name.casefold().startswith(q)]
        if len(prefix) == 1:
            return prefix[0]
        if _VOICE_ID_RE.match(query):
            return VoiceInfo(query, query)
        return None

    # --------------------------------------------------------------- quota
    async def get_quota(self) -> Quota:
        try:
            sub = await self.client.user.subscription.get()
        except ApiError as exc:
            raise TTSError(_describe_api_error(exc), exc.status_code) from exc
        except httpx.HTTPError as exc:
            raise TTSError(f"Network error talking to ElevenLabs: {exc}") from exc
        return Quota(
            used=sub.character_count,
            limit=sub.character_limit,
            reset_unix=sub.next_character_count_reset_unix,
        )


def _describe_api_error(exc: ApiError) -> str:
    """Short human-readable message from an ElevenLabs ApiError."""
    detail: Any = exc.body
    if isinstance(detail, dict):
        detail = detail.get("detail", detail)
        if isinstance(detail, dict):
            detail = detail.get("message") or detail.get("status") or detail
    hints = {
        401: "invalid API key",
        402: "out of credits",
        404: "voice or model not found",
        422: "invalid request",
        429: "rate limited / too many concurrent requests",
    }
    hint = hints.get(exc.status_code or 0, "API error")
    return f"ElevenLabs {exc.status_code} ({hint}): {detail}"
