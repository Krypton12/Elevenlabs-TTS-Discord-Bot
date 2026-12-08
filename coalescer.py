"""Per-user message debouncer shared by the Discord bot and the local DM bridge.

Rapid-fire messages ("hey" / "wait" / "look at this") are merged into a single
TTS request so the voice sounds natural and fewer requests are made. Short
messages that are already in the TTS disk cache skip the wait entirely.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from sanitizer import apply_default_emotion

log = logging.getLogger(__name__)

# Any hashable key works: the bot uses (guild_id, user_id), the bridge ("dm", user_id).
CoalesceKey = Hashable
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

    def cancel_where(self, predicate: Callable[[CoalesceKey], bool]) -> int:
        """Drop (without speaking) all buffered text whose key matches."""
        keys = [k for k in self._pending if predicate(k)]
        for key in keys:
            pending = self._pending.pop(key)
            if pending.handle:
                pending.handle.cancel()
        return len(keys)

    def cancel_all(self) -> int:
        return self.cancel_where(lambda _: True)

    def cancel_guild(self, guild_id: int) -> int:
        """Drop all buffered text for a guild (keys of the form ``(guild_id, user_id)``)."""
        return self.cancel_where(lambda k: isinstance(k, tuple) and k[0] == guild_id)

    def _emit(self, key: CoalesceKey, text: str, voice_id: str) -> None:
        try:
            self._on_flush(key, text, voice_id)
        except Exception:
            log.exception("Coalescer flush callback failed")
