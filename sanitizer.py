"""Turn a raw Discord message into clean text for ElevenLabs TTS.

Pipeline (see :func:`sanitize`):

1. Discord markup  -> speakable text (mentions, custom emoji, timestamps, code, markdown)
2. URLs            -> "a link"; link/attachment-only messages are dropped
3. Emoji / emoticon cues at the start or end -> ElevenLabs audio tag (e.g. 😂 -> [laughs]),
   unless the user already typed an explicit ``[tag]``. All raw emoji are stripped.
4. Length limit    -> truncate cleanly at a sentence/word boundary (or drop)
5. Default emotion -> prepended only if the message still has no tag at all

Tag precedence: explicit ``[tag]`` > emoji cue > per-user default emotion.

This module is pure (no I/O) so it can be unit-tested and shared by the
Discord bot and the local DM bridge.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

# --------------------------------------------------------------------------- tags

# An audio tag: [laughs], [whispers], [happy and excited], [sarcastic] ...
# Must start with a letter so things like "[1]" or "[ ]" are not treated as tags.
_TAG_BODY = r"[^\W\d_][\w '\-]{0,39}"
TAG_RE = re.compile(rf"\[({_TAG_BODY})\]")
_VALID_TAG_RE = re.compile(rf"^{_TAG_BODY}$")
_CLEAR_WORDS = {"", "none", "off", "clear", "reset", "null", "-"}

# Tags documented for ElevenLabs expressive models (shown in help / autocomplete).
# Users may type any other tag too; the model interprets them freely.
KNOWN_TAGS: tuple[str, ...] = (
    "laughs", "chuckles", "sighs", "whispers", "excited", "sad", "curious",
    "annoyed", "crying", "mad", "tired", "nervously", "cheerful", "sarcastic",
    "surprised", "gasps", "shouting", "calm", "happy",
)  # fmt: skip


def has_tag(text: str) -> bool:
    """True if ``text`` contains at least one ``[audio tag]``."""
    return TAG_RE.search(text) is not None


def normalize_tag(value: str | None) -> str | None:
    """Normalize user input into a ``[tag]`` or ``None`` (clear).

    >>> normalize_tag("Cheerful")
    '[cheerful]'
    >>> normalize_tag("[whispers]")
    '[whispers]'
    >>> normalize_tag("none") is None
    True
    """
    if value is None:
        return None
    body = value.strip().strip("[]").strip()
    if body.lower() in _CLEAR_WORDS:
        return None
    body = re.sub(r"\s+", " ", body).lower()
    if not _VALID_TAG_RE.match(body):
        raise ValueError(f"Invalid audio tag: {value!r} (letters, spaces, - and ' only)")
    return f"[{body}]"


# ------------------------------------------------------------------ emoji / cues

# Edge emoji -> audio tag. ``None`` means "strip, but no tag".
# Order matters only for documentation; matching picks the left-most emoji in the run.
EMOJI_TAGS: dict[str, str | None] = {
    "😂": "[laughs]", "🤣": "[laughs]", "😆": "[laughs]", "😹": "[laughs]",
    "😭": "[crying]", "😢": "[crying]", "🥲": "[sad]",
    "😞": "[sad]", "😔": "[sad]", "🙁": "[sad]", "☹️": "[sad]", "☹": "[sad]", "💔": "[sad]",
    "😡": "[mad]", "🤬": "[mad]", "😠": "[mad]",
    "😤": "[annoyed]", "🙄": "[annoyed]", "😒": "[annoyed]",
    "😴": "[tired]", "🥱": "[tired]", "😪": "[tired]",
    "😳": "[nervously]", "😬": "[nervously]", "😅": "[nervously]",
    "🤫": "[whispers]",
    "🤔": "[curious]", "🧐": "[curious]",
    "🤩": "[excited]", "🥳": "[excited]", "🎉": "[excited]",
    "😮‍💨": "[sighs]",
    "😱": "[gasps]", "😮": "[surprised]", "😲": "[surprised]",
    "😏": "[sarcastic]",
}  # fmt: skip

# ASCII emoticons, only recognised as whole tokens at the very start/end of a message.
EMOTICON_TAGS: dict[str, str | None] = {
    "xd": "[laughs]", ":d": "[laughs]", ":'d": "[laughs]",
    ":'(": "[crying]", ":,(": "[crying]",
    ":(": "[sad]", ":-(": "[sad]",
    ">:(": "[mad]", ">:-(": "[mad]",
    "-_-": "[annoyed]", "-.-": "[annoyed]",
    ":o": "[surprised]", ":-o": "[surprised]",
    ":)": None, ":-)": None, ";)": None, ";-)": None, ":p": None, ":-p": None, "<3": None,
}  # fmt: skip

# Unicode pictographs + emoji modifiers. Deliberately broad: anything in here is
# removed from the spoken text so the model never reads "face with tears of joy".
_EMOJI_CLASS = (
    "\U0001f000-\U0001faff"  # emoticons, pictographs, transport, supplemental symbols, flags
    "⌀-⏿"  # misc technical (⌛ ⏰ ⏩)
    "☀-➿"  # misc symbols + dingbats (☀ ❤ ✨ ✅)
    "⬀-⯿"  # stars / arrows (⭐ ⬆)
    "︎️‍⃣"  # variation selectors, ZWJ, keycap
    "\U000e0020-\U000e007f"  # tag sequences (subdivision flags)
)
EMOJI_RE = re.compile(f"[{_EMOJI_CLASS}]+")
_LEADING_EMOJI_RUN = re.compile(rf"^[{_EMOJI_CLASS}\s]+")
_TRAILING_EMOJI_RUN = re.compile(rf"[{_EMOJI_CLASS}\s]+$")

# Longest keys first so "😮‍💨" wins over "😮" at the same position.
_EMOJI_KEYS = sorted(EMOJI_TAGS, key=len, reverse=True)
_EMOTICON_ALT = "|".join(re.escape(e) for e in sorted(EMOTICON_TAGS, key=len, reverse=True))
# "xd" also covers "xDDD"/"XD" via the D+ suffix handling below.
_EMOTICON_TOKEN = rf"(?:x+d+|{_EMOTICON_ALT})"
_LEADING_EMOTICON = re.compile(rf"^\s*({_EMOTICON_TOKEN})(?=\s|$)", re.IGNORECASE)
_TRAILING_EMOTICON = re.compile(rf"(?:^|(?<=\s))({_EMOTICON_TOKEN})\s*$", re.IGNORECASE)


def _emoticon_tag(token: str) -> str | None:
    t = token.lower()
    if re.fullmatch(r"x+d+", t):
        return "[laughs]"
    return EMOTICON_TAGS.get(t)


def _first_mapped_emoji(run: str) -> str | None:
    """Return the tag of the left-most mapped emoji inside an emoji run."""
    best: tuple[int, str | None] | None = None
    for key in _EMOJI_KEYS:
        idx = run.find(key)
        if idx != -1 and (best is None or idx < best[0]):
            best = (idx, EMOJI_TAGS[key])
    return best[1] if best else None


def extract_edge_cue(text: str) -> tuple[str | None, str]:
    """Find an emotion cue at the start or end of ``text``.

    Returns ``(tag_or_None, text_with_edge_emoticons_removed)``. Emoji are *not*
    removed here (that happens globally afterwards), but ASCII emoticons at the
    edges are, since they would otherwise be read aloud ("x d").
    Leading cues take precedence over trailing ones.
    """
    tag: str | None = None
    found = False

    for pattern in (_LEADING_EMOTICON, _TRAILING_EMOTICON):
        # Repeatedly peel emoticons off this edge ("lol :) xD").
        while m := pattern.search(text):
            t = _emoticon_tag(m.group(1))
            if not found and t:
                tag, found = t, True
            text = (text[: m.start()] + text[m.end() :]).strip()
            # Emoji may sit between emoticons; peel them via the emoji check below.
            if not text:
                break

    for run_re in (_LEADING_EMOJI_RUN, _TRAILING_EMOJI_RUN):
        if found:
            break
        if m := run_re.search(text):
            t = _first_mapped_emoji(m.group(0))
            if t:
                tag, found = t, True

    return tag, text


# --------------------------------------------------------------- Discord markup

_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_MASKED_LINK_RE = re.compile(r"\[([^\]\n]+)\]\(\s*<?(?:https?://|www\.)[^)\s]*>?\s*\)")
_USER_MENTION_RE = re.compile(r"<@!?(\d+)>")
_ROLE_MENTION_RE = re.compile(r"<@&(\d+)>")
_CHANNEL_MENTION_RE = re.compile(r"<#(\d+)>")
_SLASH_CMD_RE = re.compile(r"</([\w\- ]+):\d+>")
_CUSTOM_EMOJI_RE = re.compile(r"<a?:(\w+):\d+>")
_TIMESTAMP_RE = re.compile(r"<t:-?\d+(?::[tTdDfFR])?>")
_URL_RE = re.compile(r"<?(?:https?://|www\.)[^\s<>]+>?", re.IGNORECASE)
_LINK_WORDS = "a link"
_REPEATED_LINKS_RE = re.compile(rf"{_LINK_WORDS}(?:[\s,]+{_LINK_WORDS})+")
_LINE_PREFIX_RE = re.compile(r"^\s*(?:>>>\s?|>\s|-#\s|#{1,3}\s|[-*]\s)", re.MULTILINE)
_MD_MARKERS_RE = re.compile(r"\*\*|__|~~|\|\|")
_SINGLE_EMPHASIS_RE = re.compile(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])")
_WS_RE = re.compile(r"\s+")
_SPEAKABLE_RE = re.compile(r"[^\W_]")  # any letter or digit


def clean_discord_markup(
    text: str,
    names: Mapping[str, str] | None = None,
    custom_emoji_mode: Literal["name", "remove"] = "name",
) -> str:
    """Replace Discord-specific markup with speakable text.

    ``names`` maps snowflake IDs (users, roles, channels) to display names.
    Unknown user mentions become "someone".
    """
    names = names or {}

    text = _CODE_BLOCK_RE.sub(" a code block ", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _MASKED_LINK_RE.sub(r"\1", text)  # [label](url) -> label
    text = _USER_MENTION_RE.sub(lambda m: names.get(m.group(1), "someone"), text)
    text = _ROLE_MENTION_RE.sub(lambda m: names.get(m.group(1), "a role"), text)
    text = _CHANNEL_MENTION_RE.sub(lambda m: names.get(m.group(1), "a channel"), text)
    text = _SLASH_CMD_RE.sub(r"\1", text)
    text = _TIMESTAMP_RE.sub("a timestamp", text)
    if custom_emoji_mode == "name":
        text = _CUSTOM_EMOJI_RE.sub(lambda m: f" {m.group(1).replace('_', ' ')} ", text)
    else:
        text = _CUSTOM_EMOJI_RE.sub(" ", text)
    text = text.replace("@everyone", "everyone").replace("@here", "here")

    text = _URL_RE.sub(f" {_LINK_WORDS} ", text)
    text = _WS_RE.sub(" ", text)
    text = _REPEATED_LINKS_RE.sub("some links", text)

    text = _LINE_PREFIX_RE.sub("", text)
    text = _MD_MARKERS_RE.sub("", text)
    text = _SINGLE_EMPHASIS_RE.sub(r"\1", text)
    return text


def strip_emoji(text: str) -> str:
    return EMOJI_RE.sub(" ", text)


# ------------------------------------------------------------------ truncation

_SENTENCE_END_RE = re.compile(r"[.!?…](?=\s)")


def truncate(text: str, limit: int) -> tuple[str, bool]:
    """Cut ``text`` to at most ``limit`` chars at a clean boundary.

    Prefers the last sentence end in the final 40 % of the window, then the
    last word boundary, never splits an ``[audio tag]``, and appends "…" when
    cutting mid-sentence. Returns ``(text, was_truncated)``.
    """
    if len(text) <= limit:
        return text, False

    window = text[: limit - 1]  # leave room for the ellipsis
    # Never leave a half tag: "... [whisp"
    lb = window.rfind("[")
    if lb > window.rfind("]"):
        window = window[:lb]

    sentence_ends = [m.end() for m in _SENTENCE_END_RE.finditer(window + " ")]
    if sentence_ends and sentence_ends[-1] >= limit * 0.6:
        return window[: sentence_ends[-1]].rstrip(), True

    space = window.rfind(" ")
    if space >= limit * 0.5:
        window = window[:space]
    return window.rstrip(" ,;:-–—") + "…", True


# --------------------------------------------------------------------- pipeline


SILENT_PREFIX = "//"


def is_silent(content: str) -> bool:
    """Messages starting with ``//`` are never read aloud (silent chat)."""
    return content.lstrip().startswith(SILENT_PREFIX)


def apply_default_emotion(text: str, default_emotion: str | None) -> str:
    """Prefix ``default_emotion`` unless ``text`` already contains an audio tag."""
    if default_emotion and not has_tag(text):
        return f"{default_emotion} {text}"
    return text


@dataclass(frozen=True)
class SanitizedMessage:
    text: str  # final text to send to ElevenLabs (tags included)
    tag_source: Literal["explicit", "emoji", "default", "none"]
    truncated: bool = False


def sanitize(
    content: str,
    *,
    names: Mapping[str, str] | None = None,
    default_emotion: str | None = None,
    max_chars: int = 180,
    skip_overlong: bool = False,
    custom_emoji_mode: Literal["name", "remove"] = "name",
    allow_tag_only: bool = False,
) -> SanitizedMessage | None:
    """Full message -> TTS text pipeline. Returns ``None`` if nothing should be spoken.

    Messages are skipped when they are empty (attachment/sticker only), start
    with ``//`` (silent), contain only links, contain nothing speakable besides
    emoji/tags (unless ``allow_tag_only``), or exceed ``max_chars`` with
    ``skip_overlong=True``.
    """
    if not content or not content.strip() or is_silent(content):
        return None

    text = unicodedata.normalize("NFC", content)
    text = clean_discord_markup(text, names, custom_emoji_mode)

    # Link-only message: nothing left besides "a link"/"some links" and punctuation.
    without_links = re.sub(r"\b(?:a link|some links)\b", "", text)
    if not _SPEAKABLE_RE.search(strip_emoji(without_links)) and (
        "a link" in text or "some links" in text
    ):
        return None

    tag_source: Literal["explicit", "emoji", "default", "none"] = "none"
    if has_tag(text):
        tag_source = "explicit"
        _, text = extract_edge_cue(text)  # still strip edge emoticons
    else:
        cue_tag, text = extract_edge_cue(text)
        if cue_tag:
            text = f"{cue_tag} {text}"
            tag_source = "emoji"

    text = _WS_RE.sub(" ", strip_emoji(text)).strip()
    # Tidy spacing around punctuation left behind by removals: "hi , there" -> "hi, there"
    text = re.sub(r"\s+([,.!?;:…])", r"\1", text)

    if not text:
        return None
    # Something speakable must remain. Emoji-only / tag-only messages ("😂", "[sighs]")
    # are skipped by default so no credits are spent on a bare tag.
    tag_only_ok = allow_tag_only and tag_source != "none"
    if not tag_only_ok and not _SPEAKABLE_RE.search(TAG_RE.sub("", text)):
        return None

    text, truncated = truncate(text, max_chars)
    if truncated and skip_overlong:
        return None

    if tag_source == "none" and default_emotion:
        text = apply_default_emotion(text, default_emotion)
        tag_source = "default"

    return SanitizedMessage(text=text, tag_source=tag_source, truncated=truncated)


# ------------------------------------------------------------------- cache key

_STRETCHED_LETTER_RE = re.compile(r"([^\W\d_])\1{3,}")  # 4+ identical letters
_REPEATED_UNIT_RE = re.compile(r"([^\W\d_]{2,3})\1{2,}")  # "ha" x3+, "lol" x3+


def normalize_for_cache(text: str) -> str:
    """Canonical form used for the audio cache key.

    Case-insensitive, whitespace-collapsed, repeated ``!``/``?`` squashed,
    trailing period dropped: "OK!!" and "ok!" share audio; "ok?" stays distinct.
    Stretched reactions are squashed too so they share audio:
    "noooooo" -> "nooo" (3+ identical letters -> 3), "hahahaha" -> "haha"
    (a 2-3 letter unit repeated 3+ times -> 2 repeats).
    """
    t = unicodedata.normalize("NFC", text).casefold()
    t = _WS_RE.sub(" ", t).strip()
    t = _STRETCHED_LETTER_RE.sub(r"\1\1\1", t)
    t = _REPEATED_UNIT_RE.sub(r"\1\1", t)
    t = re.sub(r"([!?])\1+", r"\1", t)
    t = re.sub(r"(?<!\.)\.$", "", t)  # "ok." -> "ok", but keep "ok..."
    return t
