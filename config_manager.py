"""Persistent JSON configuration shared by the Discord bot and the local DM bridge.

All Discord IDs are stored as *strings*: snowflakes exceed JavaScript's safe integer
range, and the BetterDiscord plugin sends them as strings too.

Layout of ``config.json``::

    {
      "default_voice_id": "...",
      "targets": ["123", "456"],                 # users whose messages are read aloud
      "users": {                                 # per-user preferences (kept even if untargeted)
        "123": {"voice_id": "...", "voice_name": "George", "emotion": "[cheerful]"}
      },
      "auto_join_users": ["123"],                # targets the bot follows into voice
      "max_chars": 300, ...
    }
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from sanitizer import normalize_tag

log = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config.json")
# ElevenLabs premade voice "George" (available on every account).
DEFAULT_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"


@dataclass
class UserSettings:
    """Per-user TTS preferences."""

    voice_id: str | None = None
    voice_name: str | None = None
    emotion: str | None = None  # normalized audio tag, e.g. "[cheerful]"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserSettings:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def is_empty(self) -> bool:
        return self.voice_id is None and self.emotion is None


@dataclass
class AppConfig:
    """Whole application config. Unknown keys in the JSON file are ignored."""

    default_voice_id: str = DEFAULT_VOICE_ID
    model_id: str = "eleven_v4_turbo"
    # ISO 639-1 code to force a language, or None to let the model auto-detect
    # (needed for seamless German/English code-switching).
    language_code: str | None = None
    targets: list[str] = field(default_factory=list)
    users: dict[str, UserSettings] = field(default_factory=dict)
    max_chars: int = 180
    skip_overlong: bool = False  # False = truncate cleanly at max_chars, True = drop message
    cache_max_chars: int = 50  # messages shorter than this are cached on disk
    allow_tag_only: bool = False  # speak emoji-only messages like "😂" as a bare [laughs]
    coalesce_delay: float = 1.2  # seconds to wait for more messages from the same user
    coalesce_max_wait: float = 3.0  # never hold a message longer than this
    custom_emoji_mode: Literal["name", "remove"] = "name"
    bridge_host: str = "127.0.0.1"
    bridge_port: int = 8765
    skip_hotkey: str = "<f9>"  # pynput GlobalHotKeys syntax; "" disables the hotkey
    # sounddevice output device for DM playback: index, name substring, or None = default.
    local_audio_device: int | str | None = None
    auto_join_users: list[str] = field(default_factory=list)  # follow these into voice
    auto_leave_delay: float = 5.0  # seconds without a target in voice before leaving; 0 = now
    expand_abbreviations: bool = True  # "idk" -> "I don't know"
    # Extra or replacement entries for the built-in list; "" disables a built-in one.
    custom_abbreviations: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        known = {f.name for f in fields(cls)} - {"users", "targets", "auto_join_users"}
        cfg = cls(**{k: v for k, v in data.items() if k in known})
        cfg.targets = [str(t) for t in data.get("targets", [])]
        cfg.auto_join_users = [str(u) for u in data.get("auto_join_users") or []]
        cfg.users = {
            str(uid): UserSettings.from_dict(s)
            for uid, s in (data.get("users") or {}).items()
            if isinstance(s, dict)
        }
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConfigManager:
    """Thread-safe load/save wrapper around :class:`AppConfig`.

    Every mutating method persists immediately with an atomic write
    (temp file + ``os.replace``) so a crash never leaves a half-written file.
    """

    def __init__(self, path: str | os.PathLike[str] = DEFAULT_CONFIG_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self.config = self._load()

    # ------------------------------------------------------------------ I/O
    def _load(self) -> AppConfig:
        if not self.path.exists():
            cfg = AppConfig()
            self._write(cfg)
            log.info("Created default config at %s", self.path)
            return cfg
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read config file {self.path}: {exc}") from exc
        return AppConfig.from_dict(data)

    def _write(self, cfg: AppConfig) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def save(self) -> None:
        with self._lock:
            self._write(self.config)

    def reload(self) -> None:
        with self._lock:
            self.config = self._load()

    # -------------------------------------------------------------- targets
    def is_target(self, user_id: int | str) -> bool:
        with self._lock:
            return str(user_id) in self.config.targets

    def list_targets(self) -> list[tuple[str, UserSettings]]:
        with self._lock:
            return [(uid, self.get_user(uid)) for uid in self.config.targets]

    def add_target(
        self, user_id: int | str, voice_id: str | None = None, voice_name: str | None = None
    ) -> bool:
        """Add a target user. Returns False if they were already a target."""
        uid = str(user_id)
        with self._lock:
            added = uid not in self.config.targets
            if added:
                self.config.targets.append(uid)
            if voice_id:
                self._settings_for(uid).voice_id = voice_id
                self._settings_for(uid).voice_name = voice_name
            self.save()
            return added

    def remove_target(self, user_id: int | str) -> bool:
        """Stop reading a user and following them. Voice/emotion preferences are kept."""
        uid = str(user_id)
        with self._lock:
            if uid not in self.config.targets:
                return False
            self.config.targets.remove(uid)
            if uid in self.config.auto_join_users:
                self.config.auto_join_users.remove(uid)
            self.save()
            return True

    # ------------------------------------------------------------ auto-join
    def is_auto_join(self, user_id: int | str) -> bool:
        with self._lock:
            return str(user_id) in self.config.auto_join_users

    def list_auto_join(self) -> list[str]:
        with self._lock:
            return list(self.config.auto_join_users)

    def set_auto_join(self, user_id: int | str, enabled: bool) -> bool:
        """Turn auto-join on or off for a user. Returns False if nothing changed."""
        uid = str(user_id)
        with self._lock:
            if (uid in self.config.auto_join_users) == enabled:
                return False
            if enabled:
                self.config.auto_join_users.append(uid)
            else:
                self.config.auto_join_users.remove(uid)
            self.save()
            return True

    # ------------------------------------------------------------ settings
    def _settings_for(self, uid: str) -> UserSettings:
        return self.config.users.setdefault(uid, UserSettings())

    def get_user(self, user_id: int | str) -> UserSettings:
        """Return a *copy* of the user's settings (defaults if none stored)."""
        with self._lock:
            s = self.config.users.get(str(user_id))
            return UserSettings(**asdict(s)) if s else UserSettings()

    def voice_for(self, user_id: int | str) -> str:
        return self.get_user(user_id).voice_id or self.config.default_voice_id

    def set_voice(self, user_id: int | str, voice_id: str, voice_name: str | None = None) -> None:
        with self._lock:
            s = self._settings_for(str(user_id))
            s.voice_id, s.voice_name = voice_id, voice_name
            self.save()

    def set_emotion(self, user_id: int | str, emotion: str | None) -> str | None:
        """Set (or clear with None/"none"/"") the default emotion tag.

        Returns the normalized tag that was stored, e.g. ``"cheerful"`` -> ``"[cheerful]"``.
        """
        tag = normalize_tag(emotion)
        with self._lock:
            uid = str(user_id)
            self._settings_for(uid).emotion = tag
            if self.config.users[uid].is_empty():
                del self.config.users[uid]
            self.save()
        return tag
