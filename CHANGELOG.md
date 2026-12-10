# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-10

### Upgrade notes

- **Enable the Server Members Intent** (Developer Portal → your application → **Bot**) before starting
  this version. Without it the bot does not start.

### Added

- `/tts autojoin on|off|list [user]`: the bot follows chosen target users into voice channels. Targets
  can toggle it for themselves; changing it for others needs Manage Server or bot ownership.
- Auto-leave: the bot disconnects once no target user is left in its voice channel.
- Chat shorthand in English and German is spoken in full, in server channels and DMs.
- Config options `auto_join_users`, `auto_leave_delay` (default `5.0`), `expand_abbreviations`
  (default `true`) and `custom_abbreviations`.

### Changed

- `/tts target remove` also turns off the user's auto-join, and starts auto-leave if they were the last
  target in the bot's voice channel.
- A bot started with `/tts join` now also leaves on its own when someone leaves the channel and no target
  user remains in it.
- Abbreviation expansion is on by default. `max_chars` and `skip_overlong` apply to the expanded text.

## [1.0.0] - 2026-12-08

### Added

- Discord server bot that reads target users' messages aloud with ElevenLabs voices.
- Local DM bridge and BetterDiscord plugin for DMs and group DMs.
- `/tts` commands: `join`, `channel`, `leave`, `skip`, `target add|remove|list`, `voice`, `emotion`,
  `voices`, `quota`.
- Audio tags, emoji-to-emotion mapping, per-user voice and default emotion.
- Disk cache for short messages and merging of rapid-fire messages.
