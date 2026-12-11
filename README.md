# Discord TTS (ElevenLabs) Version B0.2
!NOTE: The Better Discord Plugin is currently not in a functional state and there are no plans on a fix for now!

Reads a friend's Discord messages aloud with ElevenLabs voices, with low latency:

- **Server voice channels:** a Discord bot joins your voice channel and speaks target users' messages.
- **DMs and group DM calls:** bots can't join those, so a BetterDiscord plugin forwards DMs to a small
  local server (`127.0.0.1:8765`) that plays them on your PC.

Both modes share the same `config.json`: the same target users, voices and emotions. Short messages
("ok", "lol", "brb") are cached on disk, so repeats cost no credits and play instantly. Messages sent in
quick succession are merged into one sentence.

---

## 1. Requirements

| What | Why | How |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Python 3.13 + dependencies | `winget install astral-sh.uv` |
| FFmpeg on `PATH` | Decodes the MP3 audio | `winget install Gyan.FFmpeg`, then open a new terminal and check `ffmpeg -version` |
| ElevenLabs account | Speech | [elevenlabs.io](https://elevenlabs.io) |
| Discord bot | `--mode bot` / `both` only | see step 2 |
| [BetterDiscord](https://betterdiscord.app) | DMs (`--mode local` / `both`) | see step 5 |

Install the Python dependencies once:

```powershell
uv sync
```

## 2. Create the Discord bot (server voice channels)

1. Go to <https://discord.com/developers/applications>, click **New Application**, then open the **Bot** tab.
2. Click **Reset Token** and copy the token. It goes in `.env` as `DISCORD_TOKEN`.
3. On the same page, turn on **Message Content Intent** and **Server Members Intent**. The bot can't read
   messages without the first, and needs the second to see who is in a voice channel. It won't start if
   either is off.
4. Open **OAuth2 → URL Generator**:
   - Scopes: `bot`, `applications.commands`
   - Bot permissions: **View Channels**, **Send Messages**, **Embed Links**, **Connect**, **Speak**
5. Open the generated URL and add the bot to your server.

The bot's owner (you, as the application owner) can always use the admin commands, even without
*Manage Server*.

## 3. Configure `.env`

Copy the example and fill it in:

```powershell
Copy-Item .env.example .env
notepad .env
```

| Variable | Required | What it is |
|---|---|---|
| `ELEVENLABS_API_KEY` | always | elevenlabs.io → Profile → **API Keys**. Needs permissions *Text to Speech*, *Voices (read)* and *User (read)* (for `/tts quota`). |
| `DISCORD_TOKEN` | `--mode bot` / `both` | The bot token from step 2. |
| `DISCORD_GUILD_ID` | optional | Your server's ID (enable *Developer Mode* in Discord, right-click the server, **Copy Server ID**). Slash commands then show up **instantly** in that server; without it, global commands can take a while to appear. |

> Never commit `.env`. It's already in `.gitignore`.

## 4. Run it

```powershell
uv run python main.py                 # both: server bot + DM bridge (default)
uv run python main.py --mode bot      # only the Discord server bot
uv run python main.py --mode local    # only the DM bridge (no DISCORD_TOKEN needed)
```

Press **Ctrl+C** to stop. On the first run, a default `config.json` is created next to `main.py`.

### Choosing the audio output for DMs

DM messages are played on your **system default output** unless you choose a device:

```powershell
uv run python main.py --list-devices
```

```
Audio output devices (use the index or a name for `local_audio_device`):
 *   6  Headphones (USB Headset)  [MME]
    11  Speakers (USB Microphone)  [MME]
    ...
  * = system default
```

Put the index (or part of the name) in `config.json`:

```json
"local_audio_device": 6
```

Restart after editing `config.json` by hand.

> **Who hears it?** The audio plays on the device you choose. If only you need to hear your friend's DMs,
> your normal headphones are fine. If **other people in a group call** should hear it too, install a virtual
> audio cable (e.g. VB-Audio Cable), set `local_audio_device` to the cable's *input*, and mix the cable's
> *output* into your Discord microphone (e.g. with VoiceMeeter).

Press **F9** anywhere to skip the DM message that is playing (change it with `skip_hotkey` in
`config.json`, using pynput syntax such as `"<ctrl>+<alt>+s"`, or set `""` to disable it).

## 5. Install the BetterDiscord plugin (DMs)

> **Heads-up:** BetterDiscord is a client mod, and client mods are against Discord's Terms of Service.
> Using it is at your own risk. The server bot (`--mode bot`) doesn't need it.

1. Install [BetterDiscord](https://betterdiscord.app) and restart Discord.
2. In Discord, open **User Settings → BetterDiscord → Plugins → Open Plugins Folder**
   (`%AppData%\BetterDiscord\plugins`).
3. Copy `DiscordDMVoice.plugin.js` into that folder.
4. Enable **DiscordDMVoice** in the Plugins list.
5. Click the plugin's ⚙️ settings:
   - **Read incoming DMs aloud:** on/off switch.
   - **Bridge URL:** leave it at `http://127.0.0.1:8765` unless you changed `bridge_port`.
   - **Test connection:** should say *Bridge OK: N target user(s)* while `main.py` runs in `local` or `both` mode.

The plugin only forwards **DMs and group DMs**, never server messages and never your own messages. If the
bridge isn't running, messages are silently dropped (one warning a minute in the console, Ctrl+Shift+I).
The bridge only reads messages from users on the **target list** (step 6).

## 6. First-time setup in Discord

In a server text channel, as an admin:

```
/tts target add user:@Friend voice:George
/tts join
```

`/tts join` must be run while **you** are in a voice channel. The bot joins it and reads target users' messages
from that text channel and from the voice channel's built-in chat. The same target list applies to DMs.

### Auto-join and auto-leave

```
/tts autojoin action:on user:@Friend
```

- **Auto-join:** when that user joins or switches voice channels, the bot comes along and reads the voice
  channel's chat. It stays put while another target user is still in its current channel. A text channel
  bound with `/tts join` or `/tts channel` stays bound when the bot is moved.
- **Auto-leave:** when someone leaves the bot's channel and no target user remains in it, the bot
  disconnects after `auto_leave_delay` seconds and clears its queue. This applies after `/tts join` too.

---

## Cheat sheet

### Slash commands

| Command | Who can use it | What it does |
|---|---|---|
| `/tts join` | everyone | Bot joins your voice channel and reads targets in this channel |
| `/tts channel` | everyone | Read targets **only** in the channel where you send this (not the voice channel chat); `/tts join` resets it |
| `/tts leave` | everyone | Bot leaves and clears the queue |
| `/tts skip` | everyone | Skips the message being read |
| `/tts voices` | everyone | Lists the available ElevenLabs voices |
| `/tts target list` | everyone | Shows who is read aloud, with voice and emotion |
| `/tts voice voice:<name>` | targets (for themselves) | Changes **your own** voice |
| `/tts emotion emotion:<tag>` | targets (for themselves) | Sets **your own** default emotion (`none` clears it) |
| `/tts autojoin action:on\|off` | targets (for themselves) | The bot follows **you** into voice channels (or stops) |
| `/tts autojoin action:list` | everyone | Shows who the bot follows |
| `/tts autojoin action:on\|off user:@x` | admins | Same for someone else; they must already be a target |
| `/tts voice voice:<name> user:@x` | admins | Changes someone else's voice |
| `/tts emotion emotion:<tag> user:@x` | admins | Changes someone else's emotion |
| `/tts target add user:@x [voice]` | admins | Starts reading a user |
| `/tts target remove user:@x` | admins | Stops reading a user and turns their auto-join off |
| `/tts quota` | admins | Shows remaining ElevenLabs characters |

"Admins" means people with the **Manage Server** permission, or the bot owner.

### For the person being read aloud 🗣️

**Stay silent:** start a message with `//` and it won't be read:

```
// don't read this one
```

**Emotions:** put an audio tag in square brackets anywhere in your message:

```
[whispers] don't tell anyone
[laughs] that was so bad
I can't believe it [sarcastic] great idea
```

Tags that work well: `[laughs]` `[chuckles]` `[sighs]` `[whispers]` `[excited]` `[happy]` `[cheerful]`
`[sad]` `[crying]` `[curious]` `[surprised]` `[gasps]` `[annoyed]` `[mad]` `[tired]` `[nervously]`
`[sarcastic]` `[shouting]` `[calm]`. Other tags are allowed too; the voice model interprets them freely.

**Emoji become emotions:** an emoji or emoticon at the **start or end** of a message sets the tone.
Emoji are never read out:

| Emoji / emoticon | Sounds like |
|---|---|
| 😂 🤣 😆 `xD` `:D` | `[laughs]` |
| 😭 😢 `:'(` | `[crying]` |
| 🥲 😞 😔 💔 `:(` | `[sad]` |
| 😡 🤬 😠 `>:(` | `[mad]` |
| 😤 🙄 😒 `-_-` | `[annoyed]` |
| 😴 🥱 😪 | `[tired]` |
| 😳 😬 😅 | `[nervously]` |
| 🤫 | `[whispers]` |
| 🤔 🧐 | `[curious]` |
| 🤩 🥳 🎉 | `[excited]` |
| 😱 | `[gasps]` |
| 😮 😲 `:o` | `[surprised]` |
| 😏 | `[sarcastic]` |

Which tag wins: a tag you type, like `[whispers]`, beats an emoji, and an emoji beats your default
`/tts emotion`.

**Good to know**
- Several quick messages in a row are merged into one sentence (about 1.2 s after your last message).
- Links are read as "a link"; messages that are only a link, only an image, or only emoji are skipped.
- Mentions are read as names; custom emoji are read by their name.
- English and German chat shorthand is spoken in full (`idk` → "I don't know", `vllt` → "vielleicht"),
  in servers and in DMs. Text inside `[tags]` is left as typed.
- Very long messages are cut at about 180 characters, at a sentence or word boundary.
- German and English (and switching between them) work automatically.

---

## `config.json` reference

Created automatically on first run. The bot keeps it up to date when you use the slash commands.

| Key | Default | Meaning |
|---|---|---|
| `default_voice_id` | George | Voice for targets without their own voice |
| `model_id` | `eleven_v4_turbo` | ElevenLabs model |
| `language_code` | `null` | Force a language (`"de"`, `"en"`); `null` = auto-detect |
| `targets`, `users` | — | Managed with `/tts target …`, `/tts voice`, `/tts emotion` |
| `auto_join_users` | `[]` | Managed with `/tts autojoin` |
| `auto_leave_delay` | `5.0` | Seconds to wait before leaving a voice channel with no target user; `0` = immediately |
| `expand_abbreviations` | `true` | Speak chat shorthand in full |
| `custom_abbreviations` | `{}` | Add or replace entries; `""` disables a built-in one |
| `max_chars` | `180` | Longer messages are truncated… |
| `skip_overlong` | `false` | …or skipped entirely if `true` |
| `cache_max_chars` | `50` | Messages shorter than this are cached in `cache/` |
| `allow_tag_only` | `false` | Speak emoji-only messages like "😂" as a bare laugh |
| `coalesce_delay` | `1.2` | Seconds to wait for more messages before speaking |
| `coalesce_max_wait` | `3.0` | Never hold a message longer than this |
| `custom_emoji_mode` | `"name"` | `"name"` reads `:pepehands:` as "pepehands", `"remove"` drops it |
| `bridge_host`, `bridge_port` | `127.0.0.1`, `8765` | Where the DM bridge listens |
| `skip_hotkey` | `"<f9>"` | Global skip key for DMs (`""` disables it) |
| `local_audio_device` | `null` | DM output device (index or name); `null` = system default |

For example:

```json
"custom_abbreviations": { "mfg": "mit freundlichen Grüßen", "mb": "" }
```

The built-in list is `ABBREVIATIONS` in `sanitizer.py`. Some entries can misfire (`mb` as in megabytes is
read as "my bad" when written with a space); disable the ones that bother you.

Edits made by hand take effect after a restart. In `both` mode, slash-command changes also apply to DMs
immediately.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Slash commands don't show up | Set `DISCORD_GUILD_ID` and restart, or wait for global sync. Make sure the invite included `applications.commands`. |
| Bot joins but stays silent | Check that FFmpeg is on `PATH` (`ffmpeg -version`). Use `uv sync` so `davey` stays below 0.2: 0.2.x makes voice playback silent with discord.py 2.7.1. |
| `PrivilegedIntentsRequired` at startup | Enable **Message Content Intent** and **Server Members Intent** (step 2). |
| Bot ignores messages | **Message Content Intent** must be enabled; the user must be a target (`/tts target list`); write in the channel where `/tts join` was used. |
| "TTS failed: out of credits" | Check `/tts quota` or your ElevenLabs plan. |
| Plugin: "Bridge not reachable" | Start `main.py` in `local` or `both` mode; check the Bridge URL matches `bridge_port`. |
| DMs play on the wrong device | `--list-devices`, set `local_audio_device`, restart. |
| `Audio output device … is not available` | The configured device was unplugged or renamed; pick another with `--list-devices`. |
| F9 does nothing | See the startup log; some security tools block global keyboard hooks. `POST http://127.0.0.1:8765/skip` works too. |

### DM bridge HTTP API

Only accepts requests from `localhost` without an `Origin` header (scripts, curl) or from the Discord client
(`https://discord.com`, `ptb.`, `canary.`).

| Endpoint | Body | Result |
|---|---|---|
| `GET /health` | — | `{"status": "ok", "targets": [...]}` |
| `POST /speak` | `{"user_id", "username", "content", "channel_type": "dm" \| "group_dm", "names"?}` | `{"status": "immediate" \| "buffered" \| "ignored", "reason"}` |
| `POST /skip` | optional `{"clear": true}` | Skips the current clip; `clear` also drops everything queued |

## Development

```powershell
uv run ruff check .
uv run ruff format .
uv run pytest
```

## License

[MIT](LICENSE)
