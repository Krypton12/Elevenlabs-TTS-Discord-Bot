"""Unified entrypoint.

    uv run python main.py                 # --mode both (default)
    uv run python main.py --mode bot      # Discord server voice bot only
    uv run python main.py --mode local    # local DM bridge only (BetterDiscord plugin)
    uv run python main.py --list-devices  # show audio outputs for `local_audio_device`

Both services share one event loop, one ConfigManager (so ``/tts target add``
applies to DMs instantly) and one TTSEngine (shared disk cache). Ctrl+C shuts
everything down gracefully.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
from collections.abc import Coroutine
from typing import Any

log = logging.getLogger("main")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ElevenLabs TTS for Discord")
    parser.add_argument(
        "--mode",
        choices=("bot", "local", "both"),
        default="both",
        help="bot = server voice channels, local = DM bridge, both = both (default)",
    )
    parser.add_argument("--config", default="config.json", help="path to config.json")
    parser.add_argument(
        "--list-devices", action="store_true", help="list audio output devices and exit"
    )
    return parser.parse_args(argv)


def list_devices() -> None:
    import sounddevice as sd

    default_out = sd.default.device[1]
    print("Audio output devices (use the index or a name for `local_audio_device`):")
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            mark = "*" if idx == default_out else " "
            api = sd.query_hostapis(dev["hostapi"])["name"]
            print(f" {mark} {idx:>3}  {dev['name']}  [{api}]")
    print("  * = system default")


async def run(mode: str, config_path: str) -> None:
    from bot import engine_from_config
    from config_manager import ConfigManager

    cm = ConfigManager(config_path)
    engine = engine_from_config(cm.config, os.getenv("ELEVENLABS_API_KEY"))

    services: dict[str, Coroutine[Any, Any, None]] = {}
    if mode in ("bot", "both"):
        from bot import run_bot

        token = os.getenv("DISCORD_TOKEN")
        if not token:
            raise SystemExit(
                "DISCORD_TOKEN is not set (see .env.example). Use --mode local for DMs only."
            )
        services["bot"] = run_bot(cm, engine, token)
    if mode in ("local", "both"):
        from local_bridge import build_bridge, serve_bridge

        try:
            bridge = build_bridge(cm, engine)
        except RuntimeError as exc:
            for coro in services.values():
                coro.close()
            raise SystemExit(str(exc)) from exc
        services["bridge"] = serve_bridge(bridge, cm.config.bridge_host, cm.config.bridge_port)

    tasks = {asyncio.create_task(coro, name=name): name for name, coro in services.items()}
    try:
        # If one service stops (crash or clean exit), stop the others too.
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            if not task.cancelled() and (exc := task.exception()) is not None:
                log.error("%s stopped with an error", tasks[task], exc_info=exc)
            else:
                log.info("%s stopped", tasks[task])
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        log.info("Shut down cleanly")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.list_devices:
        list_devices()
        return

    import discord
    from dotenv import load_dotenv

    load_dotenv()
    discord.utils.setup_logging(level=logging.INFO)
    # Ctrl+C: asyncio.run cancels run(), whose `finally` stops the services gracefully.
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run(args.mode, args.config))


if __name__ == "__main__":
    main()
