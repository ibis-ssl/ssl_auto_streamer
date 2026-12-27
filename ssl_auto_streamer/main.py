# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""SSL Auto Streamer - Entry Point."""

import argparse
import asyncio
import logging
import os
import signal
from pathlib import Path
from typing import Any, Dict

import yaml

from ssl_auto_streamer.audio_mode import (
    DEFAULT_AUDIO_OUTPUT_MODE,
    VALID_AUDIO_OUTPUT_MODES,
    is_valid_audio_output_mode,
    normalize_audio_output_mode,
)


def load_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Load config from YAML file and merge with CLI arguments."""
    config_path = Path(args.config)
    if not config_path.is_absolute():
        # Resolve relative to CWD or package root
        if not config_path.exists():
            config_path = Path(__file__).parent.parent / args.config

    config: Dict[str, Any] = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        logging.getLogger(__name__).info(f"Loaded config from {config_path}")
    else:
        logging.getLogger(__name__).warning(
            f"Config file not found: {config_path}, using defaults"
        )

    # Ensure nested dicts exist
    config.setdefault("gemini", {})
    config.setdefault("audio", {})
    config.setdefault("ssl", {})
    config.setdefault("commentary", {})
    config.setdefault("web", {})
    config.setdefault("ai_logger", {})

    # Override with CLI arguments
    if args.gemini_api_key:
        config["gemini"]["api_key"] = args.gemini_api_key
    elif not config["gemini"].get("api_key"):
        config["gemini"]["api_key"] = os.environ.get("GEMINI_API_KEY", "")

    if args.tracker_addr:
        config["ssl"]["tracker_addr"] = args.tracker_addr
    if args.tracker_ports:
        config["ssl"]["tracker_ports"] = args.tracker_ports
    if args.gc_addr:
        config["ssl"]["gc_addr"] = args.gc_addr
    if args.gc_ports:
        config["ssl"]["gc_ports"] = args.gc_ports
    if args.vision_addr:
        config["ssl"]["vision_addr"] = args.vision_addr
    if args.vision_ports:
        config["ssl"]["vision_ports"] = args.vision_ports

    if args.web_port is not None:
        if args.web_port == 0:
            config["web"]["enabled"] = False
        else:
            config["web"]["port"] = args.web_port

    if getattr(args, "replay_log", None):
        config["ssl"]["replay_log"] = str(args.replay_log)
    if getattr(args, "replay_loop", False):
        config["ssl"]["replay_loop"] = args.replay_loop
    if getattr(args, "exit_on_replay_finish", False):
        config["ssl"]["replay_exit_on_finish"] = args.exit_on_replay_finish

    if getattr(args, "ai_log_dir", None):
        config["ai_logger"]["log_dir"] = str(Path(args.ai_log_dir).resolve())

    if getattr(args, "auto_start", False):
        config["commentary"]["auto_start"] = True

    audio_output_mode_arg = getattr(args, "audio_output_mode", None)
    if audio_output_mode_arg:
        config["audio"]["output_mode"] = audio_output_mode_arg

    raw_audio_output_mode = config["audio"].get(
        "output_mode", DEFAULT_AUDIO_OUTPUT_MODE
    )
    if not is_valid_audio_output_mode(raw_audio_output_mode):
        logging.getLogger(__name__).warning(
            "Invalid audio.output_mode=%r; falling back to %s",
            raw_audio_output_mode,
            DEFAULT_AUDIO_OUTPUT_MODE,
        )
    config["audio"]["output_mode"] = normalize_audio_output_mode(
        raw_audio_output_mode
    )

    return config


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="SSL Auto Streamer - RoboCup SSL real-time AI commentary"
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config YAML file (default: config/config.yaml)",
    )
    parser.add_argument(
        "--gemini-api-key",
        default=None,
        help="Gemini API key (overrides config and GEMINI_API_KEY env var)",
    )
    parser.add_argument(
        "--tracker-addr",
        default=None,
        help="SSL Vision Tracker multicast address (default: 224.5.23.2)",
    )
    parser.add_argument(
        "--tracker-ports",
        type=int,
        nargs=2,
        default=None,
        metavar=("PORT_A", "PORT_B"),
        help="SSL Vision Tracker ports (default: 10010 11010)",
    )
    parser.add_argument(
        "--gc-addr",
        default=None,
        help="SSL Game Controller multicast address (default: 224.5.23.1)",
    )
    parser.add_argument(
        "--gc-ports",
        type=int,
        nargs=2,
        default=None,
        metavar=("PORT_A", "PORT_B"),
        help="SSL Game Controller ports (default: 10003 11003)",
    )
    parser.add_argument(
        "--vision-addr",
        default=None,
        help="SSL Vision multicast address (default: 224.5.23.1)",
    )
    parser.add_argument(
        "--vision-ports",
        type=int,
        nargs=2,
        default=None,
        metavar=("PORT_A", "PORT_B"),
        help="SSL Vision ports (default: 10006 10020)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=None,
        help="Web UI port (default: 8080, 0 to disable)",
    )
    parser.add_argument(
        "--replay-log",
        default=None,
        help="Path to SSL log file (.log or .log.gz) to replay instead of receiving live UDP",
    )
    parser.add_argument(
        "--replay-loop",
        action="store_true",
        help="Loop log replay indefinitely",
    )
    parser.add_argument(
        "--auto-start",
        action="store_true",
        help="Automatically start commentary streaming upon app launch",
    )
    parser.add_argument(
        "--exit-on-replay-finish",
        action="store_true",
        help="Automatically shut down application when log replay finishes",
    )
    parser.add_argument(
        "--ai-log-dir",
        default=None,
        help="Directory for AI session logs (default: logs/ai)",
    )
    parser.add_argument(
        "--audio-output-mode",
        choices=VALID_AUDIO_OUTPUT_MODES,
        default=None,
        help=(
            "Audio output target: server, client, both, or off "
            "(default: server)"
        ),
    )

    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args)

    from ssl_auto_streamer.app import CommentaryApp

    app = CommentaryApp(config)

    # Handle Ctrl+C gracefully
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _shutdown(sig, frame):
        logging.getLogger(__name__).info(f"Received signal {sig}, shutting down...")
        for task in asyncio.all_tasks(loop):
            task.cancel()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        loop.run_until_complete(app.run())
    except asyncio.CancelledError:
        pass
    except KeyboardInterrupt:
        pass
    finally:
        loop.close()


if __name__ == "__main__":
    main()
