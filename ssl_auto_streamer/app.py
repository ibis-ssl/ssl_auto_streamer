# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""CommentaryApp - 部品を組み立てて動かす。

データの流れ:
    受信（UDP / リプレイ） → WorldModelWriter・EventDetector
      → Commentator（何を話すか） → SpeechScheduler（いつ話すか）
      → Voice → LiveSession（生成） → AudioPlayer（再生）
"""

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from ssl_auto_streamer.audio import AudioPlayer
from ssl_auto_streamer.audio_mode import DEFAULT_AUDIO_OUTPUT_MODE, uses_client_audio
from ssl_auto_streamer.commentary import (
    DEFAULT_BACKLOG_DELAY,
    DEFAULT_BACKLOG_EVENTS,
    DEFAULT_CATCHUP_COOLDOWN,
    SpeechScheduler,
)
from ssl_auto_streamer.commentary.commentator import REFEREE_PACKET_SEQ_KEY, Commentator
from ssl_auto_streamer.commentary.prompts import PromptBuilder
from ssl_auto_streamer.commentary.voice import Voice
from ssl_auto_streamer.event_detector import DetectedEvent, EventDetector
from ssl_auto_streamer.gemini import (
    AnalysisAgent,
    FieldVisualStreamer,
    FunctionHandler,
    LiveConfig,
    LiveSession,
    SessionState,
    SessionSupervisor,
)
from ssl_auto_streamer.gemini.live_session import DEFAULT_LIVE_MODEL, OUTPUT_SAMPLE_RATE
from ssl_auto_streamer.logger import AiActivityLogger
from ssl_auto_streamer.replay import ReplayController, list_scenarios
from ssl_auto_streamer.ssl.gc_client import GCClient
from ssl_auto_streamer.ssl.tracker_client import TrackerClient
from ssl_auto_streamer.ssl.vision_client import VisionClient
from ssl_auto_streamer.statler import WorldModelWriter
from ssl_auto_streamer.web.server import WebServer

logger = logging.getLogger(__name__)

# スケジューラの設定。config のキー: (SpeechScheduler の引数, 型, 既定値)
_SCHEDULER_SETTINGS = {
    "chain_hold_window": ("hold_window", float, 2.0),
    "max_chain_hold": ("max_chain_hold", float, 4.0),
    "backlog_delay": ("backlog_delay", float, DEFAULT_BACKLOG_DELAY),
    "backlog_events": ("backlog_events", int, DEFAULT_BACKLOG_EVENTS),
    "catchup_cooldown": ("catchup_cooldown", float, DEFAULT_CATCHUP_COOLDOWN),
}
DEFAULT_SILENCE_THRESHOLD = 3.0


def _scheduler_settings(commentary_cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        argument: cast(commentary_cfg.get(key, default))
        for key, (argument, cast, default) in _SCHEDULER_SETTINGS.items()
    }


class CommentaryApp:
    def __init__(self, config: Dict[str, Any]):
        self._config = config
        self._config_dir = Path(__file__).parent.parent / "config"
        ssl_cfg = config.get("ssl", {})
        audio_cfg = config.setdefault("audio", {})
        commentary_cfg = config.get("commentary", {})

        ssl_rules = self._load("ssl_rules.yaml") or {}
        team_profiles = self._load("team_profiles.yaml") or {}
        tournament_context = self._load("tournament_context.yaml") or {}
        self._tools = self._load("function_declarations.json") or []

        # 世界モデル
        self._writer = WorldModelWriter()
        self._event_detector = EventDetector()
        # 同一 referee パケットから出たイベントを1つの流れとして束ねるための連番
        self._referee_packet_seq = 0

        # モデルが使うツール
        self._function_handler = FunctionHandler(
            self._writer, team_profiles=team_profiles, ssl_rules=ssl_rules
        )
        self._analysis_agent = AnalysisAgent(
            writer=self._writer,
            config=config.setdefault("analysis_agent", {}),
            get_api_key=self._api_key,
            # request_analysis 自身を除外してループ再帰を防ぐ
            tool_declarations=[t for t in self._tools if t["name"] != "request_analysis"],
            tool_executor=self._function_handler.handle,
            tournament_context=tournament_context,
        )
        self._function_handler.set_analysis_agent(self._analysis_agent)
        visual_cfg = config.get("gemini", {}).get("visual_stream", {})
        self._visual_enabled = visual_cfg.get("enabled", True)
        # 1 FPS を超えたフレームはサーバー側で黙って捨てられる
        self._visual_fps = max(0.1, min(1.0, float(visual_cfg.get("fps", 1.0))))
        self._visual_streamer = FieldVisualStreamer(
            self._writer,
            width=int(visual_cfg.get("width", 640)),
            height=int(visual_cfg.get("height", 480)),
        )

        # 実況
        self._ai_logger = AiActivityLogger(config.get("ai_logger", {}))
        self._prompts = PromptBuilder(
            self._writer,
            system_instruction=self._load("system_instruction.md") or "",
            ssl_rules=ssl_rules,
            team_profiles=team_profiles,
            tournament_context=tournament_context,
        )
        self._sent_instructions: Optional[str] = None
        self._supervisor = SessionSupervisor(
            create_session=self._create_session,
            brief=self._brief_session,
            on_state=self._on_session_state,
        )
        self._player = AudioPlayer(
            audio_cfg.get("output_mode", DEFAULT_AUDIO_OUTPUT_MODE),
            sample_rate=OUTPUT_SAMPLE_RATE,
            device=audio_cfg.get("device") or None,
        )
        audio_cfg["output_mode"] = self._player.mode
        self._voice = Voice(
            self._player, self._ai_logger, get_session=lambda: self._supervisor.session
        )
        self._scheduler = SpeechScheduler(
            send_context=self._send_context,
            speak=self._voice.speak,
            is_speaking=lambda: self._voice.is_speaking,
            can_interrupt=lambda: self._voice.can_interrupt,
            on_dropped=self._ai_logger.log_dropped,
            on_chain_merged=self._ai_logger.log_chain_merged,
            on_catchup=self._ai_logger.log_catchup,
            **_scheduler_settings(commentary_cfg),
        )
        self._commentator = Commentator(
            self._writer,
            self._scheduler,
            self._prompts,
            quiet_since=self._voice.quiet_since,
            team_profiles=team_profiles,
            silence_threshold=float(
                commentary_cfg.get("analyst_silence_threshold", DEFAULT_SILENCE_THRESHOLD)
            ),
        )

        # 受信
        self._sources = {
            "tracker": TrackerClient(
                addr=ssl_cfg.get("tracker_addr", "224.5.23.2"),
                ports=ssl_cfg.get("tracker_ports", [10010, 11010]),
            ),
            "gc": GCClient(
                addr=ssl_cfg.get("gc_addr", "224.5.23.1"),
                ports=ssl_cfg.get("gc_ports", [10003, 11003]),
            ),
            "vision": VisionClient(
                addr=ssl_cfg.get("vision_addr", "224.5.23.1"),
                ports=ssl_cfg.get("vision_ports", [10006, 10020]),
            ),
        }
        self._sources["tracker"].set_callback(self._on_tracker_frame)
        self._sources["gc"].set_callback(self._on_referee_message)
        self._sources["vision"].set_geometry_callback(self._on_vision_geometry)
        self._replay = ReplayController(
            on_tracker=self._on_tracker_frame,
            on_referee=self._on_referee_message,
            on_geometry=self._on_vision_geometry,
            begin_match=self._begin_match,
        )

        self._pending_tasks: set = set()
        self._last_callback_error_log: Dict[str, float] = {}

        self._web_server: Optional[WebServer] = None
        if config.get("web", {}).get("enabled", True):
            self._web_server = self._create_web_server()
            self._player.attach_web(self._web_server)
        elif uses_client_audio(self._player.mode):
            logger.warning(
                "audio.output_mode=%s requires the Web UI, but web.enabled is false",
                self._player.mode,
            )
        self._voice.attach(self._scheduler, self._web_server)

    def _create_web_server(self) -> WebServer:
        web_cfg = self._config.get("web", {})
        return WebServer(
            host=web_cfg.get("host", "0.0.0.0"),
            port=web_cfg.get("port", 8080),
            writer=self._writer,
            config=self._config,
            config_dir=self._config_dir,
            get_session_status=self.get_session_status,
            operator=self,
            on_audio_discarded=self._voice.on_client_discarded,
            on_config_update=self._on_web_config_update,
            get_team_names=self._writer.get_team_names,
            on_start_streaming=lambda: self._fire_and_forget(self.start_streaming()),
            on_stop_streaming=lambda: self._fire_and_forget(self.stop_streaming()),
            get_audio_output_mode=lambda: self._player.mode,
            on_switch_port=self._on_switch_port,
            get_port_status=self._get_port_status,
            on_start_replay=self._replay.start,
            on_stop_replay=self.stop_replay,
            get_replay_status=self._replay.status,
            get_replay_scenarios=list_scenarios,
            on_run_pytest=self.run_pytest_suite,
            ai_logger=self._ai_logger,
            visual_streamer=self._visual_streamer,
        )

    def _load(self, filename: str) -> Any:
        path = self._config_dir / filename
        try:
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".yaml":
                return yaml.safe_load(text)
            return json.loads(text) if path.suffix == ".json" else text
        except Exception as e:
            logger.warning("Failed to load %s: %s", filename, e)
            return None

    # ------------------------------------------------------------ 起動と終了

    async def run(self) -> None:
        """アプリを起動し、リプレイの完了（指定時）か取り消しまで動かす。"""
        logger.info("SSL Auto Streamer starting...")
        ssl_cfg = self._config.get("ssl", {})
        loops = [
            asyncio.create_task(self._silence_loop()),
            asyncio.create_task(self._visual_stream_loop()),
        ]
        try:
            if self._web_server:
                try:
                    await self._web_server.start()
                except Exception as e:
                    logger.error("Failed to start web server: %s", e)

            if self._config.get("commentary", {}).get("auto_start"):
                await self.start_streaming()
            else:
                logger.info("Waiting for start command from dashboard...")

            replay_log = ssl_cfg.get("replay_log")
            if replay_log:
                self._replay.start(
                    replay_log, loop=bool(ssl_cfg.get("replay_loop")), new_match=False
                )
                if ssl_cfg.get("replay_exit_on_finish"):
                    await self._replay.wait()
                    await self._wait_until_quiet()
                    return
            else:
                await self._start_receivers()
            await asyncio.gather(*loops)
        except asyncio.CancelledError:
            pass
        finally:
            for task in loops:
                task.cancel()
            await self.shutdown()

    async def _start_receivers(self) -> None:
        loop = asyncio.get_running_loop()
        for name, client in self._sources.items():
            try:
                await client.start(loop)
                logger.info("%s client started", name)
            except Exception as e:
                logger.error("Failed to start %s client: %s", name, e)

    async def _wait_until_quiet(self, limit: float = 20.0) -> None:
        """最後の発話が終わるまで待つ。"""
        deadline = time.monotonic() + limit
        await asyncio.sleep(2.0)
        while time.monotonic() < deadline and (
            self._voice.is_speaking or self._scheduler.has_pending()
        ):
            await asyncio.sleep(0.2)

    async def shutdown(self) -> None:
        logger.info("Shutting down...")
        self._replay.stop()
        await self._supervisor.stop()
        await self._scheduler.stop()
        for client in self._sources.values():
            client.stop()
        await self._analysis_agent.close()
        if self._web_server:
            await self._web_server.stop()
        self._ai_logger.close()
        logger.info("Shutdown complete")

    # ---------------------------------------------------------- 実況の開始と停止

    async def start_streaming(self) -> bool:
        return await self._supervisor.start()

    async def stop_streaming(self) -> None:
        await self._supervisor.stop()
        self._reset_match()

    def stop_replay(self) -> bool:
        if not self._replay.stop():
            return False
        self._fire_and_forget(self._begin_match())
        return True

    async def _begin_match(self) -> None:
        """前の試合の状態を捨てる。実況中なら、文脈を引き継がないセッションに替える。"""
        self._reset_match()
        await self._supervisor.restart()

    def _reset_match(self) -> None:
        self._writer.reset()
        self._event_detector.reset()
        self._commentator.reset()

    def get_session_status(self) -> Dict[str, Any]:
        gemini_cfg = self._config.get("gemini", {})
        return {
            "state": self._supervisor.state.value,
            "connected": self._supervisor.session is not None,
            "streaming": self._supervisor.running,
            "model": gemini_cfg.get("model") or DEFAULT_LIVE_MODEL,
        }

    # -------------------------------------------------------------- セッション

    def _api_key(self) -> str:
        return self._config.get("gemini", {}).get("api_key") or os.environ.get(
            "GEMINI_API_KEY", ""
        )

    def _create_session(self) -> LiveSession:
        """いまの設定で新しいセッションを用意する。"""
        cfg = self._config.get("gemini", {})
        return LiveSession(
            LiveConfig(
                api_key=self._api_key(),
                model=cfg.get("model") or DEFAULT_LIVE_MODEL,
                thinking_level=cfg.get("thinking_level", "minimal"),
                output_transcription=cfg.get("output_transcription", True),
                tools=self._tools,
            ),
            listener=self._voice,
            execute_tool=self._function_handler.handle_async,
        )

    def _brief_session(self) -> Tuple[str, str]:
        self._sent_instructions = self._prompts.instructions()
        return self._sent_instructions, self._prompts.briefing()

    def _on_session_state(self, state: SessionState) -> None:
        logger.info("Session: %s", state.value)
        if state is SessionState.LIVE:
            config = self._supervisor.session.config
            self._ai_logger.begin_session(
                model=config.model,
                voice=config.voice,
                thinking_level=config.thinking_level,
            )
            self._player.start()
            self._scheduler.start()
            self._fire_and_forget(self._after_connected())
        elif state in (SessionState.STOPPED, SessionState.FAILED, SessionState.WAITING):
            self._ai_logger.end_session(reason=state.value)
            self._scheduler.halt()
            if state is not SessionState.WAITING:
                self._player.stop()

    async def _after_connected(self) -> None:
        # 接続を待つ間に判明したチーム名は、まだ伝わっていない
        await self._refresh_instructions()
        if self._writer.get_play_phase() == "STOPPED" and not self._writer.has_events():
            await self._commentator.greet()

    async def _refresh_instructions(self) -> None:
        """チームが判明・変更したら、セッションの前提知識を差し替える。"""
        session = self._supervisor.session
        instructions = self._prompts.instructions()
        if session is None or instructions == self._sent_instructions:
            return
        self._sent_instructions = instructions
        await session.update_instructions(instructions)

    async def _send_context(self, text: str) -> None:
        session = self._supervisor.session
        if session is not None:
            await session.send_context(text)

    # -------------------------------------------------------------- 運営の入力

    async def operator_text(self, text: str) -> bool:
        if self._supervisor.session is None:
            return False
        await self._commentator.operator_text(text)
        return True

    async def mic_start(self) -> bool:
        return await self._voice.mic_start()

    async def mic_append(self, audio_b64: str) -> None:
        await self._voice.mic_append(audio_b64)

    async def mic_end(self) -> None:
        await self._voice.mic_end()

    # ------------------------------------------------------------ 定期的な処理

    async def _silence_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            if self._supervisor.session is None:
                continue
            try:
                await self._commentator.fill_silence()
            except Exception:
                logger.exception("Failed to fill silence")

    async def _visual_stream_loop(self) -> None:
        """フィールドの鳥瞰図をモデルに送り続ける。"""
        while self._visual_enabled and self._visual_streamer.is_available:
            session = self._supervisor.session
            if session is not None:
                try:
                    frame = self._visual_streamer.render_frame_bytes()
                    if frame:
                        await session.send_image(frame)
                except Exception as e:
                    logger.debug("Visual stream frame error: %s", e)
            await asyncio.sleep(1.0 / self._visual_fps)

    # ------------------------------------------------------------ 受信データ

    def _log_callback_error(self, source: str) -> None:
        """受信ごとの例外を、5秒に1回までに絞って記録する。"""
        now = time.time()
        if now - self._last_callback_error_log.get(source, 0.0) >= 5.0:
            self._last_callback_error_log[source] = now
            logger.warning("%s processing error", source, exc_info=True)

    def _on_tracker_frame(self, frame: Any) -> None:
        try:
            self._writer.update_from_tracker(frame)
            if self._web_server:
                self._web_server.update_tracker_seen()
            for event in self._event_detector.update_from_tracker(frame):
                self._on_detected_event(event)
        except Exception:
            self._log_callback_error("Tracker frame")

    def _on_vision_geometry(self, geometry: Any) -> None:
        try:
            self._writer.update_from_geometry(geometry)
        except Exception:
            self._log_callback_error("Vision geometry")

    def _on_referee_message(self, referee: Any) -> None:
        try:
            if self._web_server:
                self._web_server.update_gc_seen()
            self._writer.update_from_referee(referee)
            if (
                self._supervisor.session is not None
                and self._writer.consume_team_names_changed()
            ):
                self._fire_and_forget(self._refresh_instructions())
            events = self._event_detector.update_from_referee(referee)
            if events:
                # 同じパケットから出たイベント（例: FOUL と YELLOW_CARD）は
                # ひと続きの出来事なので、同じ連番を付けて1本の実況にまとめる。
                self._referee_packet_seq += 1
            for event in events:
                # 連番は referee 由来のイベントにだけ付ける。トラッカー由来の
                # PASS などに付けると、無関係なプレーまで束ねてしまう。
                event.metadata = {
                    **(event.metadata or {}),
                    REFEREE_PACKET_SEQ_KEY: self._referee_packet_seq,
                }
                self._on_detected_event(event)
        except Exception:
            self._log_callback_error("Referee message")

    def _on_detected_event(self, event: DetectedEvent) -> None:
        logger.info("Detected event: %s", event.event_type)
        data = self._commentator.describe(event)
        self._writer.add_event(event.event_type, data)
        if self._web_server:
            self._web_server.push_event(event.event_type, data)
        if self._supervisor.session is None:
            return
        request = self._commentator.request_for(event, data)
        if request is not None:
            self._fire_and_forget(self._scheduler.submit(request))

    def _on_switch_port(self, source: str, port: int) -> bool:
        client = self._sources.get(source)
        return client.switch_port(port) if client else False

    def _get_port_status(self) -> Dict[str, Any]:
        return {name: c.get_port_status() for name, c in self._sources.items()}

    # -------------------------------------------------------------------- 雑務

    def _fire_and_forget(self, coro: Any) -> None:
        """Schedule a coroutine and keep a strong reference to prevent GC."""
        task = asyncio.create_task(coro)
        self._pending_tasks.add(task)
        task.add_done_callback(self._on_task_done)

    def _on_task_done(self, task: asyncio.Task) -> None:
        self._pending_tasks.discard(task)
        if not task.cancelled() and task.exception():
            logger.error("Background task failed", exc_info=task.exception())

    def _on_web_config_update(self, config: Dict[str, Any]) -> None:
        """実行中に反映できる設定を反映する。gemini の設定は次のセッションから効く。"""
        commentary_cfg = config.get("commentary", {})
        self._commentator.silence_threshold = float(
            commentary_cfg.get("analyst_silence_threshold", DEFAULT_SILENCE_THRESHOLD)
        )
        self._scheduler.update_config(**_scheduler_settings(commentary_cfg))
        self._player.set_mode(config.get("audio", {}).get("output_mode", self._player.mode))
        config.setdefault("audio", {})["output_mode"] = self._player.mode
        logger.info("Config updated from Web UI")

    async def run_pytest_suite(self) -> Dict[str, Any]:
        """Run pytest test suite in background and return output summary."""
        import subprocess

        proc = await asyncio.create_subprocess_exec(
            "uv",
            "run",
            "pytest",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": ""},
        )
        stdout, stderr = await proc.communicate()
        success = proc.returncode == 0
        out_text = stdout.decode("utf-8", errors="replace") + stderr.decode(
            "utf-8", errors="replace"
        )
        return {
            "success": success,
            "returncode": proc.returncode,
            "output": out_text,
        }
