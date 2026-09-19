# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Gemini Multimodal Live API Client for real-time audio commentary."""

import asyncio
import base64
import inspect
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, Dict, Any, List

try:
    import websockets
    from websockets.client import WebSocketClientProtocol

    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False
    WebSocketClientProtocol = None

logger = logging.getLogger(__name__)


class ThinkingLevel(str, Enum):
    """Gemini Live API のthinkingLevel設定値。"""

    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


def normalize_live_model_name(name: Optional[str]) -> str:
    """Normalize user or config model strings to canonical Live API model names."""
    if not name:
        return "gemini-3.8-live"
    cleaned = name.strip().lower().replace(" ", "-")
    if cleaned in ("gemini-3.8-flash-live", "gemini-3.8-flash-live-preview", "gemini-3.8-live-preview"):
        return "gemini-3.8-live"
    if "3.8" in cleaned and "thinking" in cleaned:
        return "gemini-3.8-live-extended-thinking"
    if "3.8" in cleaned and ("live" in cleaned or "flash" in cleaned):
        return "gemini-3.8-live"
    return name.strip()


@dataclass
class GeminiConfig:
    """Configuration for Gemini Live API."""

    api_key: str = ""
    model: str = "gemini-3.8-live"
    sample_rate: int = 24000
    voice: str = "Aoede"
    system_instruction: str = ""
    tools_config: List[Dict[str, Any]] = field(default_factory=list)
    thinking_level: str = "medium"  # minimal / low / medium / high
    output_transcription: bool = True
    language_code: str = "ja-JP"
    response_mode: str = "text"  # "text" (local TTS) or "audio" (Gemini native)


class GeminiLiveApiClient:
    """Client for Gemini Multimodal Live API."""

    def __init__(self, config: Optional[GeminiConfig] = None):
        if not WEBSOCKETS_AVAILABLE:
            raise ImportError(
                "websockets package is required. Install with: pip install websockets"
            )

        self._config = config or GeminiConfig()
        if not self._config.api_key:
            self._config.api_key = os.environ.get("GEMINI_API_KEY", "")

        self._ws: Optional[WebSocketClientProtocol] = None
        self._connected = False
        self._is_generating = False
        self._audio_callback: Optional[Callable[[bytes], None]] = None
        self._text_callback: Optional[Callable[[str], None]] = None
        self._function_call_handler: Optional[
            Callable[[str, Dict[str, Any]], Dict[str, Any]]
        ] = None
        self._receive_task: Optional[asyncio.Task] = None
        self._on_disconnect_callback: Optional[Callable[[], None]] = None
        self._turn_complete_callback: Optional[Callable[[], None]] = None
        self._on_interrupted_callback: Optional[Callable[[], None]] = None
        self._transcription_callback: Optional[Callable[[str], None]] = None
        self._thought_callback: Optional[Callable[[str], None]] = None
        self._tool_call_start_callback: Optional[
            Callable[[str, str, Dict[str, Any]], None]
        ] = None
        self._tool_call_end_callback: Optional[
            Callable[[str, str, Any, float, Optional[str]], None]
        ] = None
        self._session_start_time: float = 0.0
        self._running_tool_tasks: set = set()

        self._ws_url = (
            f"wss://generativelanguage.googleapis.com/ws/"
            f"google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"
            f"?key={self._config.api_key}"
        )

    def set_disconnect_callback(self, callback: Callable[[], None]) -> None:
        self._on_disconnect_callback = callback

    def set_turn_complete_callback(self, callback: Callable[[], None]) -> None:
        self._turn_complete_callback = callback

    def set_interrupted_callback(self, callback: Callable[[], None]) -> None:
        self._on_interrupted_callback = callback

    def set_transcription_callback(self, callback: Callable[[str], None]) -> None:
        self._transcription_callback = callback

    def set_thought_callback(self, callback: Callable[[str], None]) -> None:
        self._thought_callback = callback

    def set_tool_call_callbacks(
        self,
        start_callback: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
        end_callback: Optional[Callable[[str, str, Any, float, Optional[str]], None]] = None,
    ) -> None:
        self._tool_call_start_callback = start_callback
        self._tool_call_end_callback = end_callback

    @property
    def session_age(self) -> float:
        """Returns the number of seconds since the current session was established."""
        if self._session_start_time == 0.0:
            return 0.0
        return time.time() - self._session_start_time

    async def connect(self) -> bool:
        """Establish WebSocket connection to Gemini API."""
        if self._connected:
            return True

        if self._receive_task and not self._receive_task.done():
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
            self._receive_task = None

        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

        if not self._config.api_key:
            logger.error("GEMINI_API_KEY not set")
            return False

        try:
            self._ws = await websockets.connect(self._ws_url)

            canonical_model = normalize_live_model_name(self._config.model)

            if self._config.response_mode == "audio":
                generation_config: Dict[str, Any] = {
                    "response_modalities": ["AUDIO"],
                    "speech_config": {
                        "voice_config": {
                            "prebuilt_voice_config": {
                                "voice_name": self._config.voice
                            }
                        }
                    },
                }
                # thinkingLevel は extended-thinking または旧モデルのみ指定
                if "extended-thinking" in canonical_model or ("3.8" not in canonical_model and self._config.thinking_level):
                    generation_config["thinking_config"] = {
                        "thinkingLevel": self._config.thinking_level,
                    }
            else:
                generation_config = {
                    "response_modalities": ["TEXT"],
                }

            setup_msg = {
                "setup": {
                    "model": f"models/{canonical_model}",
                    "generation_config": generation_config,
                    "system_instruction": {
                        "parts": [{"text": self._config.system_instruction}]
                    },
                }
            }

            if self._config.output_transcription:
                setup_msg["setup"]["output_audio_transcription"] = {
                    "language_codes": [self._config.language_code]
                }

            if self._config.tools_config:
                setup_msg["setup"]["tools"] = [
                    {"function_declarations": self._config.tools_config}
                ]

            logger.debug(f"Setup message: {json.dumps(generation_config)}")
            await self._ws.send(json.dumps(setup_msg))

            response = await self._ws.recv()
            response_data = json.loads(response)

            if "setupComplete" in response_data:
                self._connected = True
                self._is_generating = False
                self._session_start_time = time.time()
                logger.info("Connected to Gemini Live API")
                self._receive_task = asyncio.create_task(self._receive_loop())
                return True
            else:
                logger.error(f"Setup failed: {response_data}")
                return False

        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False

    async def disconnect(self) -> None:
        """Close WebSocket connection."""
        if self._receive_task:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
            self._receive_task = None

        for task in list(self._running_tool_tasks):
            if not task.done():
                task.cancel()
        self._running_tool_tasks.clear()

        if self._ws:
            await self._ws.close()
            self._ws = None

        self._connected = False
        self._is_generating = False
        self._session_start_time = 0.0
        logger.info("Disconnected from Gemini Live API")

    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_generating(self) -> bool:
        """Gemini が現在音声を生成中かどうか（バージイン判定用）。"""
        return self._is_generating

    def set_audio_callback(self, callback: Callable[[bytes], None]) -> None:
        self._audio_callback = callback

    def set_text_callback(self, callback: Callable[[str], None]) -> None:
        self._text_callback = callback

    def set_function_call_handler(
        self, handler: Callable[..., Any]
    ) -> None:
        self._function_call_handler = handler

    async def set_thinking_level(self, level: str) -> None:
        """thinkingLevelを更新する。次回セッション接続時に反映される。"""
        if level == self._config.thinking_level:
            return
        logger.info(f"thinkingLevel queued: {self._config.thinking_level} -> {level} (applies on next session)")
        self._config.thinking_level = level

    async def switch_model(self, model: str) -> None:
        """Switch current or next session model."""
        canonical = normalize_live_model_name(model)
        if canonical == self._config.model:
            return
        logger.info(f"Model updated: {self._config.model} -> {canonical}")
        self._config.model = canonical

    async def send_audio(self, audio_b64: str) -> None:
        """Send audio via realtime_input (PCM 16-bit mono 16000Hz + trailing silence, base64-encoded)."""
        if not self._connected or not self._ws:
            logger.warning("Not connected to Gemini API")
            return

        message = {
            "realtime_input": {
                "media_chunks": [{
                    "mime_type": "audio/pcm;rate=16000",
                    "data": audio_b64,
                }]
            }
        }

        try:
            await self._ws.send(json.dumps(message))
            logger.debug(f"[send_audio] {len(audio_b64)} chars (b64)")
        except Exception as e:
            logger.error(f"Failed to send audio: {e}")
            self._connected = False

    async def send_image(self, image_bytes: bytes, mime_type: str = "image/jpeg") -> None:
        """Send real-time visual frame to Gemini Live API via realtime_input."""
        if not self._connected or not self._ws:
            logger.warning("Not connected to Gemini API")
            return

        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        message = {
            "realtime_input": {
                "media_chunks": [{
                    "mime_type": mime_type,
                    "data": image_b64,
                }]
            }
        }

        try:
            await self._ws.send(json.dumps(message))
            logger.debug(f"[send_image] {len(image_bytes)} bytes sent as {mime_type}")
        except Exception as e:
            logger.error(f"Failed to send image: {e}")
            self._connected = False

    async def _send_client_content(self, text: str, turn_complete: bool) -> None:
        """Send text over the client_content channel.

        client_content appends to the conversation without the interrupt semantics
        of realtime_input. With turn_complete=False the model accumulates context
        and does NOT start generating; with True it is asked to respond.
        """
        if not self._connected or not self._ws:
            logger.warning("Not connected to Gemini API")
            return

        message = {
            "client_content": {
                "turns": [{"role": "user", "parts": [{"text": text}]}],
                "turn_complete": turn_complete,
            }
        }

        try:
            await self._ws.send(json.dumps(message))
            logger.debug(
                f"[client_content turn_complete={turn_complete}] {text[:50]}..."
            )
        except Exception as e:
            logger.error(f"Failed to send client_content: {e}")
            self._connected = False

    async def send_context(self, text: str) -> None:
        """Append context without asking the model to speak (turn_complete=False)."""
        await self._send_client_content(text, turn_complete=False)

    async def send_turn(self, text: str) -> None:
        """Append text and ask the model to respond (turn_complete=True)."""
        await self._send_client_content(text, turn_complete=True)

    async def send_text(self, text: str) -> None:
        """Send text input to generate audio commentary.

        Kept as the name used throughout the app. Routes through client_content
        so it does not carry realtime_input's implicit barge-in.
        """
        await self.send_turn(text)

    async def send_text_realtime(self, text: str) -> None:
        """Send text over realtime_input, which interrupts any in-flight turn."""
        if not self._connected or not self._ws:
            logger.warning("Not connected to Gemini API")
            return

        message = {
            "realtime_input": {
                "text": text,
            }
        }

        try:
            await self._ws.send(json.dumps(message))
            logger.debug(f"Sent text (realtime): {text[:50]}...")
        except Exception as e:
            logger.error(f"Failed to send text: {e}")
            self._connected = False

    async def _receive_loop(self) -> None:
        """Background loop to receive audio data."""
        if not self._ws:
            return

        try:
            async for message in self._ws:
                try:
                    data = json.loads(message)
                    self._handle_response(data)
                except json.JSONDecodeError:
                    logger.warning("Received non-JSON message")
        except websockets.exceptions.ConnectionClosed as e:
            close_code = getattr(e.rcvd, "code", "unknown") if e.rcvd else "unknown"
            close_reason = getattr(e.rcvd, "reason", "") if e.rcvd else ""
            logger.info(f"WebSocket connection closed (code={close_code}, reason={close_reason!r})")
            self._connected = False
            if self._on_disconnect_callback:
                self._on_disconnect_callback()
        except Exception as e:
            logger.error(f"Receive loop error: {e}")
            self._connected = False
            if self._on_disconnect_callback:
                self._on_disconnect_callback()

    def _handle_response(self, data: dict) -> None:
        """Handle response from Gemini API."""
        if "serverContent" in data:
            server_content = data["serverContent"]

            if "modelTurn" in server_content:
                self._is_generating = True
                model_turn = server_content["modelTurn"]
                if "parts" in model_turn:
                    for part in model_turn["parts"]:
                        if "inlineData" in part:
                            inline_data = part["inlineData"]
                            if inline_data.get("mimeType", "").startswith("audio/"):
                                audio_b64 = inline_data.get("data", "")
                                if audio_b64 and self._audio_callback:
                                    audio_bytes = base64.b64decode(audio_b64)
                                    logger.debug(
                                        f"Received audio: {len(audio_bytes)} bytes"
                                    )
                                    self._audio_callback(audio_bytes)
                        if "text" in part:
                            text = part["text"]
                            is_thought = part.get("thought") is True or "thought" in part
                            if is_thought:
                                if text and self._thought_callback:
                                    logger.debug(f"Received thought: {text!r}")
                                    self._thought_callback(text)
                            else:
                                if text and self._text_callback:
                                    logger.debug(f"Received text: {text!r}")
                                    self._text_callback(text)

            # 出力音声の文字起こし
            if "outputTranscription" in server_content:
                transcription = server_content["outputTranscription"]
                text = transcription.get("text", "")
                if text and self._transcription_callback:
                    logger.debug(f"Transcription: {text}")
                    self._transcription_callback(text)

            if server_content.get("interrupted"):
                logger.info("Model speech interrupted")
                self._is_generating = False
                if self._on_interrupted_callback:
                    self._on_interrupted_callback()

            if server_content.get("turnComplete"):
                logger.debug("Turn complete")
                self._is_generating = False
                if self._turn_complete_callback:
                    self._turn_complete_callback()

        if "toolCall" in data:
            tool_call = data["toolCall"]
            function_calls = tool_call.get("functionCalls", [])
            for fc in function_calls:
                self._handle_function_call(fc)

    def _handle_function_call(self, fc: dict) -> None:
        """Handle a single function call from Gemini."""
        fc_id = fc.get("id", "")
        fc_name = fc.get("name", "")
        fc_args = fc.get("args", {})

        logger.info(f"Function call: {fc_name}({fc_args})")

        if self._tool_call_start_callback:
            try:
                self._tool_call_start_callback(fc_id, fc_name, fc_args)
            except Exception as ex:
                logger.warning(f"Error in tool_call_start_callback: {ex}")

        if self._function_call_handler:
            task = asyncio.create_task(self._execute_function_call(fc_id, fc_name, fc_args))
            self._running_tool_tasks.add(task)
            task.add_done_callback(self._running_tool_tasks.discard)
        else:
            logger.warning(f"No handler for function call: {fc_name}")
            err_msg = "No function handler registered"
            if self._tool_call_end_callback:
                try:
                    self._tool_call_end_callback(fc_id, fc_name, {"error": err_msg}, 0.0, err_msg)
                except Exception as ex:
                    logger.warning(f"Error in tool_call_end_callback: {ex}")
            task = asyncio.create_task(
                self._send_function_response(
                    fc_id, fc_name, {"error": err_msg}
                )
            )
            self._running_tool_tasks.add(task)
            task.add_done_callback(self._running_tool_tasks.discard)

    async def _execute_function_call(
        self, fc_id: str, fc_name: str, fc_args: Dict[str, Any]
    ) -> None:
        """非同期でファンクションコールを実行して結果を返送する。"""
        start_time = time.perf_counter()
        result = None
        error_msg: Optional[str] = None
        try:
            result = self._function_call_handler(fc_name, fc_args)
            if inspect.isawaitable(result):
                result = await result
            await self._send_function_response(fc_id, fc_name, result)
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Function call error: {fc_name} -> {e}")
            result = {"error": error_msg}
            await self._send_function_response(fc_id, fc_name, result)
        finally:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            if self._tool_call_end_callback:
                try:
                    self._tool_call_end_callback(
                        fc_id, fc_name, result, latency_ms, error_msg
                    )
                except Exception as ex:
                    logger.warning(f"Error in tool_call_end_callback: {ex}")

    async def _send_function_response(
        self, fc_id: str, fc_name: str, result: Dict[str, Any]
    ) -> None:
        """Send function response back to Gemini."""
        if not self._connected or not self._ws:
            return

        response_msg = {
            "tool_response": {
                "function_responses": [
                    {
                        "id": fc_id,
                        "name": fc_name,
                        "response": result,
                    }
                ]
            }
        }

        try:
            await self._ws.send(json.dumps(response_msg))
        except Exception as e:
            logger.error(f"Failed to send function response: {e}")
