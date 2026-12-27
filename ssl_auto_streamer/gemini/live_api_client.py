# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Gemini Live Interactions API client for real-time audio commentary.

https://aistudio.google.com/docs/live-api/live-interactions

実 API で確認した、文書に無い挙動（2026-12、gemini-live-1）:

* 会話途中の ``input`` は ``mode`` で配送方法を選べる。``silent`` は発話も割り込みも
  起こさず文脈だけを足し、``immediate`` は発話中のターンを切る。省略時はキューされる。
* ``immediate`` が割り込みになるのは、相手のターンの音声が始まった後だけ。応答待ちの間に
  送ると後ろに回され、前の応答を最後まで喋り終えるまで順番が来ない。
* 割り込まれたターンの ``idle`` は届かない。届くのは ``output.interrupted`` だけ。
"""

import asyncio
import base64
import inspect
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from google import genai

logger = logging.getLogger(__name__)

API_VERSION = "v1beta"
DEFAULT_LIVE_MODEL = "gemini-live-1"

# 接続確立（interaction.connected の受信）を待つ上限
CONNECT_TIMEOUT = 15.0
# 同じ interaction への再接続を試みる間隔。尽きたら新規セッションに切り替える。
RESUME_DELAYS = (0.0, 0.5, 1.5, 3.0)
# 再接続中の送信を待たせる上限
SEND_READY_TIMEOUT = 20.0
# 応答待ちのターンに割り込む要求を保留する上限
HELD_TURN_TIMEOUT = 3.0


def normalize_live_model_name(name: Optional[str]) -> str:
    """設定のモデル名を正規化する。旧 Live API 専用モデルは現行モデルに読み替える。"""
    if not name or not name.strip():
        return DEFAULT_LIVE_MODEL
    cleaned = name.strip().lower().replace(" ", "-")
    if cleaned.startswith("gemini-3") and "live" in cleaned:
        logger.warning(
            "%s は Live Interactions API に対応していないため、%s を使用します",
            name,
            DEFAULT_LIVE_MODEL,
        )
        return DEFAULT_LIVE_MODEL
    return cleaned


@dataclass
class GeminiConfig:
    """Configuration for the Live Interactions API."""

    api_key: str = ""
    model: str = DEFAULT_LIVE_MODEL
    sample_rate: int = 24000
    voice: str = "Aoede"
    system_instruction: str = ""
    tools_config: List[Dict[str, Any]] = field(default_factory=list)
    # minimal / low / medium / high。セッション作成時に固定され、途中では変えられない。
    thinking_level: str = "minimal"
    output_transcription: bool = True
    language_code: str = "ja-JP"

    def __post_init__(self) -> None:
        self.model = normalize_live_model_name(self.model)


class GeminiLiveApiClient:
    """Client for the Gemini Live Interactions API.

    接続が切れても同じ interaction に自動でつなぎ直すので、``is_connected()`` は
    「セッションが生きているか」を表す。復帰できなかったときだけ切断を通知する。
    """

    def __init__(self, config: Optional[GeminiConfig] = None):
        self._config = config or GeminiConfig()
        if not self._config.api_key:
            self._config.api_key = os.environ.get("GEMINI_API_KEY", "")

        self._client: Any = None
        self._session: Any = None
        self._interaction_id: Optional[str] = None
        self._connected = False
        # 送信できる接続があるか（再接続中は落ちる）
        self._ready = asyncio.Event()
        self._run_task: Optional[asyncio.Task] = None
        self._connect_task: Optional[asyncio.Task] = None
        self._lifecycle_lock = asyncio.Lock()
        self._running_tool_tasks: Set[asyncio.Task] = set()
        self._reset_turn_state()

        self._audio_callback: Optional[Callable[[bytes], None]] = None
        self._function_call_handler: Optional[Callable[..., Any]] = None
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

    def _reset_turn_state(self) -> None:
        self._is_generating = False
        # 音声を渡し始めたが、まだ完了も中断も通知していないターンがあるか
        self._turn_open = False
        # 発話を要求して送信したが、まだ音声が始まっていないか
        self._awaiting_output = False
        # 切った側のターンの残りを捨てている最中か
        self._discarding = False
        # 今は送れない発話要求。最新の1件だけを残す。
        self._held_turn: Optional[str] = None
        self._held_turn_task: Optional[asyncio.Task] = None
        self._reconnect_requested = False
        self._transcript_sources: Dict[str, str] = {}

    # ------------------------------------------------------------ コールバック

    def set_audio_callback(self, callback: Callable[[bytes], None]) -> None:
        self._audio_callback = callback

    def set_function_call_handler(self, handler: Callable[..., Any]) -> None:
        self._function_call_handler = handler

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

    # -------------------------------------------------------------------- 状態

    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_generating(self) -> bool:
        """Gemini が現在音声を生成中かどうか（バージイン判定用）。"""
        return self._is_generating

    # ------------------------------------------------------------ 接続と再接続

    def _create_sdk_client(self) -> Any:
        # キーは必ず明示する。省略すると SDK は GOOGLE_API_KEY を優先する。
        return genai.Client(
            api_key=self._config.api_key, http_options={"api_version": API_VERSION}
        )

    def _build_create_params(self, initial_context: Optional[str]) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "model": self._config.model,
            "store": False,  # Live Interactions の必須条件
            "system_instruction": self._config.system_instruction,
            "generation_config": {
                "thinking_level": self._config.thinking_level,
                "speech_config": [
                    {
                        "voice": self._config.voice,
                        "language": self._config.language_code,
                    }
                ],
                "audio_config": {
                    "input_stream": "audio/pcm;rate=16000",
                    "vad_mode": "auto",
                },
            },
            "api_version": API_VERSION,
        }
        if self._config.tools_config:
            params["tools"] = [
                {"type": "function", **decl} for decl in self._config.tools_config
            ]
        if initial_context:
            params["input"] = initial_context
            params["input_mode"] = "silent"
        return params

    async def connect(self, initial_context: Optional[str] = None) -> bool:
        """新しいセッションを作って接続する。

        initial_context は発話を起こさない前提知識として、作成時に渡される。
        途中で disconnect() されたら False を返す。
        """
        async with self._lifecycle_lock:
            if self._connected:
                return True
            if not self._config.api_key:
                logger.error("GEMINI_API_KEY not set")
                return False
            task = asyncio.create_task(self._open_session(initial_context))
            self._connect_task = task
            try:
                await asyncio.wait({task})
            finally:
                self._connect_task = None
                task.cancel()  # 完了済みなら何も起きない
            if task.cancelled():
                await self._teardown()  # 作りかけのセッションをサーバーに残さない
                return False
            return task.result()

    async def _open_session(self, initial_context: Optional[str]) -> bool:
        await self._teardown()
        try:
            self._client = self._create_sdk_client()
            interaction = await asyncio.wait_for(
                self._client.aio.interactions.create(
                    **self._build_create_params(initial_context)
                ),
                CONNECT_TIMEOUT,
            )
            self._interaction_id = interaction.id
            events = await self._attach()
        except Exception as e:
            logger.error("Connection failed: %s: %s", type(e).__name__, e)
            await self._teardown()
            return False

        self._connected = True
        self._run_task = asyncio.create_task(self._run(events))
        logger.info("Connected to Gemini Live Interactions API (%s)", self._config.model)
        return True

    async def _attach(self) -> Any:
        """現在の interaction に接続し、確立を確認してからイベント列を返す。"""
        session = await self._client.aio.interactions.connect(
            self._interaction_id, api_version=API_VERSION, timeout=CONNECT_TIMEOUT
        )
        try:
            events = session.receive()
            await asyncio.wait_for(self._wait_connected(events), CONNECT_TIMEOUT)
        except BaseException:
            await session.detach()
            raise
        self._session = session
        self._reconnect_requested = False
        self._ready.set()
        return events

    async def _wait_connected(self, events: Any) -> None:
        async for event in events:
            if event.event_type == "interaction.connected":
                return
            if event.event_type == "error":
                raise ConnectionError(_describe_error(event))
            self._handle_event(event)
        raise ConnectionError("closed before interaction.connected")

    async def _run(self, events: Any) -> None:
        """受信を続け、接続が切れたら同じ interaction につなぎ直す。"""
        while events is not None:
            alive = await self._receive(events)
            self._ready.clear()
            session, self._session = self._session, None
            if session is not None:
                try:
                    await session.detach()
                except Exception as e:
                    logger.debug("detach failed: %s", e)
            if not alive:
                self._interaction_id = None  # サーバー側で終わっているので取り消し不要
            events = await self._resume() if alive else None
            if events is not None and self._held_turn is not None:
                if self._awaiting_output:
                    self._hold_turn(self._held_turn)  # 猶予を数え直す
                else:
                    self._release_held_turn()

        # 復帰に失敗しただけなら ID を残す。次の _teardown() がサーバー側を取り消す。
        self._connected = False
        self._cancel_held_turn()
        self._reset_turn_state()
        # 再接続待ちの送信を起こして、切断に気付かせる
        self._ready.set()
        if self._on_disconnect_callback:
            self._on_disconnect_callback()

    async def _receive(self, events: Any) -> bool:
        """接続が終わるまで受信する。interaction がまだ生きていれば True。"""
        try:
            async for event in events:
                if event.event_type in ("interaction.completed", "interaction.cancelled"):
                    logger.warning("Interaction ended by server: %s", event.event_type)
                    return False
                try:
                    self._handle_event(event)
                except Exception:
                    logger.exception("Failed to handle %s", event.event_type)
                if self._reconnect_requested and not (
                    self._is_generating or self._awaiting_output
                ):
                    return True
        except Exception as e:
            logger.warning("Live connection lost: %s: %s", type(e).__name__, e)
        return True

    async def _resume(self) -> Any:
        # 途切れたターンの続きが来るとは限らない。来れば音声の受信で再び立つ。
        # _awaiting_output は残す。切れる前に送った要求の応答が、復帰後に始まりうる。
        self._is_generating = False
        # 割り込みの通知は切断中に失われうる。待ち続けると新しいターンまで捨ててしまう。
        self._discarding = False
        for delay in RESUME_DELAYS:
            await asyncio.sleep(delay)
            try:
                events = await self._attach()
                logger.info("Resumed the same live interaction")
                return events
            except Exception as e:
                logger.warning("Resume failed: %s: %s", type(e).__name__, e)
        logger.error("Could not resume the live interaction")
        return None

    def abort_connect(self) -> None:
        """進行中の connect() を打ち切る。connect() は False を返す。"""
        if self._connect_task is not None:
            self._connect_task.cancel()

    async def disconnect(self) -> None:
        """セッションを終了する。接続や再接続の途中でも止め、サーバー側にも残さない。"""
        self.abort_connect()
        async with self._lifecycle_lock:
            self._connected = False
            await self._teardown()
        logger.info("Disconnected from Gemini Live Interactions API")

    async def _teardown(self) -> None:
        self._cancel_held_turn()
        tasks = [t for t in (self._run_task, *self._running_tool_tasks) if t]
        self._run_task = None
        self._running_tool_tasks.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        session, self._session = self._session, None
        client, self._client = self._client, None
        interaction_id, self._interaction_id = self._interaction_id, None
        # 再接続を待っている送信を起こして諦めさせてから、送信不可にする
        self._ready.set()
        self._ready.clear()
        self._reset_turn_state()
        try:
            # detach だけでは、サーバー側に最大1時間残る
            if session is None and client is not None and interaction_id:
                session = await client.aio.interactions.connect(
                    interaction_id, api_version=API_VERSION, timeout=5.0
                )
            if session is not None:
                await asyncio.wait_for(session.cancel(), 5.0)
        except Exception as e:
            logger.debug("cancel failed: %s", e)
        try:
            if client is not None:
                await client.aio.aclose()
        except Exception as e:
            logger.debug("client close failed: %s", e)

    # -------------------------------------------------------------------- 送信

    async def _send(self, event: Dict[str, Any], wait: bool = True) -> bool:
        """イベントを送る。

        wait なら、再接続中は復帰を待ち、送信中に切れたら一度だけ送り直す。
        """
        interaction_id = self._interaction_id
        for _ in range(2 if wait else 1):
            if not self._connected or not (wait or self._ready.is_set()):
                break
            try:
                await asyncio.wait_for(self._ready.wait(), SEND_READY_TIMEOUT)
            except asyncio.TimeoutError:
                break
            session = self._session
            if session is None or self._interaction_id != interaction_id:
                break  # 待っている間に別のセッションになった。前の試合の文脈を混ぜない。
            try:
                await session.send(event)
                return True
            except (TypeError, ValueError):
                # JSON にできない値。接続の問題ではないので送り直さない。
                logger.exception("Cannot serialize %s", event["event_type"])
                return False
            except Exception as e:
                logger.warning(
                    "Failed to send %s: %s: %s", event["event_type"], type(e).__name__, e
                )
                if self._session is session:
                    self._ready.clear()
        logger.warning("Could not deliver %s", event["event_type"])
        return False

    @staticmethod
    def _input_event(text: str, mode: str) -> Dict[str, Any]:
        return {
            "event_type": "input",
            "mode": mode,
            "content": [{"type": "text", "text": text}],
        }

    async def send_context(self, text: str) -> None:
        """発話も割り込みも起こさずに、文脈だけを追加する。"""
        await self._send(self._input_event(text, "silent"))

    async def send_turn(self, text: str) -> None:
        """発話を要求する。発話中なら、そのターンを断ち切って置き換える。"""
        if not self._connected:
            logger.warning("Not connected to Gemini API")
            return
        if self._awaiting_output or not self._ready.is_set():
            # 応答待ちの間に送っても割り込みにならず、前の応答の後ろに回されてしまう。
            # 前の応答の音声が始まった瞬間に送って、そこで切る。
            # 再接続中に来た要求も、古いものから順に喋らせず最新だけを残す。
            self._hold_turn(text)
            return
        await self._send_turn_now(text)

    async def send_text(self, text: str) -> None:
        """テキストを渡して発話を要求する。"""
        await self.send_turn(text)

    async def _send_turn_now(self, text: str) -> None:
        self._begin_turn()
        if await self._send(self._input_event(text, "immediate"), wait=False):
            return
        self._awaiting_output = False
        self._discarding = False
        if self._connected and self._held_turn is None:
            # 送る瞬間に切れた。復帰したら送り直す。
            self._hold_turn(text)

    def _begin_turn(self) -> None:
        # 切られる側の音声が、割り込みの通知まで届き続ける。新しいターンのものと
        # 取り違えないように捨てる。
        self._discarding = self._discarding or self._is_generating or self._turn_open
        self._is_generating = False
        self._awaiting_output = True

    def _hold_turn(self, text: str) -> None:
        self._cancel_held_turn()
        self._held_turn = text
        self._held_turn_task = asyncio.create_task(self._release_held_turn_later())

    async def _release_held_turn_later(self) -> None:
        await asyncio.sleep(HELD_TURN_TIMEOUT)
        self._held_turn_task = None
        self._awaiting_output = False
        self._release_held_turn()

    def _release_held_turn(self) -> bool:
        """保留中の要求を送る。再接続中なら保留を続け、復帰時に送る。"""
        text = self._held_turn
        if text is None or not self._ready.is_set():
            return False
        self._cancel_held_turn()
        # 送信タスクが動く前に届くイベントも、切られる側のものとして扱う
        self._begin_turn()
        self._spawn(self._send_turn_now(text))
        return True

    def _cancel_held_turn(self) -> None:
        self._held_turn = None
        task, self._held_turn_task = self._held_turn_task, None
        if task is not None:
            task.cancel()

    async def send_audio(self, audio_b64: str) -> None:
        """マイク音声を送る（PCM 16-bit mono 16kHz、base64）。"""
        await self._send({"event_type": "input.audio.append", "data": audio_b64})

    async def send_image(self, image_bytes: bytes, mime_type: str = "image/jpeg") -> None:
        """映像フレームを送る。1 FPS を超えた分はサーバーが黙って捨てる。"""
        if not self._ready.is_set():
            return  # 再接続中のフレームを後から送っても意味がない
        await self._send(
            {
                "event_type": "input.video.append",
                "mime_type": mime_type,
                "data": base64.b64encode(image_bytes).decode("ascii"),
            }
        )

    # -------------------------------------------------------------------- 受信

    def _handle_event(self, event: Any) -> None:
        kind = event.event_type

        if kind == "output.audio.start":
            self._on_output_started()
        elif kind == "output.audio.append":
            self._on_output_audio(event.data)
        elif kind == "output.transcript.start":
            self._transcript_sources[event.transcript_id] = event.source or "model"
        elif kind == "output.transcript.delta":
            self._on_transcript_delta(event)
        elif kind == "output.transcript.stop":
            self._transcript_sources.pop(event.transcript_id, None)
        elif kind == "output.interrupted":
            self._on_interrupted()
        elif kind == "interaction.status_update":
            if event.status == "idle":
                self._on_idle()
            elif event.status == "failed":
                logger.error("Interaction failed")
        elif kind == "function_call":
            self._handle_function_call(
                event.call_id or "", event.name or "", event.arguments or {}
            )
        elif kind == "step.delta":
            self._on_step_delta(event)
        elif kind == "interaction.requires_reconnection":
            logger.info("Server requested reconnection")
            self._reconnect_requested = True
        elif kind == "error":
            logger.error("Live API error: %s", _describe_error(event))

    def _on_output_started(self) -> None:
        # 新しい音声ストリームが始まった。切った側の残りはもう来ない。
        self._discarding = False
        self._awaiting_output = False
        self._is_generating = True
        self._release_held_turn()

    def _on_output_audio(self, data: Optional[str]) -> None:
        if self._discarding or not data:
            return
        # 再接続後は output.audio.start 無しで続きが届く
        self._awaiting_output = False
        self._is_generating = True
        if self._release_held_turn():
            return
        self._turn_open = True
        if self._audio_callback:
            self._audio_callback(base64.b64decode(data))

    def _on_transcript_delta(self, event: Any) -> None:
        if self._discarding or not self._config.output_transcription:
            return
        # マイク入力の文字起こしと、まだ確定していない仮の結果は流さない
        if self._transcript_sources.get(event.transcript_id, "model") != "model":
            return
        if event.transcription_type == "interim" or not event.text:
            return
        if self._transcription_callback:
            self._transcription_callback(event.text)

    def _on_interrupted(self) -> None:
        logger.info("Model speech interrupted")
        self._discarding = False
        self._is_generating = False
        self._turn_open = False
        if self._on_interrupted_callback:
            self._on_interrupted_callback()

    def _on_idle(self) -> None:
        if self._discarding:
            # 割り込みより先に自然に終わっていた。次のターンはもう要求済みなので、
            # ここで完了を通知すると、そちらが終わったことにされてしまう。
            self._discarding = False
            self._turn_open = False
            return
        self._is_generating = False
        self._awaiting_output = False
        if self._turn_open:
            self._turn_open = False
            if self._turn_complete_callback:
                self._turn_complete_callback()
        self._release_held_turn()

    def _on_step_delta(self, event: Any) -> None:
        delta = getattr(event, "delta", None)
        if getattr(delta, "type", None) != "thought_summary":
            return
        text = getattr(getattr(delta, "content", None), "text", None)
        if text and self._thought_callback:
            self._thought_callback(text)

    # ------------------------------------------------------ ファンクションコール

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._running_tool_tasks.add(task)
        task.add_done_callback(self._running_tool_tasks.discard)

    def _handle_function_call(
        self, call_id: str, name: str, args: Dict[str, Any]
    ) -> None:
        logger.info(f"Function call: {name}({args})")
        if self._tool_call_start_callback:
            try:
                self._tool_call_start_callback(call_id, name, args)
            except Exception as ex:
                logger.warning(f"Error in tool_call_start_callback: {ex}")
        self._spawn(self._execute_function_call(call_id, name, args))

    async def _execute_function_call(
        self, call_id: str, name: str, args: Dict[str, Any]
    ) -> None:
        """非同期でファンクションコールを実行して結果を返送する。"""
        start_time = time.perf_counter()
        error_msg: Optional[str] = None
        try:
            if self._function_call_handler is None:
                raise RuntimeError("No function handler registered")
            result = self._function_call_handler(name, args)
            if inspect.isawaitable(result):
                result = await result
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Function call error: {name} -> {e}")
            result = {"error": error_msg}

        await self._send(
            {
                "event_type": "function_result",
                "call_id": call_id,
                "name": name,
                "is_error": error_msg is not None,
                "result": result,
            }
        )
        if self._tool_call_end_callback:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            try:
                self._tool_call_end_callback(call_id, name, result, latency_ms, error_msg)
            except Exception as ex:
                logger.warning(f"Error in tool_call_end_callback: {ex}")


def _describe_error(event: Any) -> str:
    error = getattr(event, "error", None)
    return f"{getattr(error, 'code', None)}: {getattr(error, 'message', None)}"
