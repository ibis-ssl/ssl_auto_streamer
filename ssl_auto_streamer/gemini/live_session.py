# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Live Interactions API の1つの interaction と、その上の発話（Turn）を管理する。

https://aistudio.google.com/docs/live-api/live-interactions

LiveSession は使い捨てで、1つの interaction と寿命が一致する。接続が切れても同じ
interaction に自動でつなぎ直し、復帰できなければ ``lost`` を立てて終わる。作り直しは
SessionSupervisor の仕事。

不変条件: ``speak()`` / ``mic_end()`` に渡された Turn は、必ずちょうど1回
``on_turn_end`` に届く。

実 API で確認した、文書に無い挙動（2026-12、gemini-live-1）:

* 会話途中の ``input`` は ``mode`` で配送方法を選べる。``silent`` は発話も割り込みも
  起こさず文脈だけを足し、``immediate`` は発話中のターンを切る。省略時はキューされる。
* ``immediate`` が割り込みになるのは、相手の音声が始まった後だけ。応答待ちの間に送ると
  後ろに回され、前の応答を最後まで喋り終えるまで順番が来ない。
* 割り込まれたターンの ``idle`` は届かない。届くのは ``output.interrupted`` だけ。
* ターンを切っても、未回答の ``function_call`` は残る。残っている間は次のターンが
  終わっても ``idle`` にならず、後から結果を返すとそれだけで喋り始める。取り消しの結果を
  次の ``immediate`` と同じフレームで返すと、どちらも起きない。
* ``output.audio.start`` の ``stream_id`` は応答ごとに変わり、``append`` にも付く。
"""

import asyncio
import base64
import inspect
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Set

from google import genai

from ssl_auto_streamer.commentary.turn import Turn, TurnOutcome, TurnState

logger = logging.getLogger(__name__)

API_VERSION = "v1beta"
DEFAULT_LIVE_MODEL = "gemini-live-1"
OUTPUT_SAMPLE_RATE = 24000  # API 側で固定

# 接続確立（interaction.connected の受信）を待つ上限
CONNECT_TIMEOUT = 15.0
# 同じ interaction への再接続を試みる間隔。尽きたらセッションを諦める。
RESUME_DELAYS = (0.0, 0.5, 1.5, 3.0)
# 再接続中の送信を待たせる上限
SEND_READY_TIMEOUT = 20.0
# 応答待ちのターンに割り込む要求を保留する上限
HELD_TURN_TIMEOUT = 3.0
# これだけ音声もツール呼び出しも来なければ、そのターンは終わったとみなす
RESPONSE_TIMEOUT = 15.0
# マイクは無言のまま終わることがあり、そのときは応答が来ない
VOICE_RESPONSE_TIMEOUT = 5.0
# 音声より先に idle が届いたとき、遅れて音声が始まるのを待つ時間
EMPTY_IDLE_GRACE = 2.0
# 発話の途中で切断されたとき、復帰後に続きが届くのを待つ時間
RESUME_GRACE = 3.0

_REMEMBERED_STREAMS = 16


def create_client(api_key: str) -> genai.Client:
    # キーは必ず明示する。省略すると SDK は GOOGLE_API_KEY を優先する。
    return genai.Client(api_key=api_key, http_options={"api_version": API_VERSION})


@dataclass
class LiveConfig:
    api_key: str = ""
    model: str = DEFAULT_LIVE_MODEL
    voice: str = "Aoede"
    language_code: str = "ja-JP"
    # minimal / low / medium / high。作成時に固定され、途中では変えられない。
    thinking_level: str = "minimal"
    output_transcription: bool = True
    tools: List[Dict[str, Any]] = field(default_factory=list)


class LiveSessionListener(Protocol):
    """LiveSession からの通知先。すべてイベントループ上で同期的に呼ばれる。"""

    def on_turn_started(self, turn: Turn) -> None: ...

    def on_turn_audio(self, turn: Turn, pcm: bytes) -> None: ...

    def on_turn_text(self, turn: Turn, text: str) -> None: ...

    def on_turn_end(self, turn: Turn) -> None: ...

    def on_tool_start(
        self, turn: Optional[Turn], call_id: str, name: str, args: Dict[str, Any]
    ) -> None: ...

    def on_tool_end(
        self,
        turn: Optional[Turn],
        call_id: str,
        name: str,
        result: Any,
        latency_ms: float,
        error: Optional[str],
    ) -> None: ...


@dataclass(eq=False)
class _Call:
    """結果をまだ返していないツール呼び出し。"""

    call_id: str
    name: str
    turn: Optional[Turn]
    task: Optional[asyncio.Task] = None


class LiveSession:
    def __init__(
        self,
        config: LiveConfig,
        listener: LiveSessionListener,
        execute_tool: Callable[[str, Dict[str, Any]], Any],
        client: Any = None,
    ):
        self.config = config
        self.lost = asyncio.Event()
        self._listener = listener
        self._execute_tool = execute_tool
        self._client = client
        self._connection: Any = None
        self._interaction_id: Optional[str] = None
        self._alive = False
        self._closed = False
        # 送信できる接続があるか（再接続中は落ちる）
        self._ready = asyncio.Event()
        self._reconnect_requested = False
        self._run_task: Optional[asyncio.Task] = None
        self._tasks: Set[asyncio.Task] = set()

        self._active: Optional[Turn] = None
        # 今は送れない発話要求。最新の1件だけを残す。
        self._held: Optional[Turn] = None
        # 送った入力に対する音声が、まだ始まっていないか
        self._awaiting_output = False
        # 切った側のターンの終わり（interrupted か idle）がまだ届いていないか
        self._draining = False
        self._mic_open = False
        self._calls: Dict[str, _Call] = {}
        # 音声ストリームと文字起こしが、どのターンのものか
        self._streams: "OrderedDict[Optional[str], Optional[Turn]]" = OrderedDict()
        self._last_stream: Optional[str] = None
        self._transcripts: Dict[str, Optional[Turn]] = {}
        self._watchdog: Optional[asyncio.TimerHandle] = None
        self._held_timer: Optional[asyncio.TimerHandle] = None

    # -------------------------------------------------------------------- 状態

    @property
    def alive(self) -> bool:
        return self._alive

    @property
    def active_turn(self) -> Optional[Turn]:
        return self._active

    @property
    def busy(self) -> bool:
        """終わっていない発話、または開いているマイクがあるか。"""
        return self._active is not None or self._held is not None or self._mic_open

    # ------------------------------------------------------------ 接続と再接続

    def _create_params(self, instructions: str, briefing: str) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "model": self.config.model,
            "store": False,  # Live Interactions の必須条件
            "system_instruction": instructions,
            "generation_config": {
                "thinking_level": self.config.thinking_level,
                "speech_config": [
                    {
                        "voice": self.config.voice,
                        "language": self.config.language_code,
                    }
                ],
                # 音声入力は押している間だけのマイクなので、区間は自分で示す
                "audio_config": {
                    "input_stream": "audio/pcm;rate=16000",
                    "vad_mode": "manual",
                },
            },
            "api_version": API_VERSION,
        }
        if self.config.tools:
            params["tools"] = [{"type": "function", **d} for d in self.config.tools]
        if briefing:
            params["input"] = briefing
            params["input_mode"] = "silent"
        return params

    async def open(self, instructions: str, briefing: str = "") -> None:
        """interaction を作って接続する。失敗したら例外を投げる。

        失敗でも取り消しでも、呼び出し側は必ず ``close()`` を呼ぶこと。
        """
        if not self.config.api_key and self._client is None:
            raise ValueError("GEMINI_API_KEY not set")
        if self._client is None:
            self._client = create_client(self.config.api_key)
        interaction = await asyncio.wait_for(
            self._client.aio.interactions.create(
                **self._create_params(instructions, briefing)
            ),
            CONNECT_TIMEOUT,
        )
        self._interaction_id = interaction.id
        events = await self._attach()
        self._alive = True
        self._run_task = asyncio.create_task(self._run(events))
        logger.info("Live interaction started (%s)", self.config.model)

    async def _attach(self) -> Any:
        """interaction に接続し、確立を確認してからイベント列を返す。"""
        connection = await self._client.aio.interactions.connect(
            self._interaction_id, api_version=API_VERSION, timeout=CONNECT_TIMEOUT
        )
        try:
            events = connection.receive()
            await asyncio.wait_for(self._wait_connected(events), CONNECT_TIMEOUT)
        except BaseException:
            await connection.detach()
            raise
        self._connection = connection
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
            resumable = await self._receive(events)
            self._ready.clear()
            connection, self._connection = self._connection, None
            if connection is not None:
                try:
                    await connection.detach()
                except Exception as e:
                    logger.debug("detach failed: %s", e)
            if not resumable:
                self._interaction_id = None  # サーバー側で終わっているので取り消し不要
                break
            events = await self._resume()
            if events is not None:
                self._after_resume()

        self._alive = False
        # 再接続待ちの送信を起こして、終わったことに気付かせる
        self._ready.set()
        self._abandon_turns("connection_lost")
        self.lost.set()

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
                if self._reconnect_requested and not self.busy:
                    return True
        except Exception as e:
            logger.warning("Live connection lost: %s: %s", type(e).__name__, e)
        return True

    async def _resume(self) -> Any:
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

    def _after_resume(self) -> None:
        # 割り込みの通知は切断中に失われうる。待ち続けると次の idle を取り違える。
        self._draining = False
        if self._mic_open:
            # 途切れた音声を黙って続けても聞き取れない
            self._mic_open = False
        if self._active is not None and self._active.state is TurnState.SPEAKING:
            # 途切れた発話の続きが来るとは限らない
            self._arm_watchdog(RESUME_GRACE)
        if self._held is not None:
            if self._awaiting_output and self._active is not None:
                self._hold(self._held)  # 猶予を数え直す
            else:
                self._release_held()

    async def close(self) -> None:
        """interaction を終了する。接続や再接続の途中でも止め、サーバー側にも残さない。"""
        if self._closed:
            return
        self._closed = True
        self._alive = False
        self._ready.set()  # 待っている送信を起こして諦めさせる
        self._abandon_turns("session_closed")
        tasks = [t for t in (self._run_task, *self._tasks) if t]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._ready.clear()

        connection, self._connection = self._connection, None
        client = self._client
        if client is None:
            return
        try:
            # detach だけでは、サーバー側に最大1時間残る
            if connection is None and self._interaction_id:
                connection = await client.aio.interactions.connect(
                    self._interaction_id, api_version=API_VERSION, timeout=5.0
                )
            if connection is not None:
                await asyncio.wait_for(connection.cancel(), 5.0)
        except Exception as e:
            logger.debug("cancel failed: %s", e)
        try:
            await client.aio.aclose()
        except Exception as e:
            logger.debug("client close failed: %s", e)

    # -------------------------------------------------------------------- 送信

    async def _send(self, events: List[Dict[str, Any]], wait: bool = True) -> bool:
        """イベントを1フレームで送る。

        wait なら、再接続中は復帰を待ち、送信中に切れたら一度だけ送り直す。
        """
        label = events[-1]["event_type"]
        payload: Any = events[0] if len(events) == 1 else events
        for _ in range(2 if wait else 1):
            if not self._alive or not (wait or self._ready.is_set()):
                break
            if wait:
                try:
                    await asyncio.wait_for(self._ready.wait(), SEND_READY_TIMEOUT)
                except asyncio.TimeoutError:
                    break
            connection = self._connection
            if connection is None:
                break
            try:
                await connection.send(payload)
                return True
            except (TypeError, ValueError) as e:
                # JSON にできない内容。接続は生きているので、繋ぎ直しも送り直しもしない。
                logger.error("Cannot encode %s: %s", label, e)
                return False
            except Exception as e:
                logger.warning("Failed to send %s: %s: %s", label, type(e).__name__, e)
                if self._connection is connection:
                    self._ready.clear()
                    # 受信側は切断に気付いていないことがある。終わらせて復帰に進ませる。
                    try:
                        await connection.detach()
                    except Exception as detach_error:
                        logger.debug("detach failed: %s", detach_error)
        logger.warning("Could not deliver %s", label)
        return False

    @staticmethod
    def _input(text: str, mode: str) -> Dict[str, Any]:
        return {
            "event_type": "input",
            "mode": mode,
            "content": [{"type": "text", "text": text}],
        }

    async def send_context(self, text: str) -> bool:
        """発話も割り込みも起こさずに、文脈だけを追加する。"""
        return await self._send([self._input(text, "silent")])

    async def update_instructions(self, instructions: str) -> bool:
        """system_instruction を差し替える。発話中でも割り込みは起きない。"""
        return await self._send(
            [{"event_type": "interaction.update", "system_instruction": instructions}]
        )

    async def send_image(self, image: bytes, mime_type: str = "image/jpeg") -> None:
        """映像フレームを送る。1 FPS を超えた分はサーバーが黙って捨てる。"""
        # 再接続中のフレームを後から送っても意味がないので、待たない
        if self._alive and self._ready.is_set():
            data = base64.b64encode(image).decode("ascii")
            await self._send(
                [{"event_type": "input.video.append", "mime_type": mime_type, "data": data}],
                wait=False,
            )

    # -------------------------------------------------------------------- 発話

    async def speak(self, turn: Turn) -> None:
        """発話を要求する。発話中なら、そのターンを断ち切って置き換える。"""
        self._listener.on_turn_started(turn)
        if not self._alive or self._mic_open:
            self._end(turn, TurnOutcome.UNDELIVERED)
            return
        if self._held is not None:
            self._end(self._held, TurnOutcome.REPLACED)
        if self._must_hold():
            self._hold(turn)
            return
        self._begin(turn)
        await self._deliver(turn)

    def _must_hold(self) -> bool:
        if not self._ready.is_set():
            return True
        # 応答待ちの間に送っても割り込みにならず、前の応答の後ろに回されてしまう。
        # 音声が始まった瞬間に送って、そこで切る。ツールの結果待ちならモデルは
        # 手を止めているので、すぐに切り替えられる。
        return self._active is not None and self._awaiting_output and not self._calls

    def _begin(self, turn: Turn) -> None:
        """turn を今のターンにする。送る前に届くイベントも、前のターンのものとして扱う。"""
        previous = self._active
        if previous is not None:
            self._draining = previous.state is TurnState.SPEAKING
            self._interrupt(previous, turn.interrupts_as)
        self._active = turn
        self._awaiting_output = True
        turn.state = TurnState.REQUESTED
        turn.requested_at = time.time()
        self._arm_watchdog(RESPONSE_TIMEOUT)

    async def _deliver(self, turn: Turn) -> None:
        # 保留を解いてから送るまでの間に、マイクなどで切られていることがある
        if turn.ended or self._active is not turn:
            return
        event = self._input(turn.text, "immediate")
        if await self._send_cancelling_calls(event):
            return
        if turn.ended or self._active is not turn:
            return
        self._active = None
        self._awaiting_output = False
        if not self._alive:
            self._end(turn, TurnOutcome.UNDELIVERED)
        elif self._held is not None:
            self._end(turn, TurnOutcome.REPLACED)
        else:
            self._hold(turn)  # 送る瞬間に切れた。復帰したら送り直す。

    def _interrupt(self, turn: Turn, reason: str) -> None:
        turn.interrupt_reason = reason
        self._end(turn, TurnOutcome.INTERRUPTED)

    def _end(self, turn: Turn, outcome: TurnOutcome) -> None:
        """Turn を終わらせる唯一の場所。"""
        if self._active is turn:
            self._active = None
            self._awaiting_output = False
            self._cancel_watchdog()
        if self._held is turn:
            self._held = None
            self._cancel_held_timer()
        if turn.ended:
            return
        turn.state = TurnState.ENDED
        turn.outcome = outcome
        for call in self._calls.values():
            if call.turn is turn and call.task is not None:
                call.task.cancel()
        try:
            self._listener.on_turn_end(turn)
        except Exception:
            logger.exception("on_turn_end failed")

    def _abandon_turns(self, reason: str) -> None:
        if self._held is not None:
            self._end(self._held, TurnOutcome.UNDELIVERED)
        active = self._active
        if active is not None:
            if active.state is TurnState.SPEAKING:
                self._interrupt(active, reason)
            else:
                self._end(active, TurnOutcome.UNDELIVERED)

    def _hold(self, turn: Turn) -> None:
        self._cancel_held_timer()
        self._held = turn
        turn.state = TurnState.HELD
        self._held_timer = asyncio.get_running_loop().call_later(
            HELD_TURN_TIMEOUT, self._on_held_timeout
        )

    def _on_held_timeout(self) -> None:
        self._held_timer = None
        if not self._ready.is_set():
            return  # 復帰時に送る
        if self._active is not None and self._awaiting_output:
            self._end(self._active, TurnOutcome.NO_RESPONSE)
        self._release_held()

    def _release_held(self) -> None:
        """保留中の要求を送る。再接続中なら保留を続け、復帰時に送る。"""
        turn = self._held
        if turn is None or not self._ready.is_set():
            return
        self._held = None
        self._cancel_held_timer()
        self._begin(turn)
        self._spawn(self._deliver(turn))

    def _cancel_held_timer(self) -> None:
        if self._held_timer is not None:
            self._held_timer.cancel()
            self._held_timer = None

    def _arm_watchdog(self, delay: float) -> None:
        self._cancel_watchdog()
        self._watchdog = asyncio.get_running_loop().call_later(delay, self._on_silent)

    def _cancel_watchdog(self) -> None:
        if self._watchdog is not None:
            self._watchdog.cancel()
            self._watchdog = None

    def _on_silent(self) -> None:
        """今のターンの音声が途絶えた。終わりの通知を待ち続けて固まらないようにする。"""
        self._watchdog = None
        turn = self._active
        if turn is None:
            return
        if any(call.turn is turn for call in self._calls.values()):
            self._arm_watchdog(RESPONSE_TIMEOUT)  # ツールの実行中
            return
        logger.warning("Turn %s (%s) went silent", turn.id, turn.event_type or turn.kind)
        self._end(
            turn,
            TurnOutcome.COMPLETED if turn.audio_bytes else TurnOutcome.NO_RESPONSE,
        )
        self._release_held()

    # ------------------------------------------------------------------ マイク

    async def mic_start(self) -> bool:
        """マイク入力を始める。進行中の発話は断ち切る。"""
        if not self._alive or self._mic_open or not self._ready.is_set():
            return False
        self._mic_open = True
        if self._held is not None:
            self._end(self._held, TurnOutcome.REPLACED)
        if self._active is not None:
            self._draining = self._active.state is TurnState.SPEAKING
            self._interrupt(self._active, "operator_voice")
        sent = await self._send_cancelling_calls(
            {"event_type": "input.audio.activity_start"}
        )
        if not sent:
            self._mic_open = False
        return sent

    async def mic_append(self, audio_b64: str) -> None:
        """マイク音声を送る（PCM 16-bit mono 16kHz、base64）。"""
        if self._mic_open:
            await self._send(
                [{"event_type": "input.audio.append", "data": audio_b64}], wait=False
            )

    async def mic_end(self, turn: Turn) -> None:
        """マイク入力を終える。以降の応答は turn のものになる。"""
        self._listener.on_turn_started(turn)
        if not self._alive or not self._mic_open:
            self._end(turn, TurnOutcome.UNDELIVERED)
            return
        self._mic_open = False
        self._begin(turn)
        self._arm_watchdog(VOICE_RESPONSE_TIMEOUT)
        if not await self._send([{"event_type": "input.audio.activity_end"}], wait=False):
            self._end(turn, TurnOutcome.UNDELIVERED)

    # -------------------------------------------------------------------- 受信

    def _handle_event(self, event: Any) -> None:
        kind = event.event_type

        if kind == "output.audio.start":
            self._on_output_start(event.stream_id)
        elif kind == "output.audio.append":
            self._on_output_audio(event.stream_id, event.data)
        elif kind == "output.transcript.start":
            # マイク入力の文字起こしは流さない
            is_model = (event.source or "model") == "model"
            self._transcripts[event.transcript_id] = (
                self._streams.get(self._last_stream, self._active) if is_model else None
            )
        elif kind == "output.transcript.delta":
            self._on_transcript(event)
        elif kind == "output.transcript.stop":
            self._transcripts.pop(event.transcript_id, None)
        elif kind == "output.interrupted":
            self._on_interrupted()
        elif kind == "interaction.status_update":
            if event.status == "idle":
                self._on_idle()
            elif event.status == "failed":
                logger.error("Interaction failed")
        elif kind == "function_call":
            self._on_function_call(
                event.call_id or "", event.name or "", event.arguments or {}
            )
        elif kind == "interaction.requires_reconnection":
            logger.info("Server requested reconnection")
            self._reconnect_requested = True
        elif kind == "error":
            logger.error("Live Interactions error: %s", _describe_error(event))

    def _claim_stream(self, stream_id: Optional[str]) -> Optional[Turn]:
        """新しい音声ストリームを、今のターンのものとして覚える。"""
        # マイクが開いている間に始まる音声は、切ったはずのターンの遅れた応答
        turn = None if self._mic_open else self._active
        if turn is None:
            logger.info("Ignoring unrequested speech (%s)", stream_id)
        self._streams[stream_id] = turn
        self._streams.move_to_end(stream_id)
        while len(self._streams) > _REMEMBERED_STREAMS:
            self._streams.popitem(last=False)
        self._last_stream = stream_id
        return turn

    def _on_output_start(self, stream_id: Optional[str]) -> None:
        turn = self._claim_stream(stream_id)
        if turn is None:
            return
        self._draining = False
        self._mark_speaking(turn)

    def _mark_speaking(self, turn: Turn) -> None:
        self._awaiting_output = False
        turn.state = TurnState.SPEAKING
        self._arm_watchdog(RESPONSE_TIMEOUT)
        self._release_held()

    def _on_output_audio(self, stream_id: Optional[str], data: Optional[str]) -> None:
        if not data:
            return
        key = stream_id if stream_id is not None else self._last_stream
        if key in self._streams:
            turn = self._streams[key]
        else:
            turn = self._claim_stream(key)  # 開始の通知が切断中に失われた
        if turn is None or turn.ended:
            return
        self._mark_speaking(turn)
        if turn.ended:
            return  # 保留していた要求が、いま断ち切った
        pcm = base64.b64decode(data)
        if turn.first_audio_at is None:
            turn.first_audio_at = time.time()
        turn.audio_bytes += len(pcm)
        self._listener.on_turn_audio(turn, pcm)

    def _on_transcript(self, event: Any) -> None:
        if not self.config.output_transcription:
            return
        # まだ確定していない仮の結果は流さない
        if event.transcription_type == "interim" or not event.text:
            return
        turn = self._transcripts.get(event.transcript_id, self._active)
        if turn is None or turn.ended:
            return
        turn.transcript.append(event.text)
        self._listener.on_turn_text(turn, event.text)

    def _on_interrupted(self) -> None:
        if self._draining:
            self._draining = False
        elif self._active is not None and self._active.state is TurnState.SPEAKING:
            self._interrupt(self._active, "server_interrupted")
            self._release_held()

    def _on_idle(self) -> None:
        if self._draining:
            # 割り込みより先に自然に終わっていた。次のターンはもう要求済みなので、
            # そちらが終わったことにしない。
            self._draining = False
            return
        turn = self._active
        if turn is None:
            return
        if turn.state is TurnState.SPEAKING:
            self._end(turn, TurnOutcome.COMPLETED)
            self._release_held()
        elif self._held is not None:
            self._end(turn, TurnOutcome.NO_RESPONSE)
            self._release_held()
        else:
            self._arm_watchdog(EMPTY_IDLE_GRACE)

    # ------------------------------------------------------ ファンクションコール

    def _spawn(self, coro: Any) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _send_cancelling_calls(self, event: Dict[str, Any]) -> bool:
        """未回答のツール呼び出しの取り消しと event を、同じフレームで送る。"""
        calls, self._calls = self._calls, {}
        for call in calls.values():
            if call.task is not None:
                call.task.cancel()
        results = [
            self._result_event(call, {"cancelled": True}, is_error=False)
            for call in calls.values()
        ]
        if await self._send([*results, event], wait=False):
            return True
        self._calls = {**calls, **self._calls}  # 次の要求と一緒に取り消し直す
        return False

    @staticmethod
    def _result_event(call: _Call, result: Any, is_error: bool) -> Dict[str, Any]:
        return {
            "event_type": "function_result",
            "call_id": call.call_id,
            "name": call.name,
            "is_error": is_error,
            "result": result,
        }

    def _on_function_call(self, call_id: str, name: str, args: Dict[str, Any]) -> None:
        call = _Call(call_id, name, None if self._mic_open else self._active)
        self._calls[call_id] = call
        if call.turn is None:
            # 切ったターンの遅れた呼び出し。結果を返すとそれだけで喋り始めるので、
            # 次の発話要求と一緒に取り消す。
            logger.info("Function call without a turn: %s", name)
            return
        logger.info("Function call: %s(%s)", name, args)
        self._arm_watchdog(RESPONSE_TIMEOUT)
        self._listener.on_tool_start(call.turn, call_id, name, args)
        call.task = self._spawn(self._run_tool(call, args))
        # 応答待ちで保留していた要求は、モデルが手を止めた今なら割り込める
        self._release_held()

    async def _run_tool(self, call: _Call, args: Dict[str, Any]) -> None:
        started = time.perf_counter()
        error: Optional[str] = None
        try:
            result = self._execute_tool(call.name, args)
            if inspect.isawaitable(result):
                result = await result
            json.dumps(result)
        except asyncio.CancelledError:
            self._listener.on_tool_end(
                call.turn, call.call_id, call.name, None,
                (time.perf_counter() - started) * 1000.0, "cancelled",
            )
            raise
        except Exception as e:
            error = str(e)
            logger.error("Function call failed: %s: %s", call.name, e)
            result = {"error": error}

        self._listener.on_tool_end(
            call.turn, call.call_id, call.name, result,
            (time.perf_counter() - started) * 1000.0, error,
        )
        await self._reply(call, result, is_error=error is not None)

    async def _reply(self, call: _Call, result: Any, is_error: bool) -> None:
        event = self._result_event(call, result, is_error)
        while True:
            # 復帰か終了まで待つ。途中で諦めると、モデルが結果を待ち続けて
            # ターンが終わらなくなる。
            await self._ready.wait()
            # ターンが切られていたら返さない。返すとそれだけで喋り始めるので、
            # 未回答のまま残し、次の要求と一緒に取り消す。
            if not self._alive or call.turn is None or call.turn.ended:
                return
            # 送信中に切り替えられても二重に回答しないよう、先に外す
            self._calls.pop(call.call_id, None)
            self._awaiting_output = True
            self._arm_watchdog(RESPONSE_TIMEOUT)
            if await self._send([event], wait=False):
                return
            self._calls[call.call_id] = call


def _describe_error(event: Any) -> str:
    error = getattr(event, "error", None)
    return f"{getattr(error, 'code', None)}: {getattr(error, 'message', None)}"
