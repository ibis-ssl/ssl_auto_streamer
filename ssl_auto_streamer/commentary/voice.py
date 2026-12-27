# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""発話の出口。モデルが喋り始めてから、聞き手に届き終わるまでを受け持つ。

LiveSession の通知を受け、再生・字幕・記録・スケジューラに配る。「いま話しているか」は
生成（LiveSession）と再生（AudioPlayer）の両方を見る必要があるので、ここで答える。
"""

import logging
import time
from typing import Any, Callable, Dict, Optional

from ssl_auto_streamer.audio import AudioPlayer
from ssl_auto_streamer.commentary.speech_scheduler import SpeechScheduler
from ssl_auto_streamer.commentary.turn import Turn, TurnOutcome, TurnState
from ssl_auto_streamer.gemini.live_session import LiveSession
from ssl_auto_streamer.logger import AiActivityLogger

logger = logging.getLogger(__name__)


class Voice:
    """LiveSessionListener の実装。"""

    def __init__(
        self,
        player: AudioPlayer,
        ai_logger: AiActivityLogger,
        get_session: Callable[[], Optional[LiveSession]],
    ):
        self._player = player
        self._ai_logger = ai_logger
        self._get_session = get_session
        self._scheduler: Optional[SpeechScheduler] = None
        self._web: Any = None
        # いま鳴っている（最後に鳴った）音声の発話と、切った理由
        self._audible: Optional[Turn] = None
        self._cut_reasons: Dict[str, Optional[str]] = {}
        self._quiet_since = time.time()

    def attach(self, scheduler: SpeechScheduler, web: Any = None) -> None:
        self._scheduler = scheduler
        self._web = web

    # -------------------------------------------------------------------- 状態

    @property
    def is_speaking(self) -> bool:
        """応答待ち・生成中・再生中のどれかなら True。"""
        session = self._get_session()
        return (session is not None and session.busy) or self._player.is_playing

    @property
    def can_interrupt(self) -> bool:
        """今の発話を断ち切る意味があるか。

        要求しただけでまだ音声が届いていない間は False。ここで切ると、何も喋って
        いないターンを潰して要求し直すだけで、すぐ同じ状態に戻る。
        """
        session = self._get_session()
        turn = session.active_turn if session else None
        return self._player.is_playing or (turn is not None and turn.audio_bytes > 0)

    def quiet_since(self) -> float:
        """最後の発話が鳴り終わる（終わった）時刻。"""
        return self._quiet_since

    # -------------------------------------------------------------------- 要求

    async def speak(self, turn: Turn) -> None:
        """発話を要求する。前の発話がまだ聞こえていれば、そこで切る。"""
        session = self._get_session()
        if session is None:
            self.on_turn_started(turn)
            turn.state, turn.outcome = TurnState.ENDED, TurnOutcome.UNDELIVERED
            self.on_turn_end(turn)
            return
        self._cut(turn.interrupts_as)
        await session.speak(turn)

    async def mic_start(self) -> bool:
        session = self._get_session()
        if session is None or not await session.mic_start():
            return False
        self._cut("operator_voice")
        if self._scheduler:
            self._scheduler.pause()
        return True

    async def mic_append(self, audio_b64: str) -> None:
        session = self._get_session()
        if session is not None:
            await session.mic_append(audio_b64)

    async def mic_end(self) -> None:
        session = self._get_session()
        try:
            if session is not None:
                await session.mic_end(Turn(kind="operator_voice", event_type="OPERATOR"))
        finally:
            if self._scheduler:
                self._scheduler.resume()

    def _cut(self, reason: Optional[str]) -> None:
        """再生を止める。聞き手に届かなかった分があれば記録する。"""
        turn = self._audible
        if turn is None:
            return
        if turn.outcome is TurnOutcome.COMPLETED and not self._player.is_playing:
            return  # 最後まで鳴り終わっている
        discarded_ms = self._player.cut()
        self._audible = None
        self._quiet_since = time.time()
        self._cut_reasons = {turn.id: reason}
        self._ai_logger.log_playback_cut(turn.id, reason, discarded_ms)

    def on_client_discarded(self, turn_id: Optional[str], discarded_ms: float) -> None:
        """ブラウザが実際に捨てた音声の長さ。見込みで記録した値を置き換える。"""
        if turn_id in self._cut_reasons:
            self._ai_logger.log_playback_cut(
                turn_id, self._cut_reasons[turn_id], discarded_ms, measured=True
            )

    # ---------------------------------------------------- LiveSessionListener

    def on_turn_started(self, turn: Turn) -> None:
        self._ai_logger.log_turn_started(turn)
        if self._web:
            self._web.push_commentary(f"[{turn.event_type or turn.kind}]")

    def on_turn_audio(self, turn: Turn, pcm: bytes) -> None:
        self._audible = turn
        self._player.play(turn.id, pcm)

    def on_turn_text(self, turn: Turn, text: str) -> None:
        self._ai_logger.log_text(turn, text)
        if self._web:
            self._web.push_transcription(text, turn_id=turn.id)

    def on_turn_end(self, turn: Turn) -> None:
        if turn.outcome is TurnOutcome.INTERRUPTED and self._audible is turn:
            self._cut(turn.interrupt_reason)
        self._ai_logger.log_turn_end(turn)
        if turn.audio_bytes:
            self._player.flush()
            # 生成が終わっても、まだ数秒は鳴っている
            self._quiet_since = self._player.finishes_at
        if turn.outcome is not TurnOutcome.COMPLETED:
            logger.info("Turn %s ended: %s", turn.id, turn.outcome)
        if self._scheduler:
            self._scheduler.on_turn_end(turn)
        if self._web:
            self._web.push_turn_end(turn.id, turn.outcome.value if turn.outcome else "")

    def on_tool_start(
        self, turn: Optional[Turn], call_id: str, name: str, args: Dict[str, Any]
    ) -> None:
        self._ai_logger.log_tool_start(turn.id if turn else None, call_id, name, args)

    def on_tool_end(
        self,
        turn: Optional[Turn],
        call_id: str,
        name: str,
        result: Any,
        latency_ms: float,
        error: Optional[str],
    ) -> None:
        self._ai_logger.log_tool_end(
            turn.id if turn else None, call_id, name, result, latency_ms, error
        )
