# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""何を話すかを決める。

検出した事象、沈黙、運営の入力を発話要求に変えて SpeechScheduler に渡す。
いつ話すかは決めない。
"""

import logging
import time
from typing import Any, Callable, Dict, Optional

from ssl_auto_streamer.commentary.prompts import (
    DEFAULT_EVENT_PRIORITY,
    EVENT_PRIORITIES,
    STOPPAGE_EVENTS,
    PromptBuilder,
)
from ssl_auto_streamer.commentary.speech_scheduler import (
    BARGE_IN_PRIORITY,
    SETPLAY_CHAIN,
    SpeechRequest,
    SpeechScheduler,
)
from ssl_auto_streamer.data import get_team_reading_from_data
from ssl_auto_streamer.event_detector import PASS_CLAIM_KEY, DetectedEvent
from ssl_auto_streamer.statler import WorldModelWriter

logger = logging.getLogger(__name__)

# 同一 referee パケット由来であることを示す内部メタデータキー。
# Gemini へ送る文面には載せない。
REFEREE_PACKET_SEQ_KEY = "_referee_packet_seq"

DEFAULT_COOLDOWN = 1.0
EVENT_COOLDOWNS = {
    "SHOT": 2.0,
    "FAST_SHOT": 2.0,
    "POSSIBLE_GOAL": 5.0,
    "GOAL": 5.0,
    "BALL_OUT": 3.0,
    "SET_PLAY": 5.0,
    "PASS": 2.0,
    # 蹴った瞬間に出るので、PASS より短くしないと連続したパスの
    # 2本目以降が落ちる。落とすと「遅れて確定PASSだけ喋る」元の姿に戻る。
    "PASS_START": 1.5,
    "HALT": 3.0,
    "STOP": 3.0,
    "INPLAY_START": 2.0,
    "TIMEOUT": 10.0,
    "HALF_TIME": 10.0,
    "GAME_END": 10.0,
    "FOUL": 5.0,
    "COLLISION": 4.0,
    "INVALID_GOAL": 5.0,
    "KICKOFF": 5.0,
    "PENALTY": 5.0,
    "FREE_KICK": 3.0,
    "BALL_PLACEMENT": 5.0,
    "BALL_PLACEMENT_SUCCEEDED": 3.0,
    "BALL_PLACEMENT_FAILED": 5.0,
    "PENALTY_KICK_FAILED": 5.0,
    "NO_PROGRESS": 8.0,
    "BOT_SUBSTITUTION": 5.0,
    "CHALLENGE_FLAG": 5.0,
    "EMERGENCY_STOP": 10.0,
    "PREPARED": 3.0,
}


class Commentator:
    def __init__(
        self,
        writer: WorldModelWriter,
        scheduler: SpeechScheduler,
        prompts: PromptBuilder,
        quiet_since: Callable[[], float],
        team_profiles: Optional[Dict[str, Any]] = None,
        silence_threshold: float = 3.0,
    ):
        """quiet_since は、最後の発話が鳴り終わる（終わった）時刻を返す。"""
        self._writer = writer
        self._scheduler = scheduler
        self._prompts = prompts
        self._quiet_since = quiet_since
        self._team_profiles = team_profiles or {}
        self.silence_threshold = silence_threshold
        self.reset()

    def reset(self) -> None:
        self._last_event_at = time.time()
        self._last_request_at: Dict[str, float] = {}
        # 今の沈黙をもう解説で埋めたか。次の事象を実況するまで、繰り返さない。
        self._silence_filled = False

    # ------------------------------------------------------------------ 事象

    def describe(self, event: DetectedEvent) -> Dict[str, Any]:
        """検出した事象を、記録とモデルに渡すためのデータにする。"""
        data: Dict[str, Any] = {
            "position": {"x": event.position[0], "y": event.position[1]},
            "ball_speed": event.ball_speed,
            "confidence": event.confidence,
        }
        if event.primary_robot:
            data["primary_robot"] = event.primary_robot
        if event.secondary_robot:
            data["secondary_robot"] = event.secondary_robot

        metadata = dict(event.metadata or {})
        # スケジューラ用の内部キーは外に出さない
        metadata.pop(REFEREE_PACKET_SEQ_KEY, None)
        metadata.pop(PASS_CLAIM_KEY, None)
        names = dict(zip(("blue", "yellow"), self._writer.get_team_names()))
        for key, name_key in (("by_team", "by_team_name"), ("team", "team_name")):
            if metadata.get(key) in names:
                metadata[name_key] = get_team_reading_from_data(
                    names[metadata[key]], self._team_profiles
                )
        if metadata:
            data["metadata"] = metadata

        if isinstance(event.primary_robot, dict):
            team = event.primary_robot.get("team")
        else:
            team = metadata.get("by_team") or metadata.get("team")
        data["relative_location"] = self._writer.get_relative_location_desc(
            event.position[0], event.position[1], team=team
        )
        return data

    def request_for(
        self, event: DetectedEvent, data: Dict[str, Any]
    ) -> Optional[SpeechRequest]:
        """事象を実況する発話要求。実況しないなら None。"""
        now = time.time()
        self._last_event_at = now
        event_type = event.event_type
        metadata = event.metadata or {}
        if metadata.get("log_only"):
            return None

        # 蹴った時点で読みを喋り終えたパスは、通っても二重に実況しない。
        # クールダウンを消費させないよう、スケジューラへ渡す前に落とす。
        pass_claim = metadata.get(PASS_CLAIM_KEY)
        if event_type == "PASS" and self._scheduler.has_narrated_pass(pass_claim):
            logger.info("Skipping PASS (already narrated at kick)")
            return None

        # ゴール審議中の停止は審議の一部なので、改めて実況しない
        if self._writer.is_goal_under_review() and event_type in ("STOP", "HALT"):
            logger.info("Skipping %s (goal is currently under review)", event_type)
            return None

        # 直前の実況に続く定型遷移は、クールダウンで落とさない。
        # 落とすと、まとめて語る連鎖の途中が欠ける。
        last = self._scheduler.last_chain_event_type
        continues_chain = bool(last) and event_type in SETPLAY_CHAIN.get(last, set())
        if not continues_chain:
            cooldown = EVENT_COOLDOWNS.get(event_type, DEFAULT_COOLDOWN)
            if now - self._last_request_at.get(event_type, 0.0) < cooldown:
                logger.info("Skipping %s (cooldown)", event_type)
                return None

        self._silence_filled = False
        priority = EVENT_PRIORITIES.get(event_type, DEFAULT_EVENT_PRIORITY)
        if priority < 1:
            return None

        self._last_request_at[event_type] = now
        return SpeechRequest(
            event_type=event_type,
            priority=priority,
            message=self._prompts.event(
                event_type,
                data,
                explain_stoppage=event_type in STOPPAGE_EVENTS and not continues_chain,
            ),
            packet_seq=metadata.get(REFEREE_PACKET_SEQ_KEY),
            next_command=metadata.get("next_command"),
            team=metadata.get("team"),
            pass_claim=pass_claim,
        )

    # -------------------------------------------------------- 事象以外の発話

    async def greet(self) -> None:
        message = self._prompts.greeting()
        if message:
            await self._scheduler.submit(SpeechRequest("GREETING", 1, message))

    async def fill_silence(self) -> bool:
        """沈黙が続いていれば解説を始める。始めたら True。"""
        if self._silence_filled or self._scheduler.has_pending():
            return False
        # プレースメント中など、数秒以内に次のコマンドが来ると分かっている間は
        # 長い解説を始めない。始めても必ず途中で切られる。
        if self._writer.is_transition_imminent():
            return False
        # 沈黙は「最後に事象が来てから」ではなく「実際に音が止まってから」測る
        silence = time.time() - max(self._last_event_at, self._quiet_since())
        if silence <= self.silence_threshold:
            return False
        request = SpeechRequest("ANALYSIS", 1, self._prompts.analysis())
        if not await self._scheduler.offer(request):
            return False
        self._silence_filled = True
        return True

    async def operator_text(self, text: str) -> None:
        """運営のテキスト入力。発話中でも割り込む。"""
        await self._scheduler.submit(
            SpeechRequest("OPERATOR", BARGE_IN_PRIORITY, self._prompts.operator(text))
        )
