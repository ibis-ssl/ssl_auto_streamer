# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""発話スケジューラ - Gemini に「いつ喋らせるか」を制御する。

## 背景

Gemini Live API は、生成中に client_content(turn_complete=True) や realtime_input を
受け取ると、その場で生成中のターンをキャンセルする。モデル側に「今の文を言い終えてから
次に移る」という選択肢はない。そのため、イベントを検知するたびに素直に送信していると、
SSL の定型セットプレー連鎖
    FOUL -> STOP -> BALL_PLACEMENT -> BALL_PLACEMENT_SUCCEEDED -> FREE_KICK
のそれぞれが前の実況を殺してしまう。

## 方針

client_content(turn_complete=False) は生成を起こさず、中断も発生させない。
これを使って役割を2つに分ける:

* **文脈の投入** … イベント発生と同時に送る。中断しないので鮮度が落ちない。
* **発話の要求** … 連鎖が閉じ、かつ再生が終わってから1回だけ送る。

結果として、ひと続きのセットプレーは「1本のまとまった実況」になる。
得点など本当に割り込むべき事象（BARGE_IN_PRIORITY 以上）だけが、この規律を破る。
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Set

logger = logging.getLogger(__name__)

# この優先度以上のイベントは、発話中でも即座に割り込んでよい。
BARGE_IN_PRIORITY = 3

# ある実況の直後に続きうるイベント。実ログの遷移統計から作成。
# ここに載っている組み合わせは「ひと続きの流れ」として1本にまとめる。
SETPLAY_CHAIN: Dict[str, Set[str]] = {
    "FOUL": {"STOP", "YELLOW_CARD", "RED_CARD", "FREE_KICK", "BALL_PLACEMENT", "PENALTY"},
    "STOP": {"BALL_PLACEMENT", "FREE_KICK", "KICKOFF", "HALT", "BOT_SUBSTITUTION"},
    "BALL_PLACEMENT": {"BALL_PLACEMENT_SUCCEEDED", "BALL_PLACEMENT_FAILED", "FREE_KICK", "STOP"},
    "BALL_PLACEMENT_SUCCEEDED": {"FREE_KICK", "KICKOFF", "INPLAY_START"},
    "BALL_PLACEMENT_FAILED": {"BALL_PLACEMENT", "STOP", "FREE_KICK"},
    "YELLOW_CARD": {"FREE_KICK", "BALL_PLACEMENT", "STOP"},
    "RED_CARD": {"FREE_KICK", "BALL_PLACEMENT", "STOP"},
    "HALT": {"STOP", "BOT_SUBSTITUTION", "TIMEOUT"},
    "KICKOFF": {"INPLAY_START"},
    "FREE_KICK": {"INPLAY_START"},
}

# 一過性のイベント。待たされて鮮度が落ちたら、遅れて喋るより黙るほうがよい。
TRANSIENT_EVENTS: Set[str] = {
    "PASS", "SHOT", "FAST_SHOT", "COLLISION", "INTERCEPTION", "SAVE",
}

# 状態を表すイベント。状態は今も続いているので、遅れて触れても嘘にならない。
STATE_EVENTS: Set[str] = {
    "STOP", "HALT", "BALL_PLACEMENT", "BALL_PLACEMENT_SUCCEEDED", "BALL_PLACEMENT_FAILED",
    "FREE_KICK", "KICKOFF", "PENALTY", "TIMEOUT", "YELLOW_CARD", "RED_CARD",
    "FOUL", "INPLAY_START", "BOT_SUBSTITUTION", "NO_PROGRESS", "HALF_TIME", "GAME_END",
    "GOAL", "POSSIBLE_GOAL", "INVALID_GOAL", "EMERGENCY_STOP",
}

# 一過性イベントをこの秒数以上待たせたら、実況せずに捨てる。
DEFAULT_TRANSIENT_TTL = 3.0

# next_command で先に触れたステップを、この秒数だけ二重実況から守る。
PRE_NARRATED_TTL = 10.0

# 送信待ちの連鎖をこれ以上ため込まない。溜まるほど実況が実況から遅れていく。
MAX_QUEUED_CHAINS = 3

_CHAIN_INSTRUCTION = (
    "直前までに渡した一連のセットプレーの流れを、最終的な状況を主にして2〜3文でまとめて"
    "伝えてください。各段階を逐一読み上げず、「なぜ止まり、どう再開するか」が分かるように"
    "1つの流れとして話すこと。"
)


@dataclass
class SpeechRequest:
    """スケジューラに投入される1件の実況要求。"""

    event_type: str
    priority: int
    payload: Dict[str, Any]
    trigger: str = "reflex"
    created_at: float = field(default_factory=time.time)
    # 同一 referee パケット由来のイベントをまとめるための識別子。
    packet_seq: Optional[int] = None
    # Referee の next_command。次に何が来るか分かっている場合のみ入る。
    next_command: Optional[str] = None

    @property
    def is_transient(self) -> bool:
        return self.event_type in TRANSIENT_EVENTS and self.event_type not in STATE_EVENTS


@dataclass
class _Chain:
    """まとめて1本の実況にする、連続したイベント群。"""

    steps: List[SpeechRequest] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    hold_until: float = 0.0

    @property
    def last_type(self) -> str:
        return self.steps[-1].event_type if self.steps else ""

    @property
    def max_priority(self) -> int:
        return max((s.priority for s in self.steps), default=0)


class SpeechScheduler:
    """イベントの投入と Gemini への発話要求を切り離す。

    依存は全て呼び出し可能オブジェクトとして注入するので、アプリ本体なしでテストできる。
    """

    def __init__(
        self,
        *,
        send_context: Callable[[str], Awaitable[None]],
        send_turn: Callable[[str, int], Awaitable[None]],
        is_speaking: Callable[[], bool],
        clear_audio: Optional[Callable[[], None]] = None,
        on_dropped: Optional[Callable[[str, float, str], None]] = None,
        on_chain_merged: Optional[Callable[[List[str], float], None]] = None,
        hold_window: float = 2.0,
        max_chain_hold: float = 4.0,
        transient_ttl: float = DEFAULT_TRANSIENT_TTL,
        tick_interval: float = 0.1,
    ) -> None:
        self._send_context = send_context
        self._send_turn = send_turn
        self._is_speaking = is_speaking
        self._clear_audio = clear_audio
        self._on_dropped = on_dropped
        self._on_chain_merged = on_chain_merged

        self._hold_window = hold_window
        self._max_chain_hold = max_chain_hold
        self._transient_ttl = transient_ttl
        self._tick_interval = tick_interval

        self._chain: Optional[_Chain] = None
        self._queue: List[_Chain] = []
        self._pre_narrated: Dict[str, float] = {}
        self._lock = asyncio.Lock()
        self._task: Optional[asyncio.Task] = None
        self._running = False

    # ------------------------------------------------------------------ 状態

    def has_pending(self) -> bool:
        """まだ発話させていない要求を抱えているか。"""
        return bool(self._queue) or (
            self._chain is not None and bool(self._chain.steps)
        )

    @property
    def pending_count(self) -> int:
        queued = sum(len(c.steps) for c in self._queue)
        return queued + (len(self._chain.steps) if self._chain else 0)

    @property
    def last_chain_event_type(self) -> Optional[str]:
        """開いている連鎖の最後のイベント種別。無ければ None。"""
        if self._chain is None or not self._chain.steps:
            return None
        return self._chain.last_type

    def update_config(
        self,
        *,
        hold_window: Optional[float] = None,
        max_chain_hold: Optional[float] = None,
    ) -> None:
        if hold_window is not None:
            self._hold_window = hold_window
        if max_chain_hold is not None:
            self._max_chain_hold = max_chain_hold

    # ------------------------------------------------------------ ライフサイクル

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._running = True
            self._task = asyncio.create_task(self._run())
            logger.info("SpeechScheduler started")

    async def stop(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        async with self._lock:
            self._chain = None
            self._queue.clear()
        logger.info("SpeechScheduler stopped")

    # -------------------------------------------------------------------- 投入

    async def submit(self, request: SpeechRequest) -> None:
        """イベントを投入する。送信タイミングはスケジューラが決める。"""
        if self._is_pre_narrated(request.event_type):
            logger.info(
                "Skipping %s (already covered by an earlier next_command mention)",
                request.event_type,
            )
            self._report_dropped(request, "pre_narrated")
            return

        async with self._lock:
            # 文脈は常に即座に届ける。turn_complete=False なので中断は起きない。
            await self._push_context(request)

            if request.priority >= BARGE_IN_PRIORITY:
                await self._barge_in(request)
                return

            if self._chain and not self._continues_chain(request):
                # 別の話題が始まった。溜まっていた連鎖はここで閉じるが、
                # 送信はしない。発話中に送れば、その発話を切ってしまう。
                self._close_chain()

            if self._chain is None:
                self._chain = _Chain(steps=[request])
            else:
                self._chain.steps.append(request)

            self._arm_hold_window(request)

    # ------------------------------------------------------------ 内部ヘルパ

    def _is_pre_narrated(self, event_type: str) -> bool:
        deadline = self._pre_narrated.get(event_type)
        if deadline is None:
            return False
        if time.time() > deadline:
            del self._pre_narrated[event_type]
            return False
        del self._pre_narrated[event_type]
        return True

    def _continues_chain(self, request: SpeechRequest) -> bool:
        """この要求が、開いている連鎖の続きと言えるか。"""
        chain = self._chain
        if chain is None or not chain.steps:
            return False
        # 同じ referee パケットから出たイベントは、常にひと続きとして扱う。
        last = chain.steps[-1]
        if (
            request.packet_seq is not None
            and request.packet_seq == last.packet_seq
        ):
            return True
        return request.event_type in SETPLAY_CHAIN.get(chain.last_type, set())

    def _expects_successor(self, request: SpeechRequest) -> bool:
        """このイベントの後に続きが来ると見込めるか。

        見込めないなら待つ意味がないので、ホールド窓を開かずに即座に発話させる。
        """
        if request.next_command:
            return True
        return bool(SETPLAY_CHAIN.get(request.event_type))

    def _arm_hold_window(self, request: SpeechRequest) -> None:
        chain = self._chain
        if chain is None:
            return
        if not self._expects_successor(request):
            # 連鎖の終端。後続を待たずに発話させる。
            chain.hold_until = 0.0
            return
        chain.hold_until = min(
            time.time() + self._hold_window,
            chain.started_at + self._max_chain_hold,
        )

    async def _push_context(self, request: SpeechRequest) -> None:
        payload = dict(request.payload)
        payload["delivery"] = "context"
        try:
            await self._send_context(json.dumps(payload, ensure_ascii=False))
        except Exception:
            logger.exception("Failed to push context for %s", request.event_type)

    def _report_dropped(self, request: SpeechRequest, reason: str) -> None:
        if self._on_dropped:
            try:
                self._on_dropped(
                    request.event_type, time.time() - request.created_at, reason
                )
            except Exception:
                logger.exception("dropped callback failed")

    # ------------------------------------------------------------ 送出ロジック

    async def _barge_in(self, request: SpeechRequest) -> None:
        """得点などの重要事象。進行中の発話を意図的に断ち切る。"""
        steps = list(self._chain.steps) if self._chain else []
        for queued in self._queue:
            steps.extend(queued.steps)
        self._chain = None
        self._queue.clear()
        if self._clear_audio:
            try:
                self._clear_audio()
            except Exception:
                logger.exception("clear_audio failed during barge-in")
        logger.info(
            "Barge-in by %s (priority=%d, discarding %d queued step(s))",
            request.event_type,
            request.priority,
            len(steps),
        )
        for step in steps:
            self._report_dropped(step, "superseded_by_barge_in")
        await self._emit([request], request.priority, merged=False)

    def _close_chain(self) -> None:
        """開いている連鎖を閉じて送信待ちの列に移す。呼び出し側がロックを持つこと。"""
        chain = self._chain
        self._chain = None
        if chain is None or not chain.steps:
            return
        self._queue.append(chain)
        # 列が伸びすぎたら、遅れて喋っても意味のない古い一過性の塊から捨てる。
        while len(self._queue) > MAX_QUEUED_CHAINS:
            dropped = self._queue.pop(0)
            for step in dropped.steps:
                self._report_dropped(step, "queue_overflow")
            logger.info(
                "Dropping oldest queued chain (%s) — backlog exceeded %d",
                " -> ".join(s.event_type for s in dropped.steps),
                MAX_QUEUED_CHAINS,
            )

    async def _flush(self, reason: str) -> None:
        """送信待ちの先頭を1本の発話要求にして送る。呼び出し側がロックを持つこと。

        送信待ちが溜まっているときは、開いている連鎖もここでホールド窓を待たずに閉じる。
        列の最後尾に回るだけで即送信はされないため、実際には順番が来るまでに後続が
        出揃うことが多い。意図的な挙動であってバグではない。
        """
        if self._chain is not None:
            self._close_chain()
        if not self._queue:
            return
        chain = self._queue.pop(0)

        now = time.time()
        fresh: List[SpeechRequest] = []
        for step in chain.steps:
            age = now - step.created_at
            if step.is_transient and age > self._transient_ttl:
                logger.info(
                    "Dropping stale %s (%.1fs old, would be narrated too late)",
                    step.event_type,
                    age,
                )
                self._report_dropped(step, "stale")
                continue
            fresh.append(step)

        if not fresh:
            return

        merged = len(fresh) > 1
        if merged and self._on_chain_merged:
            try:
                self._on_chain_merged(
                    [s.event_type for s in fresh], now - chain.started_at
                )
            except Exception:
                logger.exception("chain_merged callback failed")

        logger.info(
            "Flushing %d step(s) as %s turn (reason=%s): %s",
            len(fresh),
            "merged" if merged else "single",
            reason,
            " -> ".join(s.event_type for s in fresh),
        )
        await self._emit(fresh, chain.max_priority, merged=merged)

    async def _emit(
        self, steps: Sequence[SpeechRequest], priority: int, merged: bool
    ) -> None:
        final = steps[-1]
        self._remember_pre_narration(final)

        if merged:
            payload: Dict[str, Any] = {
                "mode": "reflex_chain",
                "steps": [s.event_type for s in steps],
                "final": final.payload.get("event", final.payload),
                "instruction": _CHAIN_INSTRUCTION,
            }
        else:
            payload = dict(final.payload)

        if final.next_command:
            payload["next_command"] = final.next_command

        try:
            await self._send_turn(json.dumps(payload, ensure_ascii=False), priority)
        except Exception:
            logger.exception("Failed to send turn for %s", final.event_type)

    def _remember_pre_narration(self, request: SpeechRequest) -> None:
        """next_command に触れた場合、その事象が実際に来ても二重に喋らないようにする。"""
        if not request.next_command:
            return
        mapped = _NEXT_COMMAND_TO_EVENT.get(request.next_command)
        if mapped:
            self._pre_narrated[mapped] = time.time() + PRE_NARRATED_TTL

    # -------------------------------------------------------------- 背景ループ

    async def _run(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self._tick_interval)
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("SpeechScheduler tick failed")

    async def _tick(self) -> None:
        if self._chain is None and not self._queue:
            return
        # 再生が続いている間は、後続を吸収しながら待つ。ここが中断を消す肝。
        if self._is_speaking():
            return
        async with self._lock:
            if self._is_speaking():
                return
            if self._queue:
                # 先に閉じた分から順に片付ける
                await self._flush(reason="queued")
                return
            chain = self._chain
            if chain is None:
                return
            if time.time() < chain.hold_until:
                return
            await self._flush(reason="hold_window_elapsed")


# Referee の next_command 名から、対応する実況イベント種別への対応表。
_NEXT_COMMAND_TO_EVENT: Dict[str, str] = {
    "DIRECT_FREE_BLUE": "FREE_KICK",
    "DIRECT_FREE_YELLOW": "FREE_KICK",
    "INDIRECT_FREE_BLUE": "FREE_KICK",
    "INDIRECT_FREE_YELLOW": "FREE_KICK",
    "PREPARE_KICKOFF_BLUE": "KICKOFF",
    "PREPARE_KICKOFF_YELLOW": "KICKOFF",
    "PREPARE_PENALTY_BLUE": "PENALTY",
    "PREPARE_PENALTY_YELLOW": "PENALTY",
    "BALL_PLACEMENT_BLUE": "BALL_PLACEMENT",
    "BALL_PLACEMENT_YELLOW": "BALL_PLACEMENT",
    "TIMEOUT_BLUE": "TIMEOUT",
    "TIMEOUT_YELLOW": "TIMEOUT",
    "STOP": "STOP",
    "HALT": "HALT",
}
