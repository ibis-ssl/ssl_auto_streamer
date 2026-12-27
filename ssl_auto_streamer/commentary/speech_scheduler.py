# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""発話スケジューラ - Gemini に「いつ喋らせるか」を制御する。

## 背景

Live Interactions API は、発話中に input(mode="immediate") を受け取ると、その場で
ターンを打ち切る。mode="queue" なら言い終わるまで待つが、溜まった要求を後から
まとめたり捨てたりできず、実況が試合から遅れていく。そのため、イベントを検知する
たびに素直に送信していると、SSL の定型セットプレー連鎖
    FOUL -> STOP -> BALL_PLACEMENT -> BALL_PLACEMENT_SUCCEEDED -> FREE_KICK
のそれぞれが前の実況を殺してしまう。

## 方針

input(mode="silent") は生成を起こさず、中断も発生させない。
これを使って役割を2つに分ける:

* **文脈の投入** … イベント発生と同時に送る。中断しないので鮮度が落ちない。
* **発話の要求** … 連鎖が閉じ、かつ再生が終わってから1回だけ送る。

結果として、ひと続きのセットプレーは「1本のまとまった実況」になる。
得点など本当に割り込むべき事象（BARGE_IN_PRIORITY 以上）だけが、この規律を破る。

イベント以外の発話（開始挨拶、沈黙時の解説、運営の手動入力）も、すべてここを通る。
別の経路から送ると、互いの発話を切り合うことになる。

## 待つことの代償と、その打ち切り

「喋り終わるまで待つ」は、待たされた分だけ実況を試合から遅らせる。発話が長引く間に
イベントが積み上がると、ようやく喋り始めた頃には試合はもう先へ進んでいる。

そこで、待ち行列が育ち、かつ先頭の要求が古くなったときだけ規律を破る。今の発話を
断ち切り、溜まった経緯は語らずに最新の状況から実況を立て直す（_catch_up）。
経緯そのものは発生時に context として投入済みなので、捨てるのは「読み上げる順番」
だけであって、モデルの理解ではない。
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Set, Tuple

from ssl_auto_streamer.commentary import prompts
from ssl_auto_streamer.commentary.turn import Turn, TurnOutcome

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
    "PASS", "PASS_START", "SHOT", "FAST_SHOT", "COLLISION", "INTERCEPTION", "SAVE",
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

# 種別ごとの鮮度。既定より短くしたいものだけ書く。
# PASS_START は「この先こうなりそう」という予測なので、時間が経つと
# 遅れるだけでなく嘘になる（もう結果が出ている）。実ログではパスが通るまで
# 0.15〜1.5秒だったので、それを超えて待たせるくらいなら黙らせる。
EVENT_TTL_OVERRIDES: Dict[str, float] = {
    "PASS_START": 1.5,
}

# next_command で先に触れたステップを、この秒数だけ二重実況から守る。
PRE_NARRATED_TTL = 10.0

# 送信待ちの連鎖をこれ以上ため込まない。溜まるほど実況が実況から遅れていく。
MAX_QUEUED_CHAINS = 3

# 待たせている要求の最古がこの秒数を超え、かつ件数が DEFAULT_BACKLOG_EVENTS 以上に
# なったら、発話を断ち切って最新の状況から立て直す。片方だけでは破らない
# （1件だけ遅れているなら待てばよいし、新しい要求が数件あるだけなら遅れていない）。
DEFAULT_BACKLOG_DELAY = 6.0
DEFAULT_BACKLOG_EVENTS = 3

# 立て直しの最小間隔。連発すると、立て直した実況まで自分で切ることになる。
DEFAULT_CATCHUP_COOLDOWN = 8.0


@dataclass
class SpeechRequest:
    """スケジューラに投入される1件の実況要求。"""

    event_type: str
    priority: int
    # モデルに渡す文面。prompts の形式で、delivery は送るときに付ける。
    message: Dict[str, Any]
    created_at: float = field(default_factory=time.time)
    # 同一 referee パケット由来のイベントをまとめるための識別子。
    packet_seq: Optional[int] = None
    # Referee の next_command。次に何が来るか分かっている場合のみ入る。
    next_command: Optional[str] = None
    # 予告との照合に使うチーム（"blue" / "yellow"）。チームに紐づかない事象は None。
    team: Optional[str] = None
    # PASS_START と、その読み通りに通った PASS を対応づける識別子。
    pass_claim: Optional[int] = None

    @property
    def kind(self) -> str:
        return self.message.get("kind", "event")

    @property
    def is_transient(self) -> bool:
        return self.event_type in TRANSIENT_EVENTS and self.event_type not in STATE_EVENTS

    def ttl(self, default_ttl: float) -> float:
        """この要求の鮮度。種別ごとの上書きがあればそちらを使う。"""
        return min(default_ttl, EVENT_TTL_OVERRIDES.get(self.event_type, default_ttl))

    def is_stale(self, now: float, default_ttl: float) -> bool:
        return self.is_transient and now - self.created_at > self.ttl(default_ttl)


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
        send_context: Callable[[str], Awaitable[Any]],
        speak: Callable[[Turn], Awaitable[None]],
        is_speaking: Callable[[], bool],
        can_interrupt: Optional[Callable[[], bool]] = None,
        on_dropped: Optional[Callable[[str, float, str], None]] = None,
        on_chain_merged: Optional[Callable[[List[str], float], None]] = None,
        on_catchup: Optional[Callable[[List[str], float], None]] = None,
        hold_window: float = 2.0,
        max_chain_hold: float = 4.0,
        transient_ttl: float = DEFAULT_TRANSIENT_TTL,
        backlog_delay: float = DEFAULT_BACKLOG_DELAY,
        backlog_events: int = DEFAULT_BACKLOG_EVENTS,
        catchup_cooldown: float = DEFAULT_CATCHUP_COOLDOWN,
        tick_interval: float = 0.1,
    ) -> None:
        self._send_context = send_context
        self._speak = speak
        self._is_speaking = is_speaking
        # 断ち切る価値があるか（＝実際に音が出ているか）。要求しただけでまだ1バイトも
        # 返っていないターンを切っても、何も喋っていない発話を潰して要求し直すだけ。
        self._can_interrupt = can_interrupt or (lambda: True)
        self._on_dropped = on_dropped
        self._on_chain_merged = on_chain_merged
        self._on_catchup = on_catchup

        self._hold_window = hold_window
        self._max_chain_hold = max_chain_hold
        self._transient_ttl = transient_ttl
        self._backlog_delay = backlog_delay
        self._backlog_events = max(1, backlog_events)
        self._catchup_cooldown = catchup_cooldown
        self._tick_interval = tick_interval
        self._last_catchup_at = 0.0
        # 溢れて捨てた分の「待たせ始めた時刻」。滞留の深さを測るために残す。
        self._evicted_since = 0.0

        self._chain: Optional[_Chain] = None
        self._queue: List[_Chain] = []
        # (イベント種別, チーム) -> 二重実況から守る期限
        self._pre_narrated: Dict[Tuple[str, Optional[str]], float] = {}
        # 最後に発話を要求した PASS_START の識別子
        self._narrated_pass_claim: Optional[int] = None
        # 上の2つを語っているターン。最後まで語れなかったら、伝えていない扱いに戻す。
        self._telling_turn_id: Optional[str] = None
        # 運営がマイクで話している間は、実況を始めない
        self._paused = False
        # halt() のたびに増える。止める前に始まった投入を、次の試合に混ぜないため。
        self._generation = 0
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

    def has_narrated_pass(self, claim: Optional[int]) -> bool:
        """この読みを持つ PASS_START を、すでに発話させたか。"""
        return claim is not None and claim == self._narrated_pass_claim

    def update_config(
        self,
        *,
        hold_window: Optional[float] = None,
        max_chain_hold: Optional[float] = None,
        backlog_delay: Optional[float] = None,
        backlog_events: Optional[int] = None,
        catchup_cooldown: Optional[float] = None,
    ) -> None:
        if hold_window is not None:
            self._hold_window = hold_window
        if max_chain_hold is not None:
            self._max_chain_hold = max_chain_hold
        if backlog_delay is not None:
            self._backlog_delay = backlog_delay
        if backlog_events is not None:
            self._backlog_events = max(1, backlog_events)
        if catchup_cooldown is not None:
            self._catchup_cooldown = catchup_cooldown

    # ------------------------------------------------------------ ライフサイクル

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._running = True
            self._task = asyncio.create_task(self._run())
            logger.info("SpeechScheduler started")

    def halt(self) -> None:
        """止めて、送信待ちと実況済みの記憶を捨てる。

        次に start() したときは、最新の状況から始める。
        """
        self._generation += 1
        self._running = False
        self._paused = False
        if self._task is not None:
            self._task.cancel()
            self._task = None
        self._chain = None
        self._queue.clear()
        self._evicted_since = 0.0
        self._forget_narrated()

    async def stop(self) -> None:
        """止めて、実行中の処理が終わるまで待つ。"""
        task = self._task
        self.halt()
        if task is not None:
            await asyncio.wait({task})
        logger.info("SpeechScheduler stopped")

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def on_turn_end(self, turn: Turn) -> None:
        """発話の結果を受け取る。最後まで語れなかった内容は、伝わったことにしない。"""
        if turn.id == self._telling_turn_id and turn.outcome is not TurnOutcome.COMPLETED:
            self._forget_narrated()

    # -------------------------------------------------------------------- 投入

    async def submit(self, request: SpeechRequest) -> None:
        """イベントを投入する。送信タイミングはスケジューラが決める。"""
        generation = self._generation
        async with self._lock:
            if generation != self._generation:
                return
            if request.event_type == "PASS" and request.pass_claim is not None:
                if self.has_narrated_pass(request.pass_claim):
                    self._report_dropped(request, "covered_by_pass_start")
                    return
                # 読みを喋る前に結果が出た。予測は捨てて、結果のほうを伝える。
                self._discard_pending_pass_start(request.pass_claim)

            if request.kind == "event":
                # 文脈は常に即座に届ける。mode=silent なので中断は起きない。
                await self._push_context(request)
                if generation != self._generation:
                    return  # 文脈が届くのを待つ間に、この試合の実況は終わった

            if self._is_pre_narrated(request):
                logger.info(
                    "Skipping %s (already covered by an earlier next_command mention)",
                    request.event_type,
                )
                self._report_dropped(request, "pre_narrated")
                return

            if request.priority >= BARGE_IN_PRIORITY and not self._paused:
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

    async def offer(self, request: SpeechRequest) -> bool:
        """空いていれば今すぐ喋らせる。空いていなければ、待たせずに断る。

        沈黙を埋めるための発話に使う。待たせると、間を埋める意味がなくなる。
        """
        async with self._lock:
            if self._paused or self.has_pending() or self._is_speaking():
                return False
            await self._emit([request], request.priority)
            return True

    # ------------------------------------------------------------ 内部ヘルパ

    def _is_pre_narrated(self, request: SpeechRequest) -> bool:
        deadline = self._pre_narrated.get((request.event_type, request.team))
        # 同じ種別が実際に来た時点で、予告は当たり外れによらず役目を終える。
        for key in [k for k in self._pre_narrated if k[0] == request.event_type]:
            del self._pre_narrated[key]
        return deadline is not None and time.time() <= deadline

    def _discard_pending_pass_start(self, claim: int) -> None:
        """送信待ちの PASS_START を取り除く。呼び出し側がロックを持つこと。"""
        chains = list(self._queue)
        if self._chain is not None:
            chains.append(self._chain)
        for chain in chains:
            for step in [
                s
                for s in chain.steps
                if s.event_type == "PASS_START" and s.pass_claim == claim
            ]:
                chain.steps.remove(step)
                self._report_dropped(step, "superseded_by_pass")
        self._queue = [c for c in self._queue if c.steps]
        if self._chain is not None and not self._chain.steps:
            self._chain = None

    def _forget_narrated(self) -> None:
        """発話を断ち切った。最後まで伝わったとは言えないので、重複扱いをやめる。"""
        self._pre_narrated.clear()
        self._narrated_pass_claim = None
        self._telling_turn_id = None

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
        try:
            await self._send_context(prompts.to_json(prompts.as_context(request.message)))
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
        self._evicted_since = 0.0
        self._forget_narrated()
        logger.info(
            "Barge-in by %s (priority=%d, discarding %d queued step(s))",
            request.event_type,
            request.priority,
            len(steps),
        )
        for step in steps:
            self._report_dropped(step, "superseded_by_barge_in")
        reason = "operator" if request.kind == "operator" else "barge_in_by_priority"
        await self._emit([request], request.priority, interrupts_as=reason)

    def _pending_steps(self) -> List[SpeechRequest]:
        """送信待ちの要求を、発生順に並べて返す。"""
        steps = [s for chain in self._queue for s in chain.steps]
        if self._chain:
            steps.extend(self._chain.steps)
        return steps

    def _backlog_pressure(self) -> Optional[Tuple[float, int]]:
        """待たせすぎているなら (最古の待ち秒数, 件数) を返す。

        鮮度切れで捨てる予定の一過性イベントは数えない。数えてしまうと、
        どうせ喋らないパスの山を理由に、鳴っている実況を切ることになる。
        """
        if self._catchup_cooldown > 0.0:
            since_last = time.time() - self._last_catchup_at
            if self._last_catchup_at > 0.0 and since_last < self._catchup_cooldown:
                return None

        now = time.time()
        live = [
            s for s in self._pending_steps() if not s.is_stale(now, self._transient_ttl)
        ]
        if len(live) < self._backlog_events:
            return None
        oldest = min(s.created_at for s in live)
        if self._evicted_since:
            # 溢れて捨てた分も「待たせている」ことに変わりはない。
            oldest = min(oldest, self._evicted_since)
        waited = now - oldest
        if waited < self._backlog_delay:
            return None
        return waited, len(live)

    async def _catch_up(self, waited: float, pending: int) -> None:
        """待たせすぎた。今の発話を断ち切って、最新の状況から実況をやり直す。

        溜まった分をそのまま順に喋らせても、試合はもう先へ進んでいる。経緯は
        context として投入済みなので、モデルは事情を分かった上で最新を語れる。
        呼び出し側がロックを持つこと。
        """
        steps = self._pending_steps()
        if not steps:
            return
        latest = max(steps, key=lambda s: s.created_at)

        self._chain = None
        self._queue.clear()
        self._evicted_since = 0.0
        self._last_catchup_at = time.time()
        self._forget_narrated()

        skipped = [s.event_type for s in steps if s is not latest]
        for step in steps:
            if step is latest:
                continue
            self._report_dropped(step, "superseded_by_catchup")

        logger.info(
            "Catching up: oldest request waited %.1fs with %d pending step(s); "
            "restarting from %s (skipping %s)",
            waited,
            pending,
            latest.event_type,
            " -> ".join(skipped) or "nothing",
        )
        if self._on_catchup:
            try:
                self._on_catchup([s.event_type for s in steps], waited)
            except Exception:
                logger.exception("catchup callback failed")

        await self._emit(
            [latest], latest.priority, skipped=skipped, interrupts_as="catchup_backlog"
        )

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
            # 捨てた要求の待ち時間は指標としては残す。ここで忘れると、溢れ続けている間
            # ずっと「新しい要求しか無い」ように見えて、立て直しが永久に発動しない。
            oldest_dropped = min(s.created_at for s in dropped.steps)
            if not self._evicted_since or oldest_dropped < self._evicted_since:
                self._evicted_since = oldest_dropped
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
        if not self._queue:
            # 積み残しが無くなった。以降の滞留はこの先のイベントから数え直す。
            self._evicted_since = 0.0

        now = time.time()
        fresh: List[SpeechRequest] = []
        for step in chain.steps:
            age = now - step.created_at
            if step.is_stale(now, self._transient_ttl):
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
        await self._emit(fresh, chain.max_priority)

    async def _emit(
        self,
        steps: Sequence[SpeechRequest],
        priority: int,
        skipped: Optional[List[str]] = None,
        interrupts_as: str = "barge_in_by_priority",
    ) -> None:
        """1本の発話を要求する。skipped があれば立て直し。"""
        final = steps[-1]
        types = [s.event_type for s in steps]
        if skipped is not None:
            message = prompts.as_catchup(final.message, skipped)
        elif len(steps) > 1:
            message = prompts.as_sequence(final.message, types)
        else:
            message = dict(final.message)
        if final.next_command:
            message["next_command"] = final.next_command
        message = {"delivery": "speak", **message}

        turn = Turn(
            kind=message["kind"],
            text=prompts.to_json(message),
            payload=message,
            event_type="+".join(types),
            priority=priority,
            interrupts_as=interrupts_as,
        )
        # 送信に失敗すると on_turn_end が先に届くので、要求の前に覚えておく
        self._telling_turn_id = turn.id
        self._remember_pre_narration(final)
        for step in steps:
            if step.event_type == "PASS_START" and step.pass_claim is not None:
                self._narrated_pass_claim = step.pass_claim

        logger.info("Requesting speech for %s (%s)", turn.event_type, turn.id)
        try:
            await self._speak(turn)
        except Exception:
            logger.exception("Failed to request speech for %s", turn.event_type)
            self._forget_narrated()

    def _remember_pre_narration(self, request: SpeechRequest) -> None:
        """next_command に触れた場合、その事象が実際に来ても二重に喋らないようにする。"""
        if not request.next_command:
            return
        mapped = _NEXT_COMMAND_TO_EVENT.get(request.next_command)
        if mapped:
            team = {"BLUE": "blue", "YELLOW": "yellow"}.get(
                request.next_command.rsplit("_", 1)[-1]
            )
            self._pre_narrated[(mapped, team)] = time.time() + PRE_NARRATED_TTL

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
        if self._paused or (self._chain is None and not self._queue):
            return
        # 再生が続いている間は、後続を吸収しながら待つ。ここが中断を消す肝。
        if self._is_speaking():
            # ただし待たせすぎたら、待つのをやめて最新から立て直す。
            if self._backlog_pressure() is None or not self._can_interrupt():
                return
            async with self._lock:
                pressure = self._backlog_pressure()
                if pressure is None:
                    return
                if not self._is_speaking() or not self._can_interrupt():
                    # ロック待ちの間に喋り終わっていた。通常の送出に任せる。
                    return
                await self._catch_up(*pressure)
            return
        async with self._lock:
            if self._paused or self._is_speaking():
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
