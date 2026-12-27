# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""SpeechScheduler のテスト。

中断を減らす代わりに実況が遅れたり消えたりしていないか、という観点も含める。
"""

import asyncio
import json

from ssl_auto_streamer.commentary.speech_scheduler import (
    BARGE_IN_PRIORITY,
    _CATCHUP_INSTRUCTION,
    DEFAULT_BACKLOG_DELAY,
    DEFAULT_BACKLOG_EVENTS,
    DEFAULT_CATCHUP_COOLDOWN,
    MAX_QUEUED_CHAINS,
    SETPLAY_CHAIN,
    SpeechRequest,
    SpeechScheduler,
)


class Harness:
    """スケジューラの送信先と発話状態を差し替えて観測するための足場。"""

    def __init__(self):
        self.contexts = []
        self.turns = []
        self.dropped = []
        self.merges = []
        self.catchups = []
        self.cleared = 0
        self.clear_reasons = []
        self.speaking = False
        # 音声が鳴り始めているか。断ち切る価値の有無を表す。
        self.interruptible = True

    def build(self, **kwargs) -> SpeechScheduler:
        params = dict(
            send_context=self._send_context,
            send_turn=self._send_turn,
            is_speaking=lambda: self.speaking,
            can_interrupt=lambda: self.interruptible,
            clear_audio=self._clear_audio,
            on_dropped=lambda et, age, reason: self.dropped.append((et, reason)),
            on_chain_merged=lambda steps, hold: self.merges.append(steps),
            on_catchup=lambda steps, waited: self.catchups.append((steps, waited)),
            hold_window=0.2,
            max_chain_hold=0.6,
            transient_ttl=0.3,
            tick_interval=0.02,
            # 滞留の閾値は本番値のまま。ここを縮めると、他のテストが
            # 「待っているだけ」の状態を立て直しと誤判定してしまう。
            backlog_delay=DEFAULT_BACKLOG_DELAY,
            backlog_events=DEFAULT_BACKLOG_EVENTS,
            catchup_cooldown=DEFAULT_CATCHUP_COOLDOWN,
        )
        params.update(kwargs)
        return SpeechScheduler(**params)

    async def _send_context(self, payload: str) -> None:
        self.contexts.append(json.loads(payload))

    async def _send_turn(self, payload: str, priority: int) -> None:
        self.turns.append((json.loads(payload), priority))

    def resume_speaking_after_each_turn(self, scheduler: SpeechScheduler) -> None:
        """1本送るたびに発話中へ戻す。

        本番では送出＝発話開始なので、放っておくと1回の tick 待ちで積み残しが
        まとめて吐き出されてしまい、「1本だけ喋れた」状況を作れない。
        """
        original = scheduler._send_turn

        async def send_and_speak(payload: str, priority: int) -> None:
            await original(payload, priority)
            self.speaking = True

        scheduler._send_turn = send_and_speak

    def _clear_audio(self, reason: str) -> None:
        self.cleared += 1
        self.clear_reasons.append(reason)

    @property
    def turn_kinds(self):
        out = []
        for payload, _ in self.turns:
            if payload.get("mode") == "reflex_chain":
                out.append(tuple(payload["steps"]))
            else:
                out.append(payload.get("event", {}).get("type") or payload.get("mode"))
        return out


def make(event_type: str, priority: int = 1, **kw) -> SpeechRequest:
    return SpeechRequest(
        event_type=event_type,
        priority=priority,
        payload={"mode": "reflex", "event": {"type": event_type}},
        **kw,
    )


async def settle(seconds: float = 0.5) -> None:
    await asyncio.sleep(seconds)


def run(coro_fn):
    """async のテスト本体を同期テストとして実行する（pytest-asyncio を足さずに済ませる）。"""

    def wrapper():
        asyncio.run(coro_fn())

    wrapper.__name__ = coro_fn.__name__
    wrapper.__doc__ = coro_fn.__doc__
    return wrapper


@run
async def test_setplay_chain_merges_into_one_turn():
    """FOUL -> STOP -> BALL_PLACEMENT が1本の実況にまとまること。"""
    h = Harness()
    s = h.build()
    s.start()

    for et in ("FOUL", "STOP", "BALL_PLACEMENT"):
        await s.submit(make(et, priority=2))
        await asyncio.sleep(0.05)

    await settle()
    await s.stop()

    assert len(h.turns) == 1, f"連鎖は1ターンにまとまるべき: {h.turn_kinds}"
    payload, _ = h.turns[0]
    assert payload["mode"] == "reflex_chain"
    assert payload["steps"] == ["FOUL", "STOP", "BALL_PLACEMENT"]
    # 文脈は各ステップ発生と同時に届いている（＝鮮度が落ちない）
    assert len(h.contexts) == 3
    assert h.merges == [["FOUL", "STOP", "BALL_PLACEMENT"]]


@run
async def test_merged_turn_keeps_context():
    """まとめ送信でも context を落とさない。

    実況の文体（INPLAY は単語、停止中は文章）は context.play_phase で切り替わる。
    ここで落とすと、再開直後の1本だけ文体が戻ってしまう。
    """
    h = Harness()
    s = h.build()
    s.start()

    for et, phase in (("KICKOFF", "STOPPED"), ("INPLAY_START", "INPLAY")):
        req = make(et, priority=2)
        req.payload["context"] = {"play_phase": phase}
        await s.submit(req)
        await asyncio.sleep(0.05)

    await settle()
    await s.stop()

    assert len(h.turns) == 1, h.turn_kinds
    payload, _ = h.turns[0]
    assert payload["mode"] == "reflex_chain"
    # 最後のステップ（＝今の状況）の文脈が残ること
    assert payload["context"] == {"play_phase": "INPLAY"}


@run
async def test_no_turn_is_sent_while_speaking():
    """発話中は turn を送らない = 自分で自分を中断しない。"""
    h = Harness()
    s = h.build()
    s.start()
    h.speaking = True

    await s.submit(make("STOP", priority=1))
    await s.submit(make("BALL_PLACEMENT", priority=2))
    await settle()

    assert h.turns == [], "発話中に turn を送ってはいけない"
    assert len(h.contexts) == 2, "文脈は発話中でも届けてよい（中断しないため）"

    h.speaking = False
    await settle()
    await s.stop()

    assert len(h.turns) == 1, "発話が終わったら1本だけ送る"
    assert h.turns[0][0]["steps"] == ["STOP", "BALL_PLACEMENT"]


@run
async def test_high_priority_event_barges_in_while_speaking():
    """得点は発話中でも即座に割り込む。"""
    h = Harness()
    s = h.build()
    s.start()
    h.speaking = True

    await s.submit(make("STOP", priority=1))
    await s.submit(make("GOAL", priority=BARGE_IN_PRIORITY))
    await settle(0.1)
    await s.stop()

    assert h.cleared == 1, "バージイン時は再生中の音声を破棄する"
    assert len(h.turns) == 1
    assert h.turns[0][0]["event"]["type"] == "GOAL"
    assert ("STOP", "superseded_by_barge_in") in h.dropped


@run
async def test_chain_terminal_does_not_wait_for_hold_window():
    """後続が見込めないイベントは、ホールド窓を開かずすぐ喋る。"""
    h = Harness()
    s = h.build(hold_window=5.0, max_chain_hold=10.0)
    s.start()

    await s.submit(make("INPLAY_START", priority=1))
    await asyncio.sleep(0.15)
    await s.stop()

    assert len(h.turns) == 1, "連鎖終端で5秒も待ってはいけない"
    assert "INPLAY_START" not in SETPLAY_CHAIN, "終端イベントは後続表を持たない前提"


@run
async def test_stale_transient_event_is_dropped_not_narrated_late():
    """待たされた一過性イベントは、遅れて喋らずに捨てる。"""
    h = Harness()
    s = h.build(transient_ttl=0.2)
    s.start()
    h.speaking = True

    await s.submit(make("PASS", priority=1))
    await asyncio.sleep(0.5)  # TTL 超過
    h.speaking = False
    await settle()
    await s.stop()

    assert h.turns == [], "鮮度切れのパスを遅れて実況してはいけない"
    assert ("PASS", "stale") in h.dropped


@run
async def test_state_event_survives_long_wait():
    """状態イベントは待たされても消さない（状態は今も続いているため）。"""
    h = Harness()
    s = h.build(transient_ttl=0.2)
    s.start()
    h.speaking = True

    await s.submit(make("STOP", priority=1))
    await asyncio.sleep(0.5)
    h.speaking = False
    await settle()
    await s.stop()

    assert len(h.turns) == 1, "STOP は遅れても実況すべき"
    assert h.dropped == []


@run
async def test_next_command_pre_narration_suppresses_duplicate():
    """next_command で先に触れた事象は、実際に来ても二重実況しない。"""
    h = Harness()
    s = h.build()
    s.start()

    await s.submit(make("BALL_PLACEMENT", priority=2, next_command="DIRECT_FREE_BLUE"))
    await settle()
    assert len(h.turns) == 1

    await s.submit(make("FREE_KICK", priority=2, team="blue"))
    await settle()
    await s.stop()

    assert len(h.turns) == 1, "先読みで触れた FREE_KICK を二重に喋ってはいけない"
    assert ("FREE_KICK", "pre_narrated") in h.dropped


@run
async def test_same_packet_events_merge_even_without_chain_entry():
    """同一 referee パケット由来のイベントは、遷移表になくても1本にする。"""
    h = Harness()
    s = h.build()
    s.start()

    await s.submit(make("FOUL", priority=2, packet_seq=7))
    await s.submit(make("YELLOW_CARD", priority=2, packet_seq=7))
    await settle()
    await s.stop()

    assert len(h.turns) == 1
    assert h.turns[0][0]["steps"] == ["FOUL", "YELLOW_CARD"]


@run
async def test_unrelated_event_flushes_previous_chain():
    """連鎖外のイベントが来たら、溜まっていた分を先に喋る。"""
    h = Harness()
    s = h.build()
    s.start()
    h.speaking = False

    await s.submit(make("STOP", priority=1))
    await s.submit(make("PASS", priority=1))
    await settle()
    await s.stop()

    assert len(h.turns) == 2, f"別話題は別ターンで喋る: {h.turn_kinds}"
    assert h.turn_kinds[0] == "STOP"
    assert h.turn_kinds[1] == "PASS"


@run
async def test_max_chain_hold_caps_waiting():
    """後続が来続けても、上限を超えて溜め込まない。"""
    h = Harness()
    s = h.build(hold_window=0.3, max_chain_hold=0.5)
    s.start()

    await s.submit(make("FOUL", priority=2))
    for _ in range(6):
        await asyncio.sleep(0.15)
        await s.submit(make("STOP", priority=1))
        await asyncio.sleep(0.02)
        await s.submit(make("BALL_PLACEMENT", priority=2))

    await settle()
    await s.stop()

    assert len(h.turns) >= 2, "上限で区切られ、複数ターンに分かれるはず"


@run
async def test_backlog_interrupts_and_restarts_from_latest():
    """待たせすぎたら発話を断ち切り、溜まった分ではなく最新の状況から実況する。"""
    h = Harness()
    s = h.build(backlog_delay=0.3, backlog_events=3)
    s.start()
    h.speaking = True

    for et in ("STOP", "BALL_PLACEMENT", "FREE_KICK"):
        await s.submit(make(et, priority=2))
    await settle(0.5)
    await s.stop()

    assert len(h.turns) == 1, f"立て直しは1本だけ送る: {h.turn_kinds}"
    payload, _ = h.turns[0]
    assert payload.get("catchup") is True
    assert payload["event"]["type"] == "FREE_KICK", "最新の状況から喋り直すこと"
    assert payload["skipped"] == ["STOP", "BALL_PLACEMENT"], (
        "飛ばした事象をモデルに伝えること"
    )
    assert payload["instruction"] == _CATCHUP_INSTRUCTION, (
        "遅れているときは、元の指示（自律解説など）より立て直しを優先すること"
    )
    assert h.clear_reasons == ["catchup_backlog"], "破棄の理由を区別できること"
    assert ("STOP", "superseded_by_catchup") in h.dropped
    assert ("BALL_PLACEMENT", "superseded_by_catchup") in h.dropped
    assert len(h.catchups) == 1
    steps, waited = h.catchups[0]
    assert steps == ["STOP", "BALL_PLACEMENT", "FREE_KICK"]
    assert waited >= 0.3


@run
async def test_backlog_does_not_interrupt_on_age_alone():
    """1〜2件が遅れているだけなら、発話を切らずに待つ。"""
    h = Harness()
    s = h.build(backlog_delay=0.2, backlog_events=3)
    s.start()
    h.speaking = True

    await s.submit(make("STOP", priority=2))
    await s.submit(make("BALL_PLACEMENT", priority=2))
    await settle(0.6)
    await s.stop()

    assert h.turns == [], "件数が閾値未満なら中断しない"
    assert h.cleared == 0


@run
async def test_backlog_does_not_interrupt_on_count_alone():
    """件数が増えても、まだ遅れていないなら発話を切らない。"""
    h = Harness()
    s = h.build(backlog_delay=5.0, backlog_events=2)
    s.start()
    h.speaking = True

    for et in ("STOP", "BALL_PLACEMENT", "FREE_KICK"):
        await s.submit(make(et, priority=2))
    await settle(0.5)
    await s.stop()

    assert h.turns == [], "待ち時間が閾値未満なら中断しない"
    assert h.cleared == 0


@run
async def test_catchup_waits_until_audio_actually_started():
    """まだ音が出ていないターンは切らない。切っても空回りするだけ。"""
    h = Harness()
    s = h.build(backlog_delay=0.2, backlog_events=3)
    s.start()
    h.speaking = True
    h.interruptible = False

    for et in ("STOP", "BALL_PLACEMENT", "FREE_KICK"):
        await s.submit(make(et, priority=2))
    await settle(0.5)

    assert h.turns == [], "応答待ちの間に中断してはいけない"

    # 音声が返ってきた＝切る価値が生まれた
    h.interruptible = True
    await settle(0.2)
    await s.stop()

    assert len(h.turns) == 1, "鳴り始めてから立て直す"
    assert h.turns[0][0].get("catchup") is True


@run
async def test_catchup_cooldown_prevents_back_to_back_interrupts():
    """立て直しの直後にまた切ると、立て直した実況まで自分で潰す。"""
    h = Harness()
    s = h.build(backlog_delay=0.2, backlog_events=2, catchup_cooldown=5.0)
    s.start()
    h.speaking = True

    await s.submit(make("STOP", priority=2))
    await s.submit(make("BALL_PLACEMENT", priority=2))
    await settle(0.4)
    assert len(h.turns) == 1, "1回目は立て直す"

    await s.submit(make("FOUL", priority=2))
    await s.submit(make("FREE_KICK", priority=2))
    await settle(0.5)
    await s.stop()

    assert len(h.turns) == 1, f"冷却中は立て直さない: {h.turn_kinds}"


@run
async def test_stale_transients_alone_do_not_trigger_catchup():
    """どうせ捨てる一過性イベントの山を理由に、鳴っている実況を切らない。"""
    h = Harness()
    s = h.build(backlog_delay=0.2, backlog_events=2, transient_ttl=0.2)
    s.start()
    h.speaking = True

    await s.submit(make("PASS", priority=1))
    await s.submit(make("SHOT", priority=1))
    await s.submit(make("PASS", priority=1))
    await settle(0.6)  # TTL 超過 = 発話されずに捨てられる予定の面々
    await s.stop()

    assert h.turns == [], "鮮度切れ予定のイベントで中断してはいけない"
    assert h.cleared == 0


@run
async def test_overflow_age_survives_a_partial_flush():
    """溢れの記憶は、積み残しを1本吐いたくらいでは消えないこと。

    途中で1本喋れても、捨てた要求の分だけ実況は遅れたままなので、
    立て直しの判断材料としては残っている必要がある。
    """
    h = Harness()
    s = h.build(
        backlog_delay=0.5, backlog_events=2, hold_window=5.0, max_chain_hold=5.0
    )
    h.resume_speaking_after_each_turn(s)
    s.start()
    h.speaking = True

    # 溢れさせる（＝古い要求を捨てた事実を作る）
    for et in ("PASS", "STOP", "PASS", "STOP", "PASS", "STOP", "PASS", "STOP"):
        await s.submit(make(et, priority=2))
        await asyncio.sleep(0.05)
    assert any(r == "queue_overflow" for _, r in h.dropped), "前提: 溢れていること"

    # 積み残しを1本だけ吐かせる。送出で発話中に戻るので、queue は空にならない。
    h.speaking = False
    await asyncio.sleep(0.1)
    assert len(h.turns) == 1, f"前提: 1本だけ喋れていること: {h.turn_kinds}"
    assert s.has_pending(), "前提: 積み残しがまだ残っていること"

    before = len(h.turns)
    await s.submit(make("FREE_KICK", priority=2))
    await settle(0.4)
    await s.stop()

    assert h.catchups, "溢れの分だけ遅れている事実が消えている"
    assert len(h.turns) == before + 1


@run
async def test_drained_backlog_forgets_overflow_age():
    """積み残しを吐き切ったら、溢れの記憶も畳むこと。

    畳まないと、その後の新しいイベント数件だけで「何十秒も待たせている」と
    誤判定し、鳴り始めたばかりの実況を切ってしまう。
    """
    h = Harness()
    s = h.build(
        backlog_delay=0.5, backlog_events=2, hold_window=0.05, max_chain_hold=0.1
    )
    s.start()
    h.speaking = True

    for et in ("PASS", "STOP", "PASS", "STOP", "PASS", "STOP", "PASS", "STOP"):
        await s.submit(make(et, priority=2))
        await asyncio.sleep(0.05)
    assert any(r == "queue_overflow" for _, r in h.dropped), "前提: 溢れていること"

    # 積み残しを全部吐かせる
    h.speaking = False
    await settle(0.6)
    assert not s.has_pending(), "前提: 積み残しが空になっていること"

    # 喋り始めた直後に新しいイベントが2件来ただけ。まだ遅れてはいない。
    h.speaking = True
    await s.submit(make("FOUL", priority=2))
    await s.submit(make("FREE_KICK", priority=2))
    await settle(0.4)
    await s.stop()

    assert h.catchups == [], "溢れの記憶が残り続け、新しい実況を切っている"


@run
async def test_catchup_fires_even_when_backlog_overflows():
    """溢れて古い要求を捨てても、「遅れている」事実は消えないこと。

    捨てた分の待ち時間を忘れると、溢れ続けている間ずっと新しい要求しか
    見えなくなり、立て直しが永久に発動しない。
    """
    h = Harness()
    s = h.build(backlog_delay=0.5, backlog_events=2, hold_window=5.0, max_chain_hold=5.0)
    s.start()
    h.speaking = True

    # 連鎖に属さない話題を交互に投げ、queue を溢れさせる
    topics = ["PASS", "STOP", "PASS", "STOP", "PASS", "STOP", "PASS", "STOP"]
    for et in topics:
        await s.submit(make(et, priority=2))
        await asyncio.sleep(0.1)

    assert ("STOP", "queue_overflow") in h.dropped or (
        "PASS", "queue_overflow"
    ) in h.dropped, f"前提: 溢れが起きていること (MAX={MAX_QUEUED_CHAINS})"

    await settle(0.3)
    await s.stop()

    assert h.catchups, "溢れていても、遅れていれば立て直すこと"


def test_chain_successor_is_exempt_from_event_cooldown():
    """連鎖の後続イベントは種別クールダウンで落とさないこと。

    落とすと、合流プロンプトが欠けた連鎖を語ることになる。
    """
    import asyncio
    import json

    from ssl_auto_streamer.app import CommentaryApp
    from ssl_auto_streamer.event_detector import DetectedEvent

    async def _test():
        app = CommentaryApp({
            "gemini": {"api_key": "dummy"},
            "commentary": {
                "chain_hold_window": 0.1,
                "max_chain_hold": 1.0,
            },
            "web": {"enabled": False},
        })
        app._connected = True
        app._streaming = True

        sent = []

        async def mock_send_reflex(payload, priority):
            sent.append(json.loads(payload))

        app._send_reflex = mock_send_reflex
        app._scheduler.start()

        def fire(event_type):
            app._on_detected_event(
                DetectedEvent(
                    event_type=event_type,
                    position=(0.0, 0.0),
                    ball_speed=0.0,
                    confidence=1.0,
                    metadata={},
                )
            )

        # BALL_PLACEMENT のクールダウンは 5 秒。連鎖の途中で来ても落とさない。
        fire("BALL_PLACEMENT")
        await asyncio.sleep(0.02)
        fire("BALL_PLACEMENT_SUCCEEDED")
        await asyncio.sleep(0.02)
        fire("FREE_KICK")
        await asyncio.sleep(0.5)
        await app._scheduler.stop()

        assert len(sent) == 1
        assert sent[0]["steps"] == [
            "BALL_PLACEMENT",
            "BALL_PLACEMENT_SUCCEEDED",
            "FREE_KICK",
        ], f"連鎖の途中がクールダウンで欠けている: {sent[0]}"

    asyncio.run(_test())


def test_backlog_catchup_interrupts_speech_through_app():
    """アプリ本体を通しても、滞留が溜まれば発話を断ち切って立て直すこと。

    「音が出ているか」の判定と破棄理由の受け渡しは app 側にあるので、
    スケジューラ単体のテストでは配線の誤りを捕まえられない。
    """
    import asyncio
    import json
    import time

    from ssl_auto_streamer.app import CommentaryApp
    from ssl_auto_streamer.event_detector import DetectedEvent

    async def _test():
        app = CommentaryApp({
            "gemini": {"api_key": "dummy"},
            "commentary": {
                # 連鎖の待ちは長く取り、立て直し以外で送出されないようにする
                "chain_hold_window": 5.0,
                "max_chain_hold": 5.0,
                "backlog_delay": 0.3,
                "backlog_events": 2,
                "catchup_cooldown": 5.0,
            },
            "web": {"enabled": False},
        })
        app._connected = True
        app._streaming = True

        sent = []
        interrupts = []

        async def mock_send_reflex(payload, priority):
            sent.append(json.loads(payload))

        app._send_reflex = mock_send_reflex
        app._ai_logger.log_utterance_interrupted = (
            lambda turn_id, discarded, reason="", discarded_ms=None: interrupts.append(reason)
        )
        app._current_turn_id = "turn-under-test"

        # 「要求済みで、音声も鳴り始めている」状態を作る
        app._turn_requested_at = time.time()
        app._audio_since_request = True
        assert app._is_speaking
        assert app._can_interrupt_speech

        app._scheduler.start()

        for event_type in ("STOP", "BALL_PLACEMENT"):
            app._on_detected_event(
                DetectedEvent(
                    event_type=event_type,
                    position=(0.0, 0.0),
                    ball_speed=0.0,
                    confidence=1.0,
                    metadata={},
                )
            )
            await asyncio.sleep(0.02)

        await asyncio.sleep(0.6)
        await app._scheduler.stop()

        assert len(sent) == 1, f"立て直しが1本送られるはず: {sent}"
        assert sent[0].get("catchup") is True
        assert sent[0]["event"]["type"] == "BALL_PLACEMENT", "最新の状況から喋り直す"
        assert interrupts == ["catchup_backlog"], (
            f"中断の理由が立て直しとして記録されていない: {interrupts}"
        )

    asyncio.run(_test())


def test_backlog_catchup_waits_for_audio_to_start_in_app():
    """要求しただけで音が出ていない間は、アプリ側の判定で立て直しを止めること。"""
    import asyncio
    import json
    import time

    from ssl_auto_streamer.app import CommentaryApp
    from ssl_auto_streamer.event_detector import DetectedEvent

    async def _test():
        app = CommentaryApp({
            "gemini": {"api_key": "dummy"},
            "commentary": {
                "chain_hold_window": 5.0,
                "max_chain_hold": 5.0,
                "backlog_delay": 0.3,
                "backlog_events": 2,
                "catchup_cooldown": 5.0,
            },
            "web": {"enabled": False},
        })
        app._connected = True
        app._streaming = True

        sent = []

        async def mock_send_reflex(payload, priority):
            sent.append(json.loads(payload))

        app._send_reflex = mock_send_reflex

        # 要求はしたが、まだ1バイトも返ってきていない
        app._turn_requested_at = time.time()
        app._audio_since_request = False
        assert app._is_speaking
        assert not app._can_interrupt_speech

        app._scheduler.start()
        for event_type in ("STOP", "BALL_PLACEMENT"):
            app._on_detected_event(
                DetectedEvent(
                    event_type=event_type,
                    position=(0.0, 0.0),
                    ball_speed=0.0,
                    confidence=1.0,
                    metadata={},
                )
            )
            await asyncio.sleep(0.02)

        await asyncio.sleep(0.6)
        await app._scheduler.stop()

        assert sent == [], f"何も喋っていないターンを潰してはいけない: {sent}"

    asyncio.run(_test())


def test_tracker_events_do_not_inherit_referee_packet_seq():
    """トラッカー由来のイベントが、直前の審判イベントと誤って束ねられないこと。"""
    import asyncio
    import json

    from ssl_auto_streamer.app import REFEREE_PACKET_SEQ_KEY, CommentaryApp
    from ssl_auto_streamer.event_detector import DetectedEvent

    async def _test():
        app = CommentaryApp({
            "gemini": {"api_key": "dummy"},
            "commentary": {
                "chain_hold_window": 0.05,
                "max_chain_hold": 0.2,
            },
            "web": {"enabled": False},
        })
        app._connected = True
        app._streaming = True

        sent = []

        async def mock_send_reflex(payload, priority):
            sent.append(json.loads(payload))

        app._send_reflex = mock_send_reflex
        app._scheduler.start()

        # 審判由来（連番あり）
        app._on_detected_event(
            DetectedEvent(
                event_type="INPLAY_START",
                position=(0.0, 0.0),
                ball_speed=0.0,
                confidence=1.0,
                metadata={REFEREE_PACKET_SEQ_KEY: 5},
            )
        )
        # トラッカー由来（連番なし）
        app._on_detected_event(
            DetectedEvent(
                event_type="PASS",
                position=(1.0, 0.0),
                ball_speed=2.0,
                confidence=1.0,
                metadata={},
            )
        )
        await asyncio.sleep(0.5)
        await app._scheduler.stop()

        kinds = [
            tuple(p["steps"]) if p.get("mode") == "reflex_chain"
            else p["event"]["type"]
            for p in sent
        ]
        assert ("INPLAY_START", "PASS") not in kinds, (
            f"無関係なプレーが束ねられている: {kinds}"
        )

        # 内部キーが Gemini へのペイロードに漏れていないこと
        assert REFEREE_PACKET_SEQ_KEY not in json.dumps(sent, ensure_ascii=False)

    asyncio.run(_test())


@run
async def test_pass_start_expires_sooner_than_other_transients():
    """パスの読みは古くなると『遅い』ではなく『嘘』になるので、先に捨てる。

    確定 PASS は起きた事実なので既定の鮮度で足りるが、PASS_START は
    「この先こうなりそう」という予測。結果が出た後に喋らせてはいけない。
    """
    h = Harness()
    # 既定 TTL は 3.0 秒。PASS_START だけ EVENT_TTL_OVERRIDES で 1.5 秒に縮む。
    s = h.build(transient_ttl=3.0)
    s.start()
    h.speaking = True

    await s.submit(make("PASS_START", priority=1))
    await asyncio.sleep(1.8)  # PASS_START の TTL 超過、既定 TTL は未超過
    h.speaking = False
    await settle()
    await s.stop()

    assert h.turns == [], "結果の出たパス予測を遅れて実況してはいけない"
    assert ("PASS_START", "stale") in h.dropped


def test_pass_start_ttl_is_shorter_than_the_default():
    from ssl_auto_streamer.commentary.speech_scheduler import (
        DEFAULT_TRANSIENT_TTL,
        EVENT_TTL_OVERRIDES,
    )

    assert EVENT_TTL_OVERRIDES["PASS_START"] < DEFAULT_TRANSIENT_TTL
    assert make("PASS_START").ttl(DEFAULT_TRANSIENT_TTL) < DEFAULT_TRANSIENT_TTL
    assert make("PASS").ttl(DEFAULT_TRANSIENT_TTL) == DEFAULT_TRANSIENT_TTL


@run
async def test_pre_narration_does_not_hide_the_other_team():
    """予告と違うチームで再開したら、それは初耳なので必ず伝える。"""
    h = Harness()
    s = h.build()
    s.start()

    await s.submit(make("BALL_PLACEMENT", priority=2, next_command="DIRECT_FREE_BLUE"))
    await settle()
    await s.submit(make("FREE_KICK", priority=2, team="yellow"))
    await settle()
    await s.stop()

    assert h.turn_kinds == ["BALL_PLACEMENT", "FREE_KICK"]


@run
async def test_interrupted_pre_narration_is_not_treated_as_told():
    """予告を含む発話を断ち切ったら、その予告は伝わったことにしない。"""
    h = Harness()
    s = h.build()
    s.start()

    await s.submit(make("BALL_PLACEMENT", priority=2, next_command="DIRECT_FREE_BLUE"))
    await settle()
    await s.submit(make("GOAL", priority=BARGE_IN_PRIORITY))
    await s.submit(make("FREE_KICK", priority=2, team="blue"))
    await settle()
    await s.stop()

    assert h.turn_kinds == ["BALL_PLACEMENT", "GOAL", "FREE_KICK"]


@run
async def test_confirmed_pass_is_dropped_only_after_its_read_was_narrated():
    h = Harness()
    s = h.build()
    s.start()

    await s.submit(make("PASS_START", pass_claim=1))
    await settle(0.1)
    await s.submit(make("PASS", pass_claim=1))
    # 2本目は PASS_START がクールダウンで届かなかった場合
    await s.submit(make("PASS", pass_claim=2))
    await settle(0.1)
    await s.stop()

    assert h.turn_kinds == ["PASS_START", "PASS"]
    assert h.dropped == [("PASS", "covered_by_pass_start")]


@run
async def test_confirmed_pass_replaces_a_read_still_waiting():
    """読みを喋る前に結果が出たら、予測ではなく結果を1回だけ伝える。"""
    h = Harness()
    s = h.build()
    s.start()
    h.speaking = True

    await s.submit(make("PASS_START", pass_claim=1))
    await s.submit(make("PASS", pass_claim=1))
    h.speaking = False
    await settle(0.1)
    await s.stop()

    assert h.turn_kinds == ["PASS"]
    assert ("PASS_START", "superseded_by_pass") in h.dropped


@run
async def test_zero_backlog_events_does_not_break_the_loop():
    """設定画面で 0 を入れても、滞留なしを滞留と誤認したり落ちたりしない。"""
    h = Harness()
    s = h.build(backlog_events=0, backlog_delay=0.0)

    assert s._backlog_pressure() is None
    s.update_config(backlog_events=0)
    assert s._backlog_pressure() is None


def test_pass_is_narrated_through_app_when_its_read_was_on_cooldown():
    """PASS_START がクールダウンで落ちても、パスそのものは実況から消えない。"""
    from ssl_auto_streamer.app import CommentaryApp
    from ssl_auto_streamer.event_detector import PASS_CLAIM_KEY, DetectedEvent

    async def _test():
        app = CommentaryApp({
            "gemini": {"api_key": "dummy"},
            "web": {"enabled": False},
        })
        app._connected = True
        app._streaming = True
        sent = []

        async def mock_send_reflex(payload, priority):
            sent.append(json.loads(payload))
            app._turn_requested_at = 0.0  # 応答が返り、すぐ喋り終えたことにする

        app._send_reflex = mock_send_reflex
        app._scheduler.start()

        async def fire(event_type, claim):
            app._on_detected_event(
                DetectedEvent(
                    event_type=event_type,
                    position=(0.0, 0.0),
                    ball_speed=3.0,
                    confidence=1.0,
                    metadata={"team": "blue", PASS_CLAIM_KEY: claim},
                )
            )
            await asyncio.sleep(0.25)

        await fire("PASS_START", 1)
        await fire("PASS", 1)        # 実況済みなので黙る
        await fire("PASS_START", 2)  # 1.5秒のクールダウンで落ちる
        await fire("PASS", 2)        # 代わりに結果を伝える
        await app._scheduler.stop()

        assert [p["event"]["type"] for p in sent] == ["PASS_START", "PASS"]
        assert PASS_CLAIM_KEY not in json.dumps(sent, ensure_ascii=False)

    asyncio.run(_test())
