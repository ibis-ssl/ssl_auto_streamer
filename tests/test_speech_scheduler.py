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
        self.cleared = 0
        self.speaking = False

    def build(self, **kwargs) -> SpeechScheduler:
        params = dict(
            send_context=self._send_context,
            send_turn=self._send_turn,
            is_speaking=lambda: self.speaking,
            clear_audio=self._clear_audio,
            on_dropped=lambda et, age, reason: self.dropped.append((et, reason)),
            on_chain_merged=lambda steps, hold: self.merges.append(steps),
            hold_window=0.2,
            max_chain_hold=0.6,
            transient_ttl=0.3,
            tick_interval=0.02,
        )
        params.update(kwargs)
        return SpeechScheduler(**params)

    async def _send_context(self, payload: str) -> None:
        self.contexts.append(json.loads(payload))

    async def _send_turn(self, payload: str, priority: int) -> None:
        self.turns.append((json.loads(payload), priority))

    def _clear_audio(self) -> None:
        self.cleared += 1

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

    await s.submit(make("FREE_KICK", priority=2))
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
                "barge_in": "scheduler",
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
                "barge_in": "scheduler",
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
