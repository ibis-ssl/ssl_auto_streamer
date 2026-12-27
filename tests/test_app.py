# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""受信した事象が実況として聞こえるまでを、偽の SDK につないで通しで確かめる。

配線の誤りは部品ごとのテストでは見つからないので、内部を差し替えずに動かす。
"""

import asyncio
import json
import time

import pytest
from fakes import IDLE, INTERRUPTED, FakeSdk, audio, call, make_app, settle, start

from ssl_auto_streamer.commentary.commentator import REFEREE_PACKET_SEQ_KEY
from ssl_auto_streamer.commentary.prompts import STOPPAGE_INSTRUCTION
from ssl_auto_streamer.event_detector import PASS_CLAIM_KEY, DetectedEvent
from ssl_auto_streamer.gemini import live_session


class Match:
    def __init__(self, app, sdk):
        self.app = app
        self.sdk = sdk
        self._streams = 0

    def fire(self, event_type, **metadata):
        self.app._on_detected_event(
            DetectedEvent(
                event_type=event_type,
                position=(0.0, 0.0),
                ball_speed=3.0,
                confidence=1.0,
                metadata=metadata,
            )
        )

    @property
    def speech(self):
        """発話を要求した文面。セッションが替わっても通しで並べる。"""
        return [json.loads(t) for c in self.sdk.connections for t in c.turns]

    @property
    def kinds(self):
        return [
            tuple(m["steps"]) if m["kind"] == "sequence"
            else m.get("event", {}).get("type") or m["kind"]
            for m in self.speech
        ]

    async def answer(self, finish=True):
        """モデルが喋り始める。finish なら最後まで喋り終える。"""
        self._streams += 1
        stream = f"out_{self._streams}"
        await self.sdk.feed(start(stream), audio(b"\x00" * 4800, stream))
        if finish:
            await self.sdk.feed(IDLE)

    def logs(self, event):
        return self.app._ai_logger.get_recent_logs(200, event)


@pytest.fixture
def play(monkeypatch):
    def _play(scenario, start_session=True, commentary=None):
        async def main():
            sdk = FakeSdk()
            app = make_app(
                sdk, monkeypatch,
                commentary={"chain_hold_window": 0.1, "max_chain_hold": 0.5, **(commentary or {})},
            )
            if start_session:
                assert await app.start_streaming()
            match = Match(app, sdk)
            try:
                await asyncio.wait_for(scenario(match), 15)
            finally:
                await app.shutdown()
            asked = [r["turn_id"] for r in match.logs("prompt_sent")]
            ended = [r["turn_id"] for r in match.logs("utterance")]
            assert sorted(asked) == sorted(ended), "どの発話要求にも、結果の記録が1件ずつ残ること"

        asyncio.run(main())

    return _play


# ---------------------------------------------------------------------- 事象


def test_only_goal_interrupts_ongoing_speech(play):
    async def scenario(m):
        m.fire("SHOT")
        await asyncio.sleep(0.3)
        await m.answer(finish=False)
        m.fire("PASS")
        await asyncio.sleep(0.3)
        assert m.kinds == ["SHOT"], "発話中に要求を送ると、その発話自身が切られる"

        m.fire("GOAL", by_team="blue")
        await settle()
        assert m.kinds == ["SHOT", "GOAL"], "GOAL は待たせてはいけない"

        # 切られた側の終わりの通知で、要求したばかりの GOAL を終わったことにしない
        await m.sdk.feed(INTERRUPTED)
        m.fire("STOP")
        await asyncio.sleep(0.3)
        assert m.kinds == ["SHOT", "GOAL"], "応答待ちの間に次を要求してはいけない"

        await m.answer()
        await asyncio.sleep(0.3)
        assert m.kinds == ["SHOT", "GOAL", "STOP"]
        assert m.logs("utterance")[0]["interrupted_reason"] == "barge_in_by_priority"

    play(scenario)


def test_setplay_chain_is_one_turn_even_within_cooldown(play):
    """連鎖の途中がクールダウンで欠けず、1本にまとまること。"""

    async def scenario(m):
        for event_type in ("FOUL", "STOP", "BALL_PLACEMENT", "BALL_PLACEMENT_SUCCEEDED", "FREE_KICK"):
            m.fire(event_type)
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.3)
        assert m.kinds == [
            ("FOUL", "STOP", "BALL_PLACEMENT", "BALL_PLACEMENT_SUCCEEDED", "FREE_KICK")
        ]

    play(scenario)


def test_stoppage_gets_exactly_one_instruction(play):
    """止まったときは解説まで任せる。短く言えという指示と同居させない。"""

    async def scenario(m):
        m.fire("STOP")
        await asyncio.sleep(0.3)
        assert m.speech[0]["instruction"] == STOPPAGE_INSTRUCTION
        assert json.dumps(m.speech[0], ensure_ascii=False).count('"instruction"') == 1

    play(scenario)


def test_tracker_events_are_not_bundled_with_referee_packet(play):
    async def scenario(m):
        m.fire("INPLAY_START", **{REFEREE_PACKET_SEQ_KEY: 5})
        m.fire("PASS")
        await asyncio.sleep(0.2)
        assert m.kinds == ["INPLAY_START"]
        await m.answer()
        await asyncio.sleep(0.2)
        assert m.kinds == ["INPLAY_START", "PASS"]
        sent = json.dumps([c.sent for c in m.sdk.connections], ensure_ascii=False)
        assert REFEREE_PACKET_SEQ_KEY not in sent, "内部キーを外に出さない"

    play(scenario)


def test_pass_is_narrated_when_its_read_was_on_cooldown(play):
    """PASS_START がクールダウンで落ちても、パスそのものは実況から消えない。"""

    async def scenario(m):
        for event_type, claim in (("PASS_START", 1), ("PASS", 1), ("PASS_START", 2), ("PASS", 2)):
            before = len(m.speech)
            m.fire(event_type, team="blue", **{PASS_CLAIM_KEY: claim})
            await asyncio.sleep(0.2)
            if len(m.speech) > before:
                await m.answer()
        assert m.kinds == ["PASS_START", "PASS"]
        assert m.speech[1]["event"]["data"]["metadata"]["team"] == "blue"
        assert PASS_CLAIM_KEY not in json.dumps(m.speech)

    play(scenario)


BACKLOG = {
    # 連鎖の待ちは長く取り、立て直し以外で送出されないようにする
    "chain_hold_window": 5.0, "max_chain_hold": 5.0,
    "backlog_delay": 0.3, "backlog_events": 2, "catchup_cooldown": 5.0,
}


def test_backlog_restarts_from_latest_once_audio_is_heard(play):
    async def scenario(m):
        m.fire("SHOT")
        await asyncio.sleep(0.2)
        m.fire("STOP")
        m.fire("BALL_PLACEMENT")
        await asyncio.sleep(0.6)
        assert m.kinds == ["SHOT"], "何も喋っていないターンを潰してはいけない"

        await m.answer(finish=False)
        await asyncio.sleep(0.3)
        assert m.kinds == ["SHOT", "BALL_PLACEMENT"]
        assert m.speech[1]["kind"] == "catchup"
        assert m.speech[1]["skipped"] == ["STOP"]
        assert m.logs("playback_cut")[0]["reason"] == "catchup_backlog"

    play(scenario, commentary=BACKLOG)


# ------------------------------------------------------------ 事象以外の発話


def test_silence_is_filled_once_until_something_happens(play):
    async def scenario(m):
        await asyncio.sleep(1.4)
        assert m.kinds == ["analysis"]
        await m.answer()
        await asyncio.sleep(1.4)
        assert m.kinds == ["analysis"], "同じ沈黙を何度も埋めない"
        m.fire("SHOT")
        await asyncio.sleep(0.2)
        await m.answer()
        await asyncio.sleep(1.6)
        assert m.kinds == ["analysis", "SHOT", "analysis"]

    play(scenario, commentary={"analyst_silence_threshold": 0.2}, start_session="loop")


@pytest.fixture(autouse=True)
def _silence_loop(request, monkeypatch):
    """沈黙の監視は run() が動かすので、必要なテストでだけ自分で動かす。"""
    if request.node.name != "test_silence_is_filled_once_until_something_happens":
        return
    from ssl_auto_streamer.app import CommentaryApp

    original = CommentaryApp.start_streaming

    async def start_with_loop(self):
        self._fire_and_forget(self._silence_loop())
        return await original(self)

    async def stop_loop(self, _original=CommentaryApp.shutdown):
        for task in list(self._pending_tasks):
            task.cancel()
        await _original(self)

    monkeypatch.setattr(CommentaryApp, "start_streaming", start_with_loop)
    monkeypatch.setattr(CommentaryApp, "shutdown", stop_loop)


def test_silence_starts_when_playback_ends(play):
    """生成が終わった時刻から数えると、まだ鳴っている最中に解説が始まる。"""

    async def scenario(m):
        m.fire("SHOT")
        await asyncio.sleep(0.2)
        ends = time.time() + 6.0
        player_type = type(m.app._player)
        original = player_type.finishes_at
        player_type.finishes_at = property(lambda self: ends)
        try:
            await m.answer()
        finally:
            player_type.finishes_at = original
        assert m.app._voice.quiet_since() == ends

    play(scenario)


def test_greeting_does_not_collide_with_first_event(play):
    async def scenario(m):
        m.app._writer._blue_team_name = "ibis"
        m.app._writer._yellow_team_name = "TRAPS"
        assert await m.app.start_streaming()
        await asyncio.sleep(0.15)
        m.fire("KICKOFF")
        await asyncio.sleep(0.3)
        assert m.kinds == ["greeting"]
        await m.answer()
        await asyncio.sleep(0.2)
        assert m.kinds == ["greeting", "KICKOFF"]

    play(scenario, start_session=False)


def test_operator_text_interrupts_and_is_logged_as_its_own_turn(play):
    async def scenario(m):
        m.fire("SHOT")
        await asyncio.sleep(0.2)
        await m.answer(finish=False)
        assert await m.app.operator_text("得点王は？")
        await m.sdk.feed(INTERRUPTED)
        await m.answer()
        assert m.speech[1]["text"] == "得点王は？"
        first, second = m.logs("utterance")
        assert (first["event_type"], first["interrupted_reason"]) == ("SHOT", "operator")
        assert (second["kind"], second["status"]) == ("operator", "completed")
        assert second["audio_total_duration_ms"] == 100
        await m.app.stop_streaming()
        assert not await m.app.operator_text("届かない")

    play(scenario)


def test_commentary_waits_while_operator_is_talking(play):
    async def scenario(m):
        assert await m.app.mic_start()
        m.fire("GOAL", by_team="blue")
        await asyncio.sleep(0.3)
        assert m.kinds == []
        await m.app.mic_end()
        await asyncio.sleep(0.2)
        assert m.kinds == [], "運営への返事が終わるまで待つ"
        await m.answer()
        await asyncio.sleep(0.2)
        assert m.kinds == ["GOAL"]

    play(scenario)


# -------------------------------------------------------------- セッション


def test_team_names_are_put_into_instructions_without_speaking(play):
    async def scenario(m):
        m.app._writer._blue_team_name = "ibis"
        m.app._writer._team_names_changed = True
        await m.app._refresh_instructions()
        await m.app._refresh_instructions()  # 同じ内容は送り直さない
        updates = [e for e in m.sdk.connections[0].sent if e["event_type"] == "interaction.update"]
        assert len(updates) == 1
        assert "アイビス" in updates[0]["system_instruction"]
        assert m.kinds == []

    play(scenario)


def test_new_match_starts_a_session_without_previous_context(play):
    async def scenario(m):
        m.fire("SHOT", team="blue")
        await asyncio.sleep(0.2)
        await m.app._begin_match()
        assert len(m.sdk.created) == 2
        assert m.sdk.connections[0].cancelled
        assert "SHOT" not in m.sdk.created[1]["input"]
        m.fire("SHOT")
        await asyncio.sleep(0.2)
        assert len(m.sdk.connections[1].turns) == 1, "前の試合のクールダウンを引きずらない"

    play(scenario)


def test_event_stuck_in_reconnection_does_not_leak_into_next_match(play, monkeypatch):
    monkeypatch.setattr(live_session, "RESUME_DELAYS", (30.0,))

    async def scenario(m):
        await m.sdk.feed(ConnectionError("lost"))
        m.fire("STOP")
        m.fire("GOAL", by_team="blue")
        await settle()
        await m.app._begin_match()
        await asyncio.sleep(0.4)
        assert m.sdk.connections[-1].sent == []

    play(scenario)


def test_stopping_replay_while_switching_keeps_commentary_running(play):
    async def scenario(m):
        assert m.app._replay.start()
        await asyncio.sleep(0)
        await asyncio.sleep(0)  # セッションの切り替えが始まったところ
        assert m.app.stop_replay()
        await asyncio.sleep(0.1)
        assert m.app.get_session_status()["connected"]

    play(scenario)


def test_recreated_session_continues_the_match(play, monkeypatch):
    monkeypatch.setattr(live_session, "RESUME_DELAYS", ())
    monkeypatch.setattr("ssl_auto_streamer.gemini.session_supervisor.BACKOFF_BASE", 0.3)

    async def scenario(m):
        m.fire("SHOT")
        await asyncio.sleep(0.2)
        await m.sdk.feed(ConnectionError("lost"))
        m.fire("FOUL")
        await asyncio.sleep(0.5)
        assert "SHOT" in m.sdk.created[1]["input"] and "FOUL" in m.sdk.created[1]["input"]
        assert m.sdk.connections[1].cancelled, "失った interaction をサーバーに残さない"
        current = m.sdk.connections[2]
        assert current.turns == [], "途切れていた間の要求を、遅れて喋らない"
        m.fire("STOP")
        await asyncio.sleep(0.3)
        assert len(current.turns) == 1

    play(scenario)


def test_model_change_applies_to_next_start(play):
    async def scenario(m):
        m.app._config["gemini"]["model"] = "gemini-live-2"
        assert m.app._config["analysis_agent"] is m.app._analysis_agent._config
        await m.app.stop_streaming()
        assert await m.app.start_streaming()
        assert [p["model"] for p in m.sdk.created] == ["gemini-live-1", "gemini-live-2"]

    play(scenario)


def test_stop_does_not_wait_for_blocked_send(play, monkeypatch):
    """再接続待ちの送信を抱えていても、すぐに停止できること。"""
    monkeypatch.setattr(live_session, "RESUME_DELAYS", (30.0,))

    async def scenario(m):
        await m.sdk.feed(ConnectionError("lost"))
        m.fire("STOP")
        await settle()
        await asyncio.wait_for(m.app.stop_streaming(), 1.0)
        assert not m.app.get_session_status()["streaming"]
        assert await m.app.start_streaming()

    play(scenario)


def test_tool_calls_are_logged_with_their_turn(play):
    async def scenario(m):
        m.fire("SHOT")
        await asyncio.sleep(0.2)
        await m.sdk.feed(call("c1", "get_game_state"))
        await m.answer()
        turn_id = m.logs("prompt_sent")[0]["turn_id"]
        assert m.logs("tool_call_start")[0]["turn_id"] == turn_id
        assert m.logs("tool_call")[0]["status"] == "success"

    play(scenario)


def test_declared_tools_are_all_implemented(play):
    async def scenario(m):
        for tool in m.app._tools:
            result = await m.app._function_handler.handle_async(tool["name"], {})
            assert "Unknown function" not in str(result), tool["name"]

    play(scenario, start_session=False)
