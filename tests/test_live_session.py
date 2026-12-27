# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""LiveSession と SessionSupervisor のテスト（SDK の接続だけを偽物に置き換える）。"""

import asyncio
import base64

import pytest
from fakes import IDLE, INTERRUPTED, FakeSdk, audio, call, ev, settle, start

from ssl_auto_streamer.commentary.turn import Turn, TurnOutcome
from ssl_auto_streamer.gemini import live_session, session_supervisor
from ssl_auto_streamer.gemini.live_session import LiveConfig, LiveSession, create_client
from ssl_auto_streamer.gemini.session_supervisor import SessionState, SessionSupervisor


class Recorder:
    """通知を記録し、Turn が必ずちょうど1回終わることも確かめる。"""

    def __init__(self):
        self.log = []
        self.started = []
        self.ended = []
        self.tools = []

    def on_turn_started(self, turn):
        self.started.append(turn)

    def on_turn_audio(self, turn, pcm):
        assert not turn.ended
        self.log.append((turn.text, pcm))

    def on_turn_text(self, turn, text):
        self.log.append((turn.text, text))

    def on_turn_end(self, turn):
        self.ended.append(turn)
        self.log.append((turn.text, turn.outcome.value))

    def on_tool_start(self, turn, call_id, name, args):
        pass

    def on_tool_end(self, turn, call_id, name, result, latency_ms, error):
        self.tools.append((call_id, error))


@pytest.fixture
def run(monkeypatch):
    """接続済みのセッションを渡してシナリオを実行し、最後に Turn の不変条件を確かめる。"""
    monkeypatch.setattr(live_session, "RESUME_DELAYS", (0.0, 0.0))

    def _run(scenario, tool=lambda name, args: {"ok": True}, **config):
        async def main():
            sdk = FakeSdk()
            recorder = Recorder()
            session = LiveSession(LiveConfig(**config), recorder, tool, client=sdk)
            await session.open("規則", "状況")
            try:
                await asyncio.wait_for(scenario(session, sdk, recorder), 10)
            finally:
                await session.close()
            assert sorted(t.id for t in recorder.started) == sorted(
                t.id for t in recorder.ended
            ), "どの Turn も、ちょうど1回終わること"

        asyncio.run(main())

    return _run


def T(text, **kw):
    return Turn(kind="event", text=text, **kw)


def test_api_key_is_passed_explicitly(monkeypatch):
    """SDK は GOOGLE_API_KEY を優先するので、設定のキーを明示して渡すこと。"""
    monkeypatch.setenv("GOOGLE_API_KEY", "wrong")
    assert create_client("right")._api_client.api_key == "right"


def test_create_params(run):
    async def scenario(session, sdk, rec):
        params = sdk.created[0]
        assert params["model"] == "gemini-live-1"
        assert params["store"] is False
        assert params["system_instruction"] == "規則"
        assert (params["input"], params["input_mode"]) == ("状況", "silent")
        assert params["tools"] == [{"type": "function", "name": "f", "parameters": {}}]
        generation = params["generation_config"]
        assert generation["thinking_level"] == "minimal"
        assert generation["speech_config"] == [{"voice": "Aoede", "language": "ja-JP"}]
        assert generation["audio_config"]["vad_mode"] == "manual"

    run(scenario, tools=[{"name": "f", "parameters": {}}])


def test_send_events(run):
    async def scenario(session, sdk, rec):
        await session.send_context("文脈")
        await session.speak(T("発話"))
        await session.send_image(b"jpeg")
        await session.update_instructions("新しい規則")
        assert sdk.connections[0].sent == [
            {"event_type": "input", "mode": "silent", "content": [{"type": "text", "text": "文脈"}]},
            {"event_type": "input", "mode": "immediate", "content": [{"type": "text", "text": "発話"}]},
            {
                "event_type": "input.video.append",
                "mime_type": "image/jpeg",
                "data": base64.b64encode(b"jpeg").decode(),
            },
            {"event_type": "interaction.update", "system_instruction": "新しい規則"},
        ]

    run(scenario)


def test_turn_lifecycle_and_transcript_filter(run):
    async def scenario(session, sdk, rec):
        await sdk.feed(IDLE)
        assert rec.log == [], "要求していない idle は無視する"

        await session.speak(T("A"))
        assert session.busy
        await sdk.feed(
            start("out_0"),
            ev("output.transcript.start", transcript_id="m", source="model"),
            ev("output.transcript.start", transcript_id="u", source="user"),
            ev("output.transcript.delta", transcript_id="u", text="利用者"),
            ev("output.transcript.delta", transcript_id="m", text="仮", transcription_type="interim"),
            ev("output.transcript.delta", transcript_id="m", text="確定"),
            audio(stream_id="out_0"),
            ev("output.audio.stop"),
        )
        assert rec.log == [("A", "確定"), ("A", b"\x01\x02")]
        assert session.busy, "output.audio.stop はターンの終わりではない"
        await sdk.feed(IDLE, IDLE)
        assert rec.log[2:] == [("A", "completed")]
        assert not session.busy
        assert rec.ended[0].transcription == "確定"

    run(scenario)


def test_barge_in_discards_tail_of_cut_turn(run):
    """切った側の残りの音声を、新しいターンのものとして渡さないこと。"""

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"))
        await session.speak(T("GOAL", interrupts_as="理由"))
        assert sdk.connections[0].turns == ["A", "GOAL"]
        await sdk.feed(
            audio(b"A2", "out_0"), INTERRUPTED,
            start("out_1"), audio(b"A3", "out_0"), audio(b"G1", "out_1"), IDLE,
        )
        assert rec.log == [
            ("A", b"A1"), ("A", "interrupted"), ("GOAL", b"G1"), ("GOAL", "completed"),
        ]
        assert rec.ended[0].interrupt_reason == "理由"

    run(scenario)


def test_late_idle_of_cut_turn_is_not_reported(run):
    """割り込みと自然終了がすれ違っても、新しいターンを完了扱いにしないこと。"""

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"))
        await session.speak(T("GOAL"))
        await sdk.feed(IDLE)
        assert session.active_turn.text == "GOAL"
        await sdk.feed(start("out_1"), audio(b"G1", "out_1"), IDLE)
        assert rec.log[-2:] == [("GOAL", b"G1"), ("GOAL", "completed")]

    run(scenario)


def test_barge_in_before_audio_is_held_until_output_starts(run):
    """音声が始まる前の immediate は後ろに回されるので、始まってから送ること。"""

    async def scenario(session, sdk, rec):
        for text in ("A", "古い割り込み", "GOAL"):
            await session.speak(T(text))
        assert sdk.connections[0].turns == ["A"]
        assert rec.log == [("古い割り込み", "replaced")]
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"))
        assert sdk.connections[0].turns == ["A", "GOAL"]
        await sdk.feed(INTERRUPTED, start("out_1"), audio(b"G1", "out_1"), IDLE)
        assert rec.log[1:] == [
            ("A", "interrupted"), ("GOAL", b"G1"), ("GOAL", "completed"),
        ]

    run(scenario)


def test_held_turn_is_sent_when_no_audio_comes(run, monkeypatch):
    monkeypatch.setattr(live_session, "HELD_TURN_TIMEOUT", 0.05)

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await session.speak(T("B"))
        await sdk.feed(IDLE)  # 音声なしで終わった
        assert sdk.connections[0].turns == ["A", "B"]
        await session.speak(T("C"))  # B の応答がいつまでも来ない
        await asyncio.sleep(0.1)
        assert sdk.connections[0].turns == ["A", "B", "C"]
        assert rec.log == [("A", "no_response"), ("B", "no_response")]

    run(scenario)


def test_silent_turn_ends_without_response(run, monkeypatch):
    monkeypatch.setattr(live_session, "RESPONSE_TIMEOUT", 0.05)
    monkeypatch.setattr(live_session, "EMPTY_IDLE_GRACE", 0.05)

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await asyncio.sleep(0.1)
        await session.speak(T("B"))
        await sdk.feed(IDLE)
        assert session.busy, "idle の後に音声が始まることがあるので、少し待つ"
        await asyncio.sleep(0.1)
        await session.speak(T("C"))
        await sdk.feed(start("out_0"), audio(b"C1", "out_0"))
        await asyncio.sleep(0.1)  # 終わりの通知が失われた
        assert not session.busy
        assert rec.log == [
            ("A", "no_response"), ("B", "no_response"), ("C", b"C1"), ("C", "completed"),
        ]

    run(scenario)


# ---------------------------------------------------------------------- ツール


def test_function_call_roundtrip(run):
    async def tool(name, args):
        if name == "bad":
            raise RuntimeError("失敗")
        return {"got": args} if name == "ok" else object()

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(call("1", "ok", {"a": 1}), call("2", "bad"), call("3", "unserializable"))
        results = [e for e in sdk.connections[0].sent if e["event_type"] == "function_result"]
        assert results[:2] == [
            {"event_type": "function_result", "call_id": "1", "name": "ok",
             "is_error": False, "result": {"got": {"a": 1}}},
            {"event_type": "function_result", "call_id": "2", "name": "bad",
             "is_error": True, "result": {"error": "失敗"}},
        ]
        assert results[2]["is_error"], "JSON にできない結果も、回答しないままにしない"
        assert [error for _, error in rec.tools][:2] == [None, "失敗"]
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"), IDLE)
        assert rec.log == [("A", b"A1"), ("A", "completed")]

    run(scenario, tool=tool)


def test_turn_spans_speech_before_and_after_a_tool(run):
    """ツールの前後で音声ストリームが分かれても、1つの発話として扱うこと。"""

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"), call("1"))
        await session.speak(T("B"))
        assert sdk.connections[0].turns == ["A"], "結果への応答が始まるまで割り込めない"
        await sdk.feed(start("out_1"))
        assert sdk.connections[0].turns == ["A", "B"]

    run(scenario)


def test_pending_call_is_cancelled_in_the_same_frame_as_barge_in(run):
    """未回答の呼び出しを残すと idle が来なくなり、後から返すと勝手に喋り始める。"""
    gate = asyncio.Event()

    async def slow(name, args):
        await gate.wait()
        return {"late": True}

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(call("1"))
        await session.speak(T("GOAL"))  # モデルは手を止めているので、保留しない
        assert [e["event_type"] for e in sdk.connections[0].frames[-1]] == [
            "function_result", "input",
        ]
        assert sdk.connections[0].frames[-1][0]["result"] == {"cancelled": True}
        gate.set()
        await settle()
        results = [e for e in sdk.connections[0].sent if e["event_type"] == "function_result"]
        assert len(results) == 1, "切った後に、遅れて結果を返さないこと"
        await settle()
        assert rec.tools == [("1", "cancelled")]

    run(scenario, tool=slow)


def test_speech_nobody_requested_is_dropped(run):
    async def scenario(session, sdk, rec):
        await sdk.feed(start("out_0"), audio(b"??", "out_0"), call("1"), IDLE)
        assert rec.log == [] and rec.tools == []
        await session.speak(T("A"))
        assert [e["event_type"] for e in sdk.connections[0].frames[-1]] == [
            "function_result", "input",
        ]
        await sdk.feed(audio(b"??", "out_0"), start("out_1"), audio(b"A1", "out_1"), IDLE)
        assert rec.log == [("A", b"A1"), ("A", "completed")]

    run(scenario)


# ---------------------------------------------------------------------- マイク


def test_mic_interrupts_and_reply_is_its_own_turn(run):
    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"))
        assert await session.mic_start()
        assert not await session.mic_start(), "二重には開けない"
        await session.mic_append("QUJD")
        await session.speak(T("実況"))
        await sdk.feed(INTERRUPTED, start("out_1"), audio(b"??", "out_1"))
        await session.mic_end(T("声"))
        await sdk.feed(audio(b"??", "out_1"), start("out_2"), audio(b"V1", "out_2"), IDLE)
        assert [e["event_type"] for e in sdk.connections[0].sent[1:]] == [
            "input.audio.activity_start", "input.audio.append", "input.audio.activity_end",
        ]
        assert rec.log == [
            ("A", b"A1"), ("A", "interrupted"), ("実況", "undelivered"),
            ("声", b"V1"), ("声", "completed"),
        ]

    run(scenario)


def test_turn_cut_by_mic_before_delivery_is_not_sent(run):
    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await session.speak(T("B"))
        # B の保留が解けた直後、送信タスクが動く前にマイクが開く
        session._handle_event(start("out_0"))
        assert await session.mic_start()
        await settle()
        assert sdk.connections[0].turns == ["A"]

    run(scenario)


def test_silent_mic_does_not_block_commentary(run, monkeypatch):
    monkeypatch.setattr(live_session, "VOICE_RESPONSE_TIMEOUT", 0.05)

    async def scenario(session, sdk, rec):
        await session.mic_start()
        await session.mic_end(T("無言"))
        await asyncio.sleep(0.1)
        assert not session.busy
        assert rec.log == [("無言", "no_response")]

    run(scenario)


# -------------------------------------------------------------- 切断からの復帰


def test_resume_keeps_same_interaction(run):
    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(
            start("out_0"), audio(b"A1", "out_0"), ev("interaction.requires_reconnection")
        )
        assert len(sdk.connections) == 1, "発話の途中では切り替えない"
        await sdk.feed(IDLE)
        assert sdk.connections[0].detached
        assert sdk.connected_ids == ["int_1", "int_1"]
        assert len(sdk.created) == 1, "作り直してはいけない"
        assert session.alive
        await session.send_context("続き")
        assert len(sdk.connections[1].sent) == 1

    run(scenario)


def test_output_resumes_after_connection_loss_mid_turn(run):
    """再接続後は output.audio.start 無しで音声の続きが届く。"""

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"), ConnectionError("lost"))
        await sdk.feed(audio(b"A2", "out_0"), IDLE)
        assert rec.log == [("A", b"A1"), ("A", b"A2"), ("A", "completed")]

    run(scenario)


def test_turn_does_not_hang_when_speech_never_resumes(run, monkeypatch):
    monkeypatch.setattr(live_session, "RESUME_GRACE", 0.05)

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"), ConnectionError("lost"))
        await asyncio.sleep(0.1)
        assert not session.busy

    run(scenario)


def test_new_turn_is_heard_when_interrupted_event_is_lost(run):
    """割り込みの直後に切断され、通知が失われても、新しいターンを捨てないこと。"""

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"))
        await session.speak(T("GOAL"))
        await sdk.feed(ConnectionError("lost"))
        await sdk.feed(audio(b"G1", "out_1"), IDLE)
        assert rec.log[-2:] == [("GOAL", b"G1"), ("GOAL", "completed")]

    run(scenario)


def test_turn_is_resent_when_connection_drops_while_sending(run):
    async def scenario(session, sdk, rec):
        sdk.connections[0].fail_send = True
        await session.speak(T("GOAL"))
        await settle()
        assert sdk.connections[1].turns == ["GOAL"]
        assert len(rec.started) == 1

    run(scenario)


def test_unserializable_payload_does_not_drop_the_connection(run):
    async def scenario(session, sdk, rec):
        original = sdk.connections[0].send

        async def bad(payload):
            raise TypeError("not JSON serializable")

        sdk.connections[0].send = bad
        assert not await session.send_context("x")
        sdk.connections[0].send = original
        await session.speak(T("次"))
        assert len(sdk.connections) == 1
        assert sdk.connections[0].turns == ["次"]

    run(scenario)


def test_unserializable_tool_result_is_returned_as_an_error(run):
    async def scenario(session, sdk, rec):
        async def tool(name, args):
            return {"team": {"blue"}}  # set は JSON にできない

        session._execute_tool = tool
        await session.speak(T("A"))
        await sdk.feed(call("1"))
        (result,) = [e for e in sdk.connections[0].sent if e["event_type"] == "function_result"]
        assert result["is_error"] and "error" in result["result"]

    run(scenario)


def test_send_failure_alone_triggers_reconnection(run):
    """受信側が切断に気付かなくても、送信の失敗から復帰に進むこと。"""

    async def scenario(session, sdk, rec):
        async def broken(payload):
            raise OSError("broken pipe")

        sdk.connections[0].send = broken
        await session.speak(T("A"))
        await settle()
        assert sdk.connections[1].turns == ["A"]

    run(scenario)


def test_only_latest_turn_survives_reconnection(run, monkeypatch):
    """再接続中に溜まった要求は最新の1件だけを送り、旧ターンの idle にも惑わされないこと。"""
    monkeypatch.setattr(live_session, "RESUME_DELAYS", (0.05,))

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await session.speak(T("B"))  # A の応答待ちで保留
        sdk.handshake = [IDLE]  # 切れている間に A が終わっていた
        await sdk.feed(ConnectionError("lost"))
        await session.speak(T("C"))
        await session.speak(T("D"))
        await asyncio.sleep(0.1)
        assert sdk.connections[1].turns == ["D"]
        await session.speak(T("E"))
        assert sdk.connections[1].turns == ["D"], "D の応答待ちなので保留する"
        await sdk.feed(start("out_1"))
        assert sdk.connections[1].turns == ["D", "E"]

    run(scenario)


def test_tool_result_waits_for_reconnection(run, monkeypatch):
    monkeypatch.setattr(live_session, "RESUME_DELAYS", (0.05,))
    gate = asyncio.Event()

    async def slow(name, args):
        await gate.wait()
        return {}

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(call("1"))
        await sdk.feed(ConnectionError("lost"))
        gate.set()
        await asyncio.sleep(0.1)
        assert [e["call_id"] for e in sdk.connections[1].sent] == ["1"]

    run(scenario, tool=slow)


def test_tool_result_survives_a_long_reconnection(run, monkeypatch):
    """復帰に時間がかかっても結果を諦めない。諦めるとターンが終わらなくなる。"""
    monkeypatch.setattr(live_session, "RESUME_DELAYS", (0.1,))
    monkeypatch.setattr(live_session, "SEND_READY_TIMEOUT", 0.02)

    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        sdk.connections[0].fail_send = True  # 結果を送る瞬間に切れる
        await sdk.feed(call("1"))
        await asyncio.sleep(0.2)
        assert [e["call_id"] for e in sdk.connections[1].sent] == ["1"]
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"), IDLE)
        assert rec.log == [("A", b"A1"), ("A", "completed")]

    run(scenario)


def test_resume_survives_detach_failure(run):
    async def scenario(session, sdk, rec):
        async def broken():
            raise OSError("already closed")

        sdk.connections[0].detach = broken
        await sdk.feed(ConnectionError("lost"))
        await session.send_context("続き")
        assert len(sdk.connections[1].sent) == 1

    run(scenario)


# ---------------------------------------------------------------------- 終わり


def test_failed_resume_ends_everything(run):
    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await sdk.feed(start("out_0"), audio(b"A1", "out_0"))
        sdk.refuse_connect = True
        await sdk.feed(ConnectionError("lost"))
        await session.speak(T("B"))
        await asyncio.wait_for(session.lost.wait(), 1)
        await session.speak(T("届かない"))  # 固まらずに戻ること
        assert rec.log == [
            ("A", b"A1"), ("A", "interrupted"), ("B", "undelivered"),
            ("届かない", "undelivered"),
        ]
        sdk.refuse_connect = False
        await session.close()
        assert sdk.connections[-1].cancelled, "復帰できなくても、サーバー側を取り消すこと"

    run(scenario)


def test_close_ends_turns_and_cancels_interaction(run):
    async def scenario(session, sdk, rec):
        await session.speak(T("A"))
        await session.speak(T("B"))
        await session.close()
        assert sdk.connections[0].cancelled, "detach だけではサーバー側に残る"
        assert [t.outcome for t in rec.ended] == [TurnOutcome.UNDELIVERED] * 2

    run(scenario)


def test_close_while_resuming_releases_pending_send(run, monkeypatch):
    monkeypatch.setattr(live_session, "RESUME_DELAYS", (5.0,))

    async def scenario(session, sdk, rec):
        await sdk.feed(ConnectionError("lost"))
        pending = asyncio.create_task(session.send_context("前の試合"))
        await settle()
        assert not pending.done()
        await session.close()
        assert await asyncio.wait_for(pending, 1) is False
        assert sdk.connected_ids == ["int_1", "int_1"]
        assert sdk.connections[1].cancelled and sdk.connections[1].sent == []

    run(scenario)


# ------------------------------------------------------------ SessionSupervisor


def supervise(scenario):
    async def main():
        sdk = FakeSdk()
        states = []
        supervisor = SessionSupervisor(
            create_session=lambda: LiveSession(
                LiveConfig(), Recorder(), lambda n, a: {}, client=sdk
            ),
            brief=lambda: ("規則", f"状況{len(sdk.created) + 1}"),
            on_state=states.append,
        )
        try:
            await asyncio.wait_for(scenario(supervisor, sdk, states), 10)
        finally:
            await supervisor.stop()

    asyncio.run(main())


def test_supervisor_recreates_lost_session_with_fresh_briefing(monkeypatch):
    monkeypatch.setattr(live_session, "RESUME_DELAYS", ())
    monkeypatch.setattr(session_supervisor, "BACKOFF_BASE", 0.01)

    async def scenario(supervisor, sdk, states):
        assert await supervisor.start()
        await sdk.feed(ConnectionError("lost"))
        assert supervisor.session is None
        await asyncio.sleep(0.05)
        assert supervisor.session is not None
        assert [p["input"] for p in sdk.created] == ["状況1", "状況2"]
        assert states == [
            SessionState.CONNECTING, SessionState.LIVE, SessionState.WAITING,
            SessionState.CONNECTING, SessionState.LIVE,
        ]

    supervise(scenario)


def test_supervisor_can_restart_after_giving_up(monkeypatch):
    """上限まで失敗して諦めても、もう一度開始すれば動くこと。"""
    monkeypatch.setattr(live_session, "RESUME_DELAYS", ())
    monkeypatch.setattr(session_supervisor, "BACKOFF_BASE", 0.0)

    async def scenario(supervisor, sdk, states):
        assert await supervisor.start()
        sdk.refuse_create = True
        await sdk.feed(ConnectionError("lost"))
        await asyncio.sleep(0.1)
        assert supervisor.state is SessionState.FAILED
        assert not supervisor.running
        assert len(sdk.created) == session_supervisor.MAX_FAILURES
        sdk.refuse_create = False
        assert await supervisor.start()
        assert supervisor.state is SessionState.LIVE

    supervise(scenario)


def test_supervisor_reports_first_failure():
    async def scenario(supervisor, sdk, states):
        sdk.refuse_create = True
        assert await supervisor.start() is False
        assert supervisor.state is SessionState.FAILED

    supervise(scenario)


def test_stop_aborts_pending_start_and_allows_restart():
    """接続待ちの間に停止して開始し直しても、セッションが二重にならないこと。"""

    async def scenario(supervisor, sdk, states):
        sdk.create_gate = asyncio.Event()
        stale = asyncio.create_task(supervisor.start())
        await settle()
        await supervisor.stop()
        assert await stale is False
        sdk.create_gate = None
        assert await supervisor.start()
        assert len(sdk.connections) == 1

    supervise(scenario)


def _hold_close(connection):
    """旧セッションの終了を gate が開くまで止める。"""
    gate = asyncio.Event()
    original = connection.cancel

    async def cancel():
        await gate.wait()
        await original()

    connection.cancel = cancel
    return gate


def test_stop_wins_over_start_and_restart_in_flight():
    async def scenario(supervisor, sdk, states):
        assert await supervisor.start()
        gate = _hold_close(sdk.connections[0])
        first = asyncio.create_task(supervisor.restart())
        await settle()
        started = asyncio.create_task(supervisor.start())
        await asyncio.sleep(0)
        stopped = asyncio.create_task(supervisor.stop())
        await asyncio.sleep(0)
        late = asyncio.create_task(supervisor.restart())
        await asyncio.sleep(0)
        gate.set()
        await stopped
        assert await asyncio.gather(first, started, late) == [False, False, False]
        await settle()
        assert supervisor.session is None and not supervisor.running
        assert not await supervisor.restart(), "止まっているときの切り替えでは始めない"

    supervise(scenario)


def test_second_switch_waits_for_its_own_session():
    """切り替え中に次の切り替えが来ても、使えるセッションができるまで戻らない。"""

    async def scenario(supervisor, sdk, states):
        assert await supervisor.start()
        gate = _hold_close(sdk.connections[0])
        first = asyncio.create_task(supervisor.restart())
        await settle()
        assert supervisor.running, "切り替え中も、実況中として扱う"
        second = asyncio.create_task(supervisor.restart())
        await settle()
        assert not second.done()
        gate.set()
        assert await second
        assert supervisor.session is not None
        await first

    supervise(scenario)


def test_stop_before_the_first_step_releases_start():
    async def scenario(supervisor, sdk, states):
        pending = asyncio.create_task(supervisor.start())
        await asyncio.sleep(0)  # 監督タスクは作られたが、まだ動いていない
        await supervisor.stop()
        assert await asyncio.wait_for(pending, 1) is False

    supervise(scenario)


def test_stop_after_create_cancels_interaction():
    """作成後、接続の確立を待つ間に止めても、サーバー側に残さないこと。"""

    async def scenario(supervisor, sdk, states):
        sdk.connect_gate = asyncio.Event()
        pending = asyncio.create_task(supervisor.start())
        await settle()
        sdk.connect_gate = None
        await supervisor.stop()
        assert await pending is False
        assert sdk.connections[-1].cancelled

    supervise(scenario)
