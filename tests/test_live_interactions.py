# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Live Interactions API クライアントのテスト（SDK の接続だけを偽物に置き換える）。"""

import asyncio
import base64
from types import SimpleNamespace

import pytest

from ssl_auto_streamer.gemini import live_api_client
from ssl_auto_streamer.gemini.live_api_client import (
    GeminiConfig,
    GeminiLiveApiClient,
    normalize_live_model_name,
)


def ev(event_type, **fields):
    defaults = {
        "output.transcript.start": {"source": None},
        "output.transcript.delta": {"transcription_type": "final"},
    }.get(event_type, {})
    return SimpleNamespace(event_type=event_type, **{**defaults, **fields})


def audio(data=b"\x01\x02"):
    return ev("output.audio.append", data=base64.b64encode(data).decode())


IDLE = ev("interaction.status_update", status="idle")


class FakeSession:
    def __init__(self, connected=False):
        self.sent = []
        self.queue = asyncio.Queue()
        self.cancelled = False
        self.detached = False
        self.fail_send = False
        if connected:
            self.queue.put_nowait(ev("interaction.connected"))

    async def send(self, event):
        if self.fail_send:
            self.queue.put_nowait(ConnectionError("lost"))
            raise ConnectionError("lost")
        self.sent.append(event)

    async def receive(self):
        while True:
            item = await self.queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    async def detach(self):
        self.detached = True
        self.queue.put_nowait(None)

    async def cancel(self):
        self.cancelled = True
        self.queue.put_nowait(None)

    @property
    def turns(self):
        return [
            e["content"][0]["text"]
            for e in self.sent
            if e["event_type"] == "input" and e["mode"] == "immediate"
        ]


class FakeSdk:
    """interactions.create / connect だけを持つ偽の genai.Client。"""

    def __init__(self):
        self.created = []
        self.connected_ids = []
        self.sessions = []
        self.refuse_connect = False
        self.connect_gate = None  # 設定すると connect がここで止まる
        self.create_gate = None  # 設定すると create がここで止まる
        self.handshake = []  # interaction.connected より先に届くイベント
        self.aio = SimpleNamespace(interactions=self, aclose=self._aclose)

    async def _aclose(self):
        pass

    async def create(self, **params):
        self.created.append(params)
        if self.create_gate:
            await self.create_gate.wait()
        return SimpleNamespace(id=f"int_{len(self.created)}")

    async def connect(self, interaction_id, **_):
        self.connected_ids.append(interaction_id)
        if self.connect_gate:
            await self.connect_gate.wait()
        if self.refuse_connect:
            raise ConnectionError("refused")
        self.sessions.append(FakeSession(connected=False))
        for event in [*self.handshake, ev("interaction.connected")]:
            self.sessions[-1].queue.put_nowait(event)
        return self.sessions[-1]


async def settle():
    for _ in range(20):
        await asyncio.sleep(0)


@pytest.fixture
def run(monkeypatch):
    """接続済みのクライアントを渡してシナリオを実行する。"""
    monkeypatch.setattr(live_api_client, "RESUME_DELAYS", (0.0, 0.0))

    def _run(scenario, **config):
        async def main():
            sdk = FakeSdk()
            client = GeminiLiveApiClient(GeminiConfig(api_key="dummy", **config))
            client._create_sdk_client = lambda: sdk
            log = []
            client.set_audio_callback(lambda pcm: log.append(("audio", pcm)))
            client.set_turn_complete_callback(lambda: log.append("complete"))
            client.set_interrupted_callback(lambda: log.append("interrupted"))
            client.set_disconnect_callback(lambda: log.append("disconnected"))
            client.set_transcription_callback(lambda t: log.append(("text", t)))
            client.set_thought_callback(lambda t: log.append(("thought", t)))
            assert await client.connect(initial_context="前提")

            async def feed(*events):
                for e in events:
                    sdk.sessions[-1].queue.put_nowait(e)
                await settle()

            try:
                await asyncio.wait_for(scenario(client, sdk, log, feed), 10)
            finally:
                await client.disconnect()

        asyncio.run(main())

    return _run


@pytest.mark.parametrize(
    "name,expected",
    [
        (None, "gemini-live-1"),
        ("", "gemini-live-1"),
        ("gemini-3.8-live", "gemini-live-1"),
        ("gemini 3.8 flash live", "gemini-live-1"),
        ("gemini-3.8-live-extended-thinking", "gemini-live-1"),
        ("gemini-live-1", "gemini-live-1"),
        ("gemini-live-2", "gemini-live-2"),
    ],
)
def test_normalize_live_model_name(name, expected):
    assert normalize_live_model_name(name) == expected
    assert GeminiConfig(model=name).model == expected


def test_api_key_is_passed_explicitly(monkeypatch):
    """SDK は GOOGLE_API_KEY を優先するので、設定のキーを明示して渡すこと。"""
    monkeypatch.setenv("GOOGLE_API_KEY", "wrong")
    client = GeminiLiveApiClient(GeminiConfig(api_key="right"))
    assert client._create_sdk_client()._api_client.api_key == "right"


def test_create_params(run):
    async def scenario(client, sdk, log, feed):
        params = sdk.created[0]
        assert params["model"] == "gemini-live-1"
        assert params["store"] is False
        assert (params["input"], params["input_mode"]) == ("前提", "silent")
        assert params["tools"] == [{"type": "function", "name": "f", "parameters": {}}]
        generation = params["generation_config"]
        assert generation["thinking_level"] == "minimal"
        assert generation["speech_config"] == [{"voice": "Aoede", "language": "ja-JP"}]

    run(scenario, tools_config=[{"name": "f", "parameters": {}}])


def test_send_events(run):
    async def scenario(client, sdk, log, feed):
        await client.send_context("文脈")
        await client.send_turn("発話")
        await client.send_audio("QUJD")
        await client.send_image(b"jpeg")
        assert sdk.sessions[0].sent == [
            {"event_type": "input", "mode": "silent", "content": [{"type": "text", "text": "文脈"}]},
            {"event_type": "input", "mode": "immediate", "content": [{"type": "text", "text": "発話"}]},
            {"event_type": "input.audio.append", "data": "QUJD"},
            {
                "event_type": "input.video.append",
                "mime_type": "image/jpeg",
                "data": base64.b64encode(b"jpeg").decode(),
            },
        ]

    run(scenario)


def test_unserializable_payload_does_not_stall_later_sends(run):
    async def scenario(client, sdk, log, feed):
        session = sdk.sessions[0]
        original = session.send

        async def bad(event):
            raise TypeError("not JSON serializable")

        session.send = bad
        await client.send_context("x")
        session.send = original
        await client.send_turn("次")
        assert session.turns == ["次"]

    run(scenario)


def test_turn_lifecycle_and_transcript_filter(run):
    async def scenario(client, sdk, log, feed):
        await feed(IDLE)
        assert log == [], "音声を伴わない idle はターンの完了ではない"

        await client.send_turn("A")
        await feed(
            ev("output.audio.start"),
            ev("output.transcript.start", transcript_id="m", source="model"),
            ev("output.transcript.start", transcript_id="u", source="user"),
            ev("output.transcript.delta", transcript_id="u", text="利用者"),
            ev("output.transcript.delta", transcript_id="m", text="仮", transcription_type="interim"),
            ev("output.transcript.delta", transcript_id="m", text="確定"),
            audio(),
            ev("output.audio.stop"),
        )
        assert log == [("text", "確定"), ("audio", b"\x01\x02")]
        assert client.is_generating, "output.audio.stop はターンの終わりではない"
        await feed(IDLE, IDLE)
        assert log[2:] == ["complete"]
        assert not client.is_generating

    run(scenario)


def test_barge_in_discards_tail_of_cut_turn(run):
    """切った側の残りの音声を、新しいターンのものとして渡さないこと。"""

    async def scenario(client, sdk, log, feed):
        await client.send_turn("A")
        await feed(ev("output.audio.start"), audio(b"A1"))
        await client.send_turn("GOAL")
        assert sdk.sessions[0].turns == ["A", "GOAL"]
        await feed(audio(b"A2"), ev("output.interrupted"), ev("output.audio.start"), audio(b"G1"), IDLE)
        assert log == [("audio", b"A1"), "interrupted", ("audio", b"G1"), "complete"]

    run(scenario)


def test_late_idle_of_cut_turn_is_not_reported(run):
    """割り込みと自然終了がすれ違っても、新しいターンを完了扱いにしないこと。"""

    async def scenario(client, sdk, log, feed):
        await client.send_turn("A")
        await feed(ev("output.audio.start"), audio(b"A1"))
        await client.send_turn("GOAL")
        await feed(IDLE)
        assert "complete" not in log
        await feed(ev("output.audio.start"), audio(b"G1"), IDLE)
        assert log == [("audio", b"A1"), ("audio", b"G1"), "complete"]

    run(scenario)


def test_barge_in_before_audio_is_held_until_output_starts(run):
    """音声が始まる前の immediate は後ろに回されるので、始まってから送ること。"""

    async def scenario(client, sdk, log, feed):
        await client.send_turn("A")
        await client.send_turn("古い割り込み")
        await client.send_turn("GOAL")
        assert sdk.sessions[0].turns == ["A"]
        await feed(ev("output.audio.start"), audio(b"A1"))
        assert sdk.sessions[0].turns == ["A", "GOAL"]
        await feed(ev("output.interrupted"), ev("output.audio.start"), audio(b"G1"), IDLE)
        assert log == ["interrupted", ("audio", b"G1"), "complete"]

    run(scenario)


def test_held_turn_is_sent_when_no_audio_comes(run, monkeypatch):
    monkeypatch.setattr(live_api_client, "HELD_TURN_TIMEOUT", 0.05)

    async def scenario(client, sdk, log, feed):
        await client.send_turn("A")
        await client.send_turn("B")
        await feed(IDLE)  # 音声なしで終わった
        assert sdk.sessions[0].turns == ["A", "B"]
        await client.send_turn("C")  # B の応答がいつまでも来ない
        await asyncio.sleep(0.1)
        assert sdk.sessions[0].turns == ["A", "B", "C"]

    run(scenario)


def test_resume_keeps_same_interaction(run):
    async def scenario(client, sdk, log, feed):
        await client.send_turn("A")
        await feed(ev("output.audio.start"), audio(b"A1"), ev("interaction.requires_reconnection"))
        assert len(sdk.sessions) == 1, "発話の途中では切り替えない"
        await feed(IDLE)
        assert sdk.sessions[0].detached
        assert sdk.connected_ids == ["int_1", "int_1"]
        assert len(sdk.created) == 1, "初期コンテキストを送り直してはいけない"
        assert client.is_connected()
        await client.send_context("続き")
        assert len(sdk.sessions[1].sent) == 1
        assert "disconnected" not in log

    run(scenario)


def test_output_resumes_after_connection_loss_mid_turn(run):
    """再接続後は output.audio.start 無しで音声の続きが届く。"""

    async def scenario(client, sdk, log, feed):
        await client.send_turn("A")
        await feed(ev("output.audio.start"), audio(b"A1"), ConnectionError("lost"))
        assert not client.is_generating, "続きが来ないまま発話中に固まらないこと"
        await feed(audio(b"A2"), IDLE)
        assert log == [("audio", b"A1"), ("audio", b"A2"), "complete"]

    run(scenario)


def test_send_is_retried_after_connection_loss(run):
    async def scenario(client, sdk, log, feed):
        sdk.sessions[0].fail_send = True
        await client.send_turn("GOAL")
        await settle()
        assert sdk.sessions[1].turns == ["GOAL"]

    run(scenario)


def test_failed_resume_reports_disconnect_then_creates_new_session(run):
    async def scenario(client, sdk, log, feed):
        sdk.refuse_connect = True
        await feed(ConnectionError("lost"))
        await asyncio.sleep(0.05)
        assert log == ["disconnected"]
        assert not client.is_connected()
        await client.send_turn("届かない")  # 固まらずに戻ること

        sdk.refuse_connect = False
        assert await client.connect(initial_context="新しい前提")
        assert [p["input"] for p in sdk.created] == ["前提", "新しい前提"]
        assert sdk.connected_ids[-1] == "int_2"
        assert sdk.sessions[1].cancelled, "復帰できなかった古いセッションも取り消すこと"

    run(scenario)


def test_disconnect_cancels_interaction(run):
    async def scenario(client, sdk, log, feed):
        await client.disconnect()
        assert sdk.sessions[0].cancelled, "detach だけではサーバー側に残る"
        assert not client.is_connected()
        assert log == []

    run(scenario)


def test_function_call_roundtrip(run):
    async def scenario(client, sdk, log, feed):
        ended = []
        client.set_tool_call_callbacks(end_callback=lambda *a: ended.append(a))

        async def handler(name, args):
            if name == "bad":
                raise RuntimeError("失敗")
            return {"got": args}

        client.set_function_call_handler(handler)
        await feed(
            ev("function_call", call_id="1", name="ok", arguments={"a": 1}),
            ev("function_call", call_id="2", name="bad", arguments=None),
        )
        assert sdk.sessions[0].sent == [
            {"event_type": "function_result", "call_id": "1", "name": "ok",
             "is_error": False, "result": {"got": {"a": 1}}},
            {"event_type": "function_result", "call_id": "2", "name": "bad",
             "is_error": True, "result": {"error": "失敗"}},
        ]
        assert [e[4] for e in ended] == [None, "失敗"]

    run(scenario)


def test_only_thought_summaries_reach_thought_callback(run):
    async def scenario(client, sdk, log, feed):
        def step(kind, text):
            return ev("step.delta", delta=SimpleNamespace(type=kind, content=SimpleNamespace(text=text)))

        await feed(step("text", "本文"), step("thought_summary", "考え"))
        assert log == [("thought", "考え")]

    run(scenario)


def test_only_latest_turn_survives_reconnection(run, monkeypatch):
    """再接続中に溜まった要求は最新の1件だけを送り、旧ターンの idle にも惑わされないこと。"""
    monkeypatch.setattr(live_api_client, "RESUME_DELAYS", (0.05,))

    async def scenario(client, sdk, log, feed):
        await client.send_turn("A")
        await client.send_turn("B")  # A の応答待ちで保留
        sdk.handshake = [IDLE]  # 切れている間に A が終わっていた
        await feed(ConnectionError("lost"))
        await client.send_turn("C")
        await client.send_turn("D")
        await asyncio.sleep(0.1)
        assert sdk.sessions[1].turns == ["D"]
        await client.send_turn("E")
        assert sdk.sessions[1].turns == ["D"], "D の応答待ちなので保留する"
        await feed(ev("output.audio.start"))
        assert sdk.sessions[1].turns == ["D", "E"]

    run(scenario)


def test_disconnect_while_resuming_cancels_interaction(run, monkeypatch):
    monkeypatch.setattr(live_api_client, "RESUME_DELAYS", (5.0,))

    async def scenario(client, sdk, log, feed):
        await feed(ConnectionError("lost"))
        await client.disconnect()
        assert sdk.connected_ids == ["int_1", "int_1"]
        assert sdk.sessions[1].cancelled
        assert log == []

    run(scenario)


def test_disconnect_aborts_pending_connect_and_allows_restart(run):
    """接続待ちの間に停止して開始し直しても、セッションが二重にならないこと。"""

    async def scenario(client, sdk, log, feed):
        await client.disconnect()
        sdk.create_gate = asyncio.Event()
        stale = asyncio.create_task(client.connect(initial_context="古い"))
        await settle()
        await client.disconnect()
        assert await stale is False

        sdk.create_gate = None
        assert await client.connect(initial_context="新しい")
        assert len(sdk.sessions) == 2
        await client.send_turn("発話")
        assert sdk.sessions[1].turns == ["発話"]

    run(scenario)


def test_pending_send_does_not_leak_into_next_session(run, monkeypatch):
    """再接続待ちの送信が、停止後に作り直したセッションへ流れないこと。"""
    monkeypatch.setattr(live_api_client, "RESUME_DELAYS", (5.0,))

    async def scenario(client, sdk, log, feed):
        await feed(ConnectionError("lost"))
        pending = asyncio.create_task(client.send_context("前の試合"))
        await settle()
        await client.disconnect()
        assert await client.connect(initial_context="次の試合")
        await pending
        assert sdk.sessions[-1].sent == []

    run(scenario)


def test_resume_survives_detach_failure(run):
    async def scenario(client, sdk, log, feed):
        async def broken():
            raise OSError("already closed")

        sdk.sessions[0].detach = broken
        await feed(ConnectionError("lost"))
        await client.send_context("続き")
        assert len(sdk.sessions[1].sent) == 1

    run(scenario)


def test_app_stop_aborts_pending_start_and_allows_restart():
    """接続待ちの開始処理を停止で打ち切り、すぐに開始し直せること。"""
    from ssl_auto_streamer.app import CommentaryApp

    async def main():
        app = CommentaryApp(
            {
                "gemini": {"api_key": "dummy"},
                "web": {"enabled": False},
                "audio": {"output_mode": "off"},
                "ai_logger": {"enabled": False},
            }
        )
        sdk = FakeSdk()
        sdk.create_gate = asyncio.Event()
        app._gemini_client._create_sdk_client = lambda: sdk

        start = asyncio.create_task(app.start_streaming())
        await settle()
        stop = asyncio.create_task(app.stop_streaming())
        await settle()
        sdk.create_gate = None
        assert await app.start_streaming()
        assert await start is False
        await stop
        assert app._streaming
        assert len(sdk.sessions) == 1
        await app.stop_streaming()
        assert not app._streaming

    asyncio.run(asyncio.wait_for(main(), 10))


def test_aborted_connect_cancels_created_interaction(run):
    """作成後、接続の確立を待つ間に打ち切っても、サーバー側に残さないこと。"""

    async def scenario(client, sdk, log, feed):
        await client.disconnect()
        sdk.connect_gate = asyncio.Event()
        pending = asyncio.create_task(client.connect())
        await settle()
        sdk.connect_gate = None
        client.abort_connect()
        assert await pending is False
        assert sdk.connected_ids[-1] == "int_2"
        assert sdk.sessions[-1].cancelled

    run(scenario)


def test_new_turn_is_heard_when_interrupted_event_is_lost(run):
    """割り込みの直後に切断され、通知が失われても、新しいターンを捨てないこと。"""

    async def scenario(client, sdk, log, feed):
        await client.send_turn("A")
        await feed(ev("output.audio.start"), audio(b"A1"))
        await client.send_turn("GOAL")
        await feed(ConnectionError("lost"))
        await feed(audio(b"G1"), IDLE)
        assert log == [("audio", b"A1"), ("audio", b"G1"), "complete"]

    run(scenario)


def test_app_stop_does_not_wait_for_blocked_send(monkeypatch):
    """スケジューラが再接続待ちの送信を抱えていても、すぐに停止できること。"""
    from ssl_auto_streamer.app import CommentaryApp
    from ssl_auto_streamer.commentary.speech_scheduler import SpeechRequest

    monkeypatch.setattr(live_api_client, "RESUME_DELAYS", (30.0,))

    async def main():
        app = CommentaryApp(
            {
                "gemini": {"api_key": "dummy"},
                "web": {"enabled": False},
                "audio": {"output_mode": "off"},
                "ai_logger": {"enabled": False},
            }
        )
        sdk = FakeSdk()
        app._gemini_client._create_sdk_client = lambda: sdk
        assert await app.start_streaming()
        sdk.sessions[0].queue.put_nowait(ConnectionError("lost"))
        await settle()
        submit = asyncio.create_task(
            app._scheduler.submit(SpeechRequest("STOP", 1, {"event": {"type": "STOP"}}))
        )
        await settle()
        assert not submit.done()
        await asyncio.wait_for(app.stop_streaming(), 1.0)
        await submit

    asyncio.run(asyncio.wait_for(main(), 5))
