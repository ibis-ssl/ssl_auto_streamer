import asyncio
import json
from unittest.mock import MagicMock

import yaml

from ssl_auto_streamer.web.server import WebServer


def test_push_transcription_includes_turn_id(tmp_path):
    server = WebServer(
        host="127.0.0.1",
        port=0,
        writer=object(),
        config={},
        config_dir=tmp_path,
    )
    broadcast_messages = []

    async def fake_broadcast(msg):
        broadcast_messages.append(msg)

    server._broadcast = fake_broadcast
    server._fire_and_forget = MagicMock()

    server.push_transcription("ロボドラゴンズ対アイビス", turn_id="turn_123")
    assert server._fire_and_forget.call_count == 1
    coro = server._fire_and_forget.call_args[0][0]
    coro.close()

    server.push_transcription("後半開始")
    assert server._fire_and_forget.call_count == 2
    coro = server._fire_and_forget.call_args[0][0]
    coro.close()


class _Operator:
    def __init__(self):
        self.calls = []

    async def operator_text(self, text):
        self.calls.append(("text", text))
        return True

    async def mic_start(self):
        self.calls.append("start")
        return True

    async def mic_append(self, data):
        self.calls.append(("audio", data))

    async def mic_end(self):
        self.calls.append("end")


def test_operator_input_and_audio_report_over_websocket(tmp_path):
    """手動入力は operator に渡り、話している途中で画面を閉じてもマイクが終わること。"""
    from aiohttp.test_utils import TestClient, TestServer

    async def main():
        operator, discarded = _Operator(), []
        server = WebServer(
            host="127.0.0.1",
            port=0,
            writer=MagicMock(get_team_names=lambda: ("a", "b")),
            config={},
            config_dir=tmp_path,
            operator=operator,
            on_audio_discarded=lambda turn_id, ms: discarded.append((turn_id, ms)),
        )
        server._build_state_message = lambda: {"type": "state"}
        async with TestClient(TestServer(server._app)) as client:
            ws = await client.ws_connect("/ws")
            other = await client.ws_connect("/ws")
            await ws.send_str("壊れた JSON")
            await ws.send_json({"type": "audio_output_subscribe", "enabled": True})
            await ws.send_json({"type": "user_text", "text": " 質問 "})
            await ws.send_json({"type": "audio_discarded", "turn_id": "t1", "discarded_ms": 5})
            await ws.send_json({"type": "audio_start"})
            await ws.send_json({"type": "audio_chunk", "data": "QUJD"})
            await asyncio.sleep(0.05)
            await other.send_json({"type": "audio_start"})  # 割り込めない
            await other.send_json({"type": "audio_end"})
            await asyncio.sleep(0.05)
            server.push_audio_control("clear", turn_id="t1")
            server.push_turn_end("t1", "interrupted")
            got = {}
            while "turn_end" not in got:
                message = await ws.receive_json(timeout=2)
                got[message["type"]] = message
            assert got["output_audio_control"]["turn_id"] == "t1"
            assert got["turn_end"]["outcome"] == "interrupted"
            await ws.close()
            await asyncio.sleep(0.05)
        assert operator.calls == [("text", "質問"), "start", ("audio", "QUJD"), "end"]
        assert discarded == [("t1", 5.0)]

    asyncio.run(main())


def test_post_config_never_writes_api_keys_to_yaml(tmp_path):
    """環境変数由来のキーも画面で入力したキーも、git 管理下の YAML に残さない。"""
    config = {
        "gemini": {"api_key": "env-secret", "model": "old-model"},
        "analysis_agent": {"api_key": "agent-secret"},
    }
    server = WebServer(
        host="127.0.0.1",
        port=0,
        writer=object(),
        config=config,
        config_dir=tmp_path,
    )

    class _Request:
        def __init__(self, body):
            self._body = body

        async def json(self):
            return self._body

    def post(body):
        response = asyncio.run(server._handle_post_config(_Request(body)))
        return json.loads(response.text)

    result = post({"gemini": {"model": "new-model"}})
    text = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    assert "secret" not in text
    assert yaml.safe_load(text)["gemini"] == {"api_key": "", "model": "new-model"}
    # 保存用のコピーだけを空にし、実行中の設定は壊さない
    assert config["gemini"]["api_key"] == "env-secret"
    assert config["analysis_agent"]["api_key"] == "agent-secret"
    assert result["warnings"] == []

    result = post({"gemini": {"api_key": "typed-secret"}})
    assert "secret" not in (tmp_path / "config.yaml").read_text(encoding="utf-8")
    assert result["restart_required"] == []
    assert "GEMINI_API_KEY" in result["warnings"][0]
