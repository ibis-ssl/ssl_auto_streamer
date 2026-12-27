import asyncio
import json
from unittest.mock import MagicMock

import yaml

from ssl_auto_streamer.web.server import WebServer


class _FakeGeminiClient:
    def is_connected(self):
        return False


def test_push_transcription_includes_turn_id(tmp_path):
    server = WebServer(
        host="127.0.0.1",
        port=0,
        writer=object(),
        gemini_client=_FakeGeminiClient(),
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


def test_push_turn_complete(tmp_path):
    server = WebServer(
        host="127.0.0.1",
        port=0,
        writer=object(),
        gemini_client=_FakeGeminiClient(),
        config={},
        config_dir=tmp_path,
    )
    server._fire_and_forget = MagicMock()

    server.push_turn_complete(turn_id="turn_456")
    assert server._fire_and_forget.call_count == 1
    coro = server._fire_and_forget.call_args[0][0]
    coro.close()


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
        gemini_client=_FakeGeminiClient(),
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
    assert "GEMINI_API_KEY" in result["warnings"][0]
