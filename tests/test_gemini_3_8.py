# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Unit tests for Gemini 3.8 Live & 3.5 Flash-Lite integration."""

from ssl_auto_streamer.gemini.live_api_client import (
    GeminiConfig,
    GeminiLiveApiClient,
    normalize_live_model_name,
)
from ssl_auto_streamer.gemini.analysis_agent import AnalysisAgent
from ssl_auto_streamer.gemini.function_handler import FunctionHandler
from ssl_auto_streamer.statler.world_model_writer import WorldModelWriter


def test_normalize_live_model_name():
    """Verify normalization of user/config model strings."""
    assert normalize_live_model_name(None) == "gemini-3.8-live"
    assert normalize_live_model_name("") == "gemini-3.8-live"
    assert normalize_live_model_name("gemini-3.8-live") == "gemini-3.8-live"
    assert normalize_live_model_name("gemini-3.8-flash-live") == "gemini-3.8-live"
    assert (
        normalize_live_model_name("gemini-3.8-flash-live-preview") == "gemini-3.8-live"
    )
    assert normalize_live_model_name("gemini 3.8 flash live") == "gemini-3.8-live"
    assert (
        normalize_live_model_name("gemini-3.8-live-extended-thinking")
        == "gemini-3.8-live-extended-thinking"
    )


def test_gemini_config_defaults():
    """Verify GeminiConfig has optimal 3.8 Live defaults."""
    cfg = GeminiConfig()
    assert cfg.model == "gemini-3.8-live"
    assert cfg.output_transcription is True
    assert cfg.language_code == "ja-JP"


def test_analysis_agent_defaults():
    """Verify AnalysisAgent defaults to gemini-3.5-flash-lite."""
    writer = WorldModelWriter()
    agent = AnalysisAgent(writer=writer, config={})
    assert agent._model == "gemini-3.5-flash-lite"
    assert agent._timeout == 5


def test_function_handler_new_tools():
    """Verify get_field_geometry, get_team_profile, and get_ssl_rule."""
    writer = WorldModelWriter()
    team_profiles = {
        "profiles": {
            "ibis": {
                "reading": "アイビス",
                "country": "日本",
                "style": "パス主体",
            },
            "TIGERs Mannheim": {
                "reading": "タイガース",
                "style": "精密パス",
            },
        }
    }
    ssl_rules = {
        "basic_info": {
            "ball_speed_limit": 6.5,
            "robot_speed_in_stop": 1.5,
        },
        "fouls": {
            "BOT_KICKED_BALL_TOO_FAST": {
                "name_jp": "ボール速度超過",
                "description": "ボールを6.5m/s以上で蹴る",
                "penalty": "STOP後フリーキック",
            }
        },
    }

    handler = FunctionHandler(
        writer=writer,
        team_profiles=team_profiles,
        ssl_rules=ssl_rules,
    )

    # 1. get_field_geometry
    geom = handler.handle("get_field_geometry", {})
    assert "field_length_m" in geom
    assert "field_width_m" in geom
    assert "goal_width_m" in geom

    # 2. get_team_profile
    profile = handler.handle("get_team_profile", {"team": "all"})
    assert "blue" in profile
    assert "yellow" in profile

    # 3. get_ssl_rule with specific key
    rule_detail = handler.handle(
        "get_ssl_rule", {"rule_key": "BOT_KICKED_BALL_TOO_FAST"}
    )
    assert rule_detail.get("name_jp") == "ボール速度超過"

    # 4. get_ssl_rule without key (summary)
    rule_summary = handler.handle("get_ssl_rule", {})
    assert "basic_info" in rule_summary
    assert len(rule_summary.get("foul_types", [])) > 0


def test_live_api_thought_handling():
    """Verify that thought parts trigger thought_callback and not text_callback."""
    client = GeminiLiveApiClient()

    received_texts = []
    received_thoughts = []
    client.set_text_callback(lambda t: received_texts.append(t))
    client.set_thought_callback(lambda t: received_thoughts.append(t))

    # Simulate server response with thought and text parts
    data = {
        "serverContent": {
            "modelTurn": {
                "parts": [
                    {
                        "thought": True,
                        "text": "相手ロボットがパスコースを切っているため、右サイドの展開を予測する。",
                    },
                    {"text": "青チームが素早くパスを回します。"},
                ]
            }
        }
    }

    client._handle_response(data)

    assert len(received_thoughts) == 1
    assert "相手ロボットがパスコースを切っている" in received_thoughts[0]
    assert len(received_texts) == 1
    assert "青チームが素早くパスを回します" in received_texts[0]


def test_visual_streamer_rendering():
    """Verify FieldVisualStreamer generates valid JPEG image bytes from game state."""
    from ssl_auto_streamer.gemini.visual_streamer import (
        FieldVisualStreamer,
        PIL_AVAILABLE,
    )
    from ssl_auto_streamer.statler.world_model_writer import RobotSnapshot

    assert PIL_AVAILABLE is True

    writer = WorldModelWriter()
    # Add dummy robot and ball data
    writer._current_ball_pos = (1.2, -0.5, 0.0)
    writer._current_ball_vel = (2.0, 1.0, 0.0)
    writer._robot_snapshots_blue[3] = RobotSnapshot(
        robot_id=3,
        team="blue",
        position=(-1.0, 0.5, 0.78),
        velocity=(1.0, 0.0),
        is_available=True,
        has_ball_contact=True,
    )
    writer._robot_snapshots_yellow[0] = RobotSnapshot(
        robot_id=0,
        team="yellow",
        position=(4.0, 0.0, 3.14),
        velocity=(0.0, 0.0),
        is_available=True,
        has_ball_contact=False,
    )

    streamer = FieldVisualStreamer(writer, width=320, height=240, jpeg_quality=70)
    assert streamer.is_available is True

    frame_bytes = streamer.render_frame_bytes()
    assert frame_bytes is not None
    assert len(frame_bytes) > 500
    # JPEG magic bytes: 0xFF, 0xD8, 0xFF
    assert frame_bytes[:3] == b"\xff\xd8\xff"
    assert streamer.get_last_frame() == frame_bytes


def test_live_api_client_send_image():
    """Verify GeminiLiveApiClient.send_image sends correct realtime_input payload."""
    import asyncio
    import json

    async def _test():
        client = GeminiLiveApiClient(GeminiConfig(api_key="dummy_key"))
        client._connected = True

        sent_messages = []

        class MockWs:
            async def send(self, data):
                sent_messages.append(data)

        client._ws = MockWs()

        dummy_image = b"\xff\xd8\xff\xe0dummy_jpeg_bytes"
        await client.send_image(dummy_image, mime_type="image/jpeg")

        assert len(sent_messages) == 1
        payload = json.loads(sent_messages[0])
        assert "realtime_input" in payload
        chunks = payload["realtime_input"]["media_chunks"]
        assert len(chunks) == 1
        assert chunks[0]["mime_type"] == "image/jpeg"
        import base64

        decoded = base64.b64decode(chunks[0]["data"])
        assert decoded == dummy_image

    asyncio.run(_test())


def test_switch_model():
    """Verify switch_model updates client config."""
    import asyncio

    async def _test():
        client = GeminiLiveApiClient(GeminiConfig(model="gemini-3.8-live"))
        assert client._config.model == "gemini-3.8-live"

        await client.switch_model("gemini-3.8-live-extended-thinking")
        assert client._config.model == "gemini-3.8-live-extended-thinking"

    asyncio.run(_test())


def test_scheduler_gates_speech_and_allows_goal_barge_in():
    """発話中は喋らせず、得点だけが割り込むこと。

    旧実装は barge_in=auto のとき発話中でも即送信していた。Live API は新しい turn を
    受け取った時点で生成中のターンを切るので、これが中断の直接の原因だった。
    """
    import asyncio
    from ssl_auto_streamer.app import CommentaryApp
    from ssl_auto_streamer.event_detector import DetectedEvent

    async def _test():
        config = {
            "gemini": {"api_key": "dummy"},
            "commentary": {
                "barge_in": "scheduler",
                "chain_hold_window": 0.05,
                "max_chain_hold": 0.1,
            },
            "web": {"enabled": False},
        }
        app = CommentaryApp(config)

        app._connected = True
        app._streaming = True
        app._gemini_client._is_generating = True  # 発話中を模擬

        sent = []

        async def mock_send_reflex(payload, priority):
            sent.append((payload, priority))

        app._send_reflex = mock_send_reflex
        app._scheduler.start()

        def fire(event_type, **meta):
            app._on_detected_event(
                DetectedEvent(
                    event_type=event_type,
                    position=(0.0, 0.0),
                    ball_speed=0.0,
                    confidence=1.0,
                    metadata=meta,
                )
            )

        # 発話中に届いた通常イベントは、送信されずに保留される
        fire("PASS")
        await asyncio.sleep(0.3)
        assert sent == [], "発話中に turn を送ると、その発話自身が切られる"

        # 得点は発話中でも即座に割り込む
        fire("GOAL", by_team="blue")
        await asyncio.sleep(0.1)
        assert len(sent) == 1, "GOAL は待たせてはいけない"

        # バージインで切られた「古いターン」の完了通知が遅れて届いても、
        # 今要求したばかりの GOAL 実況のガードを解除してはいけない。
        # 解除すると、鳴り出す前のゴール実況をさらに潰すことになる。
        # 実クライアントは interrupted / turnComplete の受信時に is_generating を
        # False にするので、そこまで含めて再現する。
        app._gemini_client._is_generating = False
        app._on_gemini_interrupted()
        app._on_turn_complete()
        fire("STOP")
        await asyncio.sleep(0.3)
        assert len(sent) == 1, (
            "切られた側の完了通知で、新しい要求のガードが外れている"
        )

        # 応答が返らないうちは、次の turn も送らない
        # （Gemini は応答開始まで1秒前後かかり、その間に送ると即座に切られる）
        fire("PASS")
        await asyncio.sleep(0.3)
        assert len(sent) == 1, "応答待ちの間に turn を送ってはいけない"

        # 音声が実際に返り、そのターンが完了すれば次を喋れるようになる
        app._on_audio_received(b"\x00" * 1000)
        app._on_turn_complete()
        fire("HALT")
        await asyncio.sleep(0.3)
        assert len(sent) == 2

        await app._scheduler.stop()

    asyncio.run(_test())


def test_setplay_chain_is_narrated_as_one_turn():
    """ファール→ストップ→ボールプレイスメントが1本の実況にまとまること。"""
    import asyncio
    import json
    from ssl_auto_streamer.app import CommentaryApp
    from ssl_auto_streamer.event_detector import DetectedEvent

    async def _test():
        config = {
            "gemini": {"api_key": "dummy"},
            "commentary": {
                "barge_in": "scheduler",
                "chain_hold_window": 0.1,
                "max_chain_hold": 1.0,
            },
            "web": {"enabled": False},
        }
        app = CommentaryApp(config)
        app._connected = True
        app._streaming = True

        sent = []

        async def mock_send_reflex(payload, priority):
            sent.append(json.loads(payload))

        app._send_reflex = mock_send_reflex
        app._scheduler.start()

        for event_type in ("FOUL", "STOP", "BALL_PLACEMENT"):
            app._on_detected_event(
                DetectedEvent(
                    event_type=event_type,
                    position=(0.0, 0.0),
                    ball_speed=0.0,
                    confidence=1.0,
                    metadata={"by_team": "blue"},
                )
            )
            await asyncio.sleep(0.02)

        await asyncio.sleep(0.5)
        await app._scheduler.stop()

        assert len(sent) == 1, f"連鎖は1本にまとまるべき: {sent}"
        assert sent[0]["mode"] == "reflex_chain"
        assert sent[0]["steps"] == ["FOUL", "STOP", "BALL_PLACEMENT"]

    asyncio.run(_test())


def test_autonomous_commentary_reader():
    """Verify generate_analysis generates autonomous payloads when requested."""
    writer = WorldModelWriter()
    from ssl_auto_streamer.statler.world_model_reader import WorldModelReader

    reader = WorldModelReader(writer)

    # 1. Autonomous mode
    auto_req = reader.generate_analysis(autonomous=True)
    assert auto_req is not None
    assert auto_req.event_data is not None
    assert auto_req.event_data.get("mode") == "analyst"
    assert "自律" in auto_req.event_data.get("instruction", "")
    assert "play_situation" in auto_req.event_data.get("context", {})

    # 2. Rule-based mode (backward compatibility, requires highlights or recent_events)
    writer.add_event("PASS", {})
    rule_req = reader.generate_analysis(autonomous=False)
    assert rule_req is not None
    assert rule_req.event_data is not None
    assert rule_req.event_data.get("analysis_type") in (
        "team_introduction",
        "game_summary",
    )


def test_autonomous_commentary_app_integration():
    """Verify CommentaryApp triggers autonomous commentary on stop events."""
    import asyncio
    import json
    from ssl_auto_streamer.app import CommentaryApp
    from ssl_auto_streamer.event_detector import DetectedEvent

    async def _test():
        config = {
            "gemini": {"api_key": "dummy"},
            "commentary": {
                "mode": "auto",
                "barge_in": "scheduler",
                "chain_hold_window": 0.05,
                "max_chain_hold": 0.1,
            },
            "web": {"enabled": False},
        }
        app = CommentaryApp(config)
        assert app._commentary_mode == "auto"

        app._connected = True
        app._streaming = True

        sent_payloads = []

        async def mock_send_reflex(payload, priority):
            sent_payloads.append((payload, priority))

        app._send_reflex = mock_send_reflex
        app._scheduler.start()

        # Trigger a stoppage event (STOP)
        stop_ev = DetectedEvent(
            event_type="STOP",
            position=(0.0, 0.0),
            ball_speed=0.0,
            confidence=1.0,
            metadata={"command": "STOP"},
        )
        app._on_detected_event(stop_ev)
        # 連鎖の後続を待つホールド窓が閉じるまで待つ
        await asyncio.sleep(0.4)

        assert len(sent_payloads) == 1
        payload_str, priority = sent_payloads[0]
        payload = json.loads(payload_str)
        assert "event" in payload
        assert payload["event"]["data"].get("autonomous_analysis") is True
        assert "一時停止" in payload["event"]["data"].get("instruction", "")

        # Test Web config update updates _commentary_mode
        app._on_web_config_update({"commentary": {"mode": "rule_based"}})
        assert app._commentary_mode == "rule_based"

        await app._scheduler.stop()

    asyncio.run(_test())


def test_reflex_payload_carries_play_phase():
    """実況の文体（単語か文章か）を切り替える手がかりを reflex にも載せる。"""
    import json as _json

    from ssl_auto_streamer.statler.world_model_reader import WorldModelReader

    writer = WorldModelWriter()
    reader = WorldModelReader(writer)

    writer._play_situation_name = "NORMAL_START"
    req = reader.generate_reflex("SHOT", {"confidence": 1.0})
    payload = _json.loads(reader.to_gemini_json(req))
    assert payload["context"]["play_phase"] == "INPLAY"

    writer._play_situation_name = "STOP"
    req = reader.generate_reflex("STOP", {})
    payload = _json.loads(reader.to_gemini_json(req))
    assert payload["context"]["play_phase"] == "STOPPED"


def test_inplay_reflex_instructions_do_not_demand_robot_ids():
    """機体番号は視聴者が追えないので、実況中のテンプレートから要求しない。"""
    from ssl_auto_streamer.statler.world_model_reader import WorldModelReader

    writer = WorldModelWriter()
    reader = WorldModelReader(writer)

    for event_type in ("SHOT", "FAST_SHOT", "SAVE", "INTERCEPTION", "COLLISION"):
        instruction = reader._reflex_templates[event_type]["instruction"]
        assert "言わない" in instruction, event_type
        assert "IDを" not in instruction, event_type


def test_reflex_instructions_are_front_loaded():
    """断ち切られても要点が残るよう、テンプレートは必ず先頭の一言を指定する。"""
    from ssl_auto_streamer.statler.world_model_reader import WorldModelReader

    writer = WorldModelWriter()
    reader = WorldModelReader(writer)

    # 状況を1語で言うだけのイベント（STOP/HALT など）には前後関係が無いので対象外。
    exempt = {"STOP", "HALT", "PREPARED", "POSSIBLE_GOAL", "INPLAY_START"}
    for event_type, template in reader._reflex_templates.items():
        if event_type in exempt:
            continue
        instruction = template["instruction"]
        assert (
            "最初のひと息" in instruction
            or "先頭" in instruction
            or "単語で言い切る" in instruction
        ), event_type
