# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Unit tests for the analysis agent, function handler and commentary flow."""

import asyncio
from types import SimpleNamespace

from ssl_auto_streamer.commentary.prompts import EVENT_PRIORITIES, EVENT_TEMPLATES, PromptBuilder
from ssl_auto_streamer.gemini import analysis_agent
from ssl_auto_streamer.gemini.analysis_agent import AnalysisAgent
from ssl_auto_streamer.gemini.function_handler import FunctionHandler
from ssl_auto_streamer.statler.world_model_writer import WorldModelWriter


class FakeAnalysisSdk:
    """1回目はツールを呼び、2回目で答える通常の Interactions API。"""

    def __init__(self, error=None):
        self.requests = []
        self.error = error
        self.aio = SimpleNamespace(interactions=self, aclose=self._aclose)

    async def _aclose(self):
        pass

    async def create(self, **params):
        self.requests.append({**params, "input": list(params["input"])})
        if self.error:
            raise self.error
        if len(self.requests) == 1:
            step = SimpleNamespace(
                type="function_call", id="c1", name="get_match_stats", arguments={}
            )
            return SimpleNamespace(steps=[step], output_text="", status="requires_action")
        return SimpleNamespace(steps=[], output_text=" 青が優勢 ", status="completed")


def _analyze(sdk, monkeypatch, **config):
    monkeypatch.setattr(analysis_agent, "create_client", lambda key: sdk)
    writer = WorldModelWriter()

    async def main():
        agent = AnalysisAgent(
            writer=writer,
            config=config,
            get_api_key=lambda: "SECRET-KEY",
            tool_declarations=[{"name": "get_match_stats", "parameters": {}}],
            tool_executor=FunctionHandler(writer).handle,
        )
        try:
            return (await agent.analyze("momentum"))["analysis"]
        finally:
            await agent.close()

    return asyncio.run(main())


def test_analysis_agent_answers_tool_calls_statelessly(monkeypatch):
    """試合データをサーバーに残さず、履歴を渡し直してツールの往復を続けること。"""
    sdk = FakeAnalysisSdk()
    assert _analyze(sdk, monkeypatch) == "青が優勢"
    first, second = sdk.requests
    assert first["model"] == "gemini-3.5-flash-lite"
    assert first["store"] is second["store"] is False
    assert first["tools"] == [{"type": "function", "name": "get_match_stats", "parameters": {}}]
    assert second["input"][0] == first["input"][0]
    assert second["input"][1].type == "function_call"
    assert second["input"][2]["call_id"] == "c1"
    assert "blue" in second["input"][2]["result"]


def test_analysis_agent_failure_falls_back_without_leaking_key(monkeypatch, caplog):
    sdk = FakeAnalysisSdk(error=RuntimeError("429"))
    assert "続いている" in _analyze(sdk, monkeypatch)
    assert "429" in caplog.text
    assert "SECRET-KEY" not in caplog.text


def test_analysis_agent_time_limit_covers_the_whole_loop(monkeypatch):
    sdk = FakeAnalysisSdk()
    original = sdk.create

    async def slow(**params):
        await asyncio.sleep(0.15)
        return await original(**params)

    sdk.create = slow
    assert "続いている" in _analyze(sdk, monkeypatch, timeout_seconds=0.2)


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


def test_analysis_prompt_lets_the_model_choose_its_angle():
    writer = WorldModelWriter()
    message = PromptBuilder(writer).analysis()
    assert "自律" in message["instruction"]
    assert "play_situation" in message["situation"]
    writer.add_event("GOAL", {"metadata": {"by_team": "blue"}})
    assert PromptBuilder(writer).analysis()["highlight"]["type"] == "GOAL"


def test_goal_under_review_is_not_called_early():
    writer = WorldModelWriter()
    writer.add_event("POSSIBLE_GOAL", {"metadata": {"by_team": "blue"}})
    message = PromptBuilder(writer).analysis()
    assert "VAR" in message["instruction"]
    assert "highlight" not in message, "判定前の得点を、決まったこととして渡さない"
    assert EVENT_PRIORITIES["POSSIBLE_GOAL"] == 3


def test_event_message_carries_play_phase():
    """実況の文体（単語か文章か）を切り替える手がかりを、どの発話にも載せる。"""
    writer = WorldModelWriter()
    prompts = PromptBuilder(writer)
    writer._play_situation_name = "NORMAL_START"
    assert prompts.event("SHOT", {})["situation"]["play_phase"] == "INPLAY"
    writer._play_situation_name = "STOP"
    assert prompts.event("STOP", {})["situation"]["play_phase"] == "STOPPED"


def test_inplay_instructions_do_not_demand_robot_ids():
    """機体番号は視聴者が追えないので、実況中のテンプレートから要求しない。"""
    for event_type in ("SHOT", "FAST_SHOT", "SAVE", "INTERCEPTION", "COLLISION"):
        instruction = EVENT_TEMPLATES[event_type]["instruction"]
        assert "言わない" in instruction, event_type
        assert "IDを" not in instruction, event_type


def test_instructions_are_front_loaded():
    """断ち切られても要点が残るよう、テンプレートは必ず先頭の一言を指定する。"""
    # 状況を1語で言うだけのイベント（STOP/HALT など）には前後関係が無いので対象外。
    exempt = {"STOP", "HALT", "PREPARED", "POSSIBLE_GOAL", "INPLAY_START"}
    for event_type, template in EVENT_TEMPLATES.items():
        if event_type in exempt:
            continue
        instruction = template["instruction"]
        assert (
            "最初のひと息" in instruction
            or "先頭" in instruction
            or "単語で言い切る" in instruction
        ), event_type
