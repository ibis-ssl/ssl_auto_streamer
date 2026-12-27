from ssl_auto_streamer.commentary.prompts import PromptBuilder, build_knowledge
from ssl_auto_streamer.statler import WorldModelWriter


def _ssl_rules():
    return {
        "basic_info": {
            "field_size": "test field",
            "robot_limits": "test robot limits",
            "match_duration": "test duration",
            "ball_speed_limit": 6.5,
            "robot_speed_in_stop": 1.5,
        },
        "fouls": {},
        "set_plays": {},
    }


def _team_profiles():
    return {
        "profiles": {
            "ibis": {
                "reading": "アイビス",
                "style": "勢い",
            }
        },
        "default_profile": {
            "reading": "不明なチーム",
            "style": "不明",
        },
    }


def test_knowledge_includes_tournament_context_when_provided():
    tournament_context = {
        "tournament": {"name": "RoboCup Japan Open 2026"},
        "round_robin": {
            "ranking_policy": "掲載済み結果から順位計算しない",
            "results": [
                {
                    "team_a": "ibis",
                    "team_b": "ZUNOH Robotics",
                    "score_a": 6,
                    "score_b": 0,
                }
            ],
        },
    }

    context = build_knowledge(
        _ssl_rules(),
        _team_profiles(),
        blue_team_name="ibis",
        tournament_context=tournament_context,
    )

    assert context["tournament_context"] == tournament_context
    assert context["tournament_context"]["round_robin"]["results"][0]["score_a"] == 6


def test_knowledge_omits_tournament_context_when_not_provided():
    context = build_knowledge(_ssl_rules(), _team_profiles())

    assert "tournament_context" not in context


def test_tournament_context_does_not_require_calculated_standings():
    tournament_context = {
        "round_robin": {
            "ranking_policy": "掲載済み結果から順位計算しない",
            "results": [],
        }
    }

    context = build_knowledge(
        _ssl_rules(),
        _team_profiles(),
        tournament_context=tournament_context,
    )

    assert "standings" not in context["tournament_context"]
    assert "points" not in context["tournament_context"]["round_robin"]


def test_knowledge_keeps_rule_limits_separate_from_actual_count():
    context = build_knowledge(_ssl_rules(), _team_profiles())

    assert context["ssl_rules"]["robot_limits"] == "test robot limits"
    assert "robots_on_field" not in context["ssl_rules"]


def test_briefing_carries_actual_robot_counts_and_history():
    """ルール上の上限ではなく実際の台数を渡し、途中からでも続けられるようにする。"""
    writer = WorldModelWriter()
    prompts = PromptBuilder(writer, "規則", _ssl_rules(), _team_profiles())
    assert '"robots_on_field": {"blue": null, "yellow": null}' in prompts.briefing()
    assert "robots_on_field" not in prompts.instructions()

    writer.add_event("SHOT", {"ball_speed": 5.0, "metadata": {"team": "blue"}})
    assert "SHOT" in prompts.briefing()


def test_instructions_follow_team_names_only():
    writer = WorldModelWriter()
    prompts = PromptBuilder(writer, "規則", _ssl_rules(), _team_profiles())
    before = prompts.instructions()
    assert before.startswith("規則")
    writer.add_event("SHOT", {"ball_speed": 5.0})
    assert prompts.instructions() == before, "試合の進行では変わらない"
    writer._blue_team_name = "ibis"
    assert "アイビス" in prompts.instructions()
