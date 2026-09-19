from ssl_auto_streamer.ssl import ssl_vision_detection_tracked_pb2 as tracked_pb
from ssl_auto_streamer.ssl import ssl_vision_geometry_pb2 as geometry_pb
from ssl_auto_streamer.ssl import ssl_gc_referee_message_pb2 as referee_pb
from ssl_auto_streamer.statler.world_model_reader import WorldModelReader
from ssl_auto_streamer.statler.world_model_writer import WorldModelWriter


def _tracked_frame(robot_visibility=None):
    frame = tracked_pb.TrackedFrame()
    frame.frame_number = 1
    frame.timestamp = 1.0

    ball = frame.balls.add()
    ball.pos.x = 1.2
    ball.pos.y = -0.4
    ball.pos.z = 0.0
    ball.vel.x = 0.0
    ball.vel.y = 0.0
    ball.vel.z = 0.0

    robot = frame.robots.add()
    robot.robot_id.id = 3
    robot.robot_id.team = 2
    robot.pos.x = 0.5
    robot.pos.y = 0.25
    robot.orientation = 0.1
    robot.vel.x = 0.0
    robot.vel.y = 0.0
    robot.vel_angular = 0.0
    if robot_visibility is not None:
        robot.visibility = robot_visibility

    return frame


def test_tracker_robot_without_visibility_is_rendered_on_field():
    writer = WorldModelWriter()

    writer.update_from_tracker(_tracked_frame())

    snapshot = writer.get_field_snapshot_data()
    assert len(snapshot["robots_blue"]) == 1
    assert snapshot["robots_blue"][0]["id"] == 3
    assert snapshot["robots_blue"][0]["x"] == 0.5
    assert snapshot["robots_blue"][0]["y"] == 0.25


def test_tracker_robot_with_explicit_low_visibility_is_hidden():
    writer = WorldModelWriter()

    writer.update_from_tracker(_tracked_frame(robot_visibility=0.0))

    snapshot = writer.get_field_snapshot_data()
    assert snapshot["robots_blue"] == []


def test_field_snapshot_includes_geometry_dimensions():
    writer = WorldModelWriter()
    geometry = geometry_pb.SSL_GeometryData()
    geometry.field.field_length = 9000
    geometry.field.field_width = 6000
    geometry.field.goal_width = 1000
    geometry.field.goal_depth = 180
    geometry.field.boundary_width = 300
    geometry.field.penalty_area_depth = 1000
    geometry.field.penalty_area_width = 2000

    writer.update_from_geometry(geometry)

    assert writer.get_field_snapshot_data()["field"] == {
        "length": 9.0,
        "width": 6.0,
        "goal_width": 1.0,
        "goal_depth": 0.18,
        "penalty_depth": 1.0,
        "penalty_width": 2.0,
    }


def _referee(command):
    referee = referee_pb.Referee()
    referee.packet_timestamp = 1
    referee.stage = referee_pb.Referee.NORMAL_FIRST_HALF
    referee.stage_time_left = 300_000_000
    referee.command = command
    referee.command_counter = 1
    referee.command_timestamp = 1

    for team, name in ((referee.yellow, "Yellow"), (referee.blue, "Blue")):
        team.name = name
        team.score = 0
        team.red_cards = 0
        team.yellow_cards = 0
        team.timeouts = 4
        team.timeout_time = 300_000_000
        team.goalkeeper = 0

    return referee


def test_game_state_includes_ball_placement_state():
    writer = WorldModelWriter()
    referee = _referee(referee_pb.Referee.BALL_PLACEMENT_YELLOW)
    referee.designated_position.x = 1234.0
    referee.designated_position.y = -567.0
    referee.next_command = referee_pb.Referee.INDIRECT_FREE_YELLOW
    referee.current_action_time_remaining = 12_500_000
    referee.yellow.can_place_ball = True
    referee.yellow.ball_placement_failures = 1
    referee.yellow.ball_placement_failures_reached = False
    referee.blue.can_place_ball = False
    referee.blue.ball_placement_failures = 3
    referee.blue.ball_placement_failures_reached = True

    writer.update_from_referee(referee)

    state = writer.get_game_state_data()["ball_placement"]
    assert state["active"] is True
    assert state["team"] == "yellow"
    assert state["target_position"] == {"x": 1.234, "y": -0.567}
    assert state["next_command"] == "INDIRECT_FREE_YELLOW"
    assert state["time_remaining_sec"] == 12.5
    assert state["teams"]["yellow"] == {
        "can_place_ball": True,
        "failures": 1,
        "failures_reached": False,
    }
    assert state["teams"]["blue"] == {
        "can_place_ball": False,
        "failures": 3,
        "failures_reached": True,
    }


def test_possible_goal_lifecycle_and_review_state():
    writer = WorldModelWriter()
    assert writer.is_goal_under_review() is False

    # Receive POSSIBLE_GOAL
    writer.add_event(
        "POSSIBLE_GOAL",
        {"primary_robot": {"id": 1, "team": "blue"}, "metadata": {"by_team": "blue"}},
    )

    assert writer.is_goal_under_review() is True
    game_state = writer.get_game_state_data()
    assert "ゴール判定・確認中" in game_state["play_situation_detail"]

    # Confirmed GOAL clears under_review
    writer.add_event(
        "GOAL",
        {"primary_robot": {"id": 1, "team": "blue"}, "metadata": {"by_team": "blue"}},
    )
    assert writer.is_goal_under_review() is False
    assert "ゴール判定・確認中" not in (writer.get_game_state_data().get("play_situation_detail") or "")


def test_world_model_reader_handles_possible_goal_and_review():
    writer = WorldModelWriter()
    reader = WorldModelReader(writer)

    # 得点に関わる事象は、実況中でも割り込んでよい最上位の優先度になる
    pg_req = reader.generate_reflex("POSSIBLE_GOAL", {"by_team": "blue"})
    assert pg_req.priority == 3
    assert "ゴール判定中" in reader.to_gemini_json(pg_req)

    # When under review, analyst generates goal_under_review
    writer.add_event(
        "POSSIBLE_GOAL",
        {"primary_robot": {"id": 1, "team": "blue"}, "metadata": {"by_team": "blue"}},
    )
    analysis_req = reader.generate_analysis()
    assert analysis_req is not None
    assert analysis_req.event_data["analysis_type"] == "goal_under_review"
    assert "VAR" in analysis_req.event_data["instruction"]


def test_goal_inherits_shot_speed_and_calculates_distance_from_kick_location():
    writer = WorldModelWriter()

    # 1. SHOT event with 6.5 m/s
    writer.add_event(
        "SHOT",
        {
            "ball_speed": 6.49,
            "position": {"x": -2.38, "y": -1.04},
            "primary_robot": {"id": 2, "team": "yellow"},
            "metadata": {"speed_mps": 6.49},
        },
    )

    # 2. GOAL event with ball_speed=0.0 and kick_location from GC
    writer.add_event(
        "GOAL",
        {
            "ball_speed": 0.0,
            "position": {"x": -6.0, "y": -0.85},
            "primary_robot": {"id": 2, "team": "yellow"},
            "metadata": {
                "by_team": "yellow",
                "kicking_bot": 2,
                "kick_location": {"x": -2.38, "y": -1.04},
            },
        },
    )

    # Verify goal highlight details
    details = writer.get_highlight_details_data(highlight_type="goal")
    assert details["total_available"] >= 1
    top = details["highlights"][0]
    assert top["type"] == "goal"
    assert top["shot_details"]["ball_speed_mps"] == 6.5
    assert top["shooter"]["robot_id"] == 2
    assert top["shooter"]["team"] == "yellow"
    assert top["shooter"]["position_at_shot"] == {"x": -2.38, "y": -1.04}
    # Distance from (-2.38, -1.04) to (-6.0, 0.0) is approx sqrt((-3.62)^2 + (-1.04)^2) ≈ 3.77m
    assert 3.5 <= top["shooter"]["distance_to_goal_m"] <= 4.0



def _tracked_frame_with_counts(blue_count, yellow_count, hidden_yellow_ids=()):
    frame = tracked_pb.TrackedFrame()
    frame.frame_number = 1
    frame.timestamp = 1.0

    ball = frame.balls.add()
    ball.pos.x = 0.0
    ball.pos.y = 0.0
    ball.pos.z = 0.0
    ball.vel.x = 0.0
    ball.vel.y = 0.0
    ball.vel.z = 0.0

    for team_value, count in ((2, blue_count), (1, yellow_count)):
        for robot_id in range(count):
            robot = frame.robots.add()
            robot.robot_id.id = robot_id
            robot.robot_id.team = team_value
            robot.pos.x = float(robot_id)
            robot.pos.y = 0.0 if team_value == 2 else 1.0
            robot.orientation = 0.0
            robot.vel.x = 0.0
            robot.vel.y = 0.0
            robot.vel_angular = 0.0
            if team_value == 1 and robot_id in hidden_yellow_ids:
                robot.visibility = 0.0

    return frame


def test_game_state_reports_actual_robot_count_not_rule_maximum():
    writer = WorldModelWriter()

    writer.update_from_tracker(_tracked_frame_with_counts(6, 4))

    counts = writer.get_game_state_data()["robots_on_field"]
    assert counts == {"blue": 6, "yellow": 4}


def test_robot_count_is_unavailable_before_any_tracker_frame():
    writer = WorldModelWriter()

    counts = writer.get_robot_count_summary()

    assert counts == {"blue": None, "yellow": None}


def test_robot_count_survives_momentary_tracking_loss():
    writer = WorldModelWriter()

    writer.update_from_tracker(_tracked_frame_with_counts(6, 4))
    # 1台が一時的に見失われても、直近ウィンドウの最大値で台数を保つ
    writer.update_from_tracker(_tracked_frame_with_counts(6, 4, hidden_yellow_ids=(3,)))

    counts = writer.get_robot_count_summary()
    assert counts["yellow"] == 4


def test_all_robots_summary_exposes_robots_on_field():
    writer = WorldModelWriter()

    writer.update_from_tracker(_tracked_frame_with_counts(5, 3))

    summary = writer.get_all_robots_summary_data("all")
    assert summary["blue"]["robots_on_field"] == 5
    assert summary["yellow"]["robots_on_field"] == 3


def test_max_allowed_bots_is_unknown_until_reported_by_gc():
    writer = WorldModelWriter()

    cards = writer.get_team_cards_and_fouls_data()

    assert cards["blue"]["max_allowed_bots"] is None
    assert cards["yellow"]["max_allowed_bots"] is None
