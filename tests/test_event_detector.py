import pytest

from ssl_auto_streamer.event_detector import PASS_CLAIM_KEY, EventDetector, _GC_EVENT_MAP
from ssl_auto_streamer.ssl import ssl_gc_common_pb2 as common_pb
from ssl_auto_streamer.ssl import ssl_gc_game_event_pb2 as game_event_pb
from ssl_auto_streamer.ssl import ssl_gc_referee_message_pb2 as referee_pb
from ssl_auto_streamer.ssl import ssl_vision_detection_tracked_pb2 as tracked_pb


def _referee(command=None, counter=1):
    referee = referee_pb.Referee()
    referee.packet_timestamp = 1
    referee.stage = referee_pb.Referee.NORMAL_FIRST_HALF
    referee.stage_time_left = 300_000_000
    referee.command = (
        referee_pb.Referee.STOP if command is None else command
    )
    referee.command_counter = counter
    referee.command_timestamp = counter

    for team, name in ((referee.yellow, "Yellow"), (referee.blue, "Blue")):
        team.name = name
        team.score = 0
        team.red_cards = 0
        team.yellow_cards = 0
        team.timeouts = 4
        team.timeout_time = 300_000_000
        team.goalkeeper = 0

    return referee


def test_all_gc_game_event_oneof_fields_are_mapped():
    oneof = game_event_pb.GameEvent.DESCRIPTOR.oneofs_by_name["event"]
    event_fields = {field.name.upper() for field in oneof.fields}

    assert event_fields <= set(_GC_EVENT_MAP)


def test_gc_game_event_without_created_timestamp_is_converted_once():
    detector = EventDetector()
    referee = _referee()
    placement = referee.game_events.add().placement_succeeded
    placement.by_team = common_pb.YELLOW
    placement.time_taken = 1.2
    placement.precision = 0.03
    placement.distance = 2.4

    events = detector.update_from_referee(referee)
    duplicate_events = detector.update_from_referee(referee)

    assert len(events) == 1
    assert duplicate_events == []
    event = events[0]
    assert event.event_type == "BALL_PLACEMENT_SUCCEEDED"
    assert event.metadata["by_team"] == "yellow"
    assert event.metadata["time_taken"] == pytest.approx(1.2)
    assert event.metadata["precision"] == pytest.approx(0.03)
    assert event.metadata["distance"] == pytest.approx(2.4)


def test_type_only_gc_placement_event_is_converted():
    detector = EventDetector()
    referee = _referee()
    event = referee.game_events.add()
    event.type = game_event_pb.GameEvent.PLACEMENT_FAILED

    events = detector.update_from_referee(referee)

    assert len(events) == 1
    assert events[0].event_type == "BALL_PLACEMENT_FAILED"
    assert events[0].metadata == {
        "gc_event_type": "PLACEMENT_FAILED",
        "gc_event_has_payload": False,
    }


def test_unmapped_gc_game_event_is_logged_as_generic_game_event():
    detector = EventDetector()
    referee = _referee()
    event = referee.game_events.add()
    event.type = game_event_pb.GameEvent.UNKNOWN_GAME_EVENT_TYPE

    events = detector.update_from_referee(referee)

    assert len(events) == 1
    assert events[0].event_type == "GAME_EVENT"
    assert events[0].metadata == {
        "gc_event_type": "UNKNOWN_GAME_EVENT_TYPE",
        "gc_event_has_payload": False,
        "log_only": True,
    }


def test_identical_gc_game_events_at_different_indices_are_logged_separately():
    detector = EventDetector()
    referee = _referee()
    for _ in range(2):
        placement = referee.game_events.add().placement_failed
        placement.by_team = common_pb.BLUE
        placement.remaining_distance = 0.2

    first_events = detector.update_from_referee(referee)
    duplicate_packet_events = detector.update_from_referee(referee)

    assert [event.event_type for event in first_events] == [
        "BALL_PLACEMENT_FAILED",
        "BALL_PLACEMENT_FAILED",
    ]
    assert duplicate_packet_events == []


def test_gc_game_event_is_not_repeated_when_command_counter_changes():
    detector = EventDetector()
    first = _referee()
    placement = first.game_events.add().placement_succeeded
    placement.by_team = common_pb.YELLOW
    placement.time_taken = 1.2

    second = _referee(referee_pb.Referee.BALL_PLACEMENT_YELLOW, counter=2)
    second.designated_position.x = 1000.0
    second.designated_position.y = 500.0
    second.game_events.add().CopyFrom(first.game_events[0])

    first_events = detector.update_from_referee(first)
    second_events = detector.update_from_referee(second)

    assert [event.event_type for event in first_events] == [
        "BALL_PLACEMENT_SUCCEEDED"
    ]
    assert [event.event_type for event in second_events] == ["BALL_PLACEMENT"]


def test_initial_ball_placement_command_emits_event_with_target_position():
    detector = EventDetector()
    referee = _referee(referee_pb.Referee.BALL_PLACEMENT_BLUE)
    referee.designated_position.x = 1500.0
    referee.designated_position.y = -750.0
    referee.next_command = referee_pb.Referee.INDIRECT_FREE_BLUE

    events = detector.update_from_referee(referee)

    assert len(events) == 1
    event = events[0]
    assert event.event_type == "BALL_PLACEMENT"
    assert event.position == (1.5, -0.75)
    assert event.metadata["team"] == "blue"
    assert event.metadata["target_position"] == {"x": 1.5, "y": -0.75}
    assert event.metadata["next_command"] == "INDIRECT_FREE_BLUE"


def test_same_command_with_new_counter_emits_new_set_play_event():
    detector = EventDetector()
    first = _referee(referee_pb.Referee.BALL_PLACEMENT_YELLOW, counter=1)
    first.designated_position.x = 1000.0
    first.designated_position.y = 0.0
    detector.update_from_referee(first)

    second = _referee(referee_pb.Referee.BALL_PLACEMENT_YELLOW, counter=2)
    second.designated_position.x = 2500.0
    second.designated_position.y = 500.0

    events = detector.update_from_referee(second)

    assert len(events) == 1
    assert events[0].event_type == "BALL_PLACEMENT"
    assert events[0].position == (2.5, 0.5)


def test_defender_in_defense_area_maps_to_foul_with_robot_and_metadata():
    detector = EventDetector()
    referee = _referee()
    foul = referee.game_events.add().defender_in_defense_area
    foul.by_team = common_pb.BLUE
    foul.by_bot = 4
    foul.location.x = -1.0
    foul.location.y = 0.25
    foul.distance = 0.18

    events = detector.update_from_referee(referee)

    assert len(events) == 1
    event = events[0]
    assert event.event_type == "FOUL"
    assert event.position == (-1.0, 0.25)
    assert event.primary_robot == {"id": 4, "team": "blue"}
    assert event.metadata["gc_event_type"] == "DEFENDER_IN_DEFENSE_AREA"
    assert event.metadata["distance"] == pytest.approx(0.18)


def test_possible_goal_gc_game_event_is_mapped_to_possible_goal():
    detector = EventDetector()
    referee = _referee()
    pg = referee.game_events.add().possible_goal
    pg.by_team = common_pb.BLUE
    pg.kicking_bot = 7

    events = detector.update_from_referee(referee)

    assert len(events) == 1
    event = events[0]
    assert event.event_type == "POSSIBLE_GOAL"
    assert event.metadata["by_team"] == "blue"
    assert event.metadata["kicking_bot"] == 7


def test_find_nearest_robot_without_visibility_field():
    detector = EventDetector()
    frame = tracked_pb.TrackedFrame()
    frame.timestamp = 1.0
    r = frame.robots.add()
    r.robot_id.id = 2
    r.robot_id.team = 1  # YELLOW
    r.pos.x = 0.0
    r.pos.y = 0.0

    nearest = detector._find_nearest_robot(frame, (0.05, 0.0), "yellow")
    assert nearest is not None
    assert nearest["id"] == 2
    assert nearest["team"] == "yellow"


def test_possible_goal_inherits_last_shot_speed():
    detector = EventDetector()
    detector._last_shot_speed = 6.5
    detector._last_shot_time = 100.0

    referee = _referee()
    pg = referee.game_events.add().possible_goal
    pg.by_team = common_pb.YELLOW
    pg.kicking_bot = 2

    events = detector.update_from_referee(referee)
    assert len(events) == 1
    assert events[0].event_type == "POSSIBLE_GOAL"
    assert events[0].ball_speed == pytest.approx(6.5)
    assert events[0].metadata["speed_mps"] == pytest.approx(6.5)


def test_card_changes_generate_events():
    detector = EventDetector()
    referee = _referee()

    # Initial frame establishes baseline
    events0 = detector.update_from_referee(referee)
    assert not any(e.event_type in ("YELLOW_CARD", "RED_CARD") for e in events0)

    # Blue receives yellow card
    referee.blue.yellow_cards = 1
    events1 = detector.update_from_referee(referee)
    yc = [e for e in events1 if e.event_type == "YELLOW_CARD"]
    assert len(yc) == 1
    assert yc[0].metadata["team"] == "blue"
    assert yc[0].metadata["yellow_cards"] == 1

    # Same state emits no duplicates
    events_dup = detector.update_from_referee(referee)
    assert not any(e.event_type == "YELLOW_CARD" for e in events_dup)

    # Yellow receives red card
    referee.yellow.red_cards = 1
    events2 = detector.update_from_referee(referee)
    rc = [e for e in events2 if e.event_type == "RED_CARD"]
    assert len(rc) == 1
    assert rc[0].metadata["team"] == "yellow"
    assert rc[0].metadata["red_cards"] == 1




# ---------------------------------------------------------------- PASS_START
#
# パスは受け手が触れて初めて PASS になるので、実ログでは 0.15〜2.8 秒遅れていた。
# PASS_START は蹴った瞬間に出て、その差を埋めるためのイベント。


def _tracked_frame(timestamp, ball_pos, ball_vel, robots):
    """robots: [(id, team, x, y)] / team は "blue" | "yellow"."""
    frame = tracked_pb.TrackedFrame()
    frame.timestamp = timestamp
    ball = frame.balls.add()
    ball.pos.x, ball.pos.y = ball_pos
    ball.vel.x, ball.vel.y = ball_vel
    for robot_id, team, x, y in robots:
        r = frame.robots.add()
        r.robot_id.id = robot_id
        r.robot_id.team = 2 if team == "blue" else 1
        r.pos.x, r.pos.y = x, y
    return frame


def _inplay_detector():
    detector = EventDetector()
    detector.update_from_referee(_referee(command=referee_pb.Referee.NORMAL_START))
    return detector


def _kick_toward_teammate(detector, *, opponent=None, start=10.0):
    """蹴り手が持っている状態から蹴り出すまでの2フレームを流す。"""
    robots = [(1, "blue", 0.0, 0.0), (2, "blue", 3.0, 0.0)]
    if opponent is not None:
        robots.append(opponent)
    # 1フレーム目: 蹴り手がボールを保持（_recent_possessors に入る）
    detector.update_from_tracker(
        _tracked_frame(start, (0.05, 0.0), (0.0, 0.0), robots)
    )
    # 2フレーム目: 蹴り出し（速度が立ち上がり、蹴り手から離れていく）
    return detector.update_from_tracker(
        _tracked_frame(start + 0.02, (0.2, 0.0), (3.0, 0.0), robots)
    )


def test_pass_start_fires_at_kick_without_waiting_for_reception():
    detector = _inplay_detector()

    events = _kick_toward_teammate(detector)

    kinds = [e.event_type for e in events]
    assert "PASS_START" in kinds, "蹴った時点で実況を起こせていない"
    assert "PASS" not in kinds, "受け手はまだ触れていないので PASS は早すぎる"

    event = next(e for e in events if e.event_type == "PASS_START")
    assert event.primary_robot == {"id": 1, "team": "blue"}
    assert event.metadata["team"] == "blue"
    assert event.metadata["contest"] == "TEAMMATE_CLEAR"


def test_pass_start_reports_opponent_pressure_when_foe_arrives_first():
    detector = _inplay_detector()

    # 相手がパスコース上、味方より手前で待ち構えている
    events = _kick_toward_teammate(detector, opponent=(5, "yellow", 1.2, 0.05))

    event = next(e for e in events if e.event_type == "PASS_START")
    assert event.metadata["contest"] in ("OPPONENT_FAVORED", "DUEL")


def test_pass_start_position_points_where_the_ball_is_going():
    detector = _inplay_detector()

    events = _kick_toward_teammate(detector)

    event = next(e for e in events if e.event_type == "PASS_START")
    # 実況の位置表現は「ボールの現在地」ではなく「受け手のいる先」を指す
    assert event.position[0] > 1.0


def test_pass_start_is_suppressed_while_play_is_stopped():
    detector = EventDetector()
    detector.update_from_referee(
        _referee(command=referee_pb.Referee.BALL_PLACEMENT_BLUE)
    )

    events = _kick_toward_teammate(detector)

    assert [e.event_type for e in events] == [], (
        "ボールプレイスメント中の運びをパスと実況してはいけない"
    )


def test_weak_nudge_is_not_reported_as_a_pass():
    detector = _inplay_detector()
    robots = [(1, "blue", 0.0, 0.0), (2, "blue", 3.0, 0.0)]
    detector.update_from_tracker(
        _tracked_frame(10.0, (0.05, 0.0), (0.0, 0.0), robots)
    )

    # 1.0 m/s は転がって 0.25 m で止まる小突き。パスではない。
    events = detector.update_from_tracker(
        _tracked_frame(10.02, (0.2, 0.0), (1.0, 0.0), robots)
    )

    assert "PASS_START" not in [e.event_type for e in events]


def test_same_kick_does_not_fire_twice():
    detector = _inplay_detector()
    robots = [(1, "blue", 0.0, 0.0), (2, "blue", 3.0, 0.0)]
    detector.update_from_tracker(
        _tracked_frame(10.0, (0.05, 0.0), (0.0, 0.0), robots)
    )
    first = detector.update_from_tracker(
        _tracked_frame(10.02, (0.2, 0.0), (3.0, 0.0), robots)
    )
    # 加速が続いているように見えるフレームが後続しても、キックは1回。
    second = detector.update_from_tracker(
        _tracked_frame(10.04, (0.3, 0.0), (4.0, 0.0), robots)
    )

    assert "PASS_START" in [e.event_type for e in first]
    assert "PASS_START" not in [e.event_type for e in second]


def test_confirming_pass_is_linked_to_the_read_that_came_true():
    detector = _inplay_detector()
    robots = [(1, "blue", 0.0, 0.0), (2, "blue", 3.0, 0.0)]
    detector.update_from_tracker(
        _tracked_frame(10.0, (0.05, 0.0), (0.0, 0.0), robots)
    )
    start = detector.update_from_tracker(
        _tracked_frame(10.02, (0.2, 0.0), (3.0, 0.0), robots)
    )
    read = next(e for e in start if e.event_type == "PASS_START")

    # ボールが味方に届き、PASS が確定する
    arrived = detector.update_from_tracker(
        _tracked_frame(11.0, (2.95, 0.0), (2.0, 0.0), robots)
    )

    confirming = next(e for e in arrived if e.event_type == "PASS")
    assert confirming.metadata[PASS_CLAIM_KEY] == read.metadata[PASS_CLAIM_KEY]
    assert "log_only" not in confirming.metadata, (
        "読みを喋れたかは検出器には分からないので、ここで黙らせてはいけない"
    )


def test_shot_and_pass_start_do_not_both_fire_for_one_kick():
    detector = _inplay_detector()
    robots = [(1, "blue", 0.0, 0.0), (2, "blue", 3.0, 0.0)]
    detector.update_from_tracker(
        _tracked_frame(10.0, (0.05, 0.0), (0.0, 0.0), robots)
    )
    # ゴールへ向かう速い蹴り出しは SHOT として扱う
    events = detector.update_from_tracker(
        _tracked_frame(10.02, (0.2, 0.0), (7.0, 0.0), robots)
    )

    kinds = [e.event_type for e in events]
    assert "SHOT" in kinds
    assert "PASS_START" not in kinds
