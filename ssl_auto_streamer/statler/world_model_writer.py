# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""World Model Writer - Maintains game narrative in background."""

import copy
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime


@dataclass
class BallTrajectoryPoint:
    """Single point in ball trajectory history."""

    timestamp: float
    position: Tuple[float, float, float]  # x, y, z
    velocity: Tuple[float, float, float]  # vx, vy, vz


@dataclass
class RobotSnapshot:
    """Snapshot of a robot's state."""

    robot_id: int
    team: str  # "blue" or "yellow"
    position: Tuple[float, float, float]  # x, y, theta
    velocity: Tuple[float, float]  # linear_speed, angular_speed
    is_available: bool
    has_ball_contact: bool


@dataclass
class GameContext:
    """Current game context for commentary generation."""

    play_situation: int = 0
    blue_score: int = 0
    yellow_score: int = 0
    elapsed_seconds: float = 0.0
    momentum: str = "NEUTRAL"
    last_possession_team: Optional[str] = None
    recent_events: List[str] = field(default_factory=list)


@dataclass
class HighlightEvent:
    """Important event for replay/analysis."""

    event_type: str
    timestamp: datetime
    score: float
    data: Dict[str, Any] = field(default_factory=dict)


# Referee command constants (from ssl_gc_referee_message.proto)
_REFEREE_COMMAND_NAMES = {
    0: "HALT",
    1: "STOP",
    2: "NORMAL_START",
    3: "FORCE_START",
    4: "PREPARE_KICKOFF_YELLOW",
    5: "PREPARE_KICKOFF_BLUE",
    6: "PREPARE_PENALTY_YELLOW",
    7: "PREPARE_PENALTY_BLUE",
    8: "DIRECT_FREE_YELLOW",
    9: "DIRECT_FREE_BLUE",
    10: "INDIRECT_FREE_YELLOW",
    11: "INDIRECT_FREE_BLUE",
    12: "TIMEOUT_YELLOW",
    13: "TIMEOUT_BLUE",
    16: "BALL_PLACEMENT_YELLOW",
    17: "BALL_PLACEMENT_BLUE",
}

# SSL Stage constants
_REFEREE_STAGE_NAMES = {
    0: "NORMAL_FIRST_HALF_PRE",
    1: "NORMAL_FIRST_HALF",
    2: "NORMAL_HALF_TIME",
    3: "NORMAL_SECOND_HALF_PRE",
    4: "NORMAL_SECOND_HALF",
    5: "EXTRA_TIME_BREAK",
    6: "EXTRA_FIRST_HALF_PRE",
    7: "EXTRA_FIRST_HALF",
    8: "EXTRA_HALF_TIME",
    9: "EXTRA_SECOND_HALF_PRE",
    10: "EXTRA_SECOND_HALF",
    11: "PENALTY_SHOOTOUT_BREAK",
    12: "PENALTY_SHOOTOUT",
    13: "POST_GAME",
}


DEFAULT_BLUE_TEAM_NAME = "青チーム"
DEFAULT_YELLOW_TEAM_NAME = "黄チーム"

# 実台数はトラッキングの一時的な欠落で毎フレーム揺れるため、
# この秒数ぶんの最大値を「実際に出場している台数」とみなす。
# 実試合ログ（tests/data/real_cuts）での欠落は最長0.35秒だったので3秒あれば十分吸収でき、
# かつレッドカードや交代で台数が減った直後の追従も速い。
ROBOT_COUNT_WINDOW_SEC = 3.0


class WorldModelWriter:
    """
    Statler Architecture - Writer Component.

    Maintains the game narrative and context in background.
    Updated from SSL Tracker and Game Controller data via UDP multicast.
    """

    def __init__(self):
        self._context = GameContext()
        self._highlights: List[HighlightEvent] = []
        self._lock = threading.Lock()

        self.max_highlights = 100
        self.max_recent_events = 10

        self._ball_trajectory: deque[BallTrajectoryPoint] = deque(maxlen=300)

        self._robot_snapshots_blue: Dict[int, RobotSnapshot] = {}
        self._robot_snapshots_yellow: Dict[int, RobotSnapshot] = {}

        # (timestamp, blue_count, yellow_count) - 実出場台数の推定に使う
        # 100Hzのトラッカーで約6秒ぶん = ROBOT_COUNT_WINDOW_SEC の2倍を保持する
        self._robot_count_history: deque[Tuple[float, int, int]] = deque(maxlen=600)

        self._play_situation_name: str = "UNKNOWN"
        self._blue_goalie_id: int = 0
        self._yellow_goalie_id: int = 0
        self._ball_possession_team: Optional[str] = None

        self._current_ball_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._current_ball_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._ball_placement_state: Dict[str, Any] = {
            "active": False,
            "team": None,
            "target_position": None,
            "next_command": None,
            "time_remaining_sec": None,
            "teams": {
                "blue": {},
                "yellow": {},
            },
        }

        self._match_start_time: Optional[float] = None
        self._stage_time_left_us: int = 0

        # Team names from GC (defaults until first referee message)
        self._blue_team_name: str = DEFAULT_BLUE_TEAM_NAME
        self._yellow_team_name: str = DEFAULT_YELLOW_TEAM_NAME
        self._blue_team_on_positive_half: Optional[bool] = None
        self._team_names_changed: bool = False
        self._is_goal_under_review: bool = False
        self._goal_review_team: Optional[str] = None

        # Card and foul tracking keyed by team color
        _zero_cards: Dict[str, Any] = {
            "yellow_cards": 0, "red_cards": 0, "foul_counter": 0,
            "yellow_card_times": [], "max_allowed_bots": None,
        }
        self._team_cards: Dict[str, Dict[str, Any]] = {
            "blue": dict(_zero_cards),
            "yellow": dict(_zero_cards),
        }

        # Match statistics (updated via add_event)
        _zero_stats: Dict[str, int] = {
            "shots": 0, "goals": 0, "saves": 0, "passes": 0, "fouls": 0
        }
        self._stats: Dict[str, Dict[str, int]] = {
            "blue": dict(_zero_stats),
            "yellow": dict(_zero_stats),
        }
        self._possession_time_blue: float = 0.0
        self._possession_time_yellow: float = 0.0
        self._last_possession_update_time: Optional[float] = None

        # Field geometry (updated from SSL Vision geometry packets; default: Div.A)
        self._field_length: float = 12.0  # [m]
        self._field_width: float = 9.0    # [m]
        self._goal_width: float = 1.8     # [m]
        self._goal_depth: float = 0.18    # [m]
        self._penalty_depth: float = 1.8  # [m]
        self._penalty_width: float = 3.6  # [m]

        # Detailed event history
        self._event_history: deque[dict] = deque(maxlen=50)

    def get_team_names(self) -> tuple:
        """Return (blue_team_name, yellow_team_name)."""
        with self._lock:
            return (self._blue_team_name, self._yellow_team_name)

    def consume_team_names_changed(self) -> bool:
        """Return True if team names changed since last call, and reset the flag."""
        with self._lock:
            changed = self._team_names_changed
            self._team_names_changed = False
            return changed

    def are_team_names_known(self) -> bool:
        """Return True if actual team names have been received from GC."""
        with self._lock:
            return (self._blue_team_name != DEFAULT_BLUE_TEAM_NAME
                    and self._yellow_team_name != DEFAULT_YELLOW_TEAM_NAME)

    def _is_team_defending_positive_half(self, team: str) -> bool:
        """Return True if the specified team is defending the positive half (X > 0)."""
        # If blue_team_on_positive_half is True: blue defends X > 0, yellow defends X < 0.
        # If False or None: blue defends X < 0, yellow defends X > 0 (standard convention).
        blue_on_pos = bool(self._blue_team_on_positive_half)
        if team == "blue":
            return blue_on_pos
        else:
            return not blue_on_pos

    def reset(self) -> None:
        """Reset match state, statistics, highlights, and team names for a new match."""
        with self._lock:
            self._context = GameContext(
                play_situation=0,
                blue_score=0,
                yellow_score=0,
                elapsed_seconds=0.0,
                momentum="NEUTRAL",
                recent_events=[],
            )
            self._highlights.clear()
            self._robot_snapshots_blue.clear()
            self._robot_snapshots_yellow.clear()
            self._robot_count_history.clear()
            self._current_ball_pos = (0.0, 0.0, 0.0)
            self._current_ball_vel = (0.0, 0.0, 0.0)
            self._ball_trajectory.clear()
            self._blue_goalie_id = -1
            self._yellow_goalie_id = -1
            self._play_situation_name = "UNKNOWN"
            self._ball_placement_state = {
                "active": False,
                "team": None,
                "target_position": None,
                "next_command": None,
                "time_remaining_sec": None,
                "teams": {"blue": {}, "yellow": {}},
            }
            self._ball_possession_team = None
            self._match_start_time = None
            self._stage_time_left_us = 0
            self._blue_team_name = DEFAULT_BLUE_TEAM_NAME
            self._yellow_team_name = DEFAULT_YELLOW_TEAM_NAME
            self._blue_team_on_positive_half = None
            self._team_names_changed = False
            self._is_goal_under_review = False
            self._goal_review_team = None

            _zero_cards: Dict[str, Any] = {
                "yellow_cards": 0,
                "red_cards": 0,
                "foul_counter": 0,
                "yellow_card_times": [],
                "max_allowed_bots": None,
            }
            self._team_cards = {
                "blue": dict(_zero_cards),
                "yellow": dict(_zero_cards),
            }

            _zero_stats: Dict[str, int] = {
                "shots": 0,
                "goals": 0,
                "saves": 0,
                "passes": 0,
                "fouls": 0,
            }
            self._stats = {
                "blue": dict(_zero_stats),
                "yellow": dict(_zero_stats),
            }
            self._possession_time_blue = 0.0
            self._possession_time_yellow = 0.0
            self._last_possession_update_time = None
            self._event_history.clear()

    def get_relative_location_desc(
        self, x: float, y: float, team: Optional[str] = None
    ) -> str:
        """Return a human-readable Japanese location description relative to team side or field.

        Example: '敵陣ゴール前', '敵陣サイド', '自陣中央', 'センターサークル付近'

        左右は観客の立ち位置で反転して伝わらないので、横方向は「サイドか中央か」までしか
        表さない。奥行きは自陣・敵陣というチーム相対の軸なので、そのまま使える。
        """
        with self._lock:
            dist_center = math.hypot(x, y)
            if dist_center < 0.8:
                return "センターサークル付近"

            y_desc = ""
            if abs(y) > self._field_width * 0.25:
                y_desc = "サイド"
            elif abs(y) > 0.5:
                y_desc = "サイド寄り"
            else:
                y_desc = "中央"

            if team in ("blue", "yellow"):
                defending_pos = self._is_team_defending_positive_half(team)
                rel_x = -x if defending_pos else x
                half = self._field_length / 2.0

                if rel_x < -half * 0.65:
                    x_desc = "自陣ゴール前"
                elif rel_x < -0.8:
                    x_desc = "自陣"
                elif rel_x <= 0.8:
                    x_desc = "中盤"
                elif rel_x < half * 0.65:
                    x_desc = "敵陣"
                else:
                    x_desc = "敵陣ゴール前"

                if x_desc in ("自陣ゴール前", "敵陣ゴール前") and y_desc == "中央":
                    return x_desc
                return f"{x_desc}{y_desc}"
            else:
                half_desc = "プラス側の陣地" if x > 0 else "マイナス側の陣地"
                if abs(x) <= 0.8:
                    half_desc = "中盤"
                return f"{half_desc}{y_desc}"

    def update(
        self,
        play_situation: int,
        blue_score: int,
        yellow_score: int,
        elapsed_seconds: float,
    ) -> None:
        """Update game context (called periodically, ~1Hz)."""
        with self._lock:
            self._context.play_situation = play_situation
            self._context.blue_score = blue_score
            self._context.yellow_score = yellow_score
            self._context.elapsed_seconds = elapsed_seconds
            self._update_momentum()

    def update_from_geometry(self, geometry: Any) -> None:
        """Update field dimensions from SSL_GeometryData protobuf message."""
        try:
            field = geometry.field
            # SSL Vision geometry is in millimeters; convert to meters
            length_m = field.field_length / 1000.0
            width_m = field.field_width / 1000.0
            goal_width_m = field.goal_width / 1000.0
            goal_depth_m = field.goal_depth / 1000.0
            with self._lock:
                if length_m > 0 and width_m > 0:
                    self._field_length = length_m
                    self._field_width = width_m
                if goal_width_m > 0:
                    self._goal_width = goal_width_m
                if goal_depth_m > 0:
                    self._goal_depth = goal_depth_m
                if field.HasField("penalty_area_depth") and field.penalty_area_depth > 0:
                    self._penalty_depth = field.penalty_area_depth / 1000.0
                if field.HasField("penalty_area_width") and field.penalty_area_width > 0:
                    self._penalty_width = field.penalty_area_width / 1000.0
        except Exception:
            pass

    def update_from_tracker(self, frame: Any) -> None:
        """Update robot and ball state from TrackedFrame protobuf message."""
        with self._lock:
            current_time = time.time()

            # Update ball state
            if frame.balls:
                ball = frame.balls[0]
                pos = (ball.pos.x, ball.pos.y, ball.pos.z)
                vel = (ball.vel.x, ball.vel.y, ball.vel.z)
                self._current_ball_pos = pos
                self._current_ball_vel = vel
                self._ball_trajectory.append(
                    BallTrajectoryPoint(
                        timestamp=current_time,
                        position=pos,
                        velocity=vel,
                    )
                )

            # Update robots
            self._robot_snapshots_blue.clear()
            self._robot_snapshots_yellow.clear()

            for robot in frame.robots:
                robot_id = robot.robot_id.id
                # Team: 0=UNKNOWN, 1=YELLOW, 2=BLUE (from ssl_gc_common.proto Team enum)
                team_value = robot.robot_id.team
                team = "blue" if team_value == 2 else "yellow"

                snapshot = self._build_robot_snapshot_from_tracked(robot, team)

                if team == "blue":
                    self._robot_snapshots_blue[robot_id] = snapshot
                else:
                    self._robot_snapshots_yellow[robot_id] = snapshot

            self._robot_count_history.append(
                (
                    current_time,
                    sum(1 for r in self._robot_snapshots_blue.values() if r.is_available),
                    sum(1 for r in self._robot_snapshots_yellow.values() if r.is_available),
                )
            )

            # Update possession time tracking
            new_possession = self._determine_possession()
            if self._last_possession_update_time is not None:
                dt = current_time - self._last_possession_update_time
                if self._ball_possession_team == "blue":
                    self._possession_time_blue += dt
                elif self._ball_possession_team == "yellow":
                    self._possession_time_yellow += dt
            self._last_possession_update_time = current_time
            self._ball_possession_team = new_possession
            self._update_momentum()

    def update_from_referee(self, referee: Any) -> None:
        """Update game state from Referee protobuf message."""
        with self._lock:
            # Update scores and card/foul info directly from GC blue/yellow
            self._context.blue_score = referee.blue.score
            self._context.yellow_score = referee.yellow.score
            self._blue_goalie_id = referee.blue.goalkeeper
            self._yellow_goalie_id = referee.yellow.goalkeeper

            # Update team names from GC and track changes
            if referee.blue.name and referee.blue.name != self._blue_team_name:
                self._blue_team_name = referee.blue.name
                self._team_names_changed = True
            if referee.yellow.name and referee.yellow.name != self._yellow_team_name:
                self._yellow_team_name = referee.yellow.name
                self._team_names_changed = True

            # Update field side info
            if referee.HasField("blue_team_on_positive_half"):
                self._blue_team_on_positive_half = referee.blue_team_on_positive_half

            self._apply_team_card_info(referee.blue, "blue")
            self._apply_team_card_info(referee.yellow, "yellow")

            # Update play situation name from command
            command_value = referee.command
            self._play_situation_name = _REFEREE_COMMAND_NAMES.get(
                command_value, f"COMMAND_{command_value}"
            )
            self._ball_placement_state = self._build_ball_placement_state(
                referee, command_value
            )

            # Update elapsed time from stage_time_left
            self._stage_time_left_us = referee.stage_time_left
            # Stage determines half duration (300s = 5 min per half)
            stage_duration_us = 300 * 1_000_000  # 5 min in microseconds
            elapsed_us = stage_duration_us - self._stage_time_left_us
            self._context.elapsed_seconds = max(0.0, elapsed_us / 1_000_000.0)

            self._update_momentum()

    def add_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Add a new event to recent history."""
        timestamp = time.time()
        with self._lock:
            self._context.recent_events.append(event_type)
            if len(self._context.recent_events) > self.max_recent_events:
                self._context.recent_events.pop(0)

            score = self._calculate_highlight_score(event_type, data)
            if score >= 50:
                highlight = HighlightEvent(
                    event_type=event_type,
                    timestamp=datetime.now(),
                    score=score,
                    data=data,
                )
                self._highlights.append(highlight)
                if len(self._highlights) > self.max_highlights:
                    self._highlights.sort(key=lambda h: h.score, reverse=True)
                    self._highlights.pop()

            # Update match statistics
            metadata = data.get("metadata", {})
            primary = data.get("primary_robot")
            robot_team = (
                (primary.get("team") if isinstance(primary, dict) else None)
                or (metadata.get("by_team") if isinstance(metadata, dict) else None)
                or (metadata.get("team") if isinstance(metadata, dict) else None)
                or "blue"
            )
            team_key = robot_team if robot_team in ("blue", "yellow") else "blue"
            stats = self._stats[team_key]
            if event_type in ("SHOT", "FAST_SHOT"):
                stats["shots"] += 1
            elif event_type == "GOAL":
                stats["goals"] += 1
            elif event_type == "SAVE":
                stats["saves"] += 1
            elif event_type == "PASS":
                stats["passes"] += 1
            elif event_type == "FOUL":
                stats["fouls"] += 1

            # If GOAL or POSSIBLE_GOAL has zero or low ball speed, inherit from recent shot
            if event_type in ("GOAL", "POSSIBLE_GOAL"):
                try:
                    cur_speed = float(data.get("ball_speed", 0.0))
                except (ValueError, TypeError):
                    cur_speed = 0.0
                if cur_speed <= 0.1:
                    shot_speed = self._find_recent_shot_speed()
                    if shot_speed > 0.0:
                        data["ball_speed"] = shot_speed
                        if "metadata" in data and isinstance(data["metadata"], dict):
                            data["metadata"]["speed_mps"] = round(shot_speed, 2)

            if event_type == "POSSIBLE_GOAL":
                self._is_goal_under_review = True
                self._goal_review_team = team_key
            elif event_type in ("GOAL", "INVALID_GOAL", "INPLAY_START"):
                self._is_goal_under_review = False
                self._goal_review_team = None

            # Store to detailed event history
            self._event_history.append({
                "type": event_type,
                "timestamp": timestamp,
                "data": data,
            })

    def get_context(self) -> GameContext:
        """Get current game context."""
        with self._lock:
            return GameContext(
                play_situation=self._context.play_situation,
                blue_score=self._context.blue_score,
                yellow_score=self._context.yellow_score,
                elapsed_seconds=self._context.elapsed_seconds,
                momentum=self._context.momentum,
                last_possession_team=self._context.last_possession_team,
                recent_events=self._context.recent_events.copy(),
            )

    def get_pending_highlights(self) -> List[HighlightEvent]:
        """Get highlights from the last 30 seconds."""
        with self._lock:
            now = datetime.now()
            return [
                h for h in self._highlights
                if (now - h.timestamp).total_seconds() < 30
            ]

    def _update_momentum(self) -> None:
        if not self._context.recent_events:
            self._context.momentum = "NEUTRAL"
            return

        blue_score = self._context.blue_score
        yellow_score = self._context.yellow_score

        if blue_score > yellow_score + 1:
            self._context.momentum = "BLUE"
        elif yellow_score > blue_score + 1:
            self._context.momentum = "YELLOW"
        else:
            self._context.momentum = "NEUTRAL"

    def _find_recent_shot_speed(self) -> float:
        """Find the ball speed of the most recent SHOT or FAST_SHOT event."""
        for h in reversed(self._highlights):
            if h.event_type in ("SHOT", "FAST_SHOT"):
                speed = h.data.get("ball_speed") or h.data.get("metadata", {}).get("speed_mps")
                if speed and float(speed) > 0.1:
                    return float(speed)
        for ev in reversed(self._event_history):
            if ev.get("type") in ("SHOT", "FAST_SHOT"):
                speed = ev.get("data", {}).get("ball_speed") or ev.get("data", {}).get("metadata", {}).get("speed_mps")
                if speed and float(speed) > 0.1:
                    return float(speed)
        return 0.0

    def _calculate_highlight_score(
        self, event_type: str, data: Dict[str, Any]
    ) -> float:
        scores = {
            "GOAL": 100,
            "POSSIBLE_GOAL": 95,
            "FAST_SHOT": 80,
            "SAVE": 75,
            "SHOT": 60,
            "INTERCEPTION": 55,
            "PASS": 30,
        }
        base_score = scores.get(event_type, 10)

        if event_type == "GOAL":
            if data.get("score_diff_after", 0) == 0:
                base_score += 10
            elif data.get("score_diff_after", 0) == 1:
                base_score += 5

        if event_type in ["SHOT", "FAST_SHOT"]:
            speed = data.get("ball_speed", 0)
            if speed > 8.0:
                base_score += 15
            elif speed > 6.0:
                base_score += 5

        return min(base_score, 100)

    # ========== Function Calling Data Providers ==========

    def has_events(self) -> bool:
        """この試合で、もう何か起きたか。"""
        with self._lock:
            return bool(self._event_history)

    def is_goal_under_review(self) -> bool:
        """Return True if a goal is currently being reviewed / verified."""
        with self._lock:
            return self._is_goal_under_review

    def is_transition_imminent(self) -> bool:
        """まもなく次の審判コマンドに移ると分かっている状態か。

        ボールプレイスメント中や、STOP から次のコマンドが予告されている間は、
        数秒以内に必ず次のイベントが来る。ここで長い解説を始めさせると、
        始めた端から中断されることになる。
        """
        with self._lock:
            placement = self._ball_placement_state
            if placement.get("active"):
                return True
            if placement.get("next_command"):
                return True
            return self._play_situation_name.startswith("PREPARE_")

    def get_play_phase(self) -> str:
        """プレー中か停止中かの2値。実況の文体（単語か文章か）の切り替えに使う。

        GC のコマンドは NORMAL_START / FORCE_START の間だけボールが生きている。
        get_game_state_data() を丸ごと組み立てずに済むよう、この判定だけを切り出す。
        """
        with self._lock:
            if self._play_situation_name in ("NORMAL_START", "FORCE_START"):
                return "INPLAY"
            return "STOPPED"

    def get_game_state_data(self) -> Dict[str, Any]:
        with self._lock:
            blue_on_pos = self._is_team_defending_positive_half("blue")
            blue_side = "positive_half" if blue_on_pos else "negative_half"
            yellow_side = "negative_half" if blue_on_pos else "positive_half"

            b_score = self._context.blue_score
            y_score = self._context.yellow_score
            b_name = self._blue_team_name
            y_name = self._yellow_team_name

            if b_score > y_score:
                score_str = f"{b_name} {b_score} - {y_score} {y_name}（{b_score}対{y_score}）"
            elif y_score > b_score:
                score_str = f"{y_name} {y_score} - {b_score} {b_name}（{y_score}対{b_score}）"
            else:
                score_str = f"{b_score}対{y_score}の同点"

            return {
                "score": {
                    "blue": b_score,
                    "yellow": y_score,
                },
                "score_formatted": score_str,
                "team_names": {
                    "blue": b_name,
                    "yellow": y_name,
                },
                "team_sides": {
                    "blue": {
                        "defending_side": blue_side,
                        # 座標の向きは内部で自陣・敵陣を判定するためだけのもの。
                        # 「プラス側」「右」は観客に伝わらないので、音声化させない。
                        "desc": "内部参照専用（音声化禁止）: 自陣は座標X>0側、攻撃方向はX<0側" if blue_on_pos else "内部参照専用（音声化禁止）: 自陣は座標X<0側、攻撃方向はX>0側",
                    },
                    "yellow": {
                        "defending_side": yellow_side,
                        "desc": "内部参照専用（音声化禁止）: 自陣は座標X<0側、攻撃方向はX>0側" if blue_on_pos else "内部参照専用（音声化禁止）: 自陣は座標X>0側、攻撃方向はX<0側",
                    },
                },
                "robots_on_field": self._build_robot_count_summary(),
                "elapsed_minutes": round(self._context.elapsed_seconds / 60.0, 1),
                "play_situation": self._play_situation_name,
                "play_situation_detail": self._get_play_situation_detail(),
                "goal_under_review": self._is_goal_under_review,
                "goal_review_team": self._goal_review_team,
                "ball_placement": copy.deepcopy(self._ball_placement_state),
                "momentum": self._context.momentum,
                "recent_events": self._context.recent_events[-5:],
                "highlights_count": len([h for h in self._highlights if h.score >= 70]),
            }

    def get_ball_trajectory_data(self, seconds: float = 3.0) -> Dict[str, Any]:
        seconds = min(seconds, 10.0)
        with self._lock:
            current_time = time.time()
            cutoff_time = current_time - seconds

            speed = math.hypot(self._current_ball_vel[0], self._current_ball_vel[1])
            current = {
                "position": {
                    "x": round(self._current_ball_pos[0], 2),
                    "y": round(self._current_ball_pos[1], 2),
                    "z": round(self._current_ball_pos[2], 2),
                },
                "velocity": {
                    "x": round(self._current_ball_vel[0], 2),
                    "y": round(self._current_ball_vel[1], 2),
                },
                "speed_mps": round(speed, 2),
                "state": self._determine_ball_state(speed),
            }

            trajectory = []
            for pt in self._ball_trajectory:
                if pt.timestamp >= cutoff_time:
                    trajectory.append(
                        {
                            "time_offset_sec": round(pt.timestamp - current_time, 2),
                            "position": {
                                "x": round(pt.position[0], 2),
                                "y": round(pt.position[1], 2),
                            },
                        }
                    )
            if len(trajectory) > 30:
                step = len(trajectory) // 30
                trajectory = trajectory[::step][:30]

            return {
                "current": current,
                "trajectory": trajectory,
                "summary": self._generate_ball_summary(),
            }

    def get_robot_status_data(self, robot_id: int, team: str) -> Dict[str, Any]:
        with self._lock:
            snapshots = (
                self._robot_snapshots_blue if team == "blue" else self._robot_snapshots_yellow
            )
            robot = snapshots.get(robot_id)

            if not robot:
                return {"error": f"Robot {robot_id} not found"}

            goalie_id = self._blue_goalie_id if team == "blue" else self._yellow_goalie_id

            return {
                "robot_id": robot_id,
                "team": team,
                "position": {
                    "x": round(robot.position[0], 2),
                    "y": round(robot.position[1], 2),
                    "theta": round(robot.position[2], 2),
                },
                "velocity": {
                    "linear_mps": round(robot.velocity[0], 2),
                    "angular_rps": round(robot.velocity[1], 2),
                },
                "ball_contact": {"has_contact": robot.has_ball_contact},
                "is_goalkeeper": robot_id == goalie_id,
                "is_available": robot.is_available,
                "role_hint": self._infer_robot_role(robot_id, team),
            }

    def get_all_robots_summary_data(self, team: str = "all") -> Dict[str, Any]:
        with self._lock:
            result: Dict[str, Any] = {}
            if team in ("blue", "all"):
                result["blue"] = self._build_team_summary("blue")
            if team in ("yellow", "all"):
                result["yellow"] = self._build_team_summary("yellow")
            result["ball_possession"] = self._ball_possession_team
            return result

    def get_robot_count_summary(self) -> Dict[str, Optional[int]]:
        """Return the number of robots each team actually has on the field."""
        with self._lock:
            return self._build_robot_count_summary()

    def get_team_cards_and_fouls_data(self) -> Dict[str, Any]:
        with self._lock:
            result = {}
            for team, name in (("blue", self._blue_team_name), ("yellow", self._yellow_team_name)):
                cards = self._team_cards[team]
                result[team] = {
                    "team_name": name,
                    "yellow_cards": cards["yellow_cards"],
                    "yellow_card_times_sec": list(cards["yellow_card_times"]),
                    "red_cards": cards["red_cards"],
                    "foul_counter": cards["foul_counter"],
                    "max_allowed_bots": cards["max_allowed_bots"],
                }
            return result

    def get_match_stats_data(self) -> Dict[str, Any]:
        with self._lock:
            total_possession = self._possession_time_blue + self._possession_time_yellow
            blue_pct = round(
                self._possession_time_blue / total_possession * 100.0, 1
            ) if total_possession > 0 else 50.0
            return {
                "blue": self._build_team_stats_dict("blue", blue_pct),
                "yellow": self._build_team_stats_dict("yellow", round(100.0 - blue_pct, 1)),
                "total_events": len(self._event_history),
            }

    def get_event_history_data(self, count: int = 5) -> Dict[str, Any]:
        count = min(count, 10)
        with self._lock:
            current_time = time.time()
            recent = list(self._event_history)[-count:]
            events = []
            for entry in reversed(recent):
                data = entry["data"]
                robot_info = data.get("primary_robot")
                if robot_info:
                    r_id = robot_info.get("id", "?")
                    robot_team = robot_info.get("team", "blue")
                    team_label = self._blue_team_name if robot_team == "blue" else self._yellow_team_name
                    description = f"{team_label}{r_id}番が{entry['type']}"
                else:
                    description = entry["type"]
                events.append({
                    "type": entry["type"],
                    "time_ago_sec": round(current_time - entry["timestamp"], 1),
                    "description": description,
                    "data": dict(data),
                })
            return {
                "events": events,
                "total_recorded": len(self._event_history),
            }

    def get_highlight_details_data(
        self, highlight_type: str = "any", count: int = 1
    ) -> Dict[str, Any]:
        count = min(count, 5)
        with self._lock:
            type_mapping = {
                "goal": ["GOAL", "POSSIBLE_GOAL"],
                "shot": ["SHOT", "FAST_SHOT"],
                "save": ["SAVE"],
                "any": ["GOAL", "POSSIBLE_GOAL", "SHOT", "FAST_SHOT", "SAVE"],
            }
            allowed_types = type_mapping.get(highlight_type, type_mapping["any"])
            filtered = [h for h in self._highlights if h.event_type in allowed_types]
            filtered.sort(key=lambda h: h.timestamp, reverse=True)
            selected = filtered[:count]

            now = datetime.now()
            highlights_data = [
                self._build_highlight_detail(h, now) for h in selected
            ]
            return {"highlights": highlights_data, "total_available": len(filtered)}

    def get_field_geometry_data(self) -> Dict[str, Any]:
        """Return field dimensions and goal/penalty area geometry data."""
        with self._lock:
            return {
                "field_length_m": round(self._field_length, 3),
                "field_width_m": round(self._field_width, 3),
                "goal_width_m": round(self._goal_width, 3),
                "goal_depth_m": round(self._goal_depth, 3),
                "penalty_area_depth_m": round(self._penalty_depth, 3),
                "penalty_area_width_m": round(self._penalty_width, 3),
                "boundary_width_m": 0.3,
            }

    def get_field_snapshot_data(self) -> Dict[str, Any]:
        """Return ball and robot positions for field visualization."""
        with self._lock:
            robots_blue = []
            for r in self._robot_snapshots_blue.values():
                if r.is_available:
                    robots_blue.append({
                        "id": r.robot_id,
                        "x": round(r.position[0], 3),
                        "y": round(r.position[1], 3),
                        "theta": round(r.position[2], 3),
                        "has_ball": r.has_ball_contact,
                    })
            robots_yellow = []
            for r in self._robot_snapshots_yellow.values():
                if r.is_available:
                    robots_yellow.append({
                        "id": r.robot_id,
                        "x": round(r.position[0], 3),
                        "y": round(r.position[1], 3),
                        "theta": round(r.position[2], 3),
                        "has_ball": r.has_ball_contact,
                    })
            return {
                "field": {
                    "length": round(self._field_length, 3),
                    "width": round(self._field_width, 3),
                    "goal_width": round(self._goal_width, 3),
                    "goal_depth": round(self._goal_depth, 3),
                    "penalty_depth": round(self._penalty_depth, 3),
                    "penalty_width": round(self._penalty_width, 3),
                },
                "ball": {
                    "x": round(self._current_ball_pos[0], 3),
                    "y": round(self._current_ball_pos[1], 3),
                },
                "robots_blue": robots_blue,
                "robots_yellow": robots_yellow,
            }

    # ========== Helper Methods ==========

    def _apply_team_card_info(self, team_proto: Any, team: str) -> None:
        """Extract card/foul fields from a Referee TeamInfo proto and store them."""
        cards = self._team_cards[team]
        cards["yellow_cards"] = team_proto.yellow_cards
        cards["red_cards"] = team_proto.red_cards
        cards["foul_counter"] = team_proto.foul_counter
        if self._has_proto_field(team_proto, "max_allowed_bots"):
            cards["max_allowed_bots"] = team_proto.max_allowed_bots
        new_times = [int(t) for t in team_proto.yellow_card_times]
        if len(new_times) != len(cards["yellow_card_times"]):
            cards["yellow_card_times"] = new_times

    def _build_ball_placement_state(
        self, referee: Any, command_value: int
    ) -> Dict[str, Any]:
        """Build the current ball placement state from a Referee message."""
        active_team = {
            16: "yellow",
            17: "blue",
        }.get(command_value)

        target_position = None
        if self._has_proto_field(referee, "designated_position"):
            target_position = {
                "x": round(referee.designated_position.x / 1000.0, 3),
                "y": round(referee.designated_position.y / 1000.0, 3),
            }

        next_command = None
        if self._has_proto_field(referee, "next_command"):
            next_value = referee.next_command
            next_command = _REFEREE_COMMAND_NAMES.get(
                next_value, f"COMMAND_{next_value}"
            )

        time_remaining_sec = None
        if self._has_proto_field(referee, "current_action_time_remaining"):
            time_remaining_sec = round(
                referee.current_action_time_remaining / 1_000_000.0, 3
            )

        return {
            "active": active_team is not None,
            "team": active_team,
            "target_position": target_position,
            "next_command": next_command,
            "time_remaining_sec": time_remaining_sec,
            "teams": {
                "blue": self._team_ball_placement_status(referee.blue),
                "yellow": self._team_ball_placement_status(referee.yellow),
            },
        }

    def _team_ball_placement_status(self, team_proto: Any) -> Dict[str, Any]:
        return {
            "can_place_ball": self._get_optional_proto_value(
                team_proto, "can_place_ball"
            ),
            "failures": self._get_optional_proto_value(
                team_proto, "ball_placement_failures", 0
            ),
            "failures_reached": self._get_optional_proto_value(
                team_proto, "ball_placement_failures_reached", False
            ),
        }

    @staticmethod
    def _has_proto_field(message: Any, field_name: str) -> bool:
        try:
            return message.HasField(field_name)
        except (AttributeError, ValueError):
            return True

    @staticmethod
    def _get_optional_proto_value(
        message: Any, field_name: str, default: Any = None
    ) -> Any:
        try:
            if not message.HasField(field_name):
                return default
        except (AttributeError, ValueError):
            pass
        return getattr(message, field_name, default)

    def _build_team_stats_dict(self, team_key: str, possession_pct: float) -> Dict[str, Any]:
        """Build the stats sub-dict for get_match_stats_data()."""
        s = self._stats[team_key]
        team_name = self._blue_team_name if team_key == "blue" else self._yellow_team_name
        return {
            "team_name": team_name,
            "shots": s["shots"],
            "goals": s["goals"],
            "saves": s["saves"],
            "passes": s["passes"],
            "fouls_committed": s["fouls"],
            "ball_possession_percent": possession_pct,
        }

    def _build_robot_snapshot_from_tracked(
        self, robot: Any, team: str
    ) -> RobotSnapshot:
        """Build RobotSnapshot from TrackedRobot protobuf message."""
        robot_id = robot.robot_id.id
        pos = (robot.pos.x, robot.pos.y, robot.orientation)
        vel = (
            math.hypot(robot.vel.x, robot.vel.y),
            robot.vel_angular,
        )
        # Estimate ball contact by proximity
        ball_pos = self._current_ball_pos[:2]
        dist = math.hypot(robot.pos.x - ball_pos[0], robot.pos.y - ball_pos[1])
        has_ball_contact = dist < 0.15

        return RobotSnapshot(
            robot_id=robot_id,
            team=team,
            position=pos,
            velocity=vel,
            is_available=self._is_tracked_robot_available(robot),
            has_ball_contact=has_ball_contact,
        )

    @staticmethod
    def _is_tracked_robot_available(robot: Any) -> bool:
        """Treat missing optional visibility as available."""
        try:
            if not robot.HasField("visibility"):
                return True
        except (AttributeError, ValueError):
            pass
        return getattr(robot, "visibility", 1.0) > 0.5

    def _get_play_situation_detail(self) -> str:
        if self._is_goal_under_review:
            team_name = self._yellow_team_name if self._goal_review_team == "yellow" else self._blue_team_name
            return f"ゴール判定・確認中（{team_name}のシュート）"

        details = {
            "HALT": "試合停止中",
            "STOP": "ボール停止待ち",
            "NORMAL_START": "試合開始",
            "FORCE_START": "強制開始",
            "PREPARE_KICKOFF_YELLOW": "黄チームキックオフ準備",
            "PREPARE_KICKOFF_BLUE": "青チームキックオフ準備",
            "PREPARE_PENALTY_YELLOW": "黄チームPK準備",
            "PREPARE_PENALTY_BLUE": "青チームPK準備",
            "DIRECT_FREE_YELLOW": "黄チームフリーキック",
            "DIRECT_FREE_BLUE": "青チームフリーキック",
            "INDIRECT_FREE_YELLOW": "黄チームインダイレクトフリーキック",
            "INDIRECT_FREE_BLUE": "青チームインダイレクトフリーキック",
            "TIMEOUT_YELLOW": "黄チームタイムアウト",
            "TIMEOUT_BLUE": "青チームタイムアウト",
            "BALL_PLACEMENT_YELLOW": "黄チームボールプレイスメント",
            "BALL_PLACEMENT_BLUE": "青チームボールプレイスメント",
        }
        return details.get(self._play_situation_name, self._play_situation_name)

    def _determine_ball_state(self, speed: float) -> str:
        if speed < 0.1:
            return "STOPPED"
        elif speed < 3.0:
            return "ROLLING_SLOW"
        elif speed < 6.0:
            return "ROLLING_FAST"
        else:
            return "FAST_MOVING"

    def _generate_ball_summary(self) -> str:
        if not self._ball_trajectory:
            return "ボール情報なし"

        speed = math.hypot(self._current_ball_vel[0], self._current_ball_vel[1])
        x, y = self._current_ball_pos[0], self._current_ball_pos[1]

        if x < -3.0:
            zone = "マイナス側深く"
        elif x < 0:
            zone = "マイナス側"
        elif x < 3.0:
            zone = "プラス側"
        else:
            zone = "プラス側深く"

        if abs(y) > 2.0:
            side = "サイド"
        else:
            side = "中央"

        if speed < 0.1:
            return f"ボールはフィールド{zone}{side}で静止"
        elif speed < 3.0:
            return f"ボールはフィールド{zone}{side}をゆっくり移動中"
        else:
            return f"ボールはフィールド{zone}{side}を高速で移動中（{speed:.1f}m/s）"

    def _determine_possession(self) -> Optional[str]:
        for robot in self._robot_snapshots_blue.values():
            if robot.has_ball_contact:
                return "blue"

        ball_pos = self._current_ball_pos[:2]
        min_blue_dist = float("inf")
        min_yellow_dist = float("inf")

        for robot in self._robot_snapshots_blue.values():
            if robot.is_available:
                dist = math.hypot(
                    robot.position[0] - ball_pos[0],
                    robot.position[1] - ball_pos[1],
                )
                min_blue_dist = min(min_blue_dist, dist)

        for robot in self._robot_snapshots_yellow.values():
            if robot.is_available:
                dist = math.hypot(
                    robot.position[0] - ball_pos[0],
                    robot.position[1] - ball_pos[1],
                )
                min_yellow_dist = min(min_yellow_dist, dist)

        if min_blue_dist < 0.3:
            return "blue"
        elif min_yellow_dist < 0.3:
            return "yellow"
        elif min_blue_dist < min_yellow_dist - 0.5:
            return "blue"
        elif min_yellow_dist < min_blue_dist - 0.5:
            return "yellow"
        return None

    def _infer_robot_role(self, robot_id: int, team: str) -> str:
        snapshots = (
            self._robot_snapshots_blue if team == "blue" else self._robot_snapshots_yellow
        )
        robot = snapshots.get(robot_id)
        if not robot:
            return "不明"

        goalie_id = self._blue_goalie_id if team == "blue" else self._yellow_goalie_id
        if robot_id == goalie_id:
            return "ゴールキーパー"

        x = robot.position[0]
        defending_pos = self._is_team_defending_positive_half(team)
        rel_x = -x if defending_pos else x

        if rel_x < -4.0:
            return "守備（ゴール前）"
        elif rel_x < -2.0:
            return "守備"
        elif rel_x < 2.0:
            return "中盤"
        elif rel_x < 4.0:
            return "攻撃"
        else:
            return "攻撃（ゴール前）"

    def _build_team_summary(self, team: str) -> Dict[str, Any]:
        snapshots = (
            self._robot_snapshots_blue if team == "blue" else self._robot_snapshots_yellow
        )
        goalie_id = self._blue_goalie_id if team == "blue" else self._yellow_goalie_id

        active_robots = [r for r in snapshots.values() if r.is_available]
        robots_info = []

        for robot in active_robots:
            role = self._infer_robot_role(robot.robot_id, team)
            zone = self._get_position_zone(robot.position[0], team=team)
            robots_info.append({"id": robot.robot_id, "role": role, "position_zone": zone})

        return {
            "robots_on_field": self._build_robot_count_summary()[team],
            "goalkeeper_id": goalie_id,
            "robots": robots_info,
        }

    def _build_robot_count_summary(
        self, window_sec: float = ROBOT_COUNT_WINDOW_SEC
    ) -> Dict[str, Optional[int]]:
        """Count the robots each team actually fields. None until tracking arrives."""
        cutoff = time.time() - window_sec
        recent = [s for s in self._robot_count_history if s[0] >= cutoff]

        if not recent:
            return {"blue": None, "yellow": None}

        return {
            "blue": max(s[1] for s in recent),
            "yellow": max(s[2] for s in recent),
        }

    def _get_position_zone(self, x: float, team: str = "blue") -> str:
        defending_pos = self._is_team_defending_positive_half(team)
        rel_x = -x if defending_pos else x

        half = self._field_length / 2.0
        t1, t2 = half * 0.67, half * 0.33
        if rel_x < -t1:
            return "goal_area"
        elif rel_x < -t2:
            return "defense"
        elif rel_x < t2:
            return "midfield"
        elif rel_x < t1:
            return "attack"
        else:
            return "opponent_goal_area"

    def _build_highlight_detail(
        self, highlight: HighlightEvent, now: datetime
    ) -> Dict[str, Any]:
        time_offset = -(now - highlight.timestamp).total_seconds()
        result = {
            "type": highlight.event_type.lower(),
            "timestamp_offset_sec": round(time_offset, 1),
            "importance_score": highlight.score,
        }

        data = highlight.data
        metadata = data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {}
        kick_loc = metadata.get("kick_location") or data.get("kick_location")

        if "primary_robot" in data and isinstance(data["primary_robot"], dict):
            robot_info = data["primary_robot"]
            robot_team = robot_info.get("team", "blue")
            pos_at_shot = kick_loc or data.get("position", {"x": 0, "y": 0})
            result["shooter"] = {
                "robot_id": robot_info.get("id", -1),
                "team": robot_team,
                "position_at_shot": pos_at_shot,
                "distance_to_goal_m": self._calculate_distance_to_goal(
                    pos_at_shot,
                    robot_team,
                ),
            }

        try:
            ball_speed = float(data.get("ball_speed", 0.0))
        except (ValueError, TypeError):
            ball_speed = 0.0

        if ball_speed <= 0.1 and highlight.event_type in ("GOAL", "POSSIBLE_GOAL"):
            recent_speed = self._find_recent_shot_speed()
            if recent_speed > 0.1:
                ball_speed = recent_speed

        result["shot_details"] = {
            "ball_speed_mps": round(ball_speed, 1),
            "shot_angle_deg": self._estimate_shot_angle(data),
            "target_zone": self._determine_target_zone(data),
            "shot_type": "direct",
        }

        if highlight.event_type == "SAVE" and "secondary_robot" in data:
            gk_info = data["secondary_robot"]
            result["goalkeeper_response"] = {
                "robot_id": gk_info.get("id", 0),
                "reaction_time_sec": 0.2,
                "dive_direction": self._estimate_dive_direction(data),
                "save_attempt": True,
            }
        elif highlight.event_type in ("GOAL", "POSSIBLE_GOAL"):
            scoring_team = data.get("primary_robot", {}).get("team", "blue")
            defending_team = "yellow" if scoring_team == "blue" else "blue"
            defending_goalie = self._blue_goalie_id if defending_team == "blue" else self._yellow_goalie_id
            result["goalkeeper_response"] = {
                "robot_id": defending_goalie,
                "reaction_time_sec": 0.15,
                "dive_direction": "none",
                "save_attempt": False,
            }

        result["context"] = {
            "score_before": data.get("score_before", {"blue": 0, "yellow": 0}),
            "score_after": data.get("score_after", {"blue": 0, "yellow": 0}),
            "game_minute": round(self._context.elapsed_seconds / 60.0, 1),
            "significance": self._determine_goal_significance(data),
        }

        return result

    def _calculate_distance_to_goal(
        self, position: Dict[str, float], team: str
    ) -> float:
        # Blue attacks positive x side by default (may vary per blue_team_on_positive_half)
        if self._blue_team_on_positive_half is not None:
            blue_attacks_positive = not self._blue_team_on_positive_half
        else:
            blue_attacks_positive = True
        half = self._field_length / 2.0
        goal_x = half if (team == "blue") == blue_attacks_positive else -half
        return round(
            math.hypot(
                position.get("x", 0) - goal_x, position.get("y", 0)
            ),
            1,
        )

    def _estimate_shot_angle(self, data: Dict[str, Any]) -> float:
        pos = data.get("position", {"x": 0, "y": 0})
        dx = self._field_length / 2.0 - pos.get("x", 0)
        dy = 0 - pos.get("y", 0)
        return round(math.degrees(math.atan2(dy, dx)), 1)

    def _determine_target_zone(self, data: Dict[str, Any]) -> str:
        pos = data.get("position", {"x": 0, "y": 0})
        y = pos.get("y", 0)
        if y > 0.3:
            return "top_left"
        elif y < -0.3:
            return "top_right"
        else:
            return "center"

    def _estimate_dive_direction(self, data: Dict[str, Any]) -> str:
        pos = data.get("position", {"x": 0, "y": 0})
        y = pos.get("y", 0)
        if y > 0.2:
            return "left"
        elif y < -0.2:
            return "right"
        else:
            return "center"

    def _determine_goal_significance(self, data: Dict[str, Any]) -> str:
        before = data.get("score_before", {"blue": 0, "yellow": 0})
        after = data.get("score_after", {"blue": 0, "yellow": 0})
        scoring_team = data.get("primary_robot", {}).get("team", "blue")
        other_team = "yellow" if scoring_team == "blue" else "blue"

        score_diff_before = before.get(scoring_team, 0) - before.get(other_team, 0)
        score_diff_after = after.get(scoring_team, 0) - after.get(other_team, 0)

        if score_diff_before < 0:
            if score_diff_after == 0:
                return "equalizer"
            elif score_diff_after > 0:
                return "comeback"
        elif score_diff_before == 0:
            return "go_ahead"
        else:
            return "insurance"
        return "regular"
