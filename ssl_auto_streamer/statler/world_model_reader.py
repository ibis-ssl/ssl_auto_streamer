# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""World Model Reader - Generates commentary from game state."""

import json
from enum import Enum
from typing import Dict, Any, Optional
from dataclasses import dataclass

from .world_model_writer import WorldModelWriter, GameContext


class CommentaryMode(Enum):
    """Commentary generation mode."""

    REFLEX = "reflex"
    ANALYST = "analyst"


# 発話中でも割り込んでよい事象。ここに入れるのは「聞き手が驚くべきこと」だけ。
# 定型のセットプレー遷移を入れると、実況が途切れ続ける原因になる。
INTERRUPTING_EVENTS = (
    "GOAL",
    "POSSIBLE_GOAL",
    "INVALID_GOAL",
    "RED_CARD",
    "PENALTY",
    "EMERGENCY_STOP",
    "GAME_END",
    "HALF_TIME",
)

# 重要だが、今の発話を止めてまで伝える必要はない事象。
IMPORTANT_EVENTS = (
    "FOUL",
    "YELLOW_CARD",
    "KICKOFF",
    "FREE_KICK",
    "BALL_PLACEMENT",
    "BALL_PLACEMENT_FAILED",
    "FAST_SHOT",
    "SAVE",
    "PENALTY_KICK_FAILED",
)

DEFAULT_EVENT_PRIORITY = 1

EVENT_PRIORITIES = {
    **{name: 3 for name in INTERRUPTING_EVENTS},
    **{name: 2 for name in IMPORTANT_EVENTS},
    "BALL_OUT": 0,
}


@dataclass
class CommentaryRequest:
    """Request for commentary generation."""

    mode: CommentaryMode
    event_type: Optional[str] = None
    event_data: Optional[Dict[str, Any]] = None
    context: Optional[GameContext] = None
    priority: int = 1


class WorldModelReader:
    """
    Statler Architecture - Reader Component.

    Generates commentary content based on events and game state.
    """

    def __init__(self, writer: WorldModelWriter):
        self._writer = writer
        self._current_mode = CommentaryMode.REFLEX

        # 実況は途中で断ち切られる前提で書く（speech_scheduler の catch-up / barge-in）。
        # そのため instruction は必ず「最初のひと息に何を置くか」から始める。
        # 機体番号は原則使わない。番号そのものが話の中身になる場面（得点者など）だけ、
        # 要点を言い切った後ろに添える。
        self._reflex_templates = {
            "GOAL": {
                "hint": "ゴール。",
                "instruction": "最初のひと息で『得点したチーム名』と『更新後のスコア』を言い切る（例:『アイビス、先制。1対0。』）。スコアは必ず得点したチーム（またはリードしているチーム）を先に読む。'0対1'のように失点側を先に読むことは禁止。得点者の番号は、言うとしてもスコアを言い切った後ろに一言だけ添える。詳細な振り返りは直後の解説で行うため端的に完結させる。",
                "suggested_function": None,
            },
            "POSSIBLE_GOAL": {
                "hint": "ゴール判定中。",
                "instruction": "最初のひと息で『判定中』であることを言い切る（例:『ゴールか、判定中です。』）。シュートがゴールに入った可能性がありますが、現在レフェリーによる判定・確認中です。最終判定が出る前に『外れた』『無得点』『ノーゴール』と断定してはいけません。逆に『ゴール！』と決めつけることも禁止です。ここは単語実況にせず、断定を避けた文で伝えること。",
                "suggested_function": "get_game_state",
            },
            "FAST_SHOT": {
                "hint": "強烈なシュート。",
                "instruction": "最初のひと息は『チーム名＋シュート』の単語で言い切る。速度はその後ろに数値だけ添える（例:『アイビス、強烈なシュート。秒速7.2メートル。』）。制限速度秒速6.5メートルを超えている場合のみ、さらに一言触れてよい。機体番号は言わない。",
                "suggested_function": "get_highlight_details",
            },
            "SHOT": {
                "hint": "シュート。",
                "instruction": "『チーム名＋シュート』だけを単語で言い切る（例:『アイビス、シュート。』）。位置に触れるのは、ゴール前など意味があるときだけ後ろに一言。機体番号は言わない。",
                "suggested_function": None,
            },
            "SAVE": {
                "hint": "セーブ。",
                "instruction": "『キーパー、セーブ。』のように役割と結果を単語で言い切る。反応の良さに触れるのは後ろに一言だけ。機体番号は言わない。",
                "suggested_function": "get_highlight_details",
            },
            "INTERCEPTION": {
                "hint": "カット。",
                "instruction": "奪ったチーム名を先頭に置き、単語で言い切る（例:『トラップス、カット。』）。機体番号は言わない。",
                "suggested_function": None,
            },
            "PASS": {
                "hint": "パス。",
                "instruction": "『チーム名＋パス』を単語で言い切る（例:『アイビス、パス。』）。通ったかどうかだけを一言で添える。機体番号は言わない。",
                "suggested_function": None,
            },
            # パスは通ってから話すと必ず遅れる（受け手が触れるまで確定しないため、
            # 実ログで0.15〜2.8秒の遅れがあった）。これは蹴った瞬間のイベントで、
            # ボールが着く前に「この先どうなりそうか」を乗せるためにある。
            "PASS_START": {
                "hint": "パス。",
                "instruction": (
                    "ボールはまだ動いている最中です。着いてからではなく、いま話すこと。"
                    "最初のひと息は『チーム名＋パス』の単語で言い切る（例:『アイビス、パス。』）。"
                    "その直後に、event.data.metadata.contest（読みの要約は同 contest_desc）に応じた読みを短く一言だけ足す:"
                    "　TEAMMATE_CLEAR なら『前に味方が走り込んでいます』のように、"
                    "味方が先に触れそうだという“見込み”として述べる。"
                    "まだ触れていないので『完全にフリー』『確実に通る』と断定してはいけない。"
                    "　CONTESTED なら『ここは競り合いになりそうです』と、どちらに転ぶか"
                    "決めつけずに伝える。"
                    "　OPPONENT_FAVORED なら『相手が先に詰めています』のように、"
                    "相手に引っかかりそうだと伝える。ここは言い切ってよい。"
                    "　DUEL なら、パスというより至近距離の奪い合いなので"
                    "『そこで競り合い』と伝える。"
                    "全体で1文、長くても2文。到達時間や距離の数値、座標、左右、"
                    "機体番号は一切口に出さない。"
                ),
                "suggested_function": None,
            },
            "BALL_OUT": {
                "hint": "ボールアウト。",
                "instruction": "『どちらが出したか』を先頭に置いて単語で短く。位置は必要なときだけ後ろに一言添える。",
                "suggested_function": None,
            },
            "SET_PLAY": {
                "hint": "セットプレー。",
                "instruction": "最初のひと息で『対象チーム＋セットプレーの種類』を言い切る。補足はその後ろに1文まで。",
                "suggested_function": "get_game_state",
            },
            "KICKOFF": {
                "hint": "キックオフ。",
                "instruction": "最初のひと息で『キックオフを行うチーム』を言い切る。前半・後半などの文脈は、その後ろに一言だけ。",
                "suggested_function": "get_game_state",
            },
            "PENALTY": {
                "hint": "ペナルティーキック。",
                "instruction": "最初のひと息で『PKを行うチーム』を言い切る。相手チームや緊張感の表現は後ろに短く添える。",
                "suggested_function": "get_game_state",
            },
            "FREE_KICK": {
                "hint": "フリーキック。",
                "instruction": "最初のひと息で『フリーキックを行うチーム』を言い切る。インダイレクトの場合のみ、直接ゴールを狙えない点を後ろに一言補足する。",
                "suggested_function": "get_game_state",
            },
            "BALL_PLACEMENT": {
                "hint": "ボールプレイスメント。",
                "instruction": "最初のひと息で『ボールプレイスメントを行うチーム』を言い切る。指定位置に触れる場合は後ろに回し、『センターサークル付近』『自陣・敵陣』のような大まかな表現にする。数値の座標（XやY）と左右の言及は禁止。",
                "suggested_function": "get_game_state",
            },
            "YELLOW_CARD": {
                "hint": "イエローカード。",
                "instruction": "最初のひと息で『警告を受けたチーム』を言い切る。一時退場や数的不利は、その後ろに一言。反則を繰り返している機体がいる場合に限り、番号を1回だけ添えてよい。",
                "suggested_function": "get_team_cards_and_fouls",
            },
            "RED_CARD": {
                "hint": "レッドカード。",
                "instruction": "最初のひと息で『退場になったチーム』を言い切る。今後の数的不利は、その後ろに一言。",
                "suggested_function": "get_team_cards_and_fouls",
            },
            "BALL_PLACEMENT_SUCCEEDED": {
                "hint": "ボールプレイスメント成功。",
                "instruction": "最初のひと息で『配置したチームと成功』を言い切る。所要時間や精度は後ろに一言だけ添える。",
                "suggested_function": "get_game_state",
            },
            "BALL_PLACEMENT_FAILED": {
                "hint": "ボールプレイスメント失敗。",
                "instruction": "最初のひと息で『失敗したチーム』を言い切る。残り距離などの理由は後ろに短く添える。",
                "suggested_function": "get_game_state",
            },
            "FOUL": {
                "hint": "ファール。",
                "instruction": "最初のひと息で『反則したチームと、何の反則か』を言い切る。基準値との比較や詳しい説明は後ろに回す（例:『トラップス、速度超過。秒速7.2メートル、制限は6.5メートルです。』）。数値は日本語で読み上げる。機体番号は原則言わない。",
                "suggested_function": "get_game_state",
            },
            "COLLISION": {
                "hint": "接触。",
                "instruction": "『どちらとどちらが接触したか』をチーム名で単語で言い切る。機体番号は言わない。",
                "suggested_function": "get_game_state",
            },
            "INVALID_GOAL": {
                "hint": "ノーゴール。",
                "instruction": "最初のひと息で『ゴールが認められなかったこと』を言い切る。理由や対象チームは、データに基づいて後ろに簡潔に添える。",
                "suggested_function": "get_game_state",
            },
            "PENALTY_KICK_FAILED": {
                "hint": "PK失敗。",
                "instruction": "最初のひと息で『失敗したチーム』を言い切る。ボール位置などは後ろに短く。",
                "suggested_function": "get_game_state",
            },
            "NO_PROGRESS": {
                "hint": "試合が動きません。",
                "instruction": "最初のひと息で『進行が止まっていること』を言い切る。発生位置や経過時間は後ろに添える。",
                "suggested_function": "get_game_state",
            },
            "BOT_SUBSTITUTION": {
                "hint": "ロボット交代。",
                "instruction": "最初のひと息で『交代するチーム』を言い切る。補足は一言まで。SSLのロボット交代は人間のサッカーのような戦術的交代ではなく、バッテリー切れや故障・転倒による退場が大半です。『戦術的な交代』『切り札の投入』といった語り方は禁止。理由を断定できないので、触れるとしても『バッテリーか不調とみられます』程度にとどめること。",
                "suggested_function": "get_ssl_rule",
            },
            "CHALLENGE_FLAG": {
                "hint": "チャレンジフラッグ。",
                "instruction": "最初のひと息で『チャレンジを要求したチーム』を言い切る。補足は一言まで。",
                "suggested_function": "get_game_state",
            },
            "EMERGENCY_STOP": {
                "hint": "エマージェンシーストップ。",
                "instruction": "最初のひと息で『緊急停止が出たこと』と対象チームを言い切る。",
                "suggested_function": "get_game_state",
            },
            "PREPARED": {
                "hint": "再開準備完了。",
                "instruction": "『再開準備が整ったこと』を短く伝える。所要時間は必要なときだけ後ろに添える。",
                "suggested_function": "get_game_state",
            },
            "TIMEOUT": {
                "hint": "タイムアウト。",
                "instruction": "最初のひと息で『タイムアウトを取ったチーム』を言い切る。",
                "suggested_function": "get_game_state",
            },
            "HALT": {
                "hint": "ハルト。",
                "instruction": "試合が一時停止したことを短く伝える。",
                "suggested_function": None,
            },
            "STOP": {
                "hint": "ストップ。",
                "instruction": "試合がストップ状態になったことを短く伝える。",
                "suggested_function": None,
            },
            "HALF_TIME": {
                "hint": "ハーフタイム。",
                "instruction": "最初のひと息でハーフタイムに入ったことと現在のスコアを言い切る。前半の総括はその後ろに2文まで。",
                "suggested_function": "get_game_state",
            },
            "GAME_END": {
                "hint": "試合終了。",
                "instruction": "最初のひと息で『試合終了』と最終スコアを言い切る。スコアは勝ったチームを先に読む。総括はその後ろに2文まで。",
                "suggested_function": "get_game_state",
            },
            "INPLAY_START": {
                "hint": "プレー再開。",
                "instruction": "『再開。』のように単語で短く伝える。ここから先は単語中心の実況に切り替える。",
                "suggested_function": None,
            },
        }

    def set_mode(self, mode: CommentaryMode) -> None:
        self._current_mode = mode

    def get_mode(self) -> CommentaryMode:
        return self._current_mode

    def generate_reflex(
        self, event_type: str, event_data: Dict[str, Any]
    ) -> CommentaryRequest:
        """Generate reflex-mode commentary for an event."""
        context = self._writer.get_context()

        priority = EVENT_PRIORITIES.get(event_type, DEFAULT_EVENT_PRIORITY)

        return CommentaryRequest(
            mode=CommentaryMode.REFLEX,
            event_type=event_type,
            event_data=event_data,
            context=context,
            priority=priority,
        )

    def generate_analysis(self, autonomous: bool = True) -> Optional[CommentaryRequest]:
        """Generate analyst-mode commentary."""
        context = self._writer.get_context()
        highlights = self._writer.get_pending_highlights()

        if self._writer.is_goal_under_review():
            analysis_type = "goal_under_review"
            payload = {
                "mode": "analyst",
                "analysis_type": analysis_type,
                "instruction": self._ANALYSIS_INSTRUCTIONS["goal_under_review"],
                "recommended_functions": self._get_recommended_functions(analysis_type),
                "context": {
                    "score": {
                        "blue": context.blue_score,
                        "yellow": context.yellow_score,
                    },
                    "elapsed_minutes": context.elapsed_seconds / 60.0,
                    "momentum": context.momentum,
                },
            }
            return CommentaryRequest(
                mode=CommentaryMode.ANALYST,
                event_data=payload,
                context=context,
                priority=1,
            )

        if autonomous:
            # Gemini 3.8 Live 自律解説モード:
            # 固定テンプレートを強制せず、最新のゲーム状況を提示してAI自身に切り口を自律選択させる
            payload = {
                "mode": "analyst",
                "instruction": (
                    "試合停止・膠着状態です。変な沈黙を作らず、直ちに自律して解説を展開してください。"
                    "同じ定型的な総括やチーム紹介の繰り返しは禁止。最新の視覚配置や各種ツール（カード、スタッツ、ルール、ロボット状態）"
                    "を活用し、毎回新鮮な独自の切り口で2〜3文以内で解説してください。"
                    "結論を第1文に置き、根拠は後ろに回すこと。プレーが再開すれば途中で断ち切られます。"
                ),
                "context": {
                    "score": {
                        "blue": context.blue_score,
                        "yellow": context.yellow_score,
                    },
                    "elapsed_minutes": round(context.elapsed_seconds / 60.0, 1),
                    "momentum": context.momentum,
                    "play_situation": self._writer.get_game_state_data().get(
                        "play_situation", "UNKNOWN"
                    ),
                    "recent_events": context.recent_events[-3:],
                },
            }
            if highlights:
                top_highlight = max(highlights, key=lambda h: h.score)
                payload["highlight"] = {
                    "type": top_highlight.event_type,
                    "data": top_highlight.data,
                    "importance": top_highlight.score,
                }
            return CommentaryRequest(
                mode=CommentaryMode.ANALYST,
                event_data=payload,
                context=context,
                priority=1,
            )

        if not highlights and not context.recent_events:
            return None

        analysis_type = self._determine_analysis_type(context, highlights)

        payload = {
            "mode": "analyst",
            "analysis_type": analysis_type,
            "instruction": self._ANALYSIS_INSTRUCTIONS.get(
                analysis_type, "試合状況を分析して解説する。"
            ),
            "recommended_functions": self._get_recommended_functions(analysis_type),
            "context": {
                "score": {"blue": context.blue_score, "yellow": context.yellow_score},
                "elapsed_minutes": context.elapsed_seconds / 60.0,
                "momentum": context.momentum,
            },
        }

        if highlights:
            top_highlight = max(highlights, key=lambda h: h.score)
            payload["highlight"] = {
                "type": top_highlight.event_type,
                "data": top_highlight.data,
                "importance": top_highlight.score,
            }

        return CommentaryRequest(
            mode=CommentaryMode.ANALYST,
            event_data=payload,
            context=context,
            priority=1,
        )

    def to_gemini_json(self, request: CommentaryRequest) -> str:
        """Convert CommentaryRequest to JSON for Gemini API."""
        if request.mode == CommentaryMode.REFLEX:
            template = self._reflex_templates.get(request.event_type, {})
            event_payload: Dict[str, Any] = {
                "type": request.event_type,
                "hint": template.get("hint", "")
                if isinstance(template, dict)
                else template,
                "instruction": template.get("instruction", "")
                if isinstance(template, dict)
                else "",
                "data": request.event_data or {},
            }
            if isinstance(template, dict) and template.get("suggested_function"):
                event_payload["suggested_function"] = template["suggested_function"]
            payload = {
                "mode": "reflex",
                "event": event_payload,
                "context": self._context_to_dict(request.context),
            }
        else:
            payload = {
                "mode": "analyst",
                "data": request.event_data or {},
                "context": self._context_to_dict(request.context),
            }

        return json.dumps(payload, ensure_ascii=False)

    def _context_to_dict(self, context: Optional[GameContext]) -> Dict[str, Any]:
        if not context:
            return {}

        blue_on_pos = (
            self._writer._is_team_defending_positive_half("blue")
            if hasattr(self._writer, "_is_team_defending_positive_half")
            else False
        )
        b_score = context.blue_score
        y_score = context.yellow_score
        b_name, y_name = (
            self._writer.get_team_names()
            if hasattr(self._writer, "get_team_names")
            else ("青", "黄")
        )

        if b_score > y_score:
            score_formatted = f"{b_name} {b_score} - {y_score} {y_name}（{b_score}対{y_score}）"
        elif y_score > b_score:
            score_formatted = f"{y_name} {y_score} - {b_score} {b_name}（{y_score}対{b_score}）"
        else:
            score_formatted = f"{b_score}対{y_score}の同点"

        return {
            "score": {"blue": b_score, "yellow": y_score},
            "score_formatted": score_formatted,
            # 実況の文体（INPLAY は単語、停止中は文章）を切り替える手がかり。
            # これが無いと system_instruction の「INPLAY 中は」が何にも紐付かない。
            "play_phase": self._writer.get_play_phase()
            if hasattr(self._writer, "get_play_phase")
            else "STOPPED",
            # 自陣・敵陣を取り違えないための内部情報。左右もプラス・マイナスも観客には
            # 伝わらないので、位置は relative_location（自陣／敵陣／ゴール前など）で話させる。
            "team_sides": {
                "blue": "内部参照専用（音声化禁止）: 自陣は座標X>0側" if blue_on_pos else "内部参照専用（音声化禁止）: 自陣は座標X<0側",
                "yellow": "内部参照専用（音声化禁止）: 自陣は座標X<0側" if blue_on_pos else "内部参照専用（音声化禁止）: 自陣は座標X>0側",
            },
            "elapsed_minutes": context.elapsed_seconds / 60.0,
            "momentum": context.momentum,
            "recent_events": context.recent_events[-3:],
        }

    _ANALYSIS_INSTRUCTIONS: Dict[str, str] = {
        "goal_replay": "直前のゴールを振り返る。第1文でスコアの変動を言い切り、シュート速度や距離はその後ろに置く。2〜3文以内。得点者の番号は、番号自体が話の中身になるときだけ1回添えてよい。",
        "goal_under_review": "現在ゴールかどうかレフェリーの判定・確認（VAR）中です。シュートの状況に触れつつ、審判の最終判定を待っている状況を2〜3文以内で伝えてください。判定前に勝手に『外れた』『無得点』『ノーゴール』と断定することは絶対に禁止です。同じ文言を繰り返さず一度だけ伝えて発話を終えてください。",
        "shot_analysis": "直前のシュートを分析する。第1文で結論（惜しかったのか、対応されたのか）を言い切り、コース・速度・キーパーの反応はその後ろに。2〜3文以内。機体番号は使わない。",
        "save_highlight": "直前のセーブを分析する。第1文でキーパーが止めたことを言い切り、反応速度やポジショニングはその後ろに。2〜3文以内。際立ったセーブのときだけ、キーパーの番号を最後に1回添えてよい。",
        "game_summary": "ここまでの試合を総括する。第1文はスコアと流れの結論。ハイライトや両チームの戦い方はその後ろに。2〜3文以内。",
        "team_introduction": "両チームの特徴を紹介する。注目点を2〜3文以内で簡潔に伝える。",
        "tactical_analysis": "現在の戦術的状況を分析する。第1文でどちらが優位かを言い切り、数的優位や攻撃パターンの根拠はその後ろに。2〜3文以内。",
    }

    def _determine_analysis_type(self, context: GameContext, highlights: list) -> str:
        if self._writer.is_goal_under_review():
            return "goal_under_review"

        if highlights:
            top = max(highlights, key=lambda h: h.score)
            if top.event_type == "GOAL":
                return "goal_replay"
            elif top.event_type == "POSSIBLE_GOAL":
                return "goal_under_review"
            elif top.event_type in ["FAST_SHOT", "SHOT"]:
                return "shot_analysis"
            elif top.event_type == "SAVE":
                return "save_highlight"

        if context.elapsed_seconds > 60 * 5:
            return "game_summary"
        else:
            return "team_introduction"

    def _get_recommended_functions(self, analysis_type: str) -> list:
        recommendations: Dict[str, list] = {
            "goal_replay": [
                {
                    "function": "get_highlight_details",
                    "args": {"highlight_type": "goal"},
                    "purpose": "ゴールの詳細データ取得",
                },
                {
                    "function": "get_robot_status",
                    "purpose": "シューターの位置と状態確認",
                },
            ],
            "goal_under_review": [
                {
                    "function": "get_game_state",
                    "purpose": "審判の判定状況・試合ステータス確認",
                },
                {
                    "function": "get_highlight_details",
                    "args": {"highlight_type": "shot"},
                    "purpose": "直前のシュート状況確認",
                },
            ],
            "shot_analysis": [
                {
                    "function": "get_highlight_details",
                    "args": {"highlight_type": "shot"},
                    "purpose": "シュートの速度とコース",
                },
                {"function": "get_ball_trajectory", "purpose": "ボールの軌跡確認"},
            ],
            "save_highlight": [
                {
                    "function": "get_highlight_details",
                    "args": {"highlight_type": "save"},
                    "purpose": "セーブの詳細",
                },
                {"function": "get_robot_status", "purpose": "キーパーの反応確認"},
            ],
            "game_summary": [
                {"function": "get_game_state", "purpose": "スコアと試合状況"},
                {"function": "get_match_stats", "purpose": "試合全体の統計サマリー"},
                {
                    "function": "get_highlight_details",
                    "args": {"highlight_type": "any", "count": 3},
                    "purpose": "主要ハイライト",
                },
            ],
            "team_introduction": [
                {"function": "get_all_robots_summary", "purpose": "出場ロボット一覧"},
                {
                    "function": "get_team_cards_and_fouls",
                    "purpose": "カード・ファール状況",
                },
            ],
            "tactical_analysis": [
                {
                    "function": "get_event_history",
                    "args": {"count": 5},
                    "purpose": "直近イベントの流れ",
                },
                {"function": "get_all_robots_summary", "purpose": "全ロボット概要"},
                {"function": "get_game_state", "purpose": "試合の流れ"},
            ],
        }
        return recommendations.get(
            analysis_type, [{"function": "get_game_state", "purpose": "試合状況確認"}]
        )
