# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""モデルに渡す文面を、すべてここで組み立てる。

渡すものは4種類ある。

* **instructions** … system_instruction。話し方の規則と、試合中に変わらない知識
  （ルール、大会、チーム）。チームが判明したら丸ごと差し替える。
* **briefing** … セッション作成時に渡す、いまの試合状況。
* **context** … 起きた事実の共有。発話は求めない。
* **speak** … 発話の要求。``instruction`` は必ず1つだけ付ける。

context と speak は同じ形の JSON で、``delivery`` で区別する。形式の説明は
config/system_instruction.md にもあるので、変えるときは両方を揃えること。
"""

import json
from typing import Any, Dict, List, Optional, Tuple

from ssl_auto_streamer.data import (
    get_team_profile_from_data,
    get_team_reading_from_data,
)
from ssl_auto_streamer.statler.world_model_writer import (
    DEFAULT_BLUE_TEAM_NAME,
    DEFAULT_YELLOW_TEAM_NAME,
    WorldModelWriter,
)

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

SEQUENCE_INSTRUCTION = (
    "直前までに渡した一連のセットプレーの流れを、最終的な状況を主にして2〜3文でまとめて"
    "伝えてください。各段階を逐一読み上げず、「なぜ止まり、どう再開するか」が分かるように"
    "1つの流れとして話すこと。最終的な状況（誰の、何で再開するか）を最初のひと息で言い切り、"
    "そこに至った理由は後ろに回すこと。途中で断ち切られても要点が残るようにする。"
)

CATCHUP_INSTRUCTION = (
    "実況が試合の進行に遅れています。溜まっていた展開は逐一述べず、"
    "最新の状況から実況を立て直してください。1〜2文で簡潔に。"
    "「先ほどから」「その間に」といった前置きを付けず、いま起きていることを"
    "最初のひと息で言い切ること。"
)

STOPPAGE_INSTRUCTION = (
    "試合が一時停止しました。まず何が起きて止まったのかを最初のひと息で言い切り、"
    "その後、不自然な沈黙を作らず、直前のプレーや両チームのポジショニング・戦況を"
    "自律して2〜3文で解説してください。"
)

ANALYSIS_INSTRUCTION = (
    "試合停止・膠着状態です。変な沈黙を作らず、直ちに自律して解説を展開してください。"
    "同じ定型的な総括やチーム紹介の繰り返しは禁止。最新の視覚配置や各種ツール（カード、スタッツ、ルール、ロボット状態）"
    "を活用し、毎回新鮮な独自の切り口で2〜3文以内で解説してください。"
    "結論を第1文に置き、根拠は後ろに回すこと。プレーが再開すれば途中で断ち切られます。"
)

GOAL_REVIEW_INSTRUCTION = (
    "現在ゴールかどうかレフェリーの判定・確認（VAR）中です。シュートの状況に触れつつ、審判の最終判定を待っている状況を2〜3文以内で伝えてください。判定前に勝手に『外れた』『無得点』『ノーゴール』と断定することは絶対に禁止です。同じ文言を繰り返さず一度だけ伝えて発話を終えてください。"
)

GREETING_INSTRUCTION = (
    "試合前の挨拶として、対戦カード（両チーム名）と簡単な見どころを述べてください。"
    "「システム起動」などのメタ発言は禁止。"
)

OPERATOR_INSTRUCTION = (
    "配信の運営者からの入力です。質問には答え、依頼には従い、2〜3文以内で実況者として"
    "視聴者に向けて話してください。運営者から頼まれたことには触れないこと。"
)

# 止まった事実だけでなく、間を埋める解説まで任せる事象
STOPPAGE_EVENTS = ("STOP", "HALT", "TIMEOUT", "BALL_PLACEMENT")

# 実況は途中で断ち切られる前提で書く（SpeechScheduler の立て直しと割り込み）。
# そのため instruction は必ず「最初のひと息に何を置くか」から始める。
# 機体番号は原則使わない。番号そのものが話の中身になる場面（得点者など）だけ、
# 要点を言い切った後ろに添える。
EVENT_TEMPLATES: Dict[str, Dict[str, Optional[str]]] = {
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


def to_json(message: Dict[str, Any]) -> str:
    return json.dumps(message, ensure_ascii=False)


def as_context(message: Dict[str, Any]) -> Dict[str, Any]:
    """発話を求めない共有にする。話し方の指示を付けると、話し始める理由になる。"""
    facts = {k: v for k, v in message.items() if k != "instruction"}
    return {"delivery": "context", **facts}


def as_sequence(final: Dict[str, Any], steps: List[str]) -> Dict[str, Any]:
    """連鎖をまとめて1本で語らせる。状況は最後のステップ（＝今）のものを使う。"""
    return {
        **final,
        "kind": "sequence",
        "steps": list(steps),
        "instruction": SEQUENCE_INSTRUCTION,
    }


def as_catchup(latest: Dict[str, Any], skipped: List[str]) -> Dict[str, Any]:
    """遅れを取り戻すため、最新だけを語らせる。

    飛ばした事象は種別だけ添える。詳細は発生時に context で渡してあるので、
    モデルは「触れずに進む」判断も「一言でまとめる」判断もできる。
    """
    return {
        **latest,
        "kind": "catchup",
        "skipped": list(skipped),
        "instruction": CATCHUP_INSTRUCTION,
    }


def build_knowledge(
    ssl_rules: Dict[str, Any],
    team_profiles: Dict[str, Any],
    blue_team_name: Optional[str] = None,
    yellow_team_name: Optional[str] = None,
    tournament_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """試合中に変わらない知識。"""
    basic = ssl_rules["basic_info"]
    knowledge: Dict[str, Any] = {
        "ssl_rules": {
            "summary": "RoboCup Small Size League の基本ルール",
            "field": basic["field_size"],
            "robot_limits": basic["robot_limits"],
            "match_duration": basic["match_duration"],
            "speed_limits": {
                "ball_speed_limit_mps": basic["ball_speed_limit"],
                "robot_speed_in_stop_mps": basic["robot_speed_in_stop"],
            },
            "key_fouls": [
                {"name": name, **details} for name, details in ssl_rules["fouls"].items()
            ],
            "set_plays": ssl_rules["set_plays"],
        },
    }
    if tournament_context:
        knowledge["tournament_context"] = tournament_context

    names = {"blue_team": blue_team_name, "yellow_team": yellow_team_name}
    for key, name in names.items():
        knowledge[key] = (
            {
                "name": get_team_reading_from_data(name, team_profiles),
                "key": name,
                **get_team_profile_from_data(name, team_profiles),
            }
            if name
            else {"note": "チーム名はまだ届いていません"}
        )
    if blue_team_name and yellow_team_name:
        styles = [knowledge[key].get("style", "不明") for key in names]
        knowledge["matchup"] = (
            f"{styles[0]} vs {styles[1]}の対戦。スタイルの違いに注目"
            if "不明" not in styles
            else f"{knowledge['blue_team']['name']} vs {knowledge['yellow_team']['name']}の対戦"
        )
    return knowledge


class PromptBuilder:
    """世界モデルの現在の状態から文面を作る。"""

    def __init__(
        self,
        writer: WorldModelWriter,
        system_instruction: str = "",
        ssl_rules: Optional[Dict[str, Any]] = None,
        team_profiles: Optional[Dict[str, Any]] = None,
        tournament_context: Optional[Dict[str, Any]] = None,
    ):
        self._writer = writer
        self._system_instruction = system_instruction
        self._ssl_rules = ssl_rules or {}
        self._team_profiles = team_profiles or {}
        self._tournament_context = tournament_context or {}

    # ------------------------------------------------------ セッションの前提

    def _known_team_names(self) -> Tuple[Optional[str], Optional[str]]:
        blue, yellow = self._writer.get_team_names()
        unknown = ("", None, "Unknown", "不明なチーム")
        return (
            None if blue in (*unknown, DEFAULT_BLUE_TEAM_NAME) else blue,
            None if yellow in (*unknown, DEFAULT_YELLOW_TEAM_NAME) else yellow,
        )

    def instructions(self) -> str:
        if not self._ssl_rules:
            return self._system_instruction
        blue, yellow = self._known_team_names()
        knowledge = build_knowledge(
            self._ssl_rules, self._team_profiles, blue, yellow, self._tournament_context
        )
        body = json.dumps(knowledge, ensure_ascii=False, indent=2)
        return f"{self._system_instruction}\n\n# Match Knowledge\n\n{body}"

    def briefing(self) -> str:
        """いまの試合状況。途中で作り直したセッションも、ここから実況を続けられる。"""
        return to_json(
            {
                "delivery": "context",
                "kind": "briefing",
                "game_state": self._writer.get_game_state_data(),
                "cards_and_fouls": self._writer.get_team_cards_and_fouls_data(),
                "event_history": self._writer.get_event_history_data(10),
            }
        )

    # -------------------------------------------------------------- 発話の要求

    def situation(self) -> Dict[str, Any]:
        """どの発話にも添える、いまの状況。"""
        state = self._writer.get_game_state_data()
        return {
            "score": state["score"],
            "score_formatted": state["score_formatted"],
            # 実況の文体（INPLAY は単語、停止中は文章）を切り替える手がかり
            "play_phase": self._writer.get_play_phase(),
            # 自陣・敵陣を取り違えないための内部情報。左右もプラス・マイナスも観客には
            # 伝わらないので、位置は relative_location（自陣／敵陣など）で話させる。
            "team_sides": {
                team: side["desc"] for team, side in state["team_sides"].items()
            },
            "elapsed_minutes": state["elapsed_minutes"],
            "momentum": state["momentum"],
            "recent_events": state["recent_events"][-3:],
        }

    def event(
        self, event_type: str, data: Dict[str, Any], explain_stoppage: bool = False
    ) -> Dict[str, Any]:
        template = EVENT_TEMPLATES.get(event_type, {})
        event: Dict[str, Any] = {
            "type": event_type,
            "hint": template.get("hint") or "",
            "data": data,
        }
        if template.get("suggested_function"):
            event["suggested_function"] = template["suggested_function"]
        instruction = (
            STOPPAGE_INSTRUCTION if explain_stoppage else template.get("instruction") or ""
        )
        return {
            "kind": "event",
            "event": event,
            "situation": self.situation(),
            "instruction": instruction,
        }

    def analysis(self) -> Dict[str, Any]:
        """沈黙を埋める解説。切り口はモデルに選ばせる。"""
        message: Dict[str, Any] = {
            "kind": "analysis",
            "situation": {
                **self.situation(),
                "play_situation": self._writer.get_game_state_data()["play_situation"],
            },
            "instruction": ANALYSIS_INSTRUCTION,
        }
        if self._writer.is_goal_under_review():
            message["instruction"] = GOAL_REVIEW_INSTRUCTION
            return message
        highlights = self._writer.get_pending_highlights()
        if highlights:
            top = max(highlights, key=lambda h: h.score)
            message["highlight"] = {"type": top.event_type, "data": top.data}
        return message

    def greeting(self) -> Optional[Dict[str, Any]]:
        """試合前の挨拶。対戦カードが分からないうちは None。"""
        blue, yellow = self._known_team_names()
        if not blue or not yellow:
            return None
        return {
            "kind": "greeting",
            "teams": {
                "blue": get_team_reading_from_data(blue, self._team_profiles),
                "yellow": get_team_reading_from_data(yellow, self._team_profiles),
            },
            "situation": self.situation(),
            "instruction": GREETING_INSTRUCTION,
        }

    def operator(self, text: str) -> Dict[str, Any]:
        return {
            "kind": "operator",
            "text": text,
            "situation": self.situation(),
            "instruction": OPERATOR_INSTRUCTION,
        }
