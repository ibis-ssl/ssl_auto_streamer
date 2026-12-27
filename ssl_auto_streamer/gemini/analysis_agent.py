# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Analysis Agent - Interactions API で別の Gemini モデルに深い試合分析をさせる。"""

import asyncio
import json
import logging
from typing import Any, Callable, Dict, List, Optional

from ssl_auto_streamer.gemini.live_session import create_client
from ssl_auto_streamer.statler import WorldModelWriter

logger = logging.getLogger(__name__)

DEFAULT_ANALYSIS_MODEL = "gemini-3.5-flash-lite"

# 分析タイプごとのプロンプトテンプレート
_PROMPT_TEMPLATES: Dict[str, str] = {
    "momentum": (
        "あなたはRoboCup Small Size League（SSL）の実況解説者です。"
        "以下の初期データをもとに、必要であれば追加でツールを呼び出してデータを補完し、"
        "現在の試合の流れ・どちらが優勢か・転機となった出来事を2〜4文で分析してください。"
        "実況者が読み上げることを前提に、断定的で自然な日本語で記述してください。\n\n"
        "{data}"
    ),
    "player_spotlight": (
        "あなたはRoboCup Small Size League（SSL）の実況解説者です。"
        "以下の初期データをもとに、必要であれば追加でツールを呼び出してデータを補完し、"
        "注目すべきロボットの活躍・役割・パフォーマンスを2〜4文で紹介してください。"
        "{context_hint}"
        "実況者が読み上げることを前提に、断定的で自然な日本語で記述してください。\n\n"
        "{data}"
    ),
    "match_prediction": (
        "あなたはRoboCup Small Size League（SSL）の実況解説者です。"
        "以下の初期データをもとに、必要であれば追加でツールを呼び出してデータを補完し、"
        "残り時間と現在の状況から今後の展開予測を2〜4文で述べてください。"
        "実況者が読み上げることを前提に、断定的で自然な日本語で記述してください。\n\n"
        "{data}"
    ),
    "halftime_summary": (
        "あなたはRoboCup Small Size League（SSL）の実況解説者です。"
        "以下の初期データをもとに、必要であれば追加でツールを呼び出してデータを補完し、"
        "前半の総括（得点経緯・支配的だったチーム・両チームの課題）を2〜4文でまとめてください。"
        "実況者が読み上げることを前提に、断定的で自然な日本語で記述してください。\n\n"
        "{data}"
    ),
}


class AnalysisAgent:
    """試合データを集め、必要ならツールも使わせて、読み上げ用の分析文を作る。

    tool_declarations: 実況モデルと共有する function_declarations のうち
        request_analysis を除いたリスト（再帰防止）。
    tool_executor: FunctionHandler.handle（同期）を渡す。
    """

    def __init__(
        self,
        writer: WorldModelWriter,
        config: Dict[str, Any],
        get_api_key: Callable[[], str] = lambda: "",
        tool_declarations: Optional[List[Dict[str, Any]]] = None,
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
        tournament_context: Optional[Dict[str, Any]] = None,
    ):
        self._writer = writer
        self._config = config
        self._get_api_key = get_api_key
        self._tools = [{"type": "function", **d} for d in tool_declarations or []]
        self._tool_executor = tool_executor
        self._tournament_context = tournament_context or {}
        self._client: Any = None
        self._client_key = ""

    async def close(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.aio.aclose()

    async def _get_client(self) -> Any:
        key = self._get_api_key()
        if not key:
            raise ValueError("GEMINI_API_KEY not set")
        if self._client is None or key != self._client_key:
            await self.close()
            self._client = create_client(key)
            self._client_key = key
        return self._client

    async def analyze(self, analysis_type: str, context: Optional[str] = None) -> Dict[str, Any]:
        """指定した分析タイプで試合データを収集し、分析させる。

        制限時間は、ツールの往復を含めた全体にかかる。待つ間、実況は続きを話せない。
        """
        if not self._config.get("enabled", True):
            return {"analysis": "分析機能は現在無効です。"}

        data = self._collect_initial_data(analysis_type)
        prompt = self._build_prompt(analysis_type, data, context)
        try:
            text = await asyncio.wait_for(
                self._generate(prompt), self._config.get("timeout_seconds", 5)
            )
            logger.info("AnalysisAgent: %s analysis completed", analysis_type)
            return {"analysis": text}
        except Exception as e:
            logger.warning(
                "AnalysisAgent failed (%s): %s: %s, using fallback",
                analysis_type, type(e).__name__, e,
            )
            return self._fallback_analysis(analysis_type, data)

    def _collect_initial_data(self, analysis_type: str) -> Dict[str, Any]:
        """分析タイプに応じて WorldModelWriter から初期データを収集する。"""
        collectors = {
            "momentum": lambda: {
                "game_state": self._writer.get_game_state_data(),
                "recent_events": self._writer.get_event_history_data(10),
                "stats": self._writer.get_match_stats_data(),
            },
            "player_spotlight": lambda: {
                "robots": self._writer.get_all_robots_summary_data("all"),
                "recent_events": self._writer.get_event_history_data(10),
                "stats": self._writer.get_match_stats_data(),
            },
            "match_prediction": lambda: {
                "game_state": self._writer.get_game_state_data(),
                "stats": self._writer.get_match_stats_data(),
                "cards_and_fouls": self._writer.get_team_cards_and_fouls_data(),
            },
            "halftime_summary": lambda: {
                "game_state": self._writer.get_game_state_data(),
                "robots": self._writer.get_all_robots_summary_data("all"),
                "stats": self._writer.get_match_stats_data(),
                "recent_events": self._writer.get_event_history_data(10),
                "cards_and_fouls": self._writer.get_team_cards_and_fouls_data(),
            },
        }

        collector = collectors.get(analysis_type)
        if collector:
            try:
                data = collector()
                if self._tournament_context:
                    data["tournament_context"] = self._tournament_context
                return data
            except Exception as e:
                logger.warning(f"Data collection error for {analysis_type}: {e}")
                return {}
        if self._tournament_context:
            return {"tournament_context": self._tournament_context}
        return {}

    def _build_prompt(
        self, analysis_type: str, data: Dict[str, Any], context: Optional[str]
    ) -> str:
        """プロンプトを構築する。"""
        template = _PROMPT_TEMPLATES.get(analysis_type, _PROMPT_TEMPLATES["momentum"])
        context_hint = f"着目点: {context}\n" if context else ""
        data_str = json.dumps(data, ensure_ascii=False, indent=2)
        tournament_constraint = ""
        if self._tournament_context:
            tournament_constraint = (
                "大会情報の扱い: tournament_context の掲載済み結果と日程だけを根拠にしてください。"
                "順位、勝ち点、得失点差、決勝トーナメント進出確定は、明示データがない限り断定しないでください。\n\n"
            )

        return tournament_constraint + template.format(data=data_str, context_hint=context_hint)

    async def _generate(self, prompt: str) -> str:
        """モデルが文章を返すまで、ツールの呼び出しに応え続ける。"""
        client = await self._get_client()
        # 試合データをサーバーに残さないため store=False にし、履歴は毎回渡し直す
        history: List[Any] = [
            {"type": "user_input", "content": [{"type": "text", "text": prompt}]}
        ]
        for _ in range(self._config.get("max_tool_iterations", 3) + 1):
            interaction = await client.aio.interactions.create(
                model=self._config.get("model") or DEFAULT_ANALYSIS_MODEL,
                store=False,
                input=history,
                tools=self._tools,
                generation_config={
                    "max_output_tokens": self._config.get("max_output_tokens", 512)
                },
            )
            calls = [s for s in interaction.steps if s.type == "function_call"]
            if not calls:
                if not interaction.output_text:
                    raise ValueError(f"No text in response (status={interaction.status})")
                return interaction.output_text.strip()

            history.extend(interaction.steps)
            for call in calls:
                logger.debug("AnalysisAgent tool call: %s(%s)", call.name, call.arguments)
                result = (
                    self._tool_executor(call.name, call.arguments)
                    if self._tool_executor
                    else {"error": f"No tool executor configured: {call.name}"}
                )
                history.append(
                    {
                        "type": "function_result",
                        "call_id": call.id,
                        "name": call.name,
                        "result": result,
                    }
                )
        raise ValueError("Max tool iterations reached without final text response")

    def _fallback_analysis(self, analysis_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """API が利用できない場合のフォールバック分析テキストを生成する。"""
        game_state = data.get("game_state", {})
        score = game_state.get("score", {})
        score_blue = score.get("blue", "?")
        score_yellow = score.get("yellow", "?")

        messages = {
            "momentum": f"スコア青{score_blue}対黄{score_yellow}で試合は続いている。",
            "player_spotlight": "各ロボットがそれぞれの役割を果たしている。",
            "match_prediction": f"スコア青{score_blue}対黄{score_yellow}。このまま終盤まで接戦が続くか。",
            "halftime_summary": f"前半はスコア青{score_blue}対黄{score_yellow}で折り返した。",
        }

        text = messages.get(analysis_type, "試合は続いている。")
        return {"analysis": text}
