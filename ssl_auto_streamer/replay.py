# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""試合ログのリプレイと、画面で選べるシナリオの一覧。"""

import asyncio
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from ssl_auto_streamer.ssl.log_reader import (
    MSG_TYPE_SSL_REFBOX_2013,
    MSG_TYPE_SSL_VISION_2014,
    MSG_TYPE_SSL_VISION_TRACKER_2020,
    SSLLogReader,
)

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).parent.parent / "tests" / "data"
_SAMPLE_LOG = _DATA_DIR / "sample_match.log.gz"

_REAL_MATCH = "実試合切り出し"
_CATEGORY_ORDER = {_REAL_MATCH: 0, "長尺マッチ": 1, "基本シナリオ": 2}

_SCENARIOS: Dict[str, Dict[str, Any]] = {
    # 実試合切り出し（公式大会実データ）
    "real_goal_and_timeout.log.gz": {
        "name": "実試合: ibis vs TRAPS — 先制ゴール・タイムアウト (75秒)",
        "category": "実試合切り出し",
        "description": "公式戦実データ。キックオフ、パス連携、ibis先制ゴール、TRAPSのタイムアウトを含む白熱の攻防",
        "recommended": True,
    },
    "real_foul_placement_card.log.gz": {
        "name": "実試合: ibis vs RoboDragons — 衝突・妨害・累積カード (45秒)",
        "category": "実試合切り出し",
        "description": "公式戦実データ。ロボット衝突、ボールアウト、プレイスメント妨害の累積によるイエローカード提示",
        "recommended": True,
    },
    "real_fast_shot_and_placement.log.gz": {
        "name": "実試合: ibis vs RoboDragons — 高速キック反則・配置 (45秒)",
        "category": "実試合切り出し",
        "description": "公式戦実データ。速度超過キック反則、ラインアウト、ボールプレイスメント、STOP判定",
        "recommended": False,
    },
    "real_foul_and_card.log.gz": {
        "name": "実試合: ibis vs RoboDragons — 配置失敗・累積反則 (40秒)",
        "category": "実試合切り出し",
        "description": "公式戦実データ。プレイスメント時間切れ失敗、複数ファウル宣告、イエローカード提示",
        "recommended": False,
    },
    # 既存マッチ・シナリオ
    "sample_match.log.gz": {
        "name": "サンプルマッチ: フルゲーム攻防・VAR (65秒)",
        "category": "実試合切り出し",
        "description": "実試合ログ。パス・シュート・ゴール判定審議・得点承認を含む総合マッチログ",
        "recommended": True,
    },
    "scenario_8_tactical_foul_and_card.log.gz": {
        "name": "シナリオ8: 危険な衝突・イエローカード・直接FK (40秒)",
        "category": "長尺マッチ",
        "description": "激しい衝突タックル、STOP、イエローカード提示、戦術解説、直接FK、ボールアウト、ボールプレイスメント",
        "recommended": True,
    },
    "scenario_7_counter_attack_goal.log.gz": {
        "name": "シナリオ7: カウンター速攻・リバウンドゴール・VAR (42秒)",
        "category": "長尺マッチ",
        "description": "キックオフ、パス連携、インターセプト、高速カウンター、シュート、セーブ、リバウンドゴール、判定審議、ゴール確定",
        "recommended": True,
    },
    "scenario_1_goal.log.gz": {
        "name": "シナリオ1: シュート・ゴール (10秒)",
        "category": "基本シナリオ",
        "description": "パスから高速シュート、ゴール判定まで",
        "recommended": False,
    },
    "scenario_2_foul_card.log.gz": {
        "name": "シナリオ2: 衝突ファール・STOP (8秒)",
        "category": "基本シナリオ",
        "description": "ロボット同士の衝突とSTOP判定",
        "recommended": False,
    },
    "scenario_3_pass_chain.log.gz": {
        "name": "シナリオ3: 連続パス展開 (8秒)",
        "category": "基本シナリオ",
        "description": "複数ロボット間でのパス連携",
        "recommended": False,
    },
    "scenario_4_penalty_save.log.gz": {
        "name": "シナリオ4: ペナルティキック・GKセーブ (8秒)",
        "category": "基本シナリオ",
        "description": "PK準備からキック、GKによるファインセーブ",
        "recommended": False,
    },
    "scenario_5_ball_out.log.gz": {
        "name": "シナリオ5: タッチラインボールアウト (10秒)",
        "category": "基本シナリオ",
        "description": "ドリブルからラインアウト、STOP判定",
        "recommended": False,
    },
    "scenario_6_minimal_smoke.log.gz": {
        "name": "シナリオ6: 最小スモークテスト (1秒)",
        "category": "基本シナリオ",
        "description": "1パケットのみの最小疎通テスト",
        "recommended": False,
    },
}


def list_scenarios() -> List[Dict[str, Any]]:
    """リプレイできるシナリオを、おすすめ順に返す。"""
    sources = [(p, _REAL_MATCH) for p in (_DATA_DIR / "real_cuts").glob("*.log.gz")]
    sources += [(p, "基本シナリオ") for p in (_DATA_DIR / "scenarios").glob("*.log.gz")]
    if _SAMPLE_LOG.exists():
        sources.append((_SAMPLE_LOG, _REAL_MATCH))

    scenarios = []
    for path, category in sources:
        meta = _SCENARIOS.get(path.name, {})
        scenarios.append(
            {
                "id": path.name.removesuffix(".log.gz"),
                "filename": path.name,
                "path": str(path),
                "name": meta.get("name", path.name),
                "category": meta.get("category", category),
                "description": meta.get("description", ""),
                "recommended": meta.get("recommended", False),
            }
        )
    scenarios.sort(
        key=lambda s: (
            not s["recommended"],
            _CATEGORY_ORDER.get(s["category"], len(_CATEGORY_ORDER)),
            s["name"],
        )
    )
    return scenarios


class ReplayController:
    """ログのパケットを、UDP で受けたときと同じ処理に等倍速で流す。"""

    def __init__(
        self,
        on_tracker: Callable[[Any], None],
        on_referee: Callable[[Any], None],
        on_geometry: Callable[[Any], None],
        begin_match: Callable[[], Awaitable[None]],
    ):
        """begin_match は、前の試合の状態を捨てて新しい試合に備える処理。"""
        self._on_tracker = on_tracker
        self._on_referee = on_referee
        self._on_geometry = on_geometry
        self._begin_match = begin_match
        self._task: Optional[asyncio.Task] = None
        self._preparation: Optional[asyncio.Task] = None
        self._log_path: Optional[str] = None
        self._loop = False

    @property
    def active(self) -> bool:
        return self._task is not None and not self._task.done()

    def status(self) -> Dict[str, Any]:
        return {
            "active": self.active,
            "log_path": self._log_path if self.active else None,
            "loop": self._loop,
        }

    def start(
        self, log_path: Optional[str] = None, loop: bool = False, new_match: bool = True
    ) -> bool:
        """リプレイを始める。ログが無ければ False。

        new_match=False は、起動直後で捨てる状態が無いときに使う。
        """
        path = Path(log_path) if log_path else _SAMPLE_LOG
        if not path.exists():
            logger.error("Replay log not found: %s", path)
            return False
        self._cancel()
        self._log_path = str(path)
        self._loop = loop
        self._task = asyncio.create_task(self._run(new_match))
        logger.info("Started replay: %s", path)
        return True

    def stop(self) -> bool:
        """リプレイを止める。動いていなければ False。"""
        if not self.active:
            return False
        self._cancel()
        logger.info("Replay stopped")
        return True

    async def wait(self) -> None:
        """今のリプレイが終わるまで待つ。"""
        if self._task is not None:
            await asyncio.wait({self._task})

    def _cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    async def _run(self, new_match: bool) -> None:
        try:
            if new_match:
                # 新しいセッションの準備ができてから流す。先に流すと冒頭を実況できない。
                # リプレイだけを止めたときに、セッションの切り替えまで中断させない。
                self._preparation = asyncio.create_task(self._begin_match())
                await asyncio.shield(self._preparation)
            with SSLLogReader(self._log_path) as reader:
                async for packet in reader.iter_timed_packets(speed=1.0, loop=self._loop):
                    self._deliver(packet)
            logger.info("Log replay finished")
        except Exception:
            logger.exception("Error during log replay")

    def _deliver(self, packet: Any) -> None:
        if packet.message_type == MSG_TYPE_SSL_VISION_TRACKER_2020:
            tracker = packet.decode()
            if tracker and tracker.HasField("tracked_frame"):
                self._on_tracker(tracker.tracked_frame)
        elif packet.message_type == MSG_TYPE_SSL_REFBOX_2013:
            referee = packet.decode()
            if referee:
                self._on_referee(referee)
        elif packet.message_type == MSG_TYPE_SSL_VISION_2014:
            wrapper = packet.decode()
            if wrapper and wrapper.HasField("geometry"):
                self._on_geometry(wrapper.geometry)
