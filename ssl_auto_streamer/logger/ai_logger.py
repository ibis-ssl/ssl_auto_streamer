# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""実況 AI の活動を JSONL に記録する。

ファイルは Live セッションごとに分ける。発話（Turn）1つにつき、必ず
``prompt_sent`` と ``utterance`` が1件ずつ残る。

* ``utterance`` … 生成の結果。status は TurnOutcome の値。
* ``playback_cut`` … 聞き手に届く前に音声を捨てた記録。生成が完了した発話でも、
  再生中に切れば残る。ブラウザの実測値（measured）は後から届くので、同じ turn_id の
  最後の1件を採用すること。
"""

import datetime
import json
import logging
import threading
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from ssl_auto_streamer.commentary.turn import Turn

logger = logging.getLogger(__name__)

# PCM 24000Hz, 16-bit mono -> 48000 bytes/sec -> 48 bytes/ms
SAMPLE_RATE = 24000
BYTES_PER_SAMPLE = 2  # 16-bit
BYTES_PER_SECOND = SAMPLE_RATE * BYTES_PER_SAMPLE  # 48000
BYTES_PER_MS = BYTES_PER_SECOND / 1000.0  # 48.0

DEFAULT_LOG_DIR = Path(__file__).parent.parent.parent / "logs" / "ai"

# 後から届く実測値を結び付けるために覚えておく発話の数
_REMEMBERED_TURNS = 16


def estimate_played_text(full_text: str, completion_rate: float) -> str:
    """音声再生完了率に基づいて、どこまで発音されたかのテキストを推定する。"""
    if not full_text:
        return ""

    rate = max(0.0, min(1.0, completion_rate))
    if rate >= 0.98:
        return full_text
    if rate <= 0.05:
        return f"{full_text[:max(1, int(len(full_text) * 0.1))]}… [開始直後で中断: {int(rate * 100)}%]"

    target_len = int(len(full_text) * rate)
    target_len = max(1, min(len(full_text), target_len))

    # 句読点（、。！？）が直前（最大4文字以内）にあれば、そこで区切る
    snippet = full_text[:target_len]
    punctuation = ("、", "。", "！", "？", " ", "\n")
    for offset in range(min(5, len(snippet))):
        idx = len(snippet) - 1 - offset
        if snippet[idx] in punctuation:
            snippet = snippet[: idx + 1]
            break

    return f"{snippet}… [{int(rate * 100)}%で中断]"


# 文末とみなす記号。これで終わっていれば一区切りついた発話だったと判断する。
SENTENCE_ENDINGS = ("。", "！", "？", "!", "?", "」", "…")

# これ未満の再生時間で切られた発話は、聞き手には断片にしか聞こえない。
HARMFUL_PLAYED_MS_THRESHOLD = 3000

# 意図して断ち切る中断。聞き手には途切れて聞こえるが、事故ではなく設計上の判断
# なので「有害中断」には数えない（数えると改善が悪化に見える）。
INTENTIONAL_INTERRUPT_REASONS = frozenset(
    {"catchup_backlog", "operator", "operator_voice", "session_closed"}
)


def is_harmful_interruption(
    played_ms: int, transcription: str, reason: Optional[str] = None
) -> bool:
    """聞き手に「途切れた」と感じさせる中断かどうかを判定する。

    有害なのは、短時間で切られたか、文が終わりきっていない場合。
    """
    if reason in INTENTIONAL_INTERRUPT_REASONS or played_ms <= 0:
        return False
    if played_ms < HARMFUL_PLAYED_MS_THRESHOLD:
        return True
    text = (transcription or "").strip()
    return bool(text) and not text.endswith(SENTENCE_ENDINGS)


class AiActivityLogger:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        log_dir: Optional[Path] = None,
    ):
        cfg = config or {}
        self._enabled = cfg.get("enabled", True)
        self._save_to_file = cfg.get("save_to_file", True)
        configured = log_dir or cfg.get("log_dir")
        self._log_dir = Path(configured) if configured else DEFAULT_LOG_DIR
        if not self._log_dir.is_absolute():
            self._log_dir = Path(__file__).parent.parent.parent / self._log_dir

        self._lock = threading.Lock()
        self._recent_logs: Deque[Dict[str, Any]] = deque(maxlen=200)
        self._turns: "OrderedDict[str, Turn]" = OrderedDict()
        self._file_handle = None
        self._session_id: Optional[str] = None
        self._in_session = False

    # ---------------------------------------------------------------- 書き出し

    def _open_file(self) -> None:
        """今のセッションのログファイルを開く。呼び出し側がロックを持つこと。"""
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            for n in range(1000):
                session_id = f"{stamp}_{n}" if n else stamp
                path = self._log_dir / f"ai_session_{session_id}.jsonl"
                try:
                    self._file_handle = open(path, "x", encoding="utf-8")
                except FileExistsError:
                    continue
                self._session_id = session_id
                logger.info("AI activity log: %s", path)
                return
        except OSError as e:
            logger.error("Failed to open AI log file: %s", e)
            self._save_to_file = False

    def _close_file(self) -> None:
        handle, self._file_handle = self._file_handle, None
        self._session_id = None
        if handle:
            try:
                handle.close()
            except OSError as e:
                logger.error("Error closing AI log file: %s", e)

    def _write(self, event: str, **fields: Any) -> Dict[str, Any]:
        record = {
            "ts": datetime.datetime.now().astimezone().isoformat(),
            "event": event,
            **fields,
        }
        if not self._enabled:
            return record
        with self._lock:
            self._recent_logs.append(record)
            if self._save_to_file and not self._file_handle:
                self._open_file()
            if self._file_handle:
                try:
                    line = json.dumps(record, ensure_ascii=False, default=str)
                    self._file_handle.write(line + "\n")
                    self._file_handle.flush()
                except Exception as e:
                    logger.error("Failed to write AI log record: %s", e)
        return record

    # -------------------------------------------------------------- セッション

    def begin_session(self, model: str, voice: str, thinking_level: str) -> None:
        with self._lock:
            self._close_file()
        self._in_session = True
        self._write(
            "session_start", model=model, voice=voice, thinking_level=thinking_level
        )

    def end_session(self, reason: str) -> None:
        if not self._in_session:
            return
        self._in_session = False
        self._write("session_end", reason=reason)
        self.close()

    def close(self) -> None:
        with self._lock:
            self._close_file()

    # ------------------------------------------------------------ スケジューラ

    def log_dropped(self, event_type: str, age_sec: float, reason: str) -> None:
        """実況せずに捨てた要求を記録する。

        中断を減らした代償として実況が遅れていないかを後から測るために残す。
        """
        self._write(
            "dropped", event_type=event_type, age_sec=round(age_sec, 2), reason=reason
        )

    def log_chain_merged(self, steps: List[str], hold_sec: float) -> None:
        """定型連鎖が1本の発話に合流したことを記録する。"""
        self._write(
            "chain_merged",
            steps=steps,
            step_count=len(steps),
            hold_sec=round(hold_sec, 2),
        )

    def log_catchup(self, steps: List[str], waited_sec: float) -> None:
        """滞留が溜まり、発話を断ち切って最新から実況を立て直したことを記録する。"""
        self._write(
            "catchup",
            steps=steps,
            step_count=len(steps),
            waited_sec=round(waited_sec, 2),
        )

    # -------------------------------------------------------------------- 発話

    def log_turn_started(self, turn: Turn) -> None:
        self._turns[turn.id] = turn
        while len(self._turns) > _REMEMBERED_TURNS:
            self._turns.popitem(last=False)
        self._write(
            "prompt_sent",
            turn_id=turn.id,
            kind=turn.kind,
            event_type=turn.event_type,
            priority=turn.priority,
            payload=turn.payload,
        )

    def log_text(self, turn: Turn, text: str) -> None:
        self._write("transcription", turn_id=turn.id, text=text)

    def log_turn_end(self, turn: Turn) -> Dict[str, Any]:
        return self._write(
            "utterance",
            turn_id=turn.id,
            kind=turn.kind,
            event_type=turn.event_type,
            priority=turn.priority,
            status=turn.outcome.value if turn.outcome else None,
            interrupted_reason=turn.interrupt_reason,
            transcription=turn.transcription,
            audio_total_duration_ms=int(turn.audio_bytes / BYTES_PER_MS),
            latency_to_first_audio_ms=turn.latency_ms,
        )

    def log_playback_cut(
        self, turn_id: str, reason: Optional[str], discarded_ms: float, measured: bool = False
    ) -> Optional[Dict[str, Any]]:
        """聞き手に届く前に捨てた音声を記録する。知らない発話なら None。"""
        turn = self._turns.get(turn_id)
        if turn is None:
            return None
        total_ms = int(turn.audio_bytes / BYTES_PER_MS)
        played_ms = max(0, int(total_ms - max(0.0, discarded_ms)))
        rate = played_ms / total_ms if total_ms else 0.0
        return self._write(
            "playback_cut",
            turn_id=turn_id,
            reason=reason,
            measured=measured,
            audio_discarded_ms=total_ms - played_ms,
            audio_played_duration_ms=played_ms,
            completion_rate=round(rate, 3),
            played_text_estimate=estimate_played_text(turn.transcription, rate),
            harmful=is_harmful_interruption(played_ms, turn.transcription, reason),
            intentional=reason in INTENTIONAL_INTERRUPT_REASONS,
        )

    # ------------------------------------------------------------------ ツール

    def log_tool_start(
        self, turn_id: Optional[str], call_id: str, name: str, args: Dict[str, Any]
    ) -> None:
        self._write(
            "tool_call_start", turn_id=turn_id, call_id=call_id, tool_name=name, args=args
        )

    def log_tool_end(
        self,
        turn_id: Optional[str],
        call_id: str,
        name: str,
        result: Any,
        latency_ms: float,
        error: Optional[str] = None,
    ) -> None:
        # ログの肥大化を防ぐため、大きな結果は要約だけ残す
        if isinstance(result, dict) and len(str(result)) > 1000:
            result = {
                k: (v if len(str(v)) < 100 else f"<{type(v).__name__} len={len(str(v))}>")
                for k, v in result.items()
            }
        self._write(
            "tool_call",
            turn_id=turn_id,
            call_id=call_id,
            tool_name=name,
            latency_ms=round(latency_ms, 2),
            status="error" if error else "success",
            error=error,
            result_summary=result,
        )

    def get_recent_logs(
        self, limit: int = 50, event_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """メモリ内の最新ログを返却する。Web APIやテスト用。"""
        with self._lock:
            logs = list(self._recent_logs)
        if event_type:
            logs = [entry for entry in logs if entry.get("event") == event_type]
        return logs[-limit:]
