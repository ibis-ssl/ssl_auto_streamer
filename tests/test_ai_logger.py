# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""AiActivityLogger と、その記録を読む集計スクリプトのテスト。"""

import json
import sys
from pathlib import Path

from ssl_auto_streamer.logger import (
    AiActivityLogger,
    estimate_played_text,
)
from ssl_auto_streamer.audio.pcm_output import PcmAudioOutput
from ssl_auto_streamer.commentary.turn import Turn, TurnOutcome, TurnState

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from analyze_ai_session import parse_session_file  # noqa: E402
from analyze_interrupts import analyze  # noqa: E402


def test_estimate_played_text():
    """発話テキストの中断推定の精度と句読点境界テスト。"""
    full_text = "青の8番がシュートを放ちました！キーパーがファインセーブ！"

    # 完了時（98%以上）
    assert estimate_played_text(full_text, 1.0) == full_text
    assert estimate_played_text(full_text, 0.99) == full_text

    # 開始直後（5%以下）
    early = estimate_played_text(full_text, 0.03)
    assert "開始直後で中断" in early

    # 中盤（約60%）: 句読点（！）の境界で綺麗に切れるか
    mid = estimate_played_text(full_text, 0.6)
    assert "放ちました！" in mid
    assert "[60%で中断]" in mid

    # 空文字
    assert estimate_played_text("", 0.5) == ""


def _turn(ai_logger, seconds, text="", outcome=None, reason=None):
    """seconds 秒ぶんの音声を受け取ったターン。outcome を渡せば終わらせる。"""
    turn = Turn(kind="event", event_type="PASS", payload={"kind": "event"})
    ai_logger.log_turn_started(turn)
    turn.requested_at, turn.first_audio_at = 100.0, 100.5
    turn.audio_bytes = int(48000 * seconds)
    if text:
        turn.transcript.append(text)
        ai_logger.log_text(turn, text)
    if outcome:
        turn.state, turn.outcome, turn.interrupt_reason = TurnState.ENDED, outcome, reason
        ai_logger.log_turn_end(turn)
    return turn


def test_completed_turn_is_written_to_file(tmp_path):
    ai_logger = AiActivityLogger(log_dir=tmp_path)
    ai_logger.begin_session(model="gemini-live-1", voice="Aoede", thinking_level="minimal")
    turn = _turn(ai_logger, 1.0, "強烈なシュート！")
    ai_logger.log_tool_start(turn.id, "c1", "get_ball_trajectory", {"seconds": 2.0})
    ai_logger.log_tool_end(turn.id, "c1", "get_ball_trajectory", {"speed": 7.4}, 4.5)
    turn.state, turn.outcome = TurnState.ENDED, TurnOutcome.COMPLETED
    ai_logger.log_turn_end(turn)
    ai_logger.end_session("stopped")
    ai_logger.end_session("stopped")  # 二重に終わらせても記録は1件

    (path,) = tmp_path.glob("ai_session_*.jsonl")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in records] == [
        "session_start", "prompt_sent", "transcription",
        "tool_call_start", "tool_call", "utterance", "session_end",
    ]
    utterance = records[5]
    assert utterance["status"] == "completed"
    assert utterance["audio_total_duration_ms"] == 1000
    assert utterance["latency_to_first_audio_ms"] == 500
    assert utterance["transcription"] == "強烈なシュート！"


def test_each_session_gets_its_own_file(tmp_path):
    """リプレイを切り替えても、2つの試合の記録を混ぜない。"""
    ai_logger = AiActivityLogger(log_dir=tmp_path)
    for _ in range(3):
        ai_logger.begin_session(model="m", voice="v", thinking_level="minimal")
        ai_logger.end_session("stopped")
    files = list(tmp_path.glob("ai_session_*.jsonl"))
    assert len(files) == 3
    assert all(len(f.read_text().splitlines()) == 2 for f in files)


def test_playback_cut_uses_measured_value_when_it_arrives(tmp_path):
    ai_logger = AiActivityLogger(log_dir=tmp_path)
    turn = _turn(
        ai_logger, 2.0, "キックスが中盤で落ち着いてボールを回しています。",
        TurnOutcome.INTERRUPTED, "barge_in_by_priority",
    )
    estimated = ai_logger.log_playback_cut(turn.id, "barge_in_by_priority", 0.0)
    assert estimated["audio_played_duration_ms"] == 2000
    measured = ai_logger.log_playback_cut(turn.id, "barge_in_by_priority", 800, measured=True)
    assert measured["audio_played_duration_ms"] == 1200
    assert measured["completion_rate"] == 0.6
    assert "[60%で中断]" in measured["played_text_estimate"]
    assert measured["harmful"]
    assert ai_logger.log_playback_cut("unknown", None, 1.0) is None

    interrupts = analyze(next(tmp_path.glob("*.jsonl")))
    assert (interrupts["turns"], interrupts["interrupted"], interrupts["harmful"]) == (1, 1, 1)
    assert interrupts["harmful_median_played_ms"] == 1200
    assert interrupts["unfinished"] == 0


def test_intentional_cut_is_not_harmful(tmp_path):
    ai_logger = AiActivityLogger(log_dir=tmp_path)
    turn = _turn(ai_logger, 1.0, "途中", TurnOutcome.INTERRUPTED, "catchup_backlog")
    assert not ai_logger.log_playback_cut(turn.id, "catchup_backlog", 100)["harmful"]


def test_analyzer_counts_requests_without_result(tmp_path):
    ai_logger = AiActivityLogger(log_dir=tmp_path)
    _turn(ai_logger, 0.0, outcome=TurnOutcome.UNDELIVERED)
    _turn(ai_logger, 1.0)
    path = next(tmp_path.glob("*.jsonl"))
    assert analyze(path)["unfinished"] == 1
    turns = parse_session_file(path)["turns"].values()
    assert [t["status"] for t in turns] == ["undelivered", "in_progress"]


def test_pcm_output_discarded_bytes_tracking():
    """PcmAudioOutputのclear_bufferによる破棄バイト数計測テスト。"""
    audio = PcmAudioOutput(sample_rate=24000)
    audio._running = True  # 再生スレッドを起動せずにバッファロジックをテスト
    chunk = b"\x00\x01" * 1000  # 2000 bytes
    audio.play(chunk)
    audio.play(chunk)

    assert audio.get_buffered_bytes() == 4000
    discarded = audio.clear_buffer()
    assert discarded == 4000
    assert audio.get_buffered_bytes() == 0


def test_recent_logs_can_be_filtered():
    ai_logger = AiActivityLogger(config={"save_to_file": False})
    turn = _turn(ai_logger, 0.0)
    ai_logger.log_tool_start(turn.id, "c1", "test_tool", {})
    ai_logger.log_tool_end(turn.id, "c1", "test_tool", {"ok": True}, 1.2)
    assert len(ai_logger.get_recent_logs(limit=10)) == 3
    (entry,) = ai_logger.get_recent_logs(limit=10, event_type="tool_call")
    assert (entry["tool_name"], entry["latency_ms"]) == ("test_tool", 1.2)
