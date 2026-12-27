import pytest

from ssl_auto_streamer.logger import ai_logger


@pytest.fixture(autouse=True)
def _isolated_ai_logs(tmp_path, monkeypatch):
    """テストの記録を、実際のセッションのログ（logs/ai）に混ぜない。"""
    monkeypatch.setattr(ai_logger, "DEFAULT_LOG_DIR", tmp_path / "ai")
