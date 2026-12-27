# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""実況音声をどこで鳴らすか、まだ鳴っているかを管理する。

Gemini からの受信完了は、再生完了ではない。「聞き手にまだ聞こえているか」は
ここだけが知っている。
"""

import logging
import time
from typing import Any, Optional

from ssl_auto_streamer.audio.pcm_output import PcmAudioOutput
from ssl_auto_streamer.audio_mode import (
    is_valid_audio_output_mode,
    normalize_audio_output_mode,
    uses_client_audio,
    uses_server_audio,
)

logger = logging.getLogger(__name__)

# ブラウザ側の再生予定をこれ以上先まで積み上げない。WebSocket の取りこぼしなどで
# 予定だけが伸び続け、「ずっと発話中」と誤認して実況が止まるのを防ぐ保険。
MAX_CLIENT_PLAYBACK_LOOKAHEAD = 30.0


class AudioPlayer:
    def __init__(self, mode: object, sample_rate: int, device: Optional[str] = None):
        if not is_valid_audio_output_mode(mode):
            logger.warning("Invalid audio.output_mode=%r", mode)
        self._mode = normalize_audio_output_mode(mode)
        self._sample_rate = sample_rate
        self._server = PcmAudioOutput(sample_rate=sample_rate, device=device)
        self._web: Any = None
        self._running = False
        # ブラウザで鳴り終わる予定時刻
        self._client_deadline = 0.0
        self._turn_id: Optional[str] = None

    def attach_web(self, web: Any) -> None:
        self._web = web

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, raw_mode: object) -> None:
        """再起動せずに出力先を切り替える。"""
        if not is_valid_audio_output_mode(raw_mode):
            logger.warning("Invalid audio.output_mode=%r; keeping %s", raw_mode, self._mode)
            return
        mode = normalize_audio_output_mode(raw_mode)
        if mode == self._mode:
            return
        if self._running:
            if uses_server_audio(self._mode) and not uses_server_audio(mode):
                self._server.stop()
            elif uses_server_audio(mode) and not uses_server_audio(self._mode):
                self._server.start()
        if self._web:
            self._web.push_audio_control("clear")
        self._client_deadline = 0.0
        logger.info("Audio output mode updated: %s -> %s", self._mode, mode)
        self._mode = mode

    def start(self) -> None:
        self._running = True
        if uses_server_audio(self._mode):
            self._server.start()

    def stop(self) -> None:
        self._running = False
        if uses_server_audio(self._mode):
            self._server.stop()
        if self._client_deadline:
            # 切った直後にもう一度 clear を送ると、ほぼ 0 の破棄量が報告され、
            # 正しい実測値を上書きしてしまう
            self._clear_client()

    def play(self, turn_id: str, pcm: bytes) -> None:
        self._turn_id = turn_id
        if uses_server_audio(self._mode):
            self._server.play(pcm)
        if uses_client_audio(self._mode) and self._web:
            self._web.push_audio_chunk(pcm, sample_rate=self._sample_rate, channels=1)
            self._advance_client_clock(len(pcm))

    def flush(self) -> None:
        """端数の音声も最後まで鳴らす。発話の生成が終わったときに呼ぶ。"""
        if uses_server_audio(self._mode):
            self._server.flush_buffer()

    def cut(self) -> float:
        """鳴っている音声を捨て、聞かせられなかった長さ(ms)を返す。

        ブラウザ再生の分は見込みの値。実測値は、同じ turn_id を付けて後から届く。
        """
        discarded = 0.0
        if uses_server_audio(self._mode):
            discarded = self._server.clear_buffer() / (self._sample_rate * 2) * 1000.0
        discarded = max(discarded, self._client_remaining * 1000.0)
        self._clear_client()
        return discarded

    def _clear_client(self) -> None:
        if uses_client_audio(self._mode) and self._web:
            self._web.push_audio_control("clear", turn_id=self._turn_id)
        self._client_deadline = 0.0

    def _advance_client_clock(self, pcm_bytes: int) -> None:
        """ブラウザ側の再生終了予定時刻を進める。

        ブラウザは受け取った順に隙間なく詰めて再生するので、同じ式をサーバでも
        持てば「まだ鳴っているか」が分かる。
        """
        if not self._web.has_audio_output_clients():
            # 誰も再生していないなら進めない。進めると永久に「発話中」になる。
            self._client_deadline = 0.0
            return
        now = time.time()
        self._client_deadline = min(
            max(now, self._client_deadline) + pcm_bytes / float(self._sample_rate * 2),
            now + MAX_CLIENT_PLAYBACK_LOOKAHEAD,
        )

    @property
    def _client_remaining(self) -> float:
        if not uses_client_audio(self._mode):
            return 0.0
        if not self._web or not self._web.has_audio_output_clients():
            return 0.0
        return max(0.0, self._client_deadline - time.time())

    @property
    def is_playing(self) -> bool:
        if uses_server_audio(self._mode) and self._server.is_playing:
            return True
        return self._client_remaining > 0.0

    @property
    def finishes_at(self) -> float:
        """鳴り終わる見込みの時刻。鳴っていなければ現在時刻。"""
        remaining = self._client_remaining
        if uses_server_audio(self._mode):
            buffered = self._server.get_buffered_bytes() / (self._sample_rate * 2)
            remaining = max(remaining, buffered)
        return time.time() + remaining
