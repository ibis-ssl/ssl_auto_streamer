# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""AudioPlayer のテスト。

Gemini は実時間より速く音声を送るため、送信完了＝再生完了ではない。
サーバがブラウザの再生状況を推定できないと「まだ喋っているか」が分からず、
自分の実況を自分で潰し続けることになる。
"""

import time

from ssl_auto_streamer.audio.player import MAX_CLIENT_PLAYBACK_LOOKAHEAD, AudioPlayer

RATE = 24000


class FakeWeb:
    """再生中クライアントの有無だけを差し替えるスタブ。"""

    def __init__(self, has_clients=True):
        self.has_clients = has_clients
        self.chunks = []
        self.controls = []

    def has_audio_output_clients(self):
        return self.has_clients

    def push_audio_chunk(self, pcm_data, sample_rate, channels=1):
        self.chunks.append(len(pcm_data))

    def push_audio_control(self, action, turn_id=None):
        self.controls.append((action, turn_id))


def make(mode="client", web=None):
    player = AudioPlayer(mode, RATE)
    player.attach_web(web or FakeWeb())
    return player


def pcm(seconds: float) -> bytes:
    """指定秒数ぶんの 16bit モノラル PCM。"""
    return b"\x00" * int(RATE * 2 * seconds)


def remaining(player):
    return player.finishes_at - time.time()


def test_playback_clock_advances_by_audio_duration():
    player = make()
    assert not player.is_playing
    player.play("t", pcm(2.0))
    assert 1.5 < remaining(player) <= 2.0
    assert player.is_playing
    # 続けて送れば積み上がる（ブラウザは隙間なく詰めて再生するため）
    player.play("t", pcm(3.0))
    assert 4.5 < remaining(player) <= 5.0


def test_cut_reports_what_was_not_heard():
    web = FakeWeb()
    player = make(web=web)
    player.play("t1", pcm(5.0))
    assert 4900 < player.cut() <= 5000
    assert not player.is_playing
    assert web.controls == [("clear", "t1")], "ブラウザが実測値を返せるよう、発話を示すこと"
    player.stop()
    assert len(web.controls) == 1, "二重に送ると、実測値が 0 で上書きされる"
    assert player.cut() == 0.0


def test_no_audio_client_means_not_playing():
    """これが無いと、ブラウザを開かずに動かしたとき「ずっと発話中」になり実況が止まる。"""
    player = make(web=FakeWeb(has_clients=False))
    player.play("t", pcm(10.0))
    assert not player.is_playing


def test_playback_clock_is_capped():
    """予定だけが際限なく伸びてデッドロックしないこと。"""
    player = make()
    for _ in range(50):
        player.play("t", pcm(5.0))
    assert remaining(player) <= MAX_CLIENT_PLAYBACK_LOOKAHEAD + 1.0


def test_server_mode_uses_its_own_buffer():
    web = FakeWeb()
    player = make("server", web)
    player._server._running = True  # 再生スレッドは起こさず、バッファだけを使う
    player.play("t", pcm(3.0))
    assert web.chunks == []
    assert player.is_playing
    assert 2.9 < remaining(player) <= 3.0
    assert player.cut() == 3000.0


def test_invalid_mode_keeps_current():
    player = make("client")
    player.set_mode("loud")
    assert player.mode == "client"
    player.play("t", pcm(1.0))
    player.set_mode("off")
    assert player.mode == "off" and not player.is_playing
