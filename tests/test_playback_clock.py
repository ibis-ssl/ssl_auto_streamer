# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""クライアント再生クロックのテスト。

Gemini は実時間より速く音声を送るため、送信完了＝再生完了ではない。
サーバがブラウザの再生状況を推定できないと「まだ喋っているか」が分からず、
自分の実況を自分で潰し続けることになる。
"""

import time

from ssl_auto_streamer.app import MAX_CLIENT_PLAYBACK_LOOKAHEAD, CommentaryApp


class FakeWebServer:
    """再生中クライアントの有無だけを差し替えるスタブ。"""

    def __init__(self, has_clients=True):
        self.has_clients = has_clients
        self.chunks = []
        self.controls = []

    def has_audio_output_clients(self):
        return self.has_clients

    def push_audio_chunk(self, pcm_data, sample_rate, channels=1):
        self.chunks.append(len(pcm_data))

    def push_audio_control(self, action):
        self.controls.append(action)

    def set_audio_discarded_callback(self, callback):
        pass

    def push_turn_complete(self, turn_id):
        pass


def make_app(output_mode="client"):
    app = CommentaryApp({
        "gemini": {"api_key": "dummy"},
        "audio": {"output_mode": output_mode},
        "web": {"enabled": False},
    })
    return app


def pcm_of_seconds(app, seconds: float) -> bytes:
    """指定秒数ぶんの 16bit モノラル PCM。"""
    return b"\x00" * int(app._audio_sample_rate * 2 * seconds)


def test_playback_clock_advances_by_audio_duration():
    app = make_app()
    app._web_server = FakeWebServer()

    assert app._is_speaking is False

    app._play_audio_output(pcm_of_seconds(app, 2.0))
    remaining = app._client_playback_remaining
    assert 1.5 < remaining <= 2.0, f"2秒ぶん進むはず: {remaining}"
    assert app._is_speaking is True

    # 続けて送れば積み上がる（ブラウザは隙間なく詰めて再生するため）
    app._play_audio_output(pcm_of_seconds(app, 3.0))
    remaining = app._client_playback_remaining
    assert 4.5 < remaining <= 5.0, f"合計5秒ぶんになるはず: {remaining}"


def test_playback_clock_is_reset_on_clear():
    app = make_app()
    app._web_server = FakeWebServer()

    app._play_audio_output(pcm_of_seconds(app, 5.0))
    assert app._is_speaking is True

    app._clear_audio_output()
    assert app._client_playback_remaining == 0.0
    assert app._is_speaking is False


def test_no_audio_client_falls_back_to_is_generating():
    """誰も再生していなければ再生中と見なさない。

    これが無いと、ブラウザを開かずに動かしたとき「ずっと発話中」になり
    実況が永久に止まる。
    """
    app = make_app()
    app._web_server = FakeWebServer(has_clients=False)

    app._play_audio_output(pcm_of_seconds(app, 10.0))
    assert app._client_playback_remaining == 0.0
    assert app._is_speaking is False, "購読者ゼロで発話中判定になってはいけない"

    # この状態でも生成中フラグは従来どおり効く
    app._gemini_client._is_generating = True
    assert app._is_speaking is True


def test_playback_clock_is_capped():
    """予定だけが際限なく伸びてデッドロックしないこと。"""
    app = make_app()
    app._web_server = FakeWebServer()

    for _ in range(50):
        app._play_audio_output(pcm_of_seconds(app, 5.0))

    remaining = app._client_playback_remaining
    assert remaining <= MAX_CLIENT_PLAYBACK_LOOKAHEAD + 1.0, (
        f"上限 {MAX_CLIENT_PLAYBACK_LOOKAHEAD}s を超えて積み上がっている: {remaining}"
    )


def test_server_audio_mode_ignores_client_clock():
    """サーバ再生モードではクライアント側の推定を使わない。"""
    app = make_app(output_mode="server")
    app._web_server = FakeWebServer()

    app._play_audio_output(pcm_of_seconds(app, 3.0))
    assert app._client_playback_remaining == 0.0


def test_turn_complete_sets_silence_start_to_playback_end():
    """沈黙の起点は生成完了ではなく再生完了に合わせること。

    ここを間違えると、ブラウザでまだ鳴っている最中にアナリストが動き出す。
    """
    app = make_app()
    app._web_server = FakeWebServer()

    app._play_audio_output(pcm_of_seconds(app, 6.0))
    app._on_turn_complete()

    assert app._last_utterance_end > time.time() + 5.0, (
        "まだ6秒鳴る予定なら、沈黙の起点は未来になるはず"
    )
