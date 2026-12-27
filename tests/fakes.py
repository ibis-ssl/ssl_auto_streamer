"""Live Interactions API の接続だけを置き換える偽物。"""

import asyncio
import base64
from types import SimpleNamespace

from ssl_auto_streamer.app import CommentaryApp


def ev(event_type, **fields):
    defaults = {
        "output.audio.start": {"stream_id": None},
        "output.transcript.start": {"source": None},
        "output.transcript.delta": {"transcription_type": "final"},
    }.get(event_type, {})
    return SimpleNamespace(event_type=event_type, **{**defaults, **fields})


def start(stream_id):
    return ev("output.audio.start", stream_id=stream_id)


def audio(data=b"\x01\x02", stream_id=None):
    return ev(
        "output.audio.append", stream_id=stream_id, data=base64.b64encode(data).decode()
    )


def call(call_id, name="tool", arguments=None):
    return ev("function_call", call_id=call_id, name=name, arguments=arguments)


IDLE = ev("interaction.status_update", status="idle")
INTERRUPTED = ev("output.interrupted")


class FakeConnection:
    def __init__(self):
        self.frames = []  # send() 1回ごとのイベント列
        self.queue = asyncio.Queue()
        self.cancelled = False
        self.detached = False
        self.fail_send = False

    async def send(self, payload):
        if self.fail_send:
            self.queue.put_nowait(ConnectionError("lost"))
            raise ConnectionError("lost")
        self.frames.append(payload if isinstance(payload, list) else [payload])

    async def receive(self):
        while True:
            item = await self.queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    async def detach(self):
        self.detached = True
        self.queue.put_nowait(None)

    async def cancel(self):
        self.cancelled = True
        self.queue.put_nowait(None)

    @property
    def sent(self):
        return [event for frame in self.frames for event in frame]

    def inputs(self, mode):
        return [
            e["content"][0]["text"]
            for e in self.sent
            if e["event_type"] == "input" and e["mode"] == mode
        ]

    @property
    def turns(self):
        return self.inputs("immediate")


class FakeSdk:
    """interactions.create / connect だけを持つ偽の genai.Client。"""

    def __init__(self):
        self.created = []
        self.connected_ids = []
        self.connections = []
        self.refuse_create = False
        self.refuse_connect = False
        self.connect_gate = None  # 設定すると connect がここで止まる
        self.create_gate = None  # 設定すると create がここで止まる
        self.handshake = []  # interaction.connected より先に届くイベント
        self.aio = SimpleNamespace(interactions=self, aclose=self._aclose)

    async def _aclose(self):
        pass

    async def create(self, **params):
        self.created.append(params)
        if self.create_gate:
            await self.create_gate.wait()
        if self.refuse_create:
            raise ConnectionError("refused")
        return SimpleNamespace(id=f"int_{len(self.created)}")

    async def connect(self, interaction_id, **_):
        self.connected_ids.append(interaction_id)
        if self.connect_gate:
            await self.connect_gate.wait()
        if self.refuse_connect:
            raise ConnectionError("refused")
        connection = FakeConnection()
        self.connections.append(connection)
        for event in [*self.handshake, ev("interaction.connected")]:
            connection.queue.put_nowait(event)
        return connection

    async def feed(self, *events):
        for event in events:
            self.connections[-1].queue.put_nowait(event)
        await settle()


async def settle():
    for _ in range(20):
        await asyncio.sleep(0)


def make_app(sdk, monkeypatch, **config):
    """偽の SDK につながる CommentaryApp。"""
    monkeypatch.setattr(
        "ssl_auto_streamer.gemini.live_session.create_client", lambda key: sdk
    )
    return CommentaryApp(
        {
            "gemini": {"api_key": "dummy", "visual_stream": {"enabled": False}},
            "web": {"enabled": False},
            "audio": {"output_mode": "off"},
            **config,
        }
    )
