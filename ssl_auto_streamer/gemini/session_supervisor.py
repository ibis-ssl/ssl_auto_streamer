# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""LiveSession の作成・破棄・作り直しを1か所で行う。

「実況を動かしていたいか」と「いまセッションがあるか」の持ち主。
"""

import asyncio
import logging
import time
from enum import Enum
from typing import Callable, Optional, Tuple

from ssl_auto_streamer.gemini.live_session import LiveSession

logger = logging.getLogger(__name__)

MAX_FAILURES = 10
BACKOFF_BASE = 5.0
BACKOFF_MAX = 300.0
# これより早く失われたセッションは、作成に失敗したのと同じに数える
MIN_HEALTHY_SECONDS = 30.0


class SessionState(str, Enum):
    STOPPED = "stopped"
    CONNECTING = "connecting"
    LIVE = "live"
    WAITING = "waiting"  # 次の作り直しを待っている
    FAILED = "failed"  # 諦めた。start() でやり直せる


class SessionSupervisor:
    def __init__(
        self,
        create_session: Callable[[], LiveSession],
        brief: Callable[[], Tuple[str, str]],
        on_state: Callable[[SessionState], None],
    ):
        """brief は (system_instruction, いまの試合状況) を返す。作成のたびに呼ぶ。"""
        self._create_session = create_session
        self._brief = brief
        self._on_state = on_state
        self._state = SessionState.STOPPED
        self._session: Optional[LiveSession] = None
        self._task: Optional[asyncio.Task] = None
        # start() が待っている、最初の接続の成否
        self._connected: Optional["asyncio.Future[bool]"] = None
        self._lock = asyncio.Lock()
        self._wanted = False

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def session(self) -> Optional[LiveSession]:
        """使えるセッション。無ければ None。"""
        return self._session

    @property
    def running(self) -> bool:
        """実況中か。セッションの切り替えや作り直しの間も True。"""
        return self._wanted

    async def start(self) -> bool:
        """開始し、最初の接続の成否を返す。待っている間に stop() されたら False。"""
        self._wanted = True
        async with self._lock:
            if not self._wanted:
                return False
            if self._task is None or self._task.done():
                self._launch()
            connected = self._connected
        return await asyncio.shield(connected)

    async def stop(self) -> None:
        """接続や作り直しの途中でも、すぐに止める。"""
        # 排他の順番を待つ前に下ろす。待っている開始や切り替えが、後から始めないように。
        self._wanted = False
        async with self._lock:
            await self._halt()

    async def restart(self) -> bool:
        """実況中なら、文脈を引き継がない新しいセッションに切り替える。"""
        async with self._lock:
            if not self._wanted:
                return False
            await self._halt()
            if not self._wanted:
                return False
            self._launch()
            connected = self._connected
        return await asyncio.shield(connected)

    def _launch(self) -> None:
        self._connected = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._run(self._connected))

    async def _halt(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.wait({task})
            # 一度も動かないうちに取り消されたタスクは、自分では後始末をしない
            if not self._connected.done():
                self._connected.set_result(False)
        self._set_state(SessionState.STOPPED)

    def _set_state(self, state: SessionState) -> None:
        if state is self._state:
            return
        self._state = state
        self._on_state(state)

    async def _run(self, connected: "asyncio.Future[bool]") -> None:
        failures = 0
        try:
            while True:
                self._set_state(SessionState.CONNECTING)
                started = time.monotonic()
                opened = await self._run_session(connected)
                if not opened and not connected.done():
                    # 最初の接続の失敗は、設定の誤りのことが多い。繰り返さずに知らせる。
                    self._wanted = False
                    self._set_state(SessionState.FAILED)
                    return
                if opened and time.monotonic() - started >= MIN_HEALTHY_SECONDS:
                    failures = 0
                    continue
                failures += 1
                if failures >= MAX_FAILURES:
                    logger.error("Giving up after %d failures", failures)
                    self._wanted = False
                    self._set_state(SessionState.FAILED)
                    return
                delay = min(BACKOFF_BASE * 2 ** (failures - 1), BACKOFF_MAX)
                logger.info("Recreating the session in %.0fs", delay)
                self._set_state(SessionState.WAITING)
                await asyncio.sleep(delay)
        finally:
            if not connected.done():
                connected.set_result(False)

    async def _run_session(self, connected: "asyncio.Future[bool]") -> bool:
        """1つのセッションを、開いてから失われるまで見届ける。開けたら True。"""
        session = self._create_session()
        try:
            try:
                await session.open(*self._brief())
            except Exception as e:
                logger.error("Connection failed: %s: %s", type(e).__name__, e)
                return False
            self._session = session
            self._set_state(SessionState.LIVE)
            if not connected.done():
                connected.set_result(True)
            await session.lost.wait()
            logger.warning("Live session lost")
            return True
        finally:
            self._session = None
            await session.close()
