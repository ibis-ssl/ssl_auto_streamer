# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""1回の発話要求（Turn）。

「誰の音声か」「もう終わったか」を各所で推測しないための、唯一の識別子。
状態を進めるのは LiveSession だけで、他は読むだけにする。
"""

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional

_sequence = itertools.count(1)


def _new_id() -> str:
    return f"turn_{time.strftime('%Y%m%d_%H%M%S')}_{next(_sequence):04d}"


class TurnState(str, Enum):
    NEW = "new"
    HELD = "held"  # 今は送れないので待っている
    REQUESTED = "requested"  # 送ったが、まだ音声が来ていない
    SPEAKING = "speaking"
    ENDED = "ended"


class TurnOutcome(str, Enum):
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    REPLACED = "replaced"  # 送る前に、より新しい要求に置き換わった
    UNDELIVERED = "undelivered"  # 送れないままセッションが終わった
    NO_RESPONSE = "no_response"


@dataclass(eq=False)
class Turn:
    kind: str  # event / sequence / catchup / analysis / greeting / operator / operator_voice
    text: str = ""  # モデルに送る文面
    payload: Any = None  # ログに残す内容
    event_type: Optional[str] = None
    priority: int = 1
    # このターンが前の発話を断ち切ったとき、その理由として記録する値
    interrupts_as: str = "barge_in_by_priority"
    id: str = field(default_factory=_new_id)

    state: TurnState = TurnState.NEW
    outcome: Optional[TurnOutcome] = None
    interrupt_reason: Optional[str] = None
    requested_at: float = 0.0
    first_audio_at: Optional[float] = None
    audio_bytes: int = 0
    transcript: List[str] = field(default_factory=list)

    @property
    def ended(self) -> bool:
        return self.state is TurnState.ENDED

    @property
    def transcription(self) -> str:
        return "".join(self.transcript).strip()

    @property
    def latency_ms(self) -> Optional[int]:
        if self.first_audio_at is None:
            return None
        return int((self.first_audio_at - self.requested_at) * 1000)
