#!/usr/bin/env python3
# Copyright (c) 2026 ibis-ssl
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""実況の中断を turn 単位で集計するレポーター。

`analyze_ai_session.py` が1セッションの内容を読むのに対し、こちらは
「発話がどれだけ途切れているか」だけを測る。改善の before/after を
同じ指標で比較するためのもの。

使い方:
    uv run python scripts/analyze_interrupts.py              # 最新セッション
    uv run python scripts/analyze_interrupts.py FILE...      # 明示指定
    uv run python scripts/analyze_interrupts.py --all        # logs/ai 配下の実データ全部
"""

import argparse
import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

# 同ディレクトリの既存アナライザからログ探索を再利用する
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_ai_session import find_latest_session_log  # noqa: E402

# 実況の連鎖を構成する遷移。speech_scheduler.SETPLAY_CHAIN と揃えること。
from ssl_auto_streamer.commentary.speech_scheduler import SETPLAY_CHAIN  # noqa: E402

MIN_REAL_SESSION_BYTES = 20_000


def load_records(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def parse_ts(value: Optional[str]) -> Optional[dt.datetime]:
    if not value:
        return None
    try:
        return dt.datetime.fromisoformat(value)
    except ValueError:
        return None


def is_chain_pair(victim: Optional[str], culprit: Optional[str]) -> bool:
    """victim の実況を culprit が中断したとき、その2つが定型連鎖かどうか。"""
    if not victim or not culprit:
        return False
    return culprit in SETPLAY_CHAIN.get(victim, set())


def analyze(path: Path) -> Dict[str, Any]:
    records = load_records(path)

    prompts = {r["turn_id"]: r for r in records if r.get("event") == "prompt_sent"}
    turns = {r["turn_id"]: r for r in records if r.get("event") == "utterance"}
    # 見込みの後に実測が届くので、turn_id ごとに最後の1件が残る。
    # 生成が完了した発話でも、再生中に切られていれば中断に数える。
    cuts = {r["turn_id"]: r for r in records if r.get("event") == "playback_cut"}
    dropped = [r for r in records if r.get("event") == "dropped"]
    merged = [r for r in records if r.get("event") == "chain_merged"]
    catchups = [r for r in records if r.get("event") == "catchup"]
    harmful = [c for c in cuts.values() if c["harmful"]]
    intentional = [c for c in cuts.values() if c["intentional"]]

    # 誰が誰を中断したか: 切られた発話の、次に要求された発話が犯人
    order = list(prompts)
    pairs: Counter = Counter()
    chain_internal = 0
    for turn_id in cuts:
        if turn_id not in prompts or order.index(turn_id) + 1 >= len(order):
            continue
        victim = prompts[turn_id]["event_type"]
        culprit = prompts[order[order.index(turn_id) + 1]]["event_type"]
        pairs[(victim, culprit)] += 1
        if is_chain_pair(victim, culprit):
            chain_internal += 1

    # 発話 1 本あたりの所要時間と、セッション長あたりの中断頻度
    times = [parse_ts(r.get("ts")) for r in records]
    times = [t for t in times if t]
    span_min = ((max(times) - min(times)).total_seconds() / 60.0) if len(times) > 1 else 0.0

    played = sorted(c["audio_played_duration_ms"] for c in harmful)

    return {
        "path": path,
        "span_min": span_min,
        "prompts": len(prompts),
        "turns": len(turns),
        "unfinished": len(prompts.keys() - turns.keys()),
        "interrupted": len(cuts),
        "harmful": len(harmful),
        "chain_internal": chain_internal,
        "intentional": len(intentional),
        "catchups": len(catchups),
        "catchup_waited_sec": sum(c.get("waited_sec", 0.0) for c in catchups),
        "catchup_skipped": sum(max(0, c.get("step_count", 0) - 1) for c in catchups),
        "dropped": len(dropped),
        "merged": len(merged),
        "merged_steps": sum(m.get("step_count", 0) for m in merged),
        "pairs": pairs,
        "harmful_median_played_ms": played[len(played) // 2] if played else 0,
        "harmful_samples": [
            (c["audio_played_duration_ms"], c["played_text_estimate"][:40])
            for c in harmful[:6]
        ],
    }


def print_report(results: List[Dict[str, Any]]) -> None:
    total = Counter()
    all_pairs: Counter = Counter()

    print("=" * 78)
    print("実況中断レポート (turn 単位)")
    print("=" * 78)
    header = f"{'セッション':<34}{'turn':>6}{'中断':>6}{'有害':>6}{'連鎖内':>7}{'中断率':>8}"
    print(header)
    print("-" * 78)
    for r in results:
        rate = (100.0 * r["interrupted"] / r["turns"]) if r["turns"] else 0.0
        print(
            f"{r['path'].name:<34}{r['turns']:>6}{r['interrupted']:>6}"
            f"{r['harmful']:>6}{r['chain_internal']:>7}{rate:>7.1f}%"
        )
        for k in ("turns", "unfinished", "interrupted", "harmful", "chain_internal", "prompts",
                  "dropped", "merged", "merged_steps", "intentional", "catchups",
                  "catchup_waited_sec", "catchup_skipped"):
            total[k] += r[k]
        total["span_min"] += r["span_min"]
        all_pairs.update(r["pairs"])

    print("-" * 78)
    rate = (100.0 * total["interrupted"] / total["turns"]) if total["turns"] else 0.0
    print(
        f"{'合計':<34}{total['turns']:>6}{total['interrupted']:>6}"
        f"{total['harmful']:>6}{total['chain_internal']:>7}{rate:>7.1f}%"
    )

    accidental = total["interrupted"] - total["intentional"]
    accidental_rate = (100.0 * accidental / total["turns"]) if total["turns"] else 0.0

    print()
    print("【受け入れ条件に対応する指標】")
    print(f"  有害中断（断片で切断）        : {total['harmful']} 件   ← 目標 0 近傍")
    print(f"  連鎖内の実況どうしの中断      : {total['chain_internal']} 件   ← 目標 0")
    print(f"  意図しない中断率              : {accidental_rate:.1f}%   ← 目標 < 10%"
          f"（全中断 {rate:.1f}% のうち意図した立て直し {total['intentional']} 件を除く）")
    if total["span_min"]:
        print(f"  中断頻度                      : {total['interrupted'] / total['span_min']:.2f} 回/分")
    print(f"  終了の記録がない発話          : {total['unfinished']} 件   ← 必ず 0")
    print(f"  合流した連鎖                  : {total['merged']} 件 "
          f"({total['merged_steps']} ステップを吸収)")
    print(f"  鮮度切れ破棄                  : {total['dropped']} 件   ← 増えすぎなら実況が遅延している")
    avg_wait = (
        total["catchup_waited_sec"] / total["catchups"] if total["catchups"] else 0.0
    )
    print(f"  滞留による立て直し            : {total['catchups']} 件 "
          f"(平均 {avg_wait:.1f} 秒待たせてから中断・{total['catchup_skipped']} ステップを省略)")
    if total["span_min"] and total["catchups"]:
        print(f"    立て直し頻度                : {total['catchups'] / total['span_min']:.2f} 回/分"
              "   ← 多すぎるなら backlog_delay / backlog_events を上げる")

    if all_pairs:
        print()
        print("【中断の 被害者 → 加害者 ペア】(★ = 定型連鎖の内側＝本来消えるべきもの)")
        for (victim, culprit), n in all_pairs.most_common(15):
            mark = "★" if is_chain_pair(victim, culprit) else " "
            print(f"  {mark} {n:4d}  [{victim}] を [{culprit}] が中断")

    samples = [s for r in results for s in r["harmful_samples"]]
    if samples:
        print()
        print("【有害中断の実例】")
        for ms, text in samples[:10]:
            print(f"  {ms:>6}ms  {text!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="解析する JSONL（省略時は最新セッション）")
    ap.add_argument("--all", action="store_true",
                    help=f"logs/ai 配下の {MIN_REAL_SESSION_BYTES} バイト超のログを全部")
    ap.add_argument("--log-dir", default="logs/ai")
    args = ap.parse_args()

    if args.files:
        paths = [Path(f) for f in args.files]
    elif args.all:
        paths = sorted(
            p for p in Path(args.log_dir).glob("ai_session_*.jsonl")
            if p.stat().st_size > MIN_REAL_SESSION_BYTES
        )
    else:
        latest = find_latest_session_log(args.log_dir)
        if not latest:
            print(f"セッションログが見つかりません: {args.log_dir}", file=sys.stderr)
            return 1
        paths = [latest]

    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"ファイルがありません: {', '.join(str(p) for p in missing)}", file=sys.stderr)
        return 1

    print_report([analyze(p) for p in paths])
    return 0


if __name__ == "__main__":
    sys.exit(main())
