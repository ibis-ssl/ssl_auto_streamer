# ssl_auto_streamer

RoboCup Small Size League (SSL) の試合をAIがリアルタイムで日本語音声実況するシステム。

SSL Vision TrackerとGame Controllerから試合データをUDPマルチキャストで受信し、Google Gemini Live Interactions APIを通じて音声コメンタリーを自動生成・再生します。

## 主要機能

- **リアルタイム試合データ受信** - SSL Vision TrackerとGame ControllerからUDPマルチキャストで受信
- **ハイブリッドイベント検出** - GCのGroundTruthイベント（ゴール、ファール等）とトラッカーヒューリスティクス（パス、シュート、セーブ、ポゼッション変化）を組み合わせて検出
- **2モード実況** - 実況モード（Play-by-Play: 短く客観的）と解説モード（Color Commentary: 根拠重視の分析）を自動切替
- **Gemini Function Calling** - AIが試合データ（ゲーム状態、ボール軌跡、ロボット状態等）を自律的にクエリ
- **Web ダッシュボード** - フィールド可視化、イベントログ、設定変更、実況パイプラインの手動制御
- **OBS 配信オーバーレイ** - スコアボード等をブラウザソースとしてOBSに組み込み可能
- **チームプロファイル** - SSLチームの特徴・読み方・プレースタイルのデータベースを初期コンテキストとしてAIに提供
- **非同期ツール実行** - 試合データや統計の照会を裏側で実行し、結果を実況・解説に反映
- **リアルタイム視覚入力 (Visual Streamer)** - 2Dフィールド鳥瞰画像をLive Interactions APIへストリーミングし、ロボットの配置やオープンスペースを視覚的に直接把握

## アーキテクチャ

実況と試合分析の両方で Gemini Interactions API を使います。実況は Live Interactions API（WebSocket）、分析は通常の Interactions API です。

```
SSL Vision / Tracker / Game Controller (UDP)  または  ログのリプレイ
        │
        ├─> WorldModelWriter  いまの試合の状態 ─┬─> FunctionHandler      モデルが呼ぶツール
        │                                       └─> FieldVisualStreamer  鳥瞰図 (1 fps)
        └─> EventDetector     起きた事象
                │
           Commentator        何を話すか（事象・沈黙時の解説・挨拶・運営の入力）
                │
           SpeechScheduler    いつ話すか（発話を要求する唯一の経路）
                │
           Voice ──> LiveSession   生成。1つの interaction と寿命が同じ
                │        ↑ 作成・作り直し: SessionSupervisor
                └──> AudioPlayer   再生（サーバーのスピーカー / ブラウザ）
```

**設計の要点**:

- **発話は Turn で追う** — 音声・字幕・ツール呼び出し・終了の通知は、すべて同じ `Turn` を伴います。要求した Turn は、完了・割り込み・置き換え・未送信・応答なしのどれかで必ず1回終わります（`commentary/turn.py`）。
- **発話中に要求を送らない** — 送るとその発話が切れるためです。事象は発話を伴わない文脈としてすぐに渡し、発話の要求は1本にまとめて、話し終えてから送ります。得点など一部の事象と運営の入力だけが割り込みます（`commentary/speech_scheduler.py`）。
- **切断には2段階で備える** — 一時的な切断では同じ interaction に復帰し、文脈を保ちます。復帰できなければ、いまの試合状況を渡して新しいセッションを作ります。
- **試合ごとにセッションを分ける** — リプレイを切り替えると、前の試合の文脈を持たないセッションに替わります。
- **モデルに渡す文面は1か所で作る** — `commentary/prompts.py`。形式の説明は `config/system_instruction.md` にもあります。

API の、文書にない挙動は `gemini/live_session.py` の冒頭にまとめています。

## 必要条件

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (パッケージマネージャー)
- PortAudio（PyAudio用）
- Google Gemini API キー
- RoboCup SSL環境（SSL Vision Tracker + Game Controller）

## セットアップ

```bash
# リポジトリのクローン
git clone <repository-url>
cd ssl_auto_streamer

# 依存関係のインストール
make install
# または
uv sync --all-groups
```

## 実行方法

### ローカル実行

```bash
# 環境変数でAPIキーを渡す場合
export GEMINI_API_KEY=your_api_key
make run

# CLIオプションで指定する場合
uv run ssl-auto-streamer --gemini-api-key YOUR_KEY
```

**CLIオプション一覧**:

| オプション | デフォルト | 説明 |
|---|---|---|
| `--config` | `config/config.yaml` | 設定YAMLファイルパス |
| `--gemini-api-key` | - | Gemini APIキー（環境変数 `GEMINI_API_KEY` も可） |
| `--tracker-addr` | `224.5.23.2` | SSL Vision Trackerアドレス |
| `--tracker-ports` | `10010 11010` | SSL Vision Trackerポート（2つ） |
| `--gc-addr` | `224.5.23.1` | Game Controllerアドレス |
| `--gc-ports` | `10003 11003` | Game Controllerポート（2つ） |
| `--vision-addr` | `224.5.23.1` | SSL Visionアドレス |
| `--vision-ports` | `10006 10020` | SSL Visionポート（2つ） |
| `--web-port` | `8080` | Web UIポート（`0`で無効化） |
| `--log-level` | `INFO` | ログレベル |
| `--auto-start` | - | 起動と同時に実況を開始 |
| `--replay-log` | - | UDPの代わりにログを再生（等倍速） |
| `--replay-loop` | - | ログを繰り返し再生 |
| `--exit-on-replay-finish` | - | 再生が終わったら終了 |
| `--audio-output-mode` | `server` | `server` / `client` / `both` / `off` |
| `--ai-log-dir` | `logs/ai` | AIログの保存先 |

### Docker実行

```bash
docker run \
  -p 8080:8080 \
  --network host \
  -e GEMINI_API_KEY=your_api_key \
  ghcr.io/<owner>/ssl_auto_streamer:latest
```

> **注意**: UDPマルチキャスト受信には `--network host` が必要です。

## 設定

`config/config.yaml` で設定を管理します。

```yaml
gemini:                    # 次に実況を開始したときに反映
  api_key: ''              # 空文字の場合は GEMINI_API_KEY 環境変数から取得
  model: gemini-live-1     # 音声実況用モデル (Live Interactions API)
  thinking_level: minimal  # minimal / low / medium / high
  output_transcription: true
  visual_stream:
    enabled: true
    fps: 1.0               # API の上限は 1.0

analysis_agent:
  enabled: true
  model: gemini-3.5-flash-lite  # 試合分析用モデル (Interactions API)
  timeout_seconds: 5       # ツールの往復を含む、分析全体の制限時間
  max_output_tokens: 512

ssl:
  tracker_addr: 224.5.23.2
  tracker_ports: [10010, 11010]
  gc_addr: 224.5.23.1
  gc_ports: [10003, 11003]
  vision_addr: 224.5.23.1
  vision_ports: [10006, 10020]

commentary:                # Web UI から即時反映
  analyst_silence_threshold: 8  # 解説を始めるまでの無音時間（秒）
  chain_hold_window: 2.0   # 一連のセットプレーをまとめるために待つ時間（秒）
  max_chain_hold: 4.0      # まとめるために待つ上限（秒）
  backlog_delay: 6.0       # 実況がこれ以上遅れ、
  backlog_events: 3        # この件数以上溜まったら、最新の状況から立て直す
  catchup_cooldown: 8.0    # 立て直しの最小間隔（秒）

audio:
  device: ''               # 空文字でデフォルト出力デバイスを使用
  output_mode: client      # server / client / both / off（Web UIから即時反映）
```

その他の設定ファイル:

| ファイル | 説明 |
|---|---|
| `config/team_profiles.yaml` | チームプロファイルデータベース |
| `config/ssl_rules.yaml` | SSLルール定義（ファール・セットプレー） |
| `config/tournament_context.yaml` | 大会状況・既出結果・トーナメント日程 |
| `config/system_instruction.md` | Geminiへのシステムプロンプト |
| `config/function_declarations.json` | Gemini Function Calling定義 |

## Web ダッシュボード

起動後、ブラウザで `http://localhost:8080` にアクセスします。

- フィールドのリアルタイム可視化（ボール・ロボット位置）
- イベントログ
- 実況パイプラインの手動開始/停止
- `audio.output_mode: client` / `both` 時のブラウザ音声再生（OBSオーバーレイ側でも再生）
- OBSオーバーレイへのフィールド表示切り替え
- テキストとマイク（スペースキー長押し）による、実況への指示や質問

**OBS配信オーバーレイ**: `http://localhost:8080/overlay` をOBSのブラウザソースに追加することで、スコアボード等を配信に重ねることができます。

## テスト・ログリプレイ

実際の試合ログ（SSL_LOG_FILE形式 / `.log` または `.log.gz`）を使用して動作確認やテストを実行できます。

### 1. 直接リプレイ実行（推奨）

UDP不要で、ログファイルから直接データを読み込んでWeb UIや実況パイプラインを動かせます。

```bash
# サンプル試合データ（tests/data/sample_match.log.gz）で等倍速再生
make replay

# または任意のログファイルを指定して実行
uv run ssl-auto-streamer --replay-log /path/to/match.log.gz
```

### 2. UDP送信ツール (`ssl-log-player`)

実運用さながらにUDPマルチキャストでログパケットを送信し、別プロセスで起動した `ssl-auto-streamer` で受信テストを行います。

```bash
# ターミナル1: アプリ起動
make run

# ターミナル2: ログパケット送信
make play-log
# または
uv run ssl-log-player tests/data/sample_match.log.gz --speed 1.0
```

### 3. ログ切り出しツール (`ssl-log-cutter`)

長時間の試合ログから、指定した秒数やパケット数で軽量なテスト用ログを切り出せます。

```bash
uv run ssl-log-cutter /path/to/full_match.log.gz cut_sample.log.gz --duration-sec 60.0
```

### 4. シナリオ別テストデータ生成ツール (`ssl-log-generator`)

シュート＆ゴール、ファウル、パス連携、PK＆セーブ、プレースメント等の各試合シチュエーションを再現する軽量な合成SSLログファイルをワンコマンドで生成できます。

```bash
# 全シナリオのテストログを一括生成（tests/data/scenarios/ 配下に出力）
make generate-test-data
# または
uv run ssl-log-generator --all

# 生成されたシナリオログでリプレイ実行
uv run ssl-auto-streamer --replay-log tests/data/scenarios/scenario_1_goal.log.gz
uv run ssl-auto-streamer --replay-log tests/data/scenarios/scenario_2_foul_card.log.gz
uv run ssl-auto-streamer --replay-log tests/data/scenarios/scenario_3_pass_chain.log.gz
uv run ssl-auto-streamer --replay-log tests/data/scenarios/scenario_4_penalty_save.log.gz
uv run ssl-auto-streamer --replay-log tests/data/scenarios/scenario_5_ball_out.log.gz
uv run ssl-auto-streamer --replay-log tests/data/scenarios/scenario_6_minimal_smoke.log.gz
```

## 開発

```bash
# protobufスタブの再生成
make proto

# リンター
uv run ruff check

# テスト実行
make test

# ログリプレイテストのみ実行
make test-log

# ログを実況させ、結果を集計（Gemini API を使用）
make iterate SAMPLE_LOG=tests/data/sample_match.log.gz

# 記録済みセッションの集計
uv run python scripts/analyze_ai_session.py
uv run python scripts/analyze_interrupts.py
```

## ライセンス

Apache License 2.0
