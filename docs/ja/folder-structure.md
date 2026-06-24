# nanochat 主要フォルダ解説（nanochat / scripts / tasks）

このドキュメントは、リポジトリの主要なフォルダの役割と、その中に格納されている各ファイルが「何をしているか」を日本語でまとめた資料です。対象は以下の 3 フォルダです。

- [`nanochat/`](#1-nanochat--コアライブラリ) — コアライブラリ（モデル・学習・推論・データ・評価の中核実装）
- [`scripts/`](#2-scripts--実行エントリポイント) — 実行用エントリポイント（学習・評価・対話のスクリプト群）
- [`tasks/`](#3-tasks--タスクデータセット定義) — タスク/データセット定義（SFT・評価・RL で使う会話データ）

あわせて、全体像をつかむために [パイプライン全体の流れ](#4-パイプライン全体の流れ) も末尾にまとめています。

---

## 全体像

nanochat は「単一 GPU ノードで LLM をエンドツーエンドに学習する」ための最小限のコードベースです。役割分担はおおむね次の通りです。

```
nanochat/   … 「部品」  : モデル本体・トークナイザー・データローダー・オプティマイザ・推論エンジン・評価関数
scripts/    … 「手順」  : 上記の部品を組み合わせて「学習する」「評価する」「対話する」を実行する
tasks/      … 「教材」  : ファインチューニング/評価/強化学習で使う会話データセットを定義
```

`scripts/` の各スクリプトが `nanochat/` のモジュールと `tasks/` のデータセットを import して動かす、という依存関係になっています。

---

## ファイル構成

リポジトリ全体のディレクトリツリーは以下の通りです（`uv.lock` などの自明なファイルは省略）。本ドキュメントで詳しく扱う 3 フォルダ（`nanochat/` / `scripts/` / `tasks/`）には ★ を付けています。

```
.
├── README.md                       # README（英語・正本）
├── README.ja.md                    # README の日本語訳
├── pyproject.toml                  # 依存関係/プロジェクト設定（uv 管理）
├── docs/
│   └── ja/                         # 日本語ドキュメント
│       ├── folder-structure.md         # 本ファイル（フォルダ/ファイルの役割）
│       └── tokenizer-and-dataloader.md # トークナイザー & データローダーの実装解説
├── nanochat/                       # ★ コアライブラリ（部品）
│   ├── __init__.py                 # 空（パッケージ化のため）
│   ├── gpt.py                      # GPT トランスフォーマー本体（nn.Module）
│   ├── tokenizer.py                # GPT-4 スタイル BPE トークナイザー
│   ├── dataset.py                  # 事前学習データ（parquet）の取得/読み込み
│   ├── dataloader.py               # トークン化を行う分散データローダー
│   ├── engine.py                   # KV キャッシュによる効率的な推論エンジン
│   ├── optim.py                    # AdamW + Muon 混合オプティマイザ
│   ├── common.py                   # 各種ユーティリティ（dtype 検出/分散初期化など）
│   ├── checkpoint_manager.py       # チェックポイントの保存/読み込み
│   ├── loss_eval.py                # bits per byte (bpb) 評価
│   ├── core_eval.py                # CORE 指標の評価（DCLM 論文準拠）
│   ├── execution.py                # LLM 生成 Python コードのサンドボックス実行
│   ├── flash_attention.py          # Flash Attention の統一インターフェース
│   ├── fp8.py                      # 最小限の FP8 学習サポート
│   ├── report.py                   # 学習レポート（report.md）生成
│   ├── ui.html                     # チャット用フロントエンド（HTML/CSS/JS）
│   └── logo.svg                    # ロゴ
├── scripts/                        # ★ 実行エントリポイント（手順）
│   ├── tok_train.py                # トークナイザー: 学習
│   ├── tok_eval.py                 # トークナイザー: 圧縮率の評価
│   ├── base_train.py               # ベースモデル: 事前学習
│   ├── base_eval.py                # ベースモデル: CORE/bpb/サンプル評価
│   ├── chat_sft.py                 # チャット: SFT 学習
│   ├── chat_rl.py                  # チャット: 強化学習（GRPO 風）
│   ├── chat_eval.py                # チャット: タスク評価
│   ├── chat_cli.py                 # チャット: CLI で対話
│   └── chat_web.py                 # チャット: WebUI で対話
├── tasks/                          # ★ タスク/データセット定義（教材）
│   ├── common.py                   # 基底クラス Task / TaskMixture / TaskSequence
│   ├── arc.py                      # ARC（多肢選択の科学問題）
│   ├── mmlu.py                     # MMLU（幅広いトピックの 4 択）
│   ├── gsm8k.py                    # GSM8K（小学校算数）
│   ├── humaneval.py                # HumanEval（コーディング、名前は誤称）
│   ├── smoltalk.py                 # SmolTalk（汎用会話データ）
│   ├── spellingbee.py              # スペル/文字カウントのタスク
│   └── customjson.py               # 任意の JSONL 会話から Task を作る
├── runs/                           # エンドツーエンドの実行スクリプト
│   ├── speedrun.sh                 # ~$100 で GPT-2 相当を学習する基準手順
│   ├── miniseries.sh               # ミニシリーズ学習
│   ├── scaling_laws.sh             # スケーリング則の実験
│   └── runcpu.sh                   # CPU/MPS での小規模実行例
├── dev/                            # 開発/分析用の補助スクリプト・資料
│   ├── gen_synthetic_data.py       # identity 用の合成データ生成例
│   ├── repackage_data_reference.py # 事前学習データのシャード生成（参考）
│   ├── generate_logo.html
│   ├── estimate_gpt3_core.ipynb    # GPT-3 CORE 推定ノートブック
│   ├── scaling_analysis.ipynb      # スケーリング分析ノートブック
│   ├── LEADERBOARD.md              # リーダーボードの解説/貢献方法
│   ├── LOG.md                      # 開発ログ
│   ├── nanochat.png
│   └── scaling_laws_jan26.png
└── tests/                          # テスト
    ├── test_engine.py              # 推論エンジンのテスト
    └── test_attention_fallback.py  # Attention フォールバックのテスト
```

以降では ★ を付けた 3 フォルダについて、各ファイルが何をしているかを詳しく見ていきます。

---

## 1. `nanochat/` — コアライブラリ

モデル・データ・学習・推論・評価のための再利用可能な部品群です。`scripts/` から import して使われます。

| ファイル | 役割 |
|---------|------|
| `__init__.py` | 空。`nanochat` を Python パッケージにするためだけのファイル。 |
| `gpt.py` | **GPT トランスフォーマー本体**（`nn.Module`）。Rotary 位置埋め込み（学習可能な位置埋め込みは持たない）、QK 正規化、token 埋め込みと lm_head の重み非共有、MLP の relu^2 活性化、token 埋め込み後の正規化、学習パラメータを持たない RMSNorm、Linear 層の bias なし、Group-Query Attention(GQA)、Flash Attention 3 連携などが特徴。`GPTConfig`・`GPT`・カスタム `Linear` を定義。 |
| `tokenizer.py` | **GPT-4 スタイルの BPE トークナイザーのラッパー**。`RustBPETokenizer`（学習は rustbpe、推論は tiktoken）と `HuggingFaceTokenizer` の 2 実装を提供。会話を学習用トークン列＋ロスマスクに変換する `render_conversation` など、SFT/RL 向けユーティリティを含む。詳細は [tokenizer-and-dataloader.md](tokenizer-and-dataloader.md) を参照。 |
| `dataset.py` | **事前学習データ（parquet シャード）のダウンロード/読み込みユーティリティ**。Hugging Face 上の ClimbMix-400B データセットからオンデマンドでシャードをダウンロードし、parquet を row group 単位でバッチ読み出しする。`list_parquet_files` / `parquets_iter_batched` などを提供。`python -m nanochat.dataset -n <数>` でシャードをダウンロードできる。 |
| `dataloader.py` | **トークン化を行う分散データローダー**（事前学習用）。parquet からドキュメントを読みつつトークン化し、BOS 整列 + best-fit パッキングで `(B, T)` の入力/ターゲットバッチを生成する。DDP シャーディングと（近似的な）レジューム機能を持つ。詳細は [tokenizer-and-dataloader.md](tokenizer-and-dataloader.md) を参照。 |
| `engine.py` | **効率的な推論エンジン**。KV キャッシュを用いてトークン列から次トークンを生成する。トークナイザーの存在は意識せず、純粋にトークン id 列だけを扱う。CLI/Web チャットや評価から利用される。 |
| `optim.py` | **AdamW + Muon の混合オプティマイザ**。通常は埋め込みやスカラーを AdamW に、行列パラメータを Muon に割り当てる。単一 GPU 用 `MuonAdamW` と分散用 `DistMuonAdamW` の 2 種類を提供（modded-nanogpt 由来）。 |
| `common.py` | **各種の小さなユーティリティ / QoL（quality of life）関数**。分散学習の初期化（`compute_init`/`compute_cleanup`）、`print0`、ベースディレクトリ取得、ピーク FLOPS 取得、そしてグローバルな計算 dtype `COMPUTE_DTYPE`（`NANOCHAT_DTYPE` 環境変数で上書き可能）の自動検出などを含む。 |
| `checkpoint_manager.py` | **モデル/オプティマイザ/学習状態のチェックポイントの保存・読み込み**。`save_checkpoint` / `load_checkpoint` / `load_model` / `load_optimizer_state` などを提供。 |
| `loss_eval.py` | **bits per byte (bpb) によるベースモデル評価**。単純な平均ロスではなく、語彙サイズに依存しない bpb を計算する `evaluate_bpb` を提供。`val_bpb` は主要指標の 1 つ。 |
| `core_eval.py` | **CORE 指標の評価**（DCLM 論文準拠、ICL タスクの正答率）。プロンプトのレンダリングやスコア計算のユーティリティを含む。 |
| `execution.py` | **LLM が生成した Python コードをサンドボックス実行する**ためのユーティリティ（OpenAI HumanEval 由来）。各実行を別プロセスで動かし、タイムアウト・メモリ制限・危険関数の無効化・一時ディレクトリでの実行などを行う（ただし真のセキュリティサンドボックスではない点に注意）。ツール使用（Python REPL）や HumanEval 評価で利用される。 |
| `flash_attention.py` | **Flash Attention の統一インターフェース**。FA3 API に一致する `flash_attn` を提供し、Hopper 以外の GPU（Blackwell 含む）・MPS・CPU では PyTorch SDPA に自動フォールバックする。学習（KV キャッシュなし）と推論（KV キャッシュあり）の両方をカバー。 |
| `fp8.py` | **最小限の FP8 学習サポート**（tensorwise の動的スケーリングのみ）。torchao の `Float8Linear`（~2000 行）の代替を ~150 行で実装。forward/backward の各 matmul をスケーリング + 量子化 + `torch._scaled_mm` でラップし、bf16 比 ~2 倍高速化する。 |
| `report.py` | **学習レポートカード（report.md）の生成ユーティリティ**。システム情報の収集や、各ステージから記録されたセクションの集約を行う。`python -m nanochat.report reset` / `generate` で初期化・生成する。 |
| `ui.html` | **チャット用フロントエンド**（HTML/CSS/JS）。`scripts/chat_web.py` がサーブする ChatGPT ライクな Web UI。 |
| `logo.svg` | ロゴ画像。 |

---

## 2. `scripts/` — 実行エントリポイント

`python -m scripts.<名前>`（または `torchrun ... -m scripts.<名前>`）で実行する、ユーザー向けのエントリポイント群です。命名は「対象ステージ_動作」になっています（`tok_*` = トークナイザー、`base_*` = ベース(事前学習)モデル、`chat_*` = チャット(SFT/RL)モデル）。

| ファイル | 役割 |
|---------|------|
| `tok_train.py` | **トークナイザーの学習**。事前学習データの先頭 ~2B 文字（既定）で rustbpe を使って語彙サイズ 32768（=2^15）の BPE トークナイザーを学習し、ディスクに保存する。あわせて bpb 評価用の `token_bytes.pt`（token id → バイト数のマッピング）も書き出す。 |
| `tok_eval.py` | **トークナイザーの評価**。英語・韓国語・コードなど複数のサンプルテキストで圧縮率（compression ratio）を計測する。 |
| `base_train.py` | **ベースモデルの事前学習**。`--depth` を中心に他のハイパーパラメータを自動決定し、`dataloader` からのバッチで GPT を学習する。`torchrun` による分散学習、wandb ロギング、fp8、定期的な CORE/bpb 評価やチェックポイント保存に対応。 |
| `base_eval.py` | **ベースモデルの評価**。`--eval core,bpb,sample`（既定は全部）で、CORE 指標・train/val の bits per byte・サンプル生成を実行する。nanochat モデルだけでなく Hugging Face モデル（例: GPT-2）も評価可能。 |
| `chat_sft.py` | **Supervised Fine-Tuning (SFT)**。`tasks/` の各データセット（GSM8K, MMLU, SmolTalk, CustomJSON, Spelling 系）を `TaskMixture` で混ぜ、会話特殊トークン・ツール使用・多肢選択などをモデルに教える。 |
| `chat_rl.py` | **強化学習（GSM8K 上の "GRPO"）**。実際には KL 正則化や PPO の ratio+clip を取り除き、トークンレベル正規化・アドバンテージ `(r - mu)` を使う、REINFORCE に近いシンプルな手法。 |
| `chat_eval.py` | **チャットモデルのタスク評価**。HumanEval・MMLU・ARC・GSM8K・SpellingBee などを、生成ベース/カテゴリカルの評価ループで実行する。 |
| `chat_cli.py` | **CLI でチャットモデルと対話**。`engine.py` を使ってターミナル上で対話する。`-p` でワンショット応答、省略で対話モード。単一 GPU 想定。 |
| `chat_web.py` | **WebUI でチャットモデルと対話**。単一の FastAPI インスタンスで UI（`ui.html`）と API を配信。データ並列で複数 GPU にリクエストを分散できる。`/chat/completions`（ストリーミング）・`/health`・`/stats` などのエンドポイントと、簡単な濫用防止（メッセージ数/文字数/温度などのクランプ）を備える。 |

---

## 3. `tasks/` — タスク/データセット定義

SFT・評価・RL で使う会話データセットを定義します。各タスクは「会話（Conversation）のデータセット ＋ メタデータ ＋ （多くの場合）評価基準」というまとまりです。

| ファイル | 役割 |
|---------|------|
| `common.py` | **全タスクの基底クラス `Task`**。データセットへの軽量なスライス的ビュー（start/stop/step）を提供し、`eval_type`（`generative` か `categorical`）、`num_examples`、`get_example` を定義する。また複数タスクを組み合わせる `TaskMixture`（混合）/ `TaskSequence`（連結）や、多肢選択をレンダリングする `render_mc` などの共通ユーティリティを含む。 |
| `arc.py` | **ARC（Allen AI）**。多肢選択式の科学問題。`ARC-Easy` / `ARC-Challenge` のサブセットに対応。評価タイプは `categorical`。 |
| `mmlu.py` | **MMLU**。幅広いトピック（57 科目）の 4 択問題。評価タイプは `categorical`。 |
| `gsm8k.py` | **GSM8K**。小学校レベルの算数文章題（約 8K 問）。`#### <数値>` 形式の最終解を抽出する正規化ロジックを持つ。`<< >>` タグ内でツール呼び出し（計算）を使うのが特徴。SFT と RL の両方で使われる。 |
| `humaneval.py` | **HumanEval**（名前は誤称で、人間評価ではなくコーディングベンチマーク）。LLM の出力から Python コードを抽出し、`nanochat.execution` でサンドボックス実行して正誤を判定する。 |
| `smoltalk.py` | **SmolTalk（HuggingFace）**。汎用の会話データセット。小さいモデル向けの "smol" 版（train 約 460K 行 / test 約 24K 行）を使用。役割が user/assistant で交互になっているかの健全性チェックを行う。 |
| `spellingbee.py` | **スペル/文字カウントのタスク**（例: "How many r are in strawberry?" → 3）。手動カウントと Python を組み合わせて解かせることで、トークン→個々の文字へのマッピング能力を小さいモデルにも持たせる。`SpellingBee`（文字数え）と `SimpleSpelling`（スペル）の 2 タスクを含む。 |
| `customjson.py` | **任意の JSONL 会話から Task を作る**。各行が `{"role","content"}` メッセージの JSON 配列になっている JSONL ファイルを読み込む。`speedrun.sh` でダウンロードする identity 会話（nanochat に人格を与える合成データ）などを SFT に混ぜるのに使う。 |

---

## 4. パイプライン全体の流れ

これらのフォルダがどう連携するかは、リファレンス手順である [`runs/speedrun.sh`](../../runs/speedrun.sh) を追うとよく分かります。おおよそ次の順に進みます。

1. **データ取得** — `nanochat.dataset`（`-n` でシャードをダウンロード）
2. **トークナイザー学習/評価** — `scripts.tok_train` → `scripts.tok_eval`（`nanochat.tokenizer` を使用）
3. **事前学習/評価** — `scripts.base_train` → `scripts.base_eval`（`nanochat.gpt` / `dataloader` / `optim` / `engine` / `loss_eval` / `core_eval` を使用）
4. **SFT/評価** — `scripts.chat_sft` → `scripts.chat_eval`（`tasks/*` のデータセットを使用）
5. **（任意）強化学習** — `scripts.chat_rl`（`tasks.gsm8k` を使用）
6. **対話** — `scripts.chat_cli` または `scripts.chat_web`（`nanochat.engine` / `ui.html` を使用）
7. **レポート生成** — `nanochat.report`（各ステージのログを `report.md` に集約）

つまり、`scripts/`（手順）が `nanochat/`（部品）と `tasks/`（教材）を組み合わせて、データのダウンロードから対話可能な ChatGPT 風モデルまでを一気通貫で生み出す構成になっています。
