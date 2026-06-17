# nanochat（日本語版）

![nanochat logo](dev/nanochat.png)
![scaling laws](dev/scaling_laws_jan26.png)

> この文書は [README.md](README.md) の日本語訳です。原文（英語）が常に最新の正本です。内容に差異がある場合は英語版を優先してください。

nanochat は、LLM を学習するためのもっともシンプルな実験用ハーネスです。単一の GPU ノードで動くように設計されており、コードは最小限でハック（改造）しやすく、トークン化・事前学習・ファインチューニング・評価・推論・チャット UI といった LLM の主要なステージをすべてカバーしています。たとえば、2019 年には学習に約 $43,000 かかった「GPT-2 相当」の能力を持つ LLM を、わずか $48（8×H100 GPU ノードで約 2 時間）で学習し、ChatGPT ライクな見慣れた Web UI で対話できます。スポットインスタンスを使えば総額は ~$15 程度まで下がります。より一般的には、nanochat は `--depth`（GPT トランスフォーマーの層数）というたった 1 つの「複雑さのダイヤル」を回すだけで、計算最適（compute-optimal）なモデルのミニシリーズ全体を学習できるように初期設定されています（GPT-2 相当はおおよそ depth 26 付近）。その他のすべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、weight decay など）は自動的に最適な形で計算されます。

このリポジトリに関する質問は、Devin/Cognition の [DeepWiki](https://deepwiki.com/karpathy/nanochat) で尋ねるか、[Discussions タブ](https://github.com/karpathy/nanochat/discussions)、あるいは Discord の [#nanochat](https://discord.com/channels/1020383067459821711/1427295580895314031) チャンネルをご利用ください。

## Time-to-GPT-2 リーダーボード

現在の開発の主眼は、もっとも多くの計算量を要する事前学習ステージのチューニングに置かれています。modded-nanogpt リポジトリに触発され、進捗とコミュニティの協働を促すために、nanochat は「GPT-2 スピードラン」のリーダーボードを維持しています。これは、DCLM の CORE スコアで測定して、nanochat モデルを GPT-2 グレードの能力まで学習させるのに要する実時間（wall-clock time）です。[runs/speedrun.sh](runs/speedrun.sh) スクリプトは、常に GPT-2 グレードのモデルを学習して対話するための「リファレンス（基準）」となる手順を反映しています。現在のリーダーボードは以下のとおりです。

| # | time | val_bpb | CORE | 説明 | 日付 | Commit | Contributors |
|---|-------------|---------|------|-------------|------|--------|--------------|
| 0 | 168 hours | - | 0.2565 | オリジナルの OpenAI GPT-2 チェックポイント | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24 baseline, わずかに過学習 | Jan 29 2026 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26 わずかに学習不足 **+fp8** | Feb 2 2026 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | total batch size を 1M トークンに増加 | Feb 5 2026 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | データセットを NVIDIA ClimbMix に変更 | Mar 4 2026 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | autoresearch [round 1](https://x.com/karpathy/status/2031135152349524125) | Mar 9 2026 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | autoresearch round 2 | Mar 14 2026 | a825e63 | @karpathy |

私たちがもっとも重視する指標は「time to GPT-2」、すなわち 8×H100 GPU ノードで GPT-2（1.6B）の CORE 指標を上回るために必要な実時間です。GPT-2 の CORE スコアは 0.256525 です。2019 年には GPT-2 の学習に約 $43,000 かかっていたことを考えると、7 年間にわたるスタック全体での多くの進歩によって、はるかに高速かつ $100 を大きく下回るコストで実現できるようになったのは驚くべきことです（たとえば現在の ~$3/GPU/時 なら、8×H100 ノードは ~$24/時 で、2 時間で ~$48）。

リーダーボードの解釈方法と貢献方法の詳細は [dev/LEADERBOARD.md](dev/LEADERBOARD.md) を参照してください。

## はじめに

### セットアップ

nanochat は依存関係の管理に [uv](https://docs.astral.sh/uv/) を使用します。インストール方法:

```bash
uv sync --extra gpu    # CUDA（A100/H100 など）向け
uv sync --extra cpu    # （または）CPU のみ / MPS 向け
source .venv/bin/activate
```

開発用（pytest, matplotlib, ipykernel, transformers などを追加）:

```bash
uv sync --extra gpu --group dev
```

### GPT-2 を再現して対話する

もっとも楽しい使い方は、自分だけの GPT-2 を学習してそれと対話することです。そのためのパイプライン全体は、単一のファイル [runs/speedrun.sh](runs/speedrun.sh) に収められており、8×H100 GPU ノードで実行するように設計されています。お好みのプロバイダ（私は [Lambda](https://lambda.ai/service/gpu-cloud) を使っていて気に入っています）で新しい 8×H100 GPU ボックスを起動し、学習スクリプトを実行します。

```bash
bash runs/speedrun.sh
```

実行には ~3 時間かかるため、screen セッション内で実行するとよいでしょう。完了したら、ChatGPT ライクな Web UI で対話できます。ローカルの uv 仮想環境が有効になっていること（`source .venv/bin/activate` を実行）を再度確認してから、サーブします。

```bash
python -m scripts.chat_web
```

そして表示された URL にアクセスします。正しくアクセスするよう注意してください。たとえば Lambda では、稼働中のノードのパブリック IP の後ろにポートを付けます（例: [http://209.20.xxx.xxx:8000/](http://209.20.xxx.xxx:8000/)）。あとは ChatGPT のように、あなたの LLM と会話してください。物語や詩を書かせたり、「私は誰?」と尋ねてハルシネーションを観察したり、「空はなぜ青いの?」あるいは「なぜ緑なの?」と尋ねたりできます。このスピードランは 4e19 FLOPs 規模の能力モデルなので、幼稚園児と話しているような感覚です :)。

---

いくつかの補足:

- このコードは Ampere の 8×A100 GPU ノードでも問題なく動きますが、少し遅くなります。
- すべてのコードは `torchrun` を省略すれば単一の GPU でも問題なく動作し、ほぼ同一の結果を生み出します（コードは自動的に勾配累積に切り替わります）が、8 倍の時間がかかります。
- GPU の VRAM が 80GB 未満の場合は、ハイパーパラメータを調整しないと OOM（メモリ不足）になります。スクリプト内の `--device-batch-size` を探し、収まるまで減らしてください（例: 32（デフォルト）から 16, 8, 4, 2、あるいは 1 まで）。それ以下にする場合は、もう少し中身を理解した上で工夫が必要です。
- コードのほとんどはごく標準的な PyTorch なので、PyTorch をサポートするもの（xpu, mps など）であれば動くはずですが、私自身がすべての経路を検証したわけではないので、粗い部分があるかもしれません。

## リサーチ

研究者として nanochat の改善に協力したい場合、注目すべきスクリプトは [runs/scaling_laws.sh](runs/scaling_laws.sh) と [runs/miniseries.sh](runs/miniseries.sh) の 2 つです。関連ドキュメントは [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) を参照してください。素早く実験する（~5 分の事前学習ラン）には、12 層のモデル（GPT-1 サイズ）を学習するのが私のお気に入りです。たとえば次のようにします。

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

これは wandb（run 名 "d12"）を使い、CORE 指標を最後のステップでのみ実行し、途中のチェックポイントのサンプリングや保存を行いません。私はコードを変更して d12（または d16 など）を再実行し、改善したかを反復ループで確認するのが好きです。あるランが役立つかを見るために、私は wandb のプロットで次を監視します。

1. `val_bpb`（語彙サイズに依存しない bits per byte 単位の検証ロス）を、`step`、`total_training_time`、`total_training_flops` の関数として。
2. `core_metric`（DCLM CORE スコア）
3. VRAM 使用率、`train/mfu`（モデル FLOPS 利用率）、`train/tok_per_sec`（学習スループット）

例は[こちら](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044)を参照してください。

重要なのは、nanochat が「トランスフォーマーの深さ」という単一の複雑さのダイヤルを中心に書かれ、設定されているという点です。この 1 つの整数が、他のすべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率調整、学習ホライズン、weight decay など）を自動的に決定し、学習されたモデルが計算最適になるようにします。つまりユーザーはこれらを考えたり設定したりする必要がなく、単に `--depth` を使って小さい/大きいモデルを要求するだけで、すべてが「ちゃんと動く」のです。深さをスイープすることで、さまざまなサイズの計算最適モデルからなる nanochat ミニシリーズが得られます。GPT-2 相当のモデル（現在もっとも関心が高い）は、現状のコードでおおよそ d24〜d26 の範囲にあります。ただし、リポジトリへの変更候補は、すべての深さの設定で機能するくらい原理的に正しいものでなければなりません。

## CPU / MPS での実行

スクリプト [runs/runcpu.sh](runs/runcpu.sh) は、CPU または Apple Silicon で動かす非常にシンプルな例を示します。学習されるモデルを劇的に縮小し、数十分程度の妥当な時間で学習が収まるようにしています。この方法では強い結果は得られません。

## 精度 / dtype

nanochat は `torch.amp.autocast` を使いません。代わりに、精度は単一のグローバルな `COMPUTE_DTYPE`（`nanochat/common.py` で定義）を通じて明示的に管理されます。デフォルトではハードウェアに基づいて自動検出されます。

| ハードウェア | デフォルト dtype | 理由 |
|----------|--------------|-----|
| CUDA SM 80+（A100, H100 など） | `bfloat16` | ネイティブ bf16 テンソルコア |
| CUDA SM < 80（V100, T4 など） | `float32` | bf16 非対応; `NANOCHAT_DTYPE=float16` で fp16 利用可（GradScaler を使用） |
| CPU / MPS | `float32` | 低精度テンソルコアなし |

`NANOCHAT_DTYPE` 環境変数でデフォルトを上書きできます。

```bash
NANOCHAT_DTYPE=float32 python -m scripts.chat_cli -p "hello"   # fp32 を強制
NANOCHAT_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train  # bf16 を強制
```

仕組み: モデルの重みは（オプティマイザの精度のため）fp32 で保持されますが、カスタムの `Linear` 層が forward 中にそれらを `COMPUTE_DTYPE` にキャストします。埋め込み（Embedding）はメモリ節約のため直接 `COMPUTE_DTYPE` で保持されます。これにより autocast と同じ混合精度の恩恵を受けつつ、どの演算がどの精度で実行されるかを完全に明示的に制御できます。

補足: `float16` 学習では、勾配アンダーフローを防ぐために `base_train.py` 内で自動的に `GradScaler` が有効化されます。SFT もこれをサポートしますが、RL は現状サポートしていません。fp16 での推論はどこでも問題なく動作します。

## ガイド

役立つ情報を含むかもしれないガイドをいくつか公開しています（新しい順）。

- [Feb 1 2026: Beating GPT-2 for <<$100: the nanochat journey](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) は最初の nanochat ミニシリーズのモデルを解説しています。
- nanochat に新しい能力を追加するには、[Guide: counting r in strawberry (and how to add abilities generally)](https://github.com/karpathy/nanochat/discussions/164) を参照してください。
- nanochat をカスタマイズするには、Discussions の [Guide: infusing identity to your nanochat](https://github.com/karpathy/nanochat/discussions/139) を参照してください。合成データ生成を通じて nanochat の人格を調整し、そのデータを SFT ステージに混ぜる方法を説明しています。
- [Oct 13 2025: original nanochat post](https://github.com/karpathy/nanochat/discussions/1) は nanochat を紹介する最初の投稿ですが、現在は一部の情報が古く、モデルも現在の master より古い（結果も劣る）ものです。

## ファイル構成

```
.
├── LICENSE
├── README.md
├── dev
│   ├── gen_synthetic_data.py       # identity 用の合成データの例
│   ├── generate_logo.html
│   ├── nanochat.png
│   └── repackage_data_reference.py # 事前学習データのシャード生成
├── nanochat
│   ├── __init__.py                 # 空
│   ├── checkpoint_manager.py       # モデルチェックポイントの保存/読み込み
│   ├── common.py                   # 各種の小さなユーティリティ / QoL
│   ├── core_eval.py                # ベースモデルの CORE スコア評価（DCLM 論文）
│   ├── dataloader.py               # トークン化を行う分散データローダー
│   ├── dataset.py                  # 事前学習データのダウンロード/読み込みユーティリティ
│   ├── engine.py                   # KV キャッシュによる効率的なモデル推論
│   ├── execution.py                # LLM がツールとして Python コードを実行できるようにする
│   ├── gpt.py                      # GPT トランスフォーマーの nn.Module
│   ├── logo.svg
│   ├── loss_eval.py                # ロスの代わりに bits per byte を評価
│   ├── optim.py                    # AdamW + Muon オプティマイザ（1GPU と分散）
│   ├── report.py                   # nanochat レポートを書き出すユーティリティ
│   ├── tokenizer.py                # GPT-4 スタイルの BPE トークナイザーラッパー
│   └── ui.html                     # nanochat フロントエンドの HTML/CSS/JS
├── pyproject.toml
├── runs
│   ├── miniseries.sh               # ミニシリーズ学習スクリプト
│   ├── runcpu.sh                   # CPU/MPS での実行の小さな例
│   ├── scaling_laws.sh             # スケーリング則の実験
│   └── speedrun.sh                 # ~$100 の nanochat d20 を学習
├── scripts
│   ├── base_eval.py                # ベースモデル: CORE スコア, bits per byte, サンプル
│   ├── base_train.py               # ベースモデル: 学習
│   ├── chat_cli.py                 # チャットモデル: CLI で対話
│   ├── chat_eval.py                # チャットモデル: タスク評価
│   ├── chat_rl.py                  # チャットモデル: 強化学習
│   ├── chat_sft.py                 # チャットモデル: SFT 学習
│   ├── chat_web.py                 # チャットモデル: WebUI で対話
│   ├── tok_eval.py                 # トークナイザー: 圧縮率の評価
│   └── tok_train.py                # トークナイザー: 学習
├── tasks
│   ├── arc.py                      # 多肢選択式の科学問題
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── customjson.py               # 任意の jsonl 会話から Task を作る
│   ├── gsm8k.py                    # 8K の小学校算数問題
│   ├── humaneval.py                # （名前は誤称）シンプルな Python コーディングタスク
│   ├── mmlu.py                     # 幅広いトピックの多肢選択問題
│   ├── smoltalk.py                 # HF の SmolTalk 統合データセット
│   └── spellingbee.py              # 文字のスペル/カウントを教えるタスク
├── tests
│   └── test_engine.py
└── uv.lock
```

> 補足: 主要フォルダ（`nanochat` / `scripts` / `tasks`）の各ファイルが何をしているかの詳しい解説は [docs/ja/folder-structure.md](docs/ja/folder-structure.md) を、トークナイザーとデータローダーの処理フローの詳細は [docs/ja/tokenizer-and-dataloader.md](docs/ja/tokenizer-and-dataloader.md) を参照してください。

## コントリビューション

nanochat の目標は、エンドツーエンドで扱えるマイクロモデルにおいて、< $1000 ドルの予算でアクセス可能な状態の技術水準を向上させることです。アクセシビリティとは総コストのことでもありますが、認知的な複雑さのことでもあります。nanochat は徹底的に設定可能な LLM「フレームワーク」ではありません。巨大な設定オブジェクトや、モデルファクトリ、if-then-else の怪物はコードベースに存在しません。これは、最初から最後まで動いてあなたが対話できる ChatGPT モデルを生み出すように設計された、単一でまとまりのある、最小限で、読みやすく、ハックしやすく、最大限フォークしやすい「強力なベースライン」のコードベースです。現在、私が個人的にもっとも興味を持っているのは、GPT-2 への到達レイテンシ（つまり CORE スコアを 0.256525 より上げること）を高速化することです。現在これには ~3 時間かかりますが、事前学習ステージを改善することでさらに短縮できます。

現在の AI ポリシー: 開示。PR を提出する際は、LLM が実質的に貢献した部分、そしてあなた自身が書いていない、あるいは完全には理解していない部分を申告してください。

## 謝辞

- nanochat という名前は、私の以前のプロジェクト [nanoGPT](https://github.com/karpathy/nanoGPT)（事前学習のみをカバー）に由来します。
- nanochat は、明確な指標とリーダーボードで nanoGPT リポジトリをゲーム化した [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) にも触発されており、その多くのアイデアと事前学習向けの実装の一部を借りています。
- fineweb と smoltalk を提供してくれた [HuggingFace](https://huggingface.co/) に感謝します。
- 本プロジェクトの開発に使った計算資源を提供してくれた [Lambda](https://lambda.ai/service/gpu-cloud) に感謝します。
- LLM の達人 🧙‍♂️ Alec Radford の助言/指導に感謝します。
- nanochat の issue、プルリクエスト、ディスカッションの管理を手伝ってくれた repo czar の Sofie [@svlandeg](https://github.com/svlandeg) に感謝します。

## 引用

nanochat が研究に役立った場合は、シンプルに次のように引用してください。

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that \$100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## ライセンス

MIT
