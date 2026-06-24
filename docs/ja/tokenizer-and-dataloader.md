# トークナイザー & データローダー実装解説

このドキュメントは、nanochat の **トークナイザー**（[`nanochat/tokenizer.py`](../../nanochat/tokenizer.py)）と **データローダー**（[`nanochat/dataloader.py`](../../nanochat/dataloader.py)）の実装を読み解き、「どういう処理が、どういう流れで行われているか」を日本語でまとめた資料です。両者は事前学習の入口で密接に連携するため、あわせて解説します。

- 関連ファイル: [`nanochat/dataset.py`](../../nanochat/dataset.py)（生データの取得/読み込み）、[`scripts/tok_train.py`](../../scripts/tok_train.py)（トークナイザー学習スクリプト）

---

## 0. 全体像（1 枚で理解する）

```
                                     [生テキスト(parquet)]
                                            │
                          dataset.py: parquet を row group 単位で読み出し
                                            │
        ┌───────────────────────────────────┴───────────────────────────────┐
        │ （A) トークナイザー学習時                        （B) 事前学習時          │
        ▼                                                   ▼
 tok_train.py: text_iterator()                     dataloader.py: _document_batches()
   → RustBPETokenizer.train_from_iterator           → tokenizer.encode(docs, prepend=BOS)
   → rustbpe で BPE 学習                              → BOS 整列 + best-fit でパッキング
   → tiktoken Encoding を構築して保存                  → (B, T) の inputs / targets を yield
   → token_bytes.pt も保存(bpb 評価用)                       │
                                                            ▼
                                                    GPT(base_train.py) に投入
```

- **(A) 学習時**: 生テキストから BPE のマージ規則（語彙）を学習し、ディスクに保存する（1 回だけ）。
- **(B) 事前学習時**: 学習済みトークナイザーでテキストをトークン id 列に変換し、モデルが食べやすい固定長バッチに詰めて供給する（毎ステップ）。

---

## 1. トークナイザー（`tokenizer.py`）

### 1.1 設計の要点

nanochat のトークナイザーは **GPT-4 スタイルの BPE（Byte Pair Encoding）** です。実装は 2 系統あります。

1. `HuggingFaceTokenizer` — Hugging Face `tokenizers` を使い、学習も推論も可能（ただし API が分かりにくい）。
2. `RustBPETokenizer` — **学習は `rustbpe`、推論は `tiktoken`** という組み合わせ。**こちらが本番で使われる実装**（`get_tokenizer()` が返すのは `RustBPETokenizer`）。

共通の中核となる設定が 2 つあります。

**特殊トークン（`SPECIAL_TOKENS`）** — 会話の構造を表すためのトークン:

```python
"<|bos|>"            # ドキュメント先頭(Beginning of Sequence)。文書の区切り
"<|user_start|>" / "<|user_end|>"          # ユーザー発話
"<|assistant_start|>" / "<|assistant_end|>" # アシスタント発話
"<|python_start|>" / "<|python_end|>"       # アシスタントが Python REPL ツールを呼ぶ
"<|output_start|>" / "<|output_end|>"       # Python REPL の出力をアシスタントに返す
```

`<|bos|>` 以外は、ファインチューニング（SFT/RL）時に「会話」をトークン列へ変換するためだけに使われます。

**分割パターン（`SPLIT_PATTERN`）** — BPE をかける前に、テキストを「事前分割（pre-tokenize）」する正規表現。GPT-4 の正規表現がベースですが、数字を `\p{N}{1,3}` ではなく `\p{N}{1,2}`（最大 2 桁ずつ）に変更しています。これは、小さい語彙サイズで数字にトークンを使い過ぎないための調整です（vocab 32K では 2 桁が最適だったとのこと）。

### 1.2 学習の流れ（`RustBPETokenizer.train_from_iterator`）

呼び出し元は [`scripts/tok_train.py`](../../scripts/tok_train.py) です。流れは以下の通り。

1. **テキストイテレータの準備**（`tok_train.py` 側）
   - `parquets_iter_batched(split="train")` で parquet をバッチ読み出し。
   - 各ドキュメントを `--doc-cap`（既定 10,000）文字に切り詰め。
   - 累計文字数が `--max-chars`（既定 2,000,000,000 = 2B）に達したら打ち切り。
2. **rustbpe で BPE を学習**
   - `vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)`（特殊トークン分を引く。256 以上必須）。
   - `tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)` で、`SPLIT_PATTERN` による事前分割の上でマージ規則を学習。
   - 特殊トークンはここでは学習せず、後段で id 空間の末尾に差し込む。
3. **推論用 tiktoken Encoding の構築**
   - 学習で得た `mergeable_ranks`（`bytes → マージ優先順位 rank` の辞書）と分割パターンを取り出す。
   - 特殊トークンには `mergeable_ranks` の長さをオフセットとして連番 id を割り当てる（=通常トークンの後ろに配置）。
   - `tiktoken.Encoding(...)` を生成。BOS は `<|bos|>`。
4. **保存**（`save`）
   - `tokenizer.pkl` として `enc`（tiktoken Encoding）を pickle 保存。
   - `tok_train.py` 側では、続けて **`token_bytes.pt`** も保存する。これは「token id → その token が表す UTF-8 バイト数」の対応表で、特殊トークンは 0。後述の **bits per byte (bpb)** 評価を語彙サイズ非依存にするために使う。

> 補足: 既定の `from_pretrained` は tiktoken の既存エンコーディング（例: GPT-2 系）も読み込める。その場合、文書区切りトークンは tiktoken の慣習で `<|endoftext|>` と呼ばれる（nanochat では一貫して `<|bos|>` と呼ぶが、歴史的経緯で名前が異なるだけで役割は「シーケンス先頭の合図」）。

### 1.3 推論（エンコード/デコード）の流れ

`RustBPETokenizer.encode(text, prepend=None, append=None, num_threads=8)`:

- `text` が **文字列** の場合 → `enc.encode_ordinary(text)` で id 列に変換。
- `text` が **文字列のリスト** の場合 → `enc.encode_ordinary_batch(text, num_threads=...)` で **並列バッチエンコード**（データローダーが大量のドキュメントを高速に処理するための要）。
- `prepend` / `append` が指定されていれば、先頭/末尾に特殊トークン（id か名前）を差し込む。データローダーは `prepend=BOS` を使う。

`decode(ids)` は `enc.decode(ids)` でそのまま文字列に戻す。

### 1.4 会話のレンダリング（SFT/RL 用）

`render_conversation(conversation, max_tokens=2048)` は、チャット会話を **トークン id 列 `ids`** と **ロスマスク `mask`** に変換します。`mask=1` は「アシスタントが学習対象とすべきトークン」を意味します。流れは以下。

1. 先頭が **system メッセージ** の場合は、それを次の user メッセージに連結してしまう（system ロールを別扱いにしない簡略化）。
2. 必要な特殊トークン id をすべて取得（BOS, user_start/end, assistant_start/end, python_start/end, output_start/end）。
3. 先頭に `BOS`（mask=0）を追加。
4. メッセージを順に処理（user/assistant が交互になっているかを assert で検査）:
   - **user**: `<|user_start|>` 本文 `<|user_end|>` を **すべて mask=0**（学習しない）で追加。
   - **assistant**: `<|assistant_start|>` … `<|assistant_end|>` で囲む。中身は **mask=1**（学習する）。
     - 本文が文字列ならそのまま。
     - 本文がパーツのリストなら、`type` ごとに:
       - `text` → 本文を mask=1。
       - `python` → `<|python_start|>` 本文 `<|python_end|>` を mask=1（ツール呼び出しもモデルに学習させる）。
       - `python_output` → `<|output_start|>` 本文 `<|output_end|>` を **mask=0**（実行結果はテスト時に Python 側から来るので学習しない）。
5. 最後に `max_tokens` で truncate（OOM 防止）。

関連ヘルパー:
- `visualize_tokenization(ids, mask)` — デバッグ用。mask=1 を緑、mask=0 を赤で色分け表示。
- `render_for_completion(conversation)` — **RL 用**。末尾のアシスタントメッセージを取り除き、最後に `<|assistant_start|>` を付けて「アシスタントに続きを生成させる」状態に整える（mask は返さない）。

### 1.5 便利関数

- `get_tokenizer()` — `base_dir/tokenizer` から `RustBPETokenizer` を読み込む（本番で使われる入口）。
- `get_token_bytes(device)` — `token_bytes.pt` を読み込む（bpb 評価で使用。なければ「`tok_train.py` を先に実行せよ」と assert で知らせる）。

---

## 2. データローダー（`dataloader.py`）

### 2.1 役割と方針

事前学習用の **分散データローダー**です。parquet の生テキストを読みながらトークン化し、モデルに与える固定長 `(B, T)` のミニバッチ（入力 `inputs` とターゲット `targets`）を無限に生成します。

採用しているのは **「BOS 整列 + best-fit クロッピング」** 方式です（ファイル冒頭の docstring に要約あり）。

- **各行（row）は必ず BOS トークンで始まる**。
- ドキュメントを **best-fit（最良適合）アルゴリズム**で詰めて、クロップ（切り捨て）を最小化する。
- 残り領域にちょうど入るドキュメントが無いときは、ドキュメントをクロップして領域をぴったり埋める。
- **利用率 100%（パディングなし）** だが、T=2048 では全トークンの **~35% がクロップで捨てられる**。

トレードオフ: 単純な貪欲クロップと比べて ~35% のトークンを失うものの、すべてのトークンが BOS まで attend でき、ドキュメントの全文脈を見られるため、train/val バッチ内の「紛らわしいトークン」が減る、という狙いです（データが極端に少なく、かつ長文書ばかりの場合のみ、旧来の方式へのフォールバックが推奨されている）。

### 2.2 ドキュメント供給イテレータ（`_document_batches`）

トークン化前の「テキスト文字列のバッチ」を無限に供給するジェネレータです。

- `get_dist_info()` で DDP 情報（rank / world_size）を取得。
- `list_parquet_files()` で parquet 一覧を取得し、**最後の 1 ファイルを val、それ以外を train** とする。
- **DDP シャーディング**: 各 rank は `rg_idx = ddp_rank` から開始し、`ddp_world_size` 刻みで row group を読む（rank 間で重複しないように分担）。
- **マルチエポック**: 全ファイルを読み終えたら `epoch += 1` して最初から繰り返す（`while True` で無限）。
- **レジューム（近似）**: `resume_state_dict`（`pq_idx`, `rg_idx`, `epoch`）が与えられた場合、その位置から再開する。再開時は重複を避けるため row group を 1 つ進める。
- 各 yield は `(text_batch, (pq_idx, rg_idx, epoch))`。`text_batch` は最大 `tokenizer_batch_size`（既定 128）件のドキュメント文字列リスト。

### 2.3 メインのデータローダー（`tokenizing_distributed_data_loader_with_state_bos_bestfit`）

引数の主なもの: `tokenizer, B, T, split, tokenizer_threads=4, tokenizer_batch_size=128, device="cuda", resume_state_dict=None, buffer_size=1000`。

#### 初期化

- `row_capacity = T + 1`（入力とターゲットを 1 トークンずらして作るため、1 行あたり T+1 トークン必要）。
- `_document_batches(...)` でドキュメント供給を開始。`bos_token = tokenizer.get_bos_token_id()`。
- `doc_buffer`（トークン化済みドキュメントのバッファ、`list[list[int]]`）を用意。
- **バッファの再充填** `refill_buffer()`:
  - 次のドキュメントバッチを取得し、`tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)` で **BOS を先頭に付けて並列トークン化**。
  - 結果を `doc_buffer` に追加。位置情報 `(pq_idx, rg_idx, epoch)` も更新（レジューム用）。
- **バッファの事前確保**（Python リスト生成を避け、HtoD 転送を 1 回にまとめるための工夫）:
  - `row_buffer (B, T+1)`: 行を組み立てる作業用テンソル。
  - `cpu_buffer (2*B*T)`: ステージング用 CPU テンソル（CUDA 時は `pin_memory=True`）。レイアウトは `[inputs (B*T) | targets (B*T)]`。
  - `gpu_buffer (2*B*T)`: デバイス上のバッファ。
  - `cpu_inputs / cpu_targets / inputs / targets` は上記バッファへの **ビュー**（コピーを作らない）。

#### バッチ生成ループ（`while True`）

各バッチで、`B` 行それぞれを左から右へ `row_capacity` 分埋めます。

```
for row_idx in range(B):
    pos = 0
    while pos < row_capacity:
        # 1) バッファが buffer_size 未満なら補充
        while len(doc_buffer) < buffer_size:
            refill_buffer()
        remaining = row_capacity - pos

        # 2) 残り領域に「丸ごと収まる」最大のドキュメントを探す (best-fit)
        best_idx, best_len = -1, 0
        for i, doc in enumerate(doc_buffer):
            if len(doc) <= remaining and len(doc) > best_len:
                best_idx, best_len = i, len(doc)

        if best_idx >= 0:
            # 3a) 収まるものがあれば、その doc を取り出して配置
            doc = doc_buffer.pop(best_idx)
            row_buffer[row_idx, pos:pos+len(doc)] = tensor(doc)
            pos += len(doc)
        else:
            # 3b) 何も収まらなければ、最短の doc をクロップして残りをぴったり埋める
            shortest_idx = argmin(len(doc) for doc in doc_buffer)
            doc = doc_buffer.pop(shortest_idx)
            row_buffer[row_idx, pos:pos+remaining] = tensor(doc[:remaining])
            pos += remaining   # → ここで行が埋まりループを抜ける
```

ポイント:
- 各行は、バッファから取り出したドキュメントが必ず BOS で始まる（`refill_buffer` が `prepend=BOS` 済み）ため、**行頭は常に BOS**。
- best-fit により「丸ごと収まる最大のドキュメント」を優先して詰めることで、クロップ（無駄）を減らす。
- どうしても埋まらない最後の隙間だけ、バッファ内の最短ドキュメントを切り詰めて 100% 埋める（パディングなし）。

#### 入力/ターゲットの作成と転送

行を `B` 本ぶん埋めたら、次世代言語モデルの標準である **「1 トークンずらし」** で入力とターゲットを作ります。

```python
cpu_inputs.copy_(row_buffer[:, :-1])   # 入力 = 各行の [0 .. T-1]
cpu_targets.copy_(row_buffer[:, 1:])   # 目標 = 各行の [1 .. T]   (入力を 1 つ右にずらしたもの)

state_dict = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}

gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)  # CPU→GPU を 1 回でまとめて転送
yield inputs, targets, state_dict
```

- `inputs[t]` を見て `targets[t]`（=次トークン）を予測する、という教師信号になる。
- `cpu_buffer` を pinned メモリにし、`[inputs|targets]` を連結レイアウトで持つことで、**Host→Device 転送を 1 回**に抑えている（速度最適化）。
- `state_dict` を一緒に返すことで、学習側がチェックポイントにデータ位置を保存し、後でレジュームできる。

### 2.4 ラッパー

`tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs)` は、上記から `state_dict` を取り除いて `(inputs, targets)` だけを yield する薄いラッパー。レジュームが不要な評価などで使われる（例: `base_eval.py` や `base_train.py` が用途に応じて使い分ける）。

---

## 3. 生データの取得（`dataset.py`、参考）

データローダーが読む parquet は `dataset.py` が用意します。

- 事前学習データは **NVIDIA ClimbMix-400B**（Hugging Face: `karpathy/climbmix-400b-shuffle`）の parquet シャード群（`shard_00000.parquet` 〜 `shard_06542.parquet`）。
- `python -m nanochat.dataset -n <数>` で先頭から `<数>` シャードをダウンロード（**検証用に常に最後のシャードも追加**ダウンロード）。リトライ + 指数バックオフ付き。
- `list_parquet_files()` — データディレクトリ内の parquet パス一覧を返す（旧 FinewebEdu-100B からのレガシー移行警告つき）。
- `parquets_iter_batched(split, start, step)` — parquet を **row group 単位**でバッチ読み出しするジェネレータ。`split` で train/val を分け（最後のファイルが val）、`start/step` で DDP のスキップに対応。トークナイザー学習（`tok_train.py`）が利用する。

---

## 4. まとめ：処理の流れ（再掲）

1. **生データ**: `dataset.py` が ClimbMix の parquet をダウンロードし、row group 単位で読み出せるようにする。
2. **トークナイザー学習（1 回）**: `tok_train.py` が `parquets_iter_batched` のテキストを `RustBPETokenizer.train_from_iterator` に流し、rustbpe で BPE を学習 → tiktoken Encoding を構築して `tokenizer.pkl` と `token_bytes.pt` を保存。
3. **事前学習（毎ステップ）**: `dataloader.py` が
   - `_document_batches` で parquet をシャーディングしつつバッチ供給、
   - `tokenizer.encode(..., prepend=BOS)` で並列トークン化してバッファに貯め、
   - BOS 整列 + best-fit パッキングで `(B, T+1)` の行を作り、
   - 1 トークンずらしで `inputs/targets` を生成して GPU に転送、
   - `(inputs, targets, state_dict)` を yield する。
4. **モデル学習**: `base_train.py` が `inputs` から `targets` を予測するように GPT を学習する。

トークナイザーは「テキスト ↔ トークン id」の変換と会話の構造化（特殊トークン + ロスマスク）を担い、データローダーはそれを使って「モデルが食べやすい固定長バッチ」を効率よく無限供給する、という役割分担になっています。
