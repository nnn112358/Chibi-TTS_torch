# Chibi-TTS for PyTorch / LibTorch

日本語 TTS [chibi-tts](https://github.com/simulacra-inc/chibi-tts) と、読み・アクセント推定 [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を、**PyTorch（TorchScript）** で動かす推論実装です。同じモデルを Python（`python/`）と C++ の LibTorch（`cpp/`）の両方で動かせます。推論時に公式パッケージは要りません。

- **出力**: 24 kHz、声は `yamato` と `mio` の 2 種類
- **モデル**: 公式の重みから TorchScript に書き出した fp32（59 MB）・int8（29 MB）・int4（26 MB）
- **精度**: 読みは onnx 版（Chibi-TTS_onnx）の fp32 と一致し、fp32 の波形は onnx 版と SNR 約 60〜70 dB で一致（[検証](#検証)）
- **性能**: C++ 版の int8 は 4 スレッドで実時間の約 148 倍（RTF 0.0067）。最大 RSS は Python 版 293〜322 MiB、C++ 版 177〜206 MiB（[性能](#性能)）

## セットアップ

[uv](https://docs.astral.sh/uv/) と Python 3.10 以上が必要です。モデルはリポジトリに含まれないため、初回だけ公式の重みから書き出します。

### 1. ソースと重みを取得

```sh
git clone https://github.com/nnn112358/Chibi-TTS_torch
cd Chibi-TTS_torch

# 書き出しに使う公式ソース
git clone https://github.com/simulacra-inc/chibi-tts ../chibi-src/chibi-tts
git clone https://github.com/simulacra-inc/chibi-yomi ../chibi-src/chibi-yomi

# 公式の重み
uvx --from huggingface_hub hf download simulacra-inc/chibi-tts config.json model.safetensors --local-dir ../chibi-weights/tts
uvx --from huggingface_hub hf download simulacra-inc/chibi-yomi config.json model.safetensors words.tsv --local-dir ../chibi-weights/yomi
```

### 2. TorchScript モデルを書き出す（`models/`・`models_int8/`・`models_int4/`）

```sh
uv venv .venv --python 3.12
uv pip install --python .venv "torch==2.12.0+cpu" numpy safetensors \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
.venv/bin/python tools/export_torchscript.py --repos ../chibi-src --weights ../chibi-weights
```

| フォルダ | 精度 | 方式 |
| --- | --- | --- |
| `models/` | fp32 | 公式 `model.safetensors` のまま |
| `models_int8/` | int8 | `torch.ao.quantization.quantize_dynamic`（`nn.Linear` の重みを qint8、入力は実行時に量子化） |
| `models_int4/` | int4 | `nn.Linear` を `aten._weight_int4pack_mm_for_cpu` に置き換え（重み 4 bit・group 32 の非対称。入力は bf16 にして計算） |

int4 は、CPU の int4 行列積の制約で、入力の次元が 32 の倍数かつ出力の次元が 16 の倍数の層だけを置き換えます（tts 44 層・yomi 22 層。ほかは fp32）。int8・int4 とも、chibi-yomi の `nn.MultiheadAttention` の中は fp32 のままです（`quantize_dynamic` と同じ扱い）。

書き出しは `torch.jit.trace` で行い、書き出しに使ったのと違う長さ（1・7・150）でも元のモデルと同じ答えになるかを確かめます。

## 使い方

### Python

```sh
uv pip install --python .venv -e .
.venv/bin/chibi-tts "今日はとてもいい天気ですね。" -o out.wav
.venv/bin/chibi-tts "今日はとてもいい天気ですね。" --int8 --voice mio -o out_int8.wav      # --int4 も同様
```

オプションは Chibi-TTS_onnx の CLI と同じです（`--speed`、`--pitch-shift`、`--pitch-range`、`--seed`、`--threads`、`--stream`、`--low-memory`、`--models`）。

```python
from chibi_torch import ChibiTTS, MODELS_INT8, write_wav

tts = ChibiTTS(MODELS_INT8, threads=1)
wave = tts.speak("おはようございます。", voice="mio")  # float32 の numpy 配列
write_wav("out.wav", wave, tts.sample_rate)
```

### C++（LibTorch）

pip の torch（CPU 版）に入っている LibTorch を使います。公式配布の LibTorch を使う場合は、`CMAKE_PREFIX_PATH` にその場所を渡します。ビルドには CMake 3.18 以上、C++17 コンパイラ、OpenMP が必要です。

```sh
cmake -S cpp -B build -DCMAKE_PREFIX_PATH=$(.venv/bin/python -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake --build build -j
build/chibi "今日はとてもいい天気ですね。" -o out.wav --models models_int8 --threads 4
```

オプションは `--voice`、`--speed`、`--pitch-shift`、`--pitch-range`、`--seed`、`--threads`、`--stream` です（`chibi` だけで一覧を表示）。`--integer` は ncnn 版の名残で、この版では効きません。

## 性能

Intel Core i9-12900H、Linux x86-64、torch 2.12.0（CPU 版）、声 `yamato` での実測値です（2026-12-21）。標準 6 文（音声 15.4 秒）の読み＋声合成の合計時間で、1 回の慣らし＋5 回の中央値を 3 プロセスで取った中央値です。生データは [docs/bench_torch.json](docs/bench_torch.json)、ほかの実装（onnx・ncnn・ML ライブラリなしの C++）を含む比較は [Chibi-TTS_cpp の比較レポート](https://github.com/nnn112358/Chibi-TTS_cpp/blob/main/docs/runtime_comparison.md) にあります。

| 実装 | モデル | 1 スレッド（時間 / RTF） | 4 スレッド（時間 / RTF） | 最大 RSS（6 文 / 28 秒の 1 文、1 スレッド） |
| --- | ---: | ---: | ---: | ---: |
| Python fp32 | 59.4 MB | 270 ms / 0.0175 | 196 ms / 0.0127 | 321 / 367 MiB |
| Python int8 | 29.3 MB | 229 ms / 0.0149 | 184 ms / 0.0120 | 301 / 349 MiB |
| Python int4 | 25.7 MB | 380 ms / 0.0244 | 219 ms / 0.0141 | 293 / 334 MiB |
| C++ fp32 | 59.4 MB | 216 ms / 0.0140 | 105 ms / 0.0068 | 204 / 222 MiB |
| C++ int8 | 29.3 MB | 172 ms / 0.0112 | 104 ms / 0.0067 | 185 / 201 MiB |
| C++ int4 | 25.7 MB | 313 ms / 0.0201 | 139 ms / 0.0089 | 177 / 195 MiB |

- **C++ 版は Python 版より速く、メモリも少ない**。合計時間は 1 スレッドで 0.75〜0.82 倍、4 スレッドで 0.54〜0.63 倍、最大 RSS は約 116 MiB 少なくなります。
- **C++ 版の 4 スレッド**（fp32 105 ms・int8 104 ms、約 147 倍速）は、比較レポートの中で ML ライブラリなしの C++ 版（Chibi-TTS_cpp）に次いで速い値です。
- **メモリの大半は torch 本体**です。読み込み直後で Python 版 250〜281 MiB、C++ 版 140〜171 MiB あり、量子化しても大きくは減りません。onnx 版・ncnn 版よりは大きくなります。
- **int4 は fp32 より遅くなります**。CPU の int4 行列積が速いのは入力が bf16 のときだけなので、入力を bf16 にしています（fp32 のままだと約 40 倍遅い）。それでも fp32 より遅くなります。

手元の環境では、Python 版を次のコマンドで測れます（`--int8`・`--int4` も同様）。

```sh
.venv/bin/python tools/bench.py
```

## 検証

- **書き出し**: `tools/export_torchscript.py` が、書き出したモデルと元の PyTorch モデルの答えを、長さ 1・7・150 で比べます（浮動小数の差 1e-3 未満、整数の出力は完全一致）。
- **読み**: 標準 6 文と長文 1 文の読み（かなとアクセント）は、3 精度とも Chibi-TTS_onnx の fp32 と一致しました。
- **波形**: fp32 は Chibi-TTS_onnx の C++ 版と SNR 約 60〜70 dB（3 文で 59.7〜70.3 dB）で一致しました。Python 版と C++ 版の差は SNR 55〜80 dB です。int8・int4 は量子化の方式が onnx 版と違うので、波形は一致しません。長さの差は 0.5% 以内（int4 の短文 1 つだけ 7%）、平均スペクトルの差は 1.0〜2.0 dB で、onnx 版の同じ精度（0.7〜1.6 dB）と同程度です。

## ファイル構成

```text
cpp/
├── CMakeLists.txt         ビルド設定（LibTorch）
├── include/net.h          ncnn の <net.h> の代わり（Net = TorchScript のモジュール）
├── include/chibi/         chibi.h（Chibi-TTS_ncnn からのコピー）
└── src/
    ├── chibi.cpp          推論本体（LibTorch C++ API）
    └── text.cpp・vocoder.cpp・main.cpp・tables.h  Chibi-TTS_ncnn からのコピー
python/chibi_torch/
├── cli.py                 CLI（chibi-tts コマンド）
├── engine.py              推論本体（ChibiTTS）
├── text.py                正規化・文分割・音素化・無声化（Chibi-TTS_onnx からのコピー）
└── vocoder.py             ボコーダ・乱数・WAV 書き出し（Chibi-TTS_onnx からのコピー）
tools/
├── export_torchscript.py  公式の重み → models/・models_int8/・models_int4/
└── bench.py               Python 版の速度と最大 RSS の測定
docs/
└── bench_torch.json       性能の生データ
```

## 関連リポジトリ

- [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts)、[simulacra-inc/chibi-yomi](https://github.com/simulacra-inc/chibi-yomi): 元のモデルとコード（Apache License 2.0）
- [Chibi-TTS_onnx](https://github.com/nnn112358/Chibi-TTS_onnx): ONNX Runtime 版（Python / C++）
- [Chibi-TTS_ncnn](https://github.com/nnn112358/Chibi-TTS_ncnn): ncnn 版（C++ / Python）
- [Chibi-TTS_cpp](https://github.com/nnn112358/Chibi-TTS_cpp): ML ライブラリを使わない C++17 版。全実装の比較レポートもここにある
- [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X): M5Stack CoreP4X（ESP32-P4）向けの C++17 実装

## ライセンス・作者

- Author: [@nnn112358](https://github.com/nnn112358)
- License: [Apache License 2.0](LICENSE)
