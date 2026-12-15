#!/usr/bin/env bash
# 下载 Xenova 转换的 ONNX 模型：BAAI/bge-small-zh-v1.5、BAAI/bge-small-en-v1.5、BAAI/bge-base-zh-v1.5（MIT），
# intfloat/multilingual-e5-small（MIT）、sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2（Apache-2.0）。
# 模型文件不提交进仓库。
set -euo pipefail
cd "$(dirname "$0")/.."
for m in bge-small-zh-v1.5 bge-small-en-v1.5 bge-base-zh-v1.5 multilingual-e5-small paraphrase-multilingual-MiniLM-L12-v2; do
  mkdir -p "models/$m/onnx"
  for f in tokenizer.json config.json onnx/model.onnx onnx/model_quantized.onnx; do
    if [ ! -s "models/$m/$f" ]; then
      echo "downloading $m/$f"
      curl -sL -f -o "models/$m/$f" "https://huggingface.co/Xenova/$m/resolve/main/$f"
    fi
  done
done
sha256sum models/*/onnx/*.onnx models/*/tokenizer.json
