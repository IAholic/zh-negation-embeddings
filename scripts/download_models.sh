#!/usr/bin/env bash
# 下载 Xenova 转换的 BGE ONNX 模型（原始模型 BAAI/bge-small-zh-v1.5、BAAI/bge-small-en-v1.5，MIT）。
# 模型文件不提交进仓库。
set -euo pipefail
cd "$(dirname "$0")/.."
for m in bge-small-zh-v1.5 bge-small-en-v1.5; do
  mkdir -p "models/$m/onnx"
  for f in tokenizer.json config.json onnx/model.onnx onnx/model_quantized.onnx; do
    if [ ! -s "models/$m/$f" ]; then
      echo "downloading $m/$f"
      curl -sL -f -o "models/$m/$f" "https://huggingface.co/Xenova/$m/resolve/main/$f"
    fi
  done
done
sha256sum models/*/onnx/*.onnx models/*/tokenizer.json
