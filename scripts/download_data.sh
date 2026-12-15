#!/usr/bin/env bash
# 下载公开评测数据到 data/raw/。这些文件不提交进仓库（许可证未明确或需遵守原数据集条款）。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
# negationminpairs（CoNLL 2021）XNLI 中文否定最小对。仓库未声明许可证；底层 XNLI 许可证为 NOASSERTION。
curl -sL -f -o data/raw/negminpairs_xnli_zh.test.jsonl \
  "https://raw.githubusercontent.com/mahartmann/negationminpairs/main/data/minimal_pairs/minimal_pairs_All_xnli_zh.test.jsonl"
# jinaai/negation-dataset（英文，Apache-2.0），test 500 条
curl -sL -f -o data/raw/jina_negation_eval.tsv \
  "https://huggingface.co/datasets/jinaai/negation-dataset/resolve/main/negation_evaluation.tsv"
# OCNLI dev（备用，本轮未用于评测）
curl -sL -f -o data/raw/ocnli_dev.json \
  "https://raw.githubusercontent.com/CLUEbenchmark/OCNLI/main/data/ocnli/dev.json"
sha256sum data/raw/*
