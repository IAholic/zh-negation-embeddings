#!/usr/bin/env bash
# 下载 C-MTEB 中文检索数据到 data/raw/retrieval/（不提交）。
# C-MTEB/T2Retrieval（源自 THUIR/T2Ranking，Apache-2.0）与 C-MTEB/T2Retrieval-qrels。
# 下面是 2026-12-17 下载时的文件名（含内容哈希）与仓库版本：
#   C-MTEB/T2Retrieval        @ 8731a845f1bf500a4f111cf1070785c793d10e64
#   C-MTEB/T2Retrieval-qrels  @ 1c83b8d1544e529875e3f6930f3a1fcf749a8e97
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/retrieval
dl() { curl -sL -f -o "data/raw/retrieval/$2" "https://huggingface.co/datasets/$1/resolve/main/$3"; }
dl C-MTEB/T2Retrieval t2_corpus.parquet data/corpus-00000-of-00001-8afe7b7a7eca49e3.parquet
dl C-MTEB/T2Retrieval t2_queries.parquet data/queries-00000-of-00001-930bf3b805a80dd9.parquet
dl C-MTEB/T2Retrieval-qrels t2_qrels_dev.parquet data/dev-00000-of-00001-92ed0416056ff7e1.parquet
sha256sum data/raw/retrieval/*
