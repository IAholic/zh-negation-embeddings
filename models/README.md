# 模型说明

本目录不提交模型文件。运行 scripts/download_models.sh 后会出现：

- bge-small-zh-v1.5/：来自 Xenova/bge-small-zh-v1.5，原始模型 BAAI/bge-small-zh-v1.5（MIT），[CLS] 池化
- bge-small-en-v1.5/：来自 Xenova/bge-small-en-v1.5，原始模型 BAAI/bge-small-en-v1.5（MIT），[CLS] 池化
- bge-base-zh-v1.5/：来自 Xenova/bge-base-zh-v1.5，原始模型 BAAI/bge-base-zh-v1.5（MIT），[CLS] 池化
- multilingual-e5-small/：来自 Xenova/multilingual-e5-small，原始模型 intfloat/multilingual-e5-small（MIT），平均池化
- paraphrase-multilingual-MiniLM-L12-v2/：来自 Xenova/paraphrase-multilingual-MiniLM-L12-v2，原始模型 sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2（Apache-2.0），平均池化

2026-12-15 下载时的 SHA256：

- bge-small-zh-v1.5/onnx/model.onnx：69a0b846f4f116b5e6aabf9546ea6754d02264f3211a13a1bd69b31b8040749a
- bge-small-zh-v1.5/onnx/model_quantized.onnx：15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc
- bge-small-en-v1.5/onnx/model.onnx：828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35
- bge-small-en-v1.5/onnx/model_quantized.onnx：6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4
- bge-base-zh-v1.5/onnx/model.onnx：5e5619f7cca7380b824d329c157dba10bee7cc00d0c139e82fdb7906051b8e4f
- bge-base-zh-v1.5/onnx/model_quantized.onnx：b665f3bba56c3119bc76ba131ebcc544d720a7408cb11581bdf354aaa0198d43
- multilingual-e5-small/onnx/model.onnx：4aa845c27760e06e9a686b9d8b5d440eae4b6612cd09e5b522b716d3941f77ff
- multilingual-e5-small/onnx/model_quantized.onnx：f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193
- paraphrase-multilingual-MiniLM-L12-v2/onnx/model.onnx：185ae63f47e17a7e8d30d0e6a3cde6a6e4b79bc5b81666ecffc279a6856ca113
- paraphrase-multilingual-MiniLM-L12-v2/onnx/model_quantized.onnx：66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc
