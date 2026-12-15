"""CPU 上的句子编码：onnxruntime + tokenizers，不依赖 torch。

各模型按各自模型卡的池化方式取句向量，再做 L2 归一化：
- BAAI/bge-*-v1.5：取 [CLS]（见模型仓库 1_Pooling/config.json）。
- intfloat/multilingual-e5-small、sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2：
  对 attention mask 内的 token 做平均池化（mean pooling）。
默认不加检索指令：这里比较的是句子和句子，不是短查询和长文档。
e5 模型卡要求输入以 "query: " 或 "passage: " 开头；对称任务（句间相似度）两边都加 "query: "。
prefix 参数用于这个设置，默认不加。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRS = {
    "bge-small-zh": ROOT / "models" / "bge-small-zh-v1.5",
    "bge-small-en": ROOT / "models" / "bge-small-en-v1.5",
    "bge-base-zh": ROOT / "models" / "bge-base-zh-v1.5",
    "multilingual-e5-small": ROOT / "models" / "multilingual-e5-small",
    "multilingual-minilm": ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2",
}
POOLING = {
    "bge-small-zh": "cls",
    "bge-small-en": "cls",
    "bge-base-zh": "cls",
    "multilingual-e5-small": "mean",
    "multilingual-minilm": "mean",
}
# (pad_id, pad_token)：BGE 用 [PAD]=0，XLM-R 系列用 <pad>=1。batch_size=1 时实际不会补齐。
PAD = {
    "bge-small-zh": (0, "[PAD]"),
    "bge-small-en": (0, "[PAD]"),
    "bge-base-zh": (0, "[PAD]"),
    "multilingual-e5-small": (1, "<pad>"),
    "multilingual-minilm": (1, "<pad>"),
}


class OnnxSentenceEncoder:
    def __init__(self, name: str, quantized: bool = False, max_length: int = 512, threads: int | None = None,
                 prefix: str = "", pooling: str | None = None):
        if name not in MODEL_DIRS:
            raise ValueError(f"unknown model {name}; choose from {list(MODEL_DIRS)}")
        mdir = MODEL_DIRS[name]
        onnx_path = mdir / "onnx" / ("model_quantized.onnx" if quantized else "model.onnx")
        if not onnx_path.exists():
            raise FileNotFoundError(f"{onnx_path} 不存在，请先运行 scripts/download_models.sh")
        self.model_name = name
        self.name = name + ("-int8" if quantized else "")
        self.prefix = prefix
        self.pooling = pooling or POOLING[name]
        self.tokenizer = Tokenizer.from_file(str(mdir / "tokenizer.json"))
        self.max_length = max_length
        self.tokenizer.enable_truncation(max_length=max_length)
        # 只 pad 到批内最长句。批的组成不同会让 padding 长度不同，可能带来极小的数值差异，
        # 所以默认 batch_size=1（无 padding），保证结果与批划分无关。
        pad_id, pad_token = PAD[name]
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or min(8, os.cpu_count() or 1)
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str], batch_size: int = 1) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [self.prefix + t for t in texts[i : i + batch_size]]
            enc = self.tokenizer.encode_batch(batch)
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feed)[0]
            if self.pooling == "cls":
                vec = hidden[:, 0, :]
            elif self.pooling == "mean":
                m = mask[:, :, None].astype(hidden.dtype)
                vec = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            else:
                raise ValueError(self.pooling)
            vec = vec / np.clip(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12, None)
            out.append(vec.astype(np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 1), dtype=np.float32)


class CachedEncoder:
    """按文本缓存向量，避免重复编码。"""

    def __init__(self, encoder):
        self.encoder = encoder
        self.name = encoder.name
        self.cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            vecs = self.encoder.encode(missing)
            for t, v in zip(missing, vecs):
                self.cache[t] = v
        return np.stack([self.cache[t] for t in texts])
