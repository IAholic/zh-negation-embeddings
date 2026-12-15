"""CPU 上的句子编码：onnxruntime + tokenizers，不依赖 torch。

BAAI/bge-*-v1.5 的句向量取 [CLS] 位置的输出（见模型仓库 1_Pooling/config.json），再做 L2 归一化。
默认不加检索指令：这里比较的是句子和句子，不是短查询和长文档。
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
}


class OnnxSentenceEncoder:
    def __init__(self, name: str, quantized: bool = False, max_length: int = 512, threads: int | None = None):
        if name not in MODEL_DIRS:
            raise ValueError(f"unknown model {name}; choose from {list(MODEL_DIRS)}")
        mdir = MODEL_DIRS[name]
        onnx_path = mdir / "onnx" / ("model_quantized.onnx" if quantized else "model.onnx")
        if not onnx_path.exists():
            raise FileNotFoundError(f"{onnx_path} 不存在，请先运行 scripts/download_models.sh")
        self.name = name + ("-int8" if quantized else "")
        self.tokenizer = Tokenizer.from_file(str(mdir / "tokenizer.json"))
        self.max_length = max_length
        self.tokenizer.enable_truncation(max_length=max_length)
        # 只 pad 到批内最长句。批的组成不同会让 padding 长度不同，可能带来极小的数值差异，
        # 所以默认 batch_size=1（无 padding），保证结果与批划分无关。
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or min(8, os.cpu_count() or 1)
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str], batch_size: int = 1) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer.encode_batch(batch)
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feed)[0]
            cls = hidden[:, 0, :]
            cls = cls / np.clip(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12, None)
            out.append(cls.astype(np.float32))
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
