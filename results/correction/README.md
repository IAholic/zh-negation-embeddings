# 训练无关否定修正（2026-12-16）

问题：在不训练的前提下，能否用已有三元组估计一个「否定方向」，或对否定词加权池化，减轻中文小模型的否定盲区？副作用有多大？

## 做法

- **否定方向** d：对一批 (肯定句, 否定句)，取 `normalize(mean(emb(neg) − emb(pos)))`。
  - 模板：用 (anchor, negative) 与 (paraphrase, ¬paraphrase)。
  - negationminpairs：用 (paraphrase, negative)。
- **修正**（λ 为强度）：
  - `add_neg`：句中含否定线索则 `e' = normalize(e + λ d)`。
  - `bipolar`：含线索 +λd，否则 −λd。
  - `project_out`：`e' = normalize(e − ⟨e,d⟩ d)`（对照：去掉该方向）。
- **交叉协议**：估方向与在估计集上选 λ 的集合，与主报告的评测集合分开。主报告看：
  - 模板 → 审核子集；
  - 未审核候选（361）→ 审核子集；
  - 未审核 / 审核 → 模板（看「并非」）。
- **否定词加权池化**：对与否定线索重叠的 token 提高权重后做加权平均（BGE 上这会离开默认 [CLS]）。
- **副作用**：仓库内没有普通中文检索语料。用 `cos(anchor, paraphrase)` 与批内改写检索（Recall@1 / MRR）近似。
- 模型：bge-small-zh、bge-base-zh、multilingual-e5-small（`query: ` 前缀）、multilingual-minilm。无修正基线与 `results/more_models` 逐项一致。
- 复现：`python scripts/evaluate_correction.py && python scripts/summarize_correction.py`（CPU，约 1–2 分钟）。

## 文件

- `correction_run.log`：完整运行日志。
- `correction_results.json`：方向元数据、λ 网格、交叉评测、加权池化、基线核对。
- `correction_summary.md`：表格汇总。

## 主要结果（交叉协议）

bge-small-zh，审核子集（107）：

| 协议 | 设置 | acc_anchor | acc_para | cos(a,p) | 批内 R@1 |
|---|---|---|---|---|---|
| （无修正） | baseline | 0.850 | 0.056 | 0.717 | 0.860 |
| 模板估方向 | bipolar λ=0.25 | 0.813 | 0.692 | 0.708 | 0.766 |
| 未审核估方向 | bipolar λ=1.0 | 0.794 | 0.813 | 0.636 | 0.701 |
| 未审核估方向 | project_out | 0.748 | 0.000 | 0.718 | 0.869 |

自建模板「并非」（12 条），未审核估方向 + bipolar λ=1.0：acc_anchor 0.167 → 0.917。

## 观察

1. 方向修正能明显抬高最难的 acc_para；抹掉该方向（project_out）会更差。
2. 普通相似度有代价：批内改写 R@1 与 cos(a,p) 随 λ 下降。没有外部检索库，不能直接等同于「检索 nDCG」。
3. 加权池化有帮助但幅度小于方向修正；审核子集上约 25% 的 negative 检测不到本仓库使用的否定线索。
