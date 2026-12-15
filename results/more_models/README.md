# 多模型对比（2026-12-15）

在已发布基线（bge-small-zh-v1.5）之上，加入两个多语言小模型和一个同系列的中文模型，用同一套数据和同一指标对比。

## 做法

- 新增模型（都用 Xenova 转换的 ONNX，fp32 与 int8）：
  - BAAI/bge-base-zh-v1.5：同系列、更大的中文模型，[CLS] 池化，不加指令。
  - intfloat/multilingual-e5-small：多语言，平均池化。默认按模型卡对对称任务的要求，在每个句子前加 “query: ”；另跑一个不加前缀的版本。
  - sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2：多语言，平均池化，不加前缀。
- 数据：自建中文模板 118 条、negationminpairs 中文审核子集 107 条、negationminpairs 中文全部候选 468 条、jina 英文 test 500 条。
- 指标：与基线相同的 acc_anchor、acc_para，bootstrap 95% 区间（10000 次，种子 20261215）；另加同一批样本上的配对 bootstrap 比较。
- 同一进程重跑了基线系统和词面基线，11 项与 results/baseline_results.json 逐项一致。
- 复现：`bash scripts/download_models.sh && python scripts/evaluate_more_models.py && python scripts/summarize_more_models.py`。

文件：

- more_models_run.log：完整运行日志（约 2 分钟，CPU）。
- more_models_results.json：全部指标、基线核对、配对比较。
- more_models_summary.md：表格汇总。
- per_item__*.jsonl：逐条相似度，只含样本 ID 和分数。

## 主要结果（fp32）

| 数据 | 系统 | acc_anchor | acc_para |
|---|---|---|---|
| 自建模板（118） | bge-small-zh（基线） | 0.729 | 0.941 |
| | bge-base-zh | 0.958 | 0.975 |
| | multilingual-e5-small | 0.729 | 0.941 |
| | multilingual-e5-small（无前缀） | 0.856 | 0.941 |
| | multilingual-minilm | 0.966 | 0.966 |
| 审核子集（107） | bge-small-zh（基线） | 0.850 | 0.056 |
| | bge-base-zh | 0.935 | 0.252 |
| | multilingual-e5-small | 0.832 | 0.037 |
| | multilingual-e5-small（无前缀） | 0.822 | 0.093 |
| | multilingual-minilm | 0.869 | 0.617 |
| 全部候选（468） | bge-small-zh | 0.774 | 0.032 |
| | bge-base-zh | 0.816 | 0.132 |
| | multilingual-e5-small | 0.735 | 0.017 |
| | multilingual-minilm | 0.797 | 0.368 |
| 英文 jina（500） | bge-small-en（基线） | 0.956 | 0.362 |
| | multilingual-e5-small | 0.956 | 0.166 |
| | multilingual-minilm | 0.946 | 0.616 |

## 观察

1. 否定盲区不是小型向量模型的普遍现象，模型和训练方式的差别很大。paraphrase-multilingual-MiniLM 在审核子集上 acc_para 为 0.617，而 bge-small-zh 只有 0.056；配对差 +0.561 [+0.467, +0.654]。英文 jina 上也一样：0.616 对 bge-small-en 的 0.362。
2. 同系列换大一号也有改善。bge-base-zh 在模板上 acc_anchor 0.958（基线 0.729，配对差 +0.229 [+0.153, +0.305]）；审核子集 acc_anchor 0.935，acc_para 0.252。但审核子集 acc_para 仍远低于 0.5，说明它在“正确句和否定句只差否定词”时仍大多选错。
3. 基线里 “并非” 类 acc_anchor 只有 0.167（12 条中 2 条）。bge-base-zh 为 0.917（11/12），multilingual-minilm 为 1.000（12/12），multilingual-e5-small 为 0.500。这个弱点更像是 bge-small-zh 自身的问题，不是中文否定本身无法区分。
4. multilingual-e5-small 与基线接近或略差，且相似度整体偏高：审核子集上平均 cos(paraphrase, negative) 为 0.977。前缀的影响不稳定：模板上不加前缀 acc_anchor 从 0.729 升到 0.856，但全部候选上从 0.735 降到 0.716。
5. 否定查询方向：查询为 ¬A、正确 ¬P、干扰 A 时，bge-small-zh 0.712，bge-base-zh 0.958，multilingual-minilm 0.983。
6. int8 与 fp32 的差别都不大，结论不变。

## 局限

- 这里的“更好”只针对否定三元组排序，没有测普通检索质量。multilingual-minilm 是较早的释义匹配模型，它的普通检索质量本次没有测量，所以不能据此说它整体更好。
- 各模型的池化方式、前缀、训练目标不同，差异不能单独归因于某一个因素。
- 模板和审核子集样本少，配对比较的 p 值没有做多重比较校正。
- 仍然只有三元组排序，没有检索库上的评测；数据审核仍只有一人。
