# 池化方式对照（2026-12-15 晚）

问题：多模型对比发现 paraphrase-multilingual-MiniLM（平均池化）在审核子集的 acc_para 上明显高于 bge-small-zh（[CLS] 池化），0.617 对 0.056。两者的池化方式、训练目标和词表都不同。这里固定模型权重，只把池化方式换成另一种，看否定敏感性是否随之改变。

## 做法

- 四个模型各跑两种池化：
  - bge-small-zh、bge-base-zh：默认 [CLS]，对照平均池化（名称加 -mean）。
  - multilingual-minilm、multilingual-e5-small：默认平均池化，对照 [CLS]（名称加 -cls）。e5 两个版本都加 “query: ” 前缀。
- 平均池化与之前相同：对 attention mask 内的全部 token（含特殊符号）取平均，再 L2 归一化。[CLS] 池化取第一个 token。
- 数据、指标、bootstrap（10000 次，种子 20261215）与之前相同：自建中文模板 118 条、negationminpairs 中文审核子集 107 条、全部候选 468 条、jina 英文 test 500 条；模板上另做否定查询六个方向。
- 配对比较：同一模型、同一批样本上，“另一种池化 − 默认池化”。
- 默认池化的 14 项结果与 results/more_models/more_models_results.json 逐项一致。
- 复现：`python scripts/evaluate_pooling.py && python scripts/summarize_pooling.py`（CPU，约 2 分钟）。

文件：

- pooling_run.log：完整运行日志。
- pooling_results.json：全部指标、配对比较、两种池化向量的一致性、核对结果。
- pooling_summary.md：表格汇总。
- per_item__*.jsonl：逐条相似度，只含样本 ID 和分数。

## 主要结果（fp32）

| 数据 | 模型 | 默认池化 acc_anchor / acc_para | 另一种池化 acc_anchor / acc_para |
|---|---|---|---|
| 审核子集（107） | bge-small-zh | [CLS] 0.850 / 0.056 | 平均 0.841 / 0.019 |
| 审核子集（107） | bge-base-zh | [CLS] 0.935 / 0.252 | 平均 0.935 / 0.290 |
| 审核子集（107） | multilingual-minilm | 平均 0.869 / 0.617 | [CLS] 0.879 / 0.280 |
| 审核子集（107） | multilingual-e5-small | 平均 0.832 / 0.037 | [CLS] 0.626 / 0.009 |
| 模板（118） | bge-small-zh | [CLS] 0.729 / 0.941 | 平均 0.737 / 0.941 |
| 模板（118） | multilingual-e5-small | 平均 0.729 / 0.941 | [CLS] 0.432 / 0.915 |
| 全部候选（468） | multilingual-minilm | 平均 0.797 / 0.368 | [CLS] 0.801 / 0.177 |
| 英文 jina（500） | multilingual-minilm | 平均 0.946 / 0.616 | [CLS] 0.942 / 0.404 |

## 观察

1. 把 bge-small-zh 改成平均池化并不能改善它的否定盲区。审核子集 acc_para 从 0.056 变为 0.019（配对差 −0.037 [−0.075, −0.009]），acc_anchor 从 0.850 变为 0.841；模板 acc_anchor 从 0.729 变为 0.737。bge-base-zh 换池化的变化也小（审核子集 acc_para 0.252 变为 0.290，区间跨过 0）。bge-small-zh 的“并非”类 acc_anchor 只从 0.167 升到 0.250（12 条）。所以 bge 的否定盲区不是 [CLS] 池化造成的，单纯换池化不能当作修正方法。
2. 对 multilingual-minilm，平均池化确实与它对否定的敏感性有关。改用 [CLS] 后，审核子集 acc_para 从 0.617 降到 0.280（配对差 −0.336 [−0.430, −0.243]），全部候选从 0.368 降到 0.177，英文 jina 从 0.616 降到 0.404；acc_anchor 基本不变。但即使用 [CLS]，它在审核子集上的 acc_para（0.280）仍高于 bge-small-zh（0.056），所以池化只能解释一部分差距，其余可能来自训练目标或模型本身。
3. multilingual-minilm 的 [CLS] 向量与平均池化向量差别最大：审核子集上同一句话两种池化的余弦平均只有 0.695，其他三个模型在 0.82 到 0.91 之间。
4. multilingual-e5-small 改用 [CLS] 后明显变差：模板 acc_anchor 从 0.729 降到 0.432，低于随机水平 0.5；审核子集从 0.832 降到 0.626。它的 [CLS] 向量让各句相似度都接近 1（模板上 cos(a,n) 平均 0.991），区分度下降。
5. 这些结果仍然只针对否定三元组排序，没有测普通检索质量，也没有尝试修正方法。

## 局限

- 非默认池化的模型没有按那种池化训练过，结果说明的是“换池化会怎样”，不能说明模型训练时选哪种池化更好。
- 样本少，配对比较的 p 值没有做多重比较校正。
- 没有分离训练目标和池化方式的作用。
