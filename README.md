# 中文文本向量模型的“否定盲区”

研究问题：常用的小型中文句子向量模型，能不能区分一个句子和它的否定形式？当查询或候选句本身带否定词时，相似度排序会不会出错？

本仓库记录一个 CPU 上可复现的诊断实验。目前完成的是第一周的基线部分，还没有尝试修正方法。

## 背景与已有研究

“否定盲区”（negation blindness）指向量模型把 “X” 和 “not X” 编码得过于接近。这个问题在英文和多语言文本向量上已经有研究，不是本研究发现的：

- [Semantic Adapter for Universal Text Embeddings: Diagnosing and Mitigating Negation Blindness to Enhance Universality](https://arxiv.org/abs/2504.00584)（2025）
- [Learning Robust Negation Text Representations](https://arxiv.org/abs/2507.12782)（2025）
- [NevIR: Negation in Neural Information Retrieval](https://arxiv.org/abs/2305.07614)（EACL 2024）
- [A Multilingual Benchmark for Probing Negation-Awareness with Minimal Pairs](https://aclanthology.org/2021.conll-1.19/)（CoNLL 2021，含 XNLI 中文最小对）

可以做的空白在中文和小型模型上。2026-12-15 的检索结果：

- GitHub 仓库搜索 “negation embeddings chinese” 为 0 个；“chinese negation retrieval” 为 1 个，是中文文搜图检索。
- arXiv 摘要同时含 negation、Chinese、embedding 的为 1 篇（2018 年的否定范围检测）；同时含 negation、Chinese、retrieval 的为 0 篇。

这些计数来自关键词匹配，只能说明相对多少。

## 方法

模型：

- BAAI/bge-small-zh-v1.5（MIT），使用 Xenova 转换的 ONNX，fp32 与 int8 动态量化两个版本。
- BAAI/bge-small-en-v1.5（MIT），同样的 ONNX 版本，用作英文对照。

推理只用 onnxruntime 和 tokenizers，不需要 torch。句向量取 [CLS]，再做 L2 归一化，不加检索指令。为避免 padding 影响，编码时 batch size 为 1。

每条样本是三元组 (anchor, paraphrase, negative)：

- paraphrase 与 anchor 同义，或被 anchor 蕴含；
- negative 与 anchor 矛盾，并且与其中一个候选句主要差在否定。

两个准确率，平局记 0.5，随机水平 0.5：

- acc_anchor：cos(anchor, paraphrase) > cos(anchor, negative)。
- acc_para：cos(paraphrase, anchor) > cos(paraphrase, negative)。当 negative 与 paraphrase 只差一个否定词时，这一项更难。

词面基线：字符集合 Jaccard、字符二元组 Dice，用来判断向量模型是否只是在做字面匹配。

置信区间：按样本 bootstrap 10000 次的 95% 百分位区间，种子 20261215。

## 数据

| 数据 | 语言 | 条数 | 许可证 | 仓库中的内容 |
|---|---|---|---|---|
| 自建模板三元组 data/templates/zh_negation_templates.tsv | 中文 | 118 | 本仓库自写 | 全部提交，附逐条审核记录 |
| 自建改写句的否定形式 data/templates/zh_negation_templates_negated_paraphrase.txt | 中文 | 118 | 本仓库自写 | 全部提交 |
| [negationminpairs](https://github.com/mahartmann/negationminpairs) 的 XNLI 中文最小对 | 中文 | 候选 468，审核保留 107 | 仓库未声明许可证；底层 XNLI 标为 NOASSERTION | 只提交下载脚本、构造脚本、审核决定（pair_id）和分数 |
| [jinaai/negation-dataset](https://huggingface.co/datasets/jinaai/negation-dataset) test | 英文 | 500 | Apache-2.0 | 只提交下载脚本和分数 |

自建模板覆盖 7 类否定：不（23）、没/没有（20）、不是（18）、无（15）、未（15）、情态否定（15）、并非（12）。最初写了 127 条，逐条检查后删去 9 条：1 条用反义词而不是否定标记，8 条是祈使句、疑问句、反问句、锚句本身为否定或含两个否定。审核记录在 data/templates/zh_negation_templates_review.tsv。改写句的否定形式也逐条检查过，修正了 2 处。这些检查由本项目执行者完成，没有第二位标注者。

negationminpairs 的处理：

1. 只保留一句被改动、且两个版本标签分别为 contradiction 和 entailment 的最小对，得到 468 条候选。
2. 锚句取未改动的那一句；正确候选取标签为 entailment 的版本；否定候选取标签为 contradiction 的版本。
3. 人工检查了其中 112 条，保留 107 条，剔除 5 条（锚句与候选句关系不清，或身份不一致）。审核决定在 data/derived/negminpairs_zh_review.tsv。

原始公开数据放在 data/raw/，已被 .gitignore 排除，不提交。

## 复现

~~~bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_models.sh
bash scripts/download_data.sh
python scripts/prepare_negminpairs.py
python scripts/evaluate.py
python scripts/summarize_results.py
~~~

## 目前结果

以下数字来自 2026-12-15 15:51（北京时间）的一次运行，日志为 results/baseline_run.log，完整表格见 results/baseline_summary.md。

| 数据 | 系统 | acc_anchor | acc_para |
|---|---|---|---|
| 自建中文模板（118） | bge-small-zh | 0.729 [0.644, 0.805] | 0.941 [0.898, 0.975] |
| 自建中文模板（118） | 字符 Jaccard | 0.169 | 0.877 |
| negationminpairs 中文审核子集（107） | bge-small-zh | 0.850 [0.776, 0.916] | 0.056 [0.019, 0.103] |
| negationminpairs 中文审核子集（107） | 字符 Jaccard | 0.724 | 0.000 |
| jina 英文 test（500） | bge-small-en | 0.956 [0.938, 0.972] | 0.362 [0.320, 0.404] |
| jina 英文 test（500） | 字符 Jaccard | 0.503 | 0.113 |

int8 版本与 fp32 接近：模板 acc_anchor 0.720，审核子集 0.841，英文 0.954。

观察：

1. 结果依赖干扰句和谁字面更接近。自建模板里，否定句 ¬A 是锚句 A 加一个否定词，和 A 字面很接近。以 A 为查询时，bge-small-zh 的 acc_anchor 为 0.729，明显高于词面基线的 0.169，但仍有约 27% 的样本把否定句排在同义改写前面。
2. 按否定类型看，模板上的 acc_anchor 差别很大：“没/没有” 0.950，“并非” 0.167（12 条中只有 2 条正确），“不是” 0.611。样本少，只能看作初步现象。
3. 当正确句和否定句彼此只差否定词时，模型几乎总是认为两者最相似。审核子集上 acc_para 只有 0.056，平均 cos(paraphrase, negative) 为 0.883，高于 cos(anchor, paraphrase) 的 0.717。英文对照也有同样方向的下降：acc_anchor 0.956，acc_para 0.362。
4. 自建模板中，查询为否定句 ¬A、正确候选为 ¬P、干扰为肯定句 A 时，准确率为 0.712，和肯定查询的 0.729 接近。查询为否定句、干扰为 P 时为 0.941。也就是说，否定查询本身不一定更差，关键仍是干扰句与查询的字面重合。
5. 未审核的 468 条候选上，acc_anchor 为 0.774，acc_para 为 0.032，方向与审核子集一致。

## 局限

- 只测了 bge-small 的中文和英文版本，没有测多语言或其他大小的模型。
- 自建模板是短句，题材有限，审核只有一人。
- negationminpairs 基于 XNLI 译文，部分句子翻译生硬；审核只覆盖 112 条候选。
- 中英文数据构造方式不同，不能直接用两列数字比较中英文模型的强弱。
- 这里只做三元组排序，还没有做真实检索库上的 nDCG 评测。
- 还没有尝试修正方法，也没有测量修正对普通检索的副作用。

## 下一步

- 加入多语言小模型，以及更多中文向量模型。
- 在抽样的中文检索语料上评估否定查询的检索效果。
- 尝试不训练的修正，例如否定词位置加权、否定方向投影，并检查对普通检索的影响。
- 请第二位标注者复核自建样本和 negationminpairs 子集。
