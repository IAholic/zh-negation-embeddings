# 中文文本向量模型的“否定盲区”

研究问题：常用的小型中文句子向量模型，能不能区分一个句子和它的否定形式？当查询或候选句本身带否定词时，相似度排序会不会出错？

本仓库记录一个 CPU 上可复现的诊断实验。目前完成了基线、多模型对比、池化方式对照，以及一轮训练无关的否定方向修正（含副作用对照）。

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
- 多模型对比新增：BAAI/bge-base-zh-v1.5（MIT，[CLS] 池化）、intfloat/multilingual-e5-small（MIT，平均池化）、sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2（Apache-2.0，平均池化），均为 Xenova 转换的 ONNX，fp32 与 int8。

推理只用 onnxruntime 和 tokenizers，不需要 torch。BGE 的句向量取 [CLS]，两个多语言模型按各自模型卡做平均池化，再做 L2 归一化，不加检索指令。e5 例外：模型卡要求对称任务的输入以 “query: ” 开头，默认加上，并另跑不加前缀的版本。为避免 padding 影响，编码时 batch size 为 1。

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
# 多模型对比
python scripts/evaluate_more_models.py
python scripts/summarize_more_models.py
# 池化方式对照
python scripts/evaluate_pooling.py
python scripts/summarize_pooling.py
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

## 多模型对比（2026-12-15）

以下数字来自 2026-12-15 19:47（北京时间）的一次运行，日志为 results/more_models/more_models_run.log，完整表格、配对比较和按否定类型的分解见 results/more_models/more_models_summary.md，说明见 results/more_models/README.md。同一进程重跑的基线系统和词面基线与上面的基线数字逐项一致。

| 数据 | 系统 | acc_anchor | acc_para |
|---|---|---|---|
| 自建中文模板（118） | bge-small-zh（基线） | 0.729 | 0.941 |
| 自建中文模板（118） | bge-base-zh | 0.958 | 0.975 |
| 自建中文模板（118） | multilingual-e5-small | 0.729 | 0.941 |
| 自建中文模板（118） | multilingual-minilm | 0.966 | 0.966 |
| negationminpairs 中文审核子集（107） | bge-small-zh（基线） | 0.850 | 0.056 |
| negationminpairs 中文审核子集（107） | bge-base-zh | 0.935 | 0.252 |
| negationminpairs 中文审核子集（107） | multilingual-e5-small | 0.832 | 0.037 |
| negationminpairs 中文审核子集（107） | multilingual-minilm | 0.869 | 0.617 |
| negationminpairs 中文全部候选（468） | bge-small-zh | 0.774 | 0.032 |
| negationminpairs 中文全部候选（468） | bge-base-zh | 0.816 | 0.132 |
| negationminpairs 中文全部候选（468） | multilingual-e5-small | 0.735 | 0.017 |
| negationminpairs 中文全部候选（468） | multilingual-minilm | 0.797 | 0.368 |
| jina 英文 test（500） | bge-small-en（基线） | 0.956 | 0.362 |
| jina 英文 test（500） | multilingual-e5-small | 0.956 | 0.166 |
| jina 英文 test（500） | multilingual-minilm | 0.946 | 0.616 |

观察：

1. 否定盲区的程度在模型之间差别很大。审核子集上，paraphrase-multilingual-MiniLM 的 acc_para 为 0.617，bge-small-zh 只有 0.056，配对差 +0.561 [+0.467, +0.654]。英文 jina 上也是 0.616 对 0.362。
2. 同系列更大的 bge-base-zh 也更好：模板 acc_anchor 0.958，配对差 +0.229 [+0.153, +0.305]；审核子集 acc_anchor 0.935、acc_para 0.252。但 acc_para 仍低于 0.5。
3. 基线中 “并非” 类 acc_anchor 为 0.167（12 条中 2 条）；bge-base-zh 为 0.917（11/12），multilingual-minilm 为 1.000（12/12）。这个弱点更像 bge-small-zh 自身的问题。
4. multilingual-e5-small 与基线接近或略差，相似度整体偏高。前缀影响不稳定：不加前缀时模板 acc_anchor 从 0.729 升到 0.856，全部候选上从 0.735 降到 0.716。
5. 这些比较只针对否定三元组排序，没有测普通检索质量。

## 池化方式对照（2026-12-15 晚）

固定模型权重，只把句向量的池化方式换成另一种（BGE 由 [CLS] 改为平均池化，两个多语言模型由平均池化改为 [CLS]），检查多模型对比中的差异是否来自池化。数字来自 results/pooling/pooling_run.log（CPU，约 2 分钟），完整表格见 results/pooling/pooling_summary.md，说明见 results/pooling/README.md。默认池化的结果与上一节逐项一致。

| 数据 | 模型 | 默认池化 acc_anchor / acc_para | 另一种池化 acc_anchor / acc_para |
|---|---|---|---|
| negationminpairs 中文审核子集（107） | bge-small-zh | [CLS] 0.850 / 0.056 | 平均 0.841 / 0.019 |
| negationminpairs 中文审核子集（107） | bge-base-zh | [CLS] 0.935 / 0.252 | 平均 0.935 / 0.290 |
| negationminpairs 中文审核子集（107） | multilingual-minilm | 平均 0.869 / 0.617 | [CLS] 0.879 / 0.280 |
| negationminpairs 中文审核子集（107） | multilingual-e5-small | 平均 0.832 / 0.037 | [CLS] 0.626 / 0.009 |
| 自建中文模板（118） | bge-small-zh | [CLS] 0.729 / 0.941 | 平均 0.737 / 0.941 |
| 自建中文模板（118） | multilingual-e5-small | 平均 0.729 / 0.941 | [CLS] 0.432 / 0.915 |

观察：

1. 把 bge-small-zh 改成平均池化没有改善否定盲区：审核子集 acc_para 从 0.056 变为 0.019，模板 acc_anchor 从 0.729 变为 0.737。“并非”类只从 0.167 升到 0.250（12 条）。bge 的否定盲区不是 [CLS] 池化造成的。
2. multilingual-minilm 改用 [CLS] 后，审核子集 acc_para 从 0.617 降到 0.280（配对差 −0.336 [−0.430, −0.243]），英文 jina 从 0.616 降到 0.404。平均池化与它的否定敏感性有关，但 [CLS] 下的 0.280 仍高于 bge-small-zh 的 0.056，池化只解释一部分差距。
3. multilingual-e5-small 改用 [CLS] 后变差，模板 acc_anchor 降到 0.432，低于随机水平。


## 训练无关否定修正（2026-12-16）

在不改动模型权重的前提下，从已有三元组估计否定方向 d，或对否定词做加权池化，看能否抬高否定诊断，以及普通相似度会掉多少。数字来自 results/correction/correction_run.log（CPU，约 72 秒），完整表格见 results/correction/correction_summary.md，说明见 results/correction/README.md。无修正时的基线与 results/more_models 逐项一致。

做法摘要：

- d = normalize(mean(emb(否定句) − emb(肯定句)))。
- `add_neg` / `bipolar`：按句中是否含否定线索，把向量沿 ±d 平移后再归一化；λ 在**估计集**上按 acc_para 选取。
- `project_out`：去掉沿 d 的分量（对照）。
- 交叉协议：模板→审核子集；未审核候选（361）→审核子集；以及估方向后评模板（看「并非」）。
- 副作用：仓库内**没有**普通中文检索语料，用 cos(anchor, paraphrase) 与批内改写检索（Recall@1 / MRR）近似。

bge-small-zh，negationminpairs 中文审核子集（107）：

| 协议 | 设置 | acc_anchor | acc_para | cos(a,p) | 批内 R@1 |
|---|---|---|---|---|---|
| （无修正） | baseline | 0.850 | 0.056 | 0.717 | 0.860 |
| 模板估方向 | bipolar λ=0.25 | 0.813 | 0.692 | 0.708 | 0.766 |
| 未审核估方向 | bipolar λ=1.0 | 0.794 | 0.813 | 0.636 | 0.701 |
| 未审核估方向 | project_out | 0.748 | 0.000 | 0.718 | 0.869 |

配对差（未审核估方向、bipolar λ=1.0 − baseline）：Δ acc_para +0.757 [+0.673, +0.832]；Δ acc_anchor −0.056 [−0.121, +0.009]。

自建模板「并非」（12 条）：无修正 acc_anchor 0.167；未审核估方向 + bipolar λ=1.0 后为 0.917。

观察：

1. 沿否定方向拉开（add_neg / bipolar）能大幅抬高最难的 acc_para；把该方向投影掉（project_out）会更差，说明有用的是保留并放大极性差，而不是抹掉。
2. 副作用真实存在：批内改写 R@1 从 0.860 降到约 0.70–0.77，cos(a,p) 也下降。λ 越大，否定诊断越好、普通相似度越差。
3. 否定词加权池化有帮助但弱于方向修正（审核子集上 bge-small-zh 的 acc_para 大约到 0.13）。审核子集约 25% 的 negative 检测不到本仓库使用的否定线索，会限制依赖线索的方法。
4. 同一交叉协议下，bge-base-zh、multilingual-e5-small、multilingual-minilm 的 acc_para 也会上升，同时伴随批内 R@1 下降；幅度因模型而异。

复现：

~~~bash
python scripts/evaluate_correction.py
python scripts/summarize_correction.py
~~~

## 局限

- 已加入两个多语言小模型和 bge-base-zh，但仍没有测更大的模型或更新的多语言模型。
- 自建模板是短句，题材有限，审核只有一人。
- negationminpairs 基于 XNLI 译文，部分句子翻译生硬；审核只覆盖 112 条候选。
- 中英文数据构造方式不同，不能直接用两列数字比较中英文模型的强弱。
- 这里只做三元组排序，还没有做真实检索库上的 nDCG 评测。
- 训练无关修正已做第一轮（见上），但仓库内仍无普通中文检索语料，副作用只用批内改写检索与 cos(anchor, paraphrase) 近似。
- 池化对照中，非默认池化的模型没有按那种池化训练过。方向修正依赖否定线索检测，审核子集上约 25% 的 negative 匹配不到本仓库词表。

## 下一步

- 多模型对比已完成第一轮（见上）。可以再加入更新的多语言或多尺寸中文模型，并测量各模型在普通中文检索上的质量，判断否定敏感性是否以牺牲普通检索为代价。
- 池化方式对照已完成（见上）：换池化不能修复 bge-small-zh，但 multilingual-minilm 的否定敏感性部分依赖平均池化。
- 训练无关修正已完成第一轮（见上）。可以再试：在真正的中文检索库上测修正后的 nDCG；更稳的否定线索检测；或把方向修正做成可选后处理并报告精度–副作用曲线。
- 在抽样的中文检索语料上评估否定查询（以及修正后）的检索效果。
- 比较训练目标，例如同一模型的句子相似度版本与检索版本。
- 请第二位标注者复核自建样本和 negationminpairs 子集。
