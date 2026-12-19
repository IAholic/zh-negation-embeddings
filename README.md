# 中文文本向量模型的“否定盲区”

研究问题：常用的小型中文句子向量模型，能不能区分一个句子和它的否定形式？当查询或候选句本身带否定词时，相似度排序会不会出错？

本仓库记录一个 CPU 上可复现的诊断实验。目前完成了基线、多模型对比、池化方式对照、一轮训练无关的否定方向修正（含副作用对照）、在抽样的真实中文检索语料（T2Retrieval 子集）上的普通检索、构造否定查询评测和修正副作用测量，把文档侧否定判断改为按句子的对照，以及在 MMarcoRetrieval 子集上对后两项的复核。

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
| [C-MTEB/T2Retrieval](https://huggingface.co/datasets/C-MTEB/T2Retrieval)（源自 T2Ranking）dev | 中文 | 子集：段落 4000，查询 3489；构造极性项 139 | T2Ranking 声明 Apache-2.0 | 只提交下载脚本、抽样脚本、子集 id、构造项和审核记录 |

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
# 中文检索语料上的否定查询与修正副作用
bash scripts/download_retrieval.sh
python scripts/prepare_retrieval.py
python scripts/evaluate_retrieval.py
python scripts/summarize_retrieval.py
python scripts/evaluate_retrieval_sensitivity.py
# 文档侧否定判断改为按句子
python scripts/evaluate_sentence_doc_negation.py
python scripts/summarize_sentence_doc_negation.py
# 在 MMarcoRetrieval 子集上复核
python scripts/prepare_mmarco_retrieval.py
python scripts/evaluate_mmarco_retrieval.py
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

## 中文检索语料上的否定查询与修正副作用（2026-12-17）

在 C-MTEB/T2Retrieval 的抽样子集（4000 段，30–300 字；3489 个普通查询）上测普通检索，并用规则从相关段落中的陈述句构造 139 个极性检索项（自动筛出 169 个，人工剔除 30 个）。每个极性项有肯定查询 Q+、否定查询 Q-、原段落 D+ 和把其中一句改为否定的 D-。数字来自 results/retrieval/retrieval_run.log（CPU，约 8.6 分钟，含编码），完整表格见 results/retrieval/retrieval_summary.md，说明见 results/retrieval/README.md。

普通检索（无修正）：

| 系统 | nDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|
| bge-small-zh（查询加检索指令） | 0.882 | 0.944 | 0.870 |
| bge-base-zh（查询加检索指令） | 0.934 | 0.976 | 0.925 |
| multilingual-e5-small | 0.848 | 0.926 | 0.832 |
| multilingual-minilm | 0.528 | 0.664 | 0.496 |

极性检索（139 项，pair_ok = Q+ 选对 D+ 且 Q- 选对 D-）：

| 系统 | Q+ 选对 D+ | Q- 选对 D- | pair_ok |
|---|---|---|---|
| 字符二元组 Dice | 0.993 | 0.996 | 0.993 |
| bge-small-zh | 0.245 | 0.993 | 0.237 |
| bge-base-zh | 0.209 | 0.993 | 0.201 |
| multilingual-e5-small | 0.237 | 0.964 | 0.201 |
| multilingual-minilm | 0.835 | 0.856 | 0.691 |

否定方向修正（方向来自 361 条未审核候选）：

| 模型 | 设置 | 普通 nDCG@10 | pair_ok |
|---|---|---|---|
| bge-small-zh | 无修正 | 0.882 | 0.237 |
| bge-small-zh | 查询和文档都修正，add_neg λ=0.25 | 0.868 | 0.612 |
| bge-small-zh | 查询和文档都修正，bipolar λ=0.25 | 0.687 | 0.770 |
| bge-small-zh | 只修正查询，bipolar λ=0.5 | 0.851 | 0.770 |
| bge-small-zh | 只修正查询，bipolar λ=1.0 | 0.777 | 0.914 |
| bge-base-zh | 无修正 | 0.934 | 0.201 |
| bge-base-zh | 查询和文档都修正，add_neg λ=0.25 | 0.927 | 0.496 |
| bge-base-zh | 只修正查询，bipolar λ=1.0 | 0.874 | 0.676 |
| multilingual-minilm | 无修正 | 0.528 | 0.691 |
| multilingual-minilm | 查询和文档都修正，add_neg λ=0.25 | 0.507 | 0.871 |
| multilingual-minilm | 只修正查询，add_neg λ=0.5 | 0.521 | 0.791 |

观察：

1. 在真实段落上，BGE 和 e5 的表现不对称：否定查询几乎总能选对否定段落，但肯定查询多数时候把否定改写的段落排在原段落前面。pair_ok 约 0.20–0.24，远低于字符二元组 Dice 的 0.993。
2. multilingual-minilm 的 pair_ok 为 0.691，明显高于 BGE，但普通检索 nDCG@10 只有 0.528。否定敏感性较好不等于检索质量好。
3. 原来对查询和文档都做的修正能提高极性检索，但普通检索代价很大：bge-small-zh 上 bipolar λ=0.25 时 nDCG@10 从 0.882 降到 0.687，λ≥0.5 时约 0.32。子语料中 74.7% 的段落被原线索表判为含否定线索，文档侧的修正因此影响了大多数段落。
4. 只修正查询时代价小得多：bge-small-zh 上 bipolar λ=0.5 时 pair_ok 0.770、nDCG@10 0.851。只修正查询是看到结果后补的对照。排除部分非否定用法的线索表只能略微减轻文档侧的副作用。
5. 子集小且只含短段落，绝对 nDCG 不能与完整 T2Retrieval 的公开结果比较。极性项是规则构造的，审核只有一人。

## 文档侧否定判断改为按句子（2026-12-18）

2026-12-17 的结果里，对查询和文档都做修正时普通检索下降很多，原因之一是文档侧按整段判断否定：4000 段中 2987 段（74.7%）被判为含否定线索。这一轮按 README“下一步”的建议，把文档侧的否定判断改成按句子，在同一子集和同一批 139 个极性项上比较四种文档侧判断。查询侧始终用原来的整句判断。

- passage：整段含线索则记为否定，作为对照。
- sent_frac：按含线索句子数占全段句子数的比例修正。切句后平均每段 4.53 句；1013 段没有任何句子含线索，562 段每句都含线索，2425 段介于两者之间。
- sent_match：找与查询最相似的那一句，用这一句是否含线索来判断。
- sent_pool：文档向量改为各句向量的平均，只修正含线索的句子。这会改变文档表示本身，所以和它自己的无修正基线比较。

脚本：scripts/evaluate_sentence_doc_negation.py，汇总：scripts/summarize_sentence_doc_negation.py。完整表格见 results/sentence_doc_negation/sentence_doc_summary.md。

无修正时，把文档向量换成各句向量的平均，本身就明显改变了极性检索：

| 模型 | 文档表示 | 普通 nDCG@10 | pair_ok |
|---|---|---|---|
| bge-small-zh | 整段向量 | 0.882 | 0.237 |
| bge-small-zh | 各句向量平均 | 0.812 | 0.763 |
| bge-base-zh | 整段向量 | 0.934 | 0.201 |
| bge-base-zh | 各句向量平均 | 0.863 | 0.496 |
| multilingual-minilm | 整段向量 | 0.528 | 0.691 |
| multilingual-minilm | 各句向量平均 | 0.498 | 0.964 |

修正结果（方向来自 361 条未审核候选，查询和文档都修正）：

| 模型 | 文档侧判断 | 方法与 λ | 普通 nDCG@10 | pair_ok |
|---|---|---|---|---|
| bge-small-zh | passage | add_neg λ=0.25 | 0.868 | 0.612 |
| bge-small-zh | sent_frac | add_neg λ=0.25 | 0.871 | 0.784 |
| bge-small-zh | sent_frac | add_neg λ=0.5 | 0.832 | 0.950 |
| bge-small-zh | passage | bipolar λ=0.25 | 0.687 | 0.770 |
| bge-small-zh | sent_frac | bipolar λ=0.25 | 0.799 | 1.000 |
| bge-small-zh | sent_match | add_neg λ=0.25 | 0.866 | 1.000 |
| bge-small-zh | sent_pool | add_neg λ=0.25 | 0.795 | 0.950 |
| bge-base-zh | passage | add_neg λ=0.5 | 0.881 | 0.518 |
| bge-base-zh | sent_frac | add_neg λ=0.5 | 0.893 | 0.863 |
| bge-base-zh | passage | bipolar λ=0.25 | 0.785 | 0.568 |
| bge-base-zh | sent_frac | bipolar λ=0.25 | 0.868 | 0.921 |
| multilingual-minilm | passage | add_neg λ=0.25 | 0.507 | 0.871 |
| multilingual-minilm | sent_frac | add_neg λ=0.25 | 0.517 | 0.921 |

只修正文档时（bge-small-zh，方向同上）：

| 文档侧判断 | 方法与 λ | 普通 nDCG@10 | pair_ok |
|---|---|---|---|
| passage | bipolar λ=0.25 | 0.868 | 0.504 |
| sent_frac | add_neg λ=0.25 | 0.874 | 0.547 |
| sent_match | bipolar λ=0.25 | 0.870 | 0.878 |
| sent_match | bipolar λ=0.5 | 0.844 | 0.849 |

观察：

1. 按句子比例判断比按整段判断更好：在相近或更高的普通检索质量下，极性检索更高。bge-small-zh 上查询和文档都用 add_neg λ=0.25 修正时，pair_ok 从整段判断的 0.612 升到 0.784，nDCG@10 从 0.868 变为 0.871。bge-base-zh 和 multilingual-minilm 上也是同一方向。
2. 只修正文档、并用与查询最相似的那一句来判断时，bge-small-zh 上 bipolar λ=0.25 的 pair_ok 为 0.878，nDCG@10 为 0.870，比 2026-12-17 只修正查询的 bipolar λ=0.5（pair_ok 0.770，nDCG@10 0.851）两项都高。
3. sent_match 的高分要谨慎看。极性项的查询本来就是段落中的一句话，所以匹配几乎总能找到对应的那一句：bge-small-zh 上，D+ 被匹配到的句子含否定线索的比例为 0，D- 为 1。换成不是从段落里取出的真实查询时，这个优势可能变小。
4. 把文档向量换成各句向量的平均，不做任何修正，bge-small-zh 的 pair_ok 就从 0.237 升到 0.763，但 nDCG@10 从 0.882 降到 0.812。这说明 BGE 在整段向量里对句级否定不敏感，一部分问题出在整段表示上，而不只在修正方法上。
5. 这些设置都是在同一批数据上看结果后比较的，没有预先指定，也没有在别的数据集上复核。

## 在 MMarcoRetrieval 上复核（2026-12-19）

把 2026-12-17 的检索评测和 2026-12-18 的按句子判断，换到 C-MTEB/MMarcoRetrieval 的 dev 子集上再做一遍。抽样种子 20261219。子语料为 32000 段，普通查询 2193 个。自动构造极性项 91 个，人工剔除 23 个，保留 68 个。子语料从 4000 段改为 32000 段，是在运行任何模型之前决定的：MMarco 的 dev 标注稀疏，按 4000 段抽样时极性项太少。长度过滤和极性项构造规则没有放宽。脚本：scripts/prepare_mmarco_retrieval.py、scripts/evaluate_mmarco_retrieval.py。完整表格见 results/mmarco_retrieval/mmarco_summary.md。检索部分 2083.4 秒，句子部分 10442.2 秒，句子部分在 2026-12-19 23:50 写完。

子语料中 13872 段（43.4%）被原线索表判为含否定线索，低于 T2 子集的 74.7%。

普通检索与极性检索（无修正，68 个极性项）：

| 系统 | 普通 nDCG@10 | Q+ 选对 D+ | Q- 选对 D- | pair_ok |
|---|---|---|---|---|
| 字符二元组 Dice | — | 1.000 | 1.000 | 1.000 |
| bge-small-zh | 0.719 | 0.456 | 1.000 | 0.456 |
| bge-small-zh（查询不加检索指令） | 0.727 | 0.544 | 1.000 | 0.544 |
| bge-base-zh | 0.855 | 0.632 | 0.956 | 0.588 |
| multilingual-minilm | 0.569 | 0.912 | 0.971 | 0.882 |

整段判断下的否定方向修正（方向来自 361 条未审核候选）：

| 模型 | 设置 | 普通 nDCG@10 | pair_ok |
|---|---|---|---|
| bge-small-zh | 无修正 | 0.719 | 0.456 |
| bge-small-zh | 查询和文档都修正，add_neg λ=0.25 | 0.704 | 0.926 |
| bge-small-zh | 查询和文档都修正，bipolar λ=0.25 | 0.582 | 0.971 |
| bge-small-zh | 只修正查询，bipolar λ=0.5 | 0.680 | 0.971 |
| bge-base-zh | 无修正 | 0.855 | 0.588 |
| bge-base-zh | 查询和文档都修正，add_neg λ=0.25 | 0.850 | 0.897 |
| bge-base-zh | 只修正查询，bipolar λ=0.5 | 0.835 | 0.926 |
| multilingual-minilm | 无修正 | 0.569 | 0.882 |
| multilingual-minilm | 查询和文档都修正，add_neg λ=0.25 | 0.554 | 1.000 |

无修正时，把文档向量换成各句向量的平均：

| 模型 | 文档表示 | 普通 nDCG@10 | pair_ok |
|---|---|---|---|
| bge-small-zh | 整段向量 | 0.719 | 0.456 |
| bge-small-zh | 各句向量平均 | 0.622 | 0.926 |
| bge-base-zh | 整段向量 | 0.855 | 0.588 |
| bge-base-zh | 各句向量平均 | 0.719 | 0.985 |
| multilingual-minilm | 整段向量 | 0.569 | 0.882 |
| multilingual-minilm | 各句向量平均 | 0.468 | 0.971 |

按句子判断（方向同上，查询和文档都修正）：

| 模型 | 文档侧判断 | 方法与 λ | 普通 nDCG@10 | pair_ok |
|---|---|---|---|---|
| bge-small-zh | passage | add_neg λ=0.25 | 0.704 | 0.926 |
| bge-small-zh | sent_frac | add_neg λ=0.25 | 0.713 | 0.809 |
| bge-small-zh | passage | bipolar λ=0.25 | 0.582 | 0.971 |
| bge-small-zh | sent_frac | bipolar λ=0.25 | 0.680 | 0.971 |
| bge-small-zh | sent_match | add_neg λ=0.25 | 0.712 | 1.000 |
| bge-base-zh | passage | add_neg λ=0.25 | 0.850 | 0.897 |
| bge-base-zh | sent_frac | add_neg λ=0.25 | 0.852 | 0.838 |
| bge-base-zh | passage | bipolar λ=0.25 | 0.742 | 0.971 |
| bge-base-zh | sent_frac | bipolar λ=0.25 | 0.824 | 0.971 |

只修正文档时（bge-small-zh）：

| 文档侧判断 | 方法与 λ | 普通 nDCG@10 | pair_ok |
|---|---|---|---|
| passage | bipolar λ=0.25 | 0.709 | 0.809 |
| sent_match | bipolar λ=0.25 | 0.714 | 0.926 |

观察：

1. 无修正时，BGE 仍然不对称，但没有 T2 那么严重。bge-small-zh 的 pair_ok 为 0.456（T2 为 0.237），bge-base-zh 为 0.588（T2 为 0.201）。否定查询几乎总能选对否定段落，肯定查询选对原段落的比例分别是 0.456 和 0.632。
2. 查询和文档都做 bipolar 修正，仍然明显损伤普通检索。bge-small-zh 上 bipolar λ=0.25 时，pair_ok 从 0.456 升到 0.971，nDCG@10 从 0.719 降到 0.582。只修正查询、bipolar λ=0.5 时 pair_ok 同为 0.971，nDCG@10 为 0.680。
3. T2 上“按句子比例判断优于按整段判断”的结论，没有在 MMarco 上全面重复。bge-small-zh 上查询和文档都用 add_neg λ=0.25 时，sent_frac 的 pair_ok 为 0.809，低于整段判断的 0.926。bge-base-zh 上同一设置也是 sent_frac 更低（0.838 对 0.897）。换成 bipolar λ=0.25 时，两者 pair_ok 相同，但 sent_frac 的普通检索损失更小。
4. 只修正文档并按与查询最相似的句子判断，在 MMarco 上仍然较好：bge-small-zh 上 bipolar λ=0.25 的 pair_ok 为 0.926，nDCG@10 为 0.714。极性查询仍是段落中的原句，bge-small-zh 上 D+ 被匹配到的句子含否定线索的比例为 0，D- 为 0.985，这个优势仍可能依赖构造方式。
5. 极性项只有 68 个，pair_ok 的 95% 区间较宽，例如 bge-small-zh 无修正为 [0.338, 0.574]。设置是看到结果后比较的。MMarco 是机器翻译语料。

## 局限

- 已加入两个多语言小模型和 bge-base-zh，但仍没有测更大的模型或更新的多语言模型。
- 自建模板是短句，题材有限，审核只有一人。
- negationminpairs 基于 XNLI 译文，部分句子翻译生硬；审核只覆盖 112 条候选。
- 中英文数据构造方式不同，不能直接用两列数字比较中英文模型的强弱。
- 检索评测（2026-12-17）只在一个数据集的 4000 段短段落子集上做，qrels 只保留子集内的段落；极性项由规则构造，查询是段落中的一句话。
- 训练无关修正的副作用已在该检索子集上用 nDCG@10 测量（见上），但只覆盖一个数据集。
- 按句子判断否定（2026-12-18）原先只在 T2 子集上做。2026-12-19 在 MMarcoRetrieval 子集上复核后，按句子比例判断并不全面优于按整段判断。sent_match 仍依赖极性查询是段落中的原句这一构造方式。
- 池化对照中，非默认池化的模型没有按那种池化训练过。方向修正依赖否定线索检测，审核子集上约 25% 的 negative 匹配不到本仓库词表。

## 下一步

- 多模型对比已完成第一轮（见上）。可以再加入更新的多语言或多尺寸中文模型，并测量各模型在普通中文检索上的质量，判断否定敏感性是否以牺牲普通检索为代价。
- 池化方式对照已完成（见上）：换池化不能修复 bge-small-zh，但 multilingual-minilm 的否定敏感性部分依赖平均池化。
- 训练无关修正已完成第一轮（见上）。可以再试：在真正的中文检索库上测修正后的 nDCG；更稳的否定线索检测；或把方向修正做成可选后处理并报告精度–副作用曲线。
- 检索语料评测已完成第一轮（见上）。MMarcoRetrieval 子集上的复核已完成（见上）。还可以在 DuRetrieval 或完整语料上再复核；用真实的否定查询而不是规则构造的极性查询；把“只修正查询”作为预先指定的设置重新验证；~~改进文档侧的否定判断，例如按句子而不是按整段判断是否定。~~ 已完成第一轮（见上）：在 T2 子集上，按句子比例判断优于按整段判断；只修正文档并按与查询最相似的句子判断时，bge-small-zh 上 pair_ok 0.878、nDCG@10 0.870。2026-12-19 的 MMarco 复核里，按句子比例判断没有全面优于按整段判断。
- 比较训练目标，例如同一模型的句子相似度版本与检索版本。
- 请第二位标注者复核自建样本和 negationminpairs 子集。
