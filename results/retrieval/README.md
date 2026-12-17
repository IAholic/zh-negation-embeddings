# 中文检索语料上的否定查询与修正副作用（2026-12-17）

## 问题

前几天的实验只在三元组上做排序，2026-12-16 的副作用也只能用 cos(anchor, paraphrase) 和批内改写检索近似。今天要回答：

1. 在抽样的真实中文检索语料上，小型中文向量模型的普通检索质量如何？
2. 当查询本身带否定、并且候选段落只差一个否定时，模型能否把符合查询极性的段落排在前面？
3. 2026-12-16 的训练无关否定方向修正，对这种极性检索有没有帮助？对普通检索 nDCG@10 的副作用有多大？

## 数据

- 来源：Hugging Face 上的 [C-MTEB/T2Retrieval](https://huggingface.co/datasets/C-MTEB/T2Retrieval)（corpus、queries）和 [C-MTEB/T2Retrieval-qrels](https://huggingface.co/datasets/C-MTEB/T2Retrieval-qrels)（dev 标注）。它源自 [THUIR/T2Ranking](https://github.com/THUIR/T2Ranking)（搜狗搜索日志中的问题式查询和真实网页段落），T2Ranking 声明 Apache-2.0。下载时的仓库版本：T2Retrieval `8731a845`，T2Retrieval-qrels `1c83b8d1`。原始文件在 data/raw/retrieval/，不提交。
- 也下载了 C-MTEB/MMarcoRetrieval 作备选，但没有用于本轮评测：它是机器翻译文本，约 4.7% 的段落有乱码，而且几乎每个查询只有 1 个相关段落。
- 抽样（种子 20261217，scripts/prepare_retrieval.py）：
  - 段落先去掉 HTML 标签。只保留清洗后 30–300 字的段落作为候选池（41528 段），原因是 CPU 编码时间，以及否定改写只改一句，段落太长会稀释改动。
  - 从候选池均匀随机抽 4000 段作为子语料。
  - 普通查询：dev 查询中至少有一段相关段落在子语料内的查询，共 3489 个；qrels 只保留子语料内的段落。
- 提交的派生文件在 data/derived/retrieval/：子语料 id、子集查询与 qrels、构造的极性项、人工审核记录。

## 否定检索项的构造

构造方式类似 NevIR：每个极性项有一对只差否定的查询和一对只差一句否定的段落。

1. 对每个子集查询，在它位于子语料内的相关段落中找陈述句 S+：长度 8–45 字；不含否定字；不含条件、疑问、引导语；不含字母数字；恰好含一个可替换词（可以→不可以、能够→不能够、需要→不需要、应该→不应该、适合→不适合、属于→不属于、包括→不包括）；查询的内容字在 S+ 中的覆盖率 ≥ 0.5。每个查询保留覆盖率最高的一句。
2. S- 是把该词换成否定形式。D+ 是原段落，D- 是把段落中的 S+ 换成 S- 后的段落。
3. 极性查询 Q+ = S+，Q- = S-。Q+ 应把 D+ 排在 D- 前面，Q- 应把 D- 排在 D+ 前面。

自动筛选得到 169 项。执行者逐条看了全部 169 项（只有一位检查者），剔除 30 项，保留 139 项。剔除原因包括：否定后不通顺（如“我们可以借鉴一下”→“我们不可以借鉴一下”、“可以看到”→“不可以看到”）；被替换的词在定语中，否定后指向另一类对象（如“需要作废的发票”→“不需要作废的发票”）；原句是疑问句、本身不通顺或有乱码。记录在 data/derived/retrieval/t2_negation_items_review.tsv。

指标：
- pos_q_ok：cos(Q+, D+) > cos(Q+, D-) 的比例。
- neg_q_ok：cos(Q-, D-) > cos(Q-, D+) 的比例。
- pair_ok：两者都成立的比例（NevIR 的配对准确率），平局记 0.5。
- rr_pos / rr_neg：把全部 D- 加入子语料后，Q+ 检索 D+、Q- 检索 D- 的平均倒数排名。

## 模型与设置

- bge-small-zh-v1.5、bge-base-zh-v1.5：查询前加模型卡给出的检索指令“为这个句子生成表示以用于检索相关文章：”，段落不加。另跑 bge-small-zh 查询不加指令的版本。
- multilingual-e5-small：查询加 “query: ”，段落加 “passage: ”。
- paraphrase-multilingual-MiniLM-L12-v2：不加前缀。
- 编码按长度排序后 batch 32。与 batch 1 相比，向量差异在 1e-6 量级。

## 修正

- 否定方向 d 与 2026-12-16 相同：只用仓库已有的否定数据估计，不用检索数据。两个来源：未审核 negationminpairs 候选 361 条，自建模板 236 对。查询侧的方向用查询前缀编码，文档侧用文档前缀编码；BGE 文档侧估出的方向与 2026-12-16 的对齐度一致（0.267、0.718）。
- 方法：add_neg、bipolar、project_out，λ ∈ {0.25, 0.5, 1, 1.5, 2, 3}。
- 作用范围：both（查询和文档都修正，原方法）、query_only（只修正查询）、doc_only（只修正文档）。后两种是事后补充。
- 线索：orig（2026-12-16 的线索表）、strict（排除“不过、不同、特别、区别、是否、非常、是不是”等非否定用法，事后补充）。
- 普通检索的副作用用同一子语料上的 nDCG@10 衡量。

## 主要结果

普通检索（4000 段，3489 查询）：

| 系统 | nDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|
| bge-small-zh（加指令） | 0.882 | 0.944 | 0.870 |
| bge-small-zh（不加指令） | 0.885 | 0.946 | 0.872 |
| bge-base-zh（加指令） | 0.934 | 0.976 | 0.925 |
| multilingual-e5-small | 0.848 | 0.926 | 0.832 |
| multilingual-minilm | 0.528 | 0.664 | 0.496 |

极性检索（139 项）：

| 系统 | pos_q_ok | neg_q_ok | pair_ok |
|---|---|---|---|
| 字符二元组 Dice | 0.993 | 0.996 | 0.993 |
| 字符 Jaccard | 0.712 | 0.712 | 0.712 |
| bge-small-zh | 0.245 | 0.993 | 0.237 |
| bge-base-zh | 0.209 | 0.993 | 0.201 |
| multilingual-e5-small | 0.237 | 0.964 | 0.201 |
| multilingual-minilm | 0.835 | 0.856 | 0.691 |

修正（方向来自 361 条未审核候选）：

| 模型 | 设置 | 普通 nDCG@10 | pair_ok |
|---|---|---|---|
| bge-small-zh | 无修正 | 0.882 | 0.237 |
| bge-small-zh | both，add_neg λ=0.25 | 0.868 | 0.612 |
| bge-small-zh | both，bipolar λ=0.25 | 0.687 | 0.770 |
| bge-small-zh | query_only，bipolar λ=0.5 | 0.851 | 0.770 |
| bge-small-zh | query_only，bipolar λ=1.0 | 0.777 | 0.914 |
| bge-base-zh | 无修正 | 0.934 | 0.201 |
| bge-base-zh | both，add_neg λ=0.25 | 0.927 | 0.496 |
| bge-base-zh | query_only，bipolar λ=1.0 | 0.874 | 0.676 |
| multilingual-minilm | 无修正 | 0.528 | 0.691 |
| multilingual-minilm | both，add_neg λ=0.25 | 0.507 | 0.871 |
| multilingual-minilm | query_only，add_neg λ=0.5 | 0.521 | 0.791 |

完整 λ 网格见 retrieval_summary.md。

## 观察

1. 在真实段落上，BGE 系列和 e5 的否定盲区比三元组更明显，而且方向不对称：否定查询 Q- 几乎总能把否定段落 D- 排在前面（0.96–0.99），但肯定查询 Q+ 多数时候把否定段落 D- 排在原段落 D+ 前面（pos_q_ok 只有 0.21–0.25）。结果是 pair_ok 约 0.20–0.24，远低于字符二元组 Dice 的 0.993。
2. 同样在否定三元组上表现较好的 multilingual-minilm，在极性检索上 pair_ok 为 0.691，也低于 Dice，但明显高于 BGE。它的普通检索 nDCG@10 只有 0.528，说明否定敏感性较好并不意味着检索质量好。
3. 原方法（both）能提高极性检索，但对普通检索的代价很大。bge-small-zh 上 bipolar λ=0.25 把 pair_ok 从 0.237 提高到 0.770，nDCG@10 却从 0.882 降到 0.687；λ≥0.5 时 nDCG@10 约 0.32。原因之一是线索检测：子语料中 74.7% 的段落被判为含否定线索（139 个 D+ 中有 101 个），bipolar 会按线索把段落分成两组沿 ±d 推开，普通查询大多不含线索，于是优先匹配不含线索的段落。
4. 只修正查询（query_only）的代价小得多。bge-small-zh 上 bipolar λ=0.5：pair_ok 0.770，nDCG@10 0.851；λ=1.0：pair_ok 0.914，nDCG@10 0.777。query_only 的 add_neg 对 pair_ok 没有作用，因为 Q+ 不含线索，不会被移动。
5. 换成较严格的线索后，段落被判为含线索的比例从 74.7% 降到 66.1%，both 的副作用只略有减轻（bge-small-zh bipolar λ=0.5：nDCG@10 0.318 → 0.371）。段落较长，本身就经常含有真正的否定词，所以只靠改线索表解决不了文档侧的问题。
6. project_out 让极性检索更差（bge-small-zh pair_ok 0.237 → 0.151），与 2026-12-16 的结论一致。

## 局限

- 子语料只有 4000 段，而且只含 30–300 字的短段落；qrels 只保留子语料内的段落。绝对 nDCG 不能与完整 T2Retrieval 的公开结果比较，只能在本子集内比较各设置。
- 极性项是规则构造的，查询就是段落中的一句话，和真实用户查询不同；D+ 与 Q+ 有整句重合，这对所有系统都一样。
- 审核只有一人，剔除标准是执行者自己定的。包含被剔除项时结论不变：bge-small-zh 在全部 169 项上 pair_ok 为 0.225。
- 只测了一个检索数据集。query_only、doc_only 和 strict 线索是看到结果后补的对照，不是预先指定的设置。
- 普通查询中含否定线索的切片（438 个，较明确否定词 90 个）里有很多误报（如“区别”“不好”），而且相关性标注不区分极性，所以这个切片只能作描述。

## 文件

- retrieval_run.log：主运行日志。
- retrieval_results.json：全部指标、λ 网格、配对差。
- retrieval_summary.md：表格汇总。
- per_query_baseline.json：无修正时每个普通查询的指标。
- polarity_sensitivity_unreviewed.json、polarity_sensitivity_run.log：包含被剔除项时的极性结果。

## 复现

~~~bash
bash scripts/download_retrieval.sh
python scripts/prepare_retrieval.py
python scripts/evaluate_retrieval.py
python scripts/summarize_retrieval.py
python scripts/evaluate_retrieval_sensitivity.py
~~~
