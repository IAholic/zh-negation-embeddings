# MMarcoRetrieval 复核：否定查询、修正副作用与按句子判断文档否定

由 results/mmarco_retrieval/mmarco_results.json 和 mmarco_sentence_doc_results.json 整理。运行日期 2026-12-19，句子部分于 23:50 写完。

数据：C-MTEB/MMarcoRetrieval (dev qrels) 抽样子集。抽样种子 20261219。段落 32000，普通查询 2193。自动构造极性项 91，人工剔除 23，保留 68。
子语料由 4000 段改为 32000 段，是在运行模型之前决定的：MMarco 的 dev 标注稀疏，按 4000 段抽样时极性项太少。长度过滤和极性项构造规则与 T2Retrieval 相同。
bootstrap 种子 20261217，重采样 10000 次。检索部分 2083.4 秒，句子部分 10442.2 秒。

否定线索：普通查询含线索 98，严格否定 10；段落含线索 13872/32000（43.4%）。极性项线索标记：Qp 0，Qn 68，Dp 25，Dn 68。
严格检测：查询 49，段落 10732；极性项 Qp 0，Qn 68，Dp 20，Dn 68。

## 1. 无修正基线

| 系统 | 普通 nDCG@10 | Recall@10 | MRR@10 | Q+ 选对 D+ | Q- 选对 D- | pair_ok |
|---|---|---|---|---|---|---|
| 字符 Jaccard | — | — | — | 0.875 | 0.875 | 0.875 [0.824, 0.926] |
| 字符二元组 Dice | — | — | — | 1.000 | 1.000 | 1.000 [1.000, 1.000] |
| bge-small-zh | 0.719 [0.702, 0.736] | 0.820 | 0.689 | 0.456 | 1.000 | 0.456 [0.338, 0.574] |
| bge-small-zh-noinstr | 0.727 [0.710, 0.743] | 0.827 | 0.697 | 0.544 | 1.000 | 0.544 [0.426, 0.662] |
| bge-base-zh | 0.855 [0.843, 0.867] | 0.930 | 0.831 | 0.632 | 0.956 | 0.588 [0.471, 0.706] |
| multilingual-minilm | 0.569 [0.550, 0.587] | 0.709 | 0.527 | 0.912 | 0.971 | 0.882 [0.809, 0.956] |

## 2. 整段判断下的否定方向修正（方向来自 361 条未审核候选）

| 模型 | 设置 | 普通 nDCG@10 | pair_ok |
|---|---|---|---|
| bge-small-zh | 无修正 | 0.719 | 0.456 |
| bge-small-zh | 查询和文档都修正，add_neg λ=0.25 | 0.704 | 0.926 |
| bge-small-zh | 查询和文档都修正，bipolar λ=0.25 | 0.582 | 0.971 |
| bge-small-zh | 只修正查询，bipolar λ=0.25 | 0.705 | 0.912 |
| bge-small-zh | 只修正查询，bipolar λ=0.5 | 0.680 | 0.971 |
| bge-small-zh | 只修正查询，bipolar λ=1.0 | 0.592 | 0.985 |
| bge-small-zh | 只修正文档，bipolar λ=0.25 | 0.709 | 0.809 |
| bge-base-zh | 无修正 | 0.855 | 0.588 |
| bge-base-zh | 查询和文档都修正，add_neg λ=0.25 | 0.850 | 0.897 |
| bge-base-zh | 查询和文档都修正，bipolar λ=0.25 | 0.742 | 0.971 |
| bge-base-zh | 只修正查询，bipolar λ=0.25 | 0.850 | 0.824 |
| bge-base-zh | 只修正查询，bipolar λ=0.5 | 0.835 | 0.926 |
| bge-base-zh | 只修正查询，bipolar λ=1.0 | 0.769 | 0.971 |
| bge-base-zh | 只修正文档，bipolar λ=0.25 | 0.851 | 0.824 |
| multilingual-minilm | 无修正 | 0.569 | 0.882 |
| multilingual-minilm | 查询和文档都修正，add_neg λ=0.25 | 0.554 | 1.000 |
| multilingual-minilm | 查询和文档都修正，bipolar λ=0.25 | 0.450 | 1.000 |
| multilingual-minilm | 只修正查询，bipolar λ=0.25 | 0.548 | 0.971 |
| multilingual-minilm | 只修正查询，bipolar λ=0.5 | 0.507 | 0.985 |
| multilingual-minilm | 只修正查询，bipolar λ=1.0 | 0.374 | 0.985 |
| multilingual-minilm | 只修正文档，bipolar λ=0.25 | 0.548 | 0.897 |

## 3. 文档侧否定判断改为按句子

切句：prepare_retrieval.sentences：按 。！？!?；; 换行 及句末 . 切分。共 115861 句，平均每段 3.62 句。
整段判断含否定线索的段落：13872/32000。按句比例 s：s=0 的段落 18128，s=1 的 1509，介于两者之间的 12363，平均 s=0.190。

无修正时，整段向量与各句向量平均：

| 模型 | 文档表示 | 普通 nDCG@10 | pos_q_ok | neg_q_ok | pair_ok |
|---|---|---|---|---|---|
| bge-small-zh | 整段向量 | 0.719 [0.702, 0.736] | 0.456 | 1.000 | 0.456 [0.338, 0.574] |
| bge-small-zh | 各句向量平均 | 0.622 [0.604, 0.639] | 0.956 | 0.971 | 0.926 [0.853, 0.985] |
| bge-base-zh | 整段向量 | 0.855 [0.843, 0.867] | 0.632 | 0.956 | 0.588 [0.471, 0.706] |
| bge-base-zh | 各句向量平均 | 0.719 [0.704, 0.735] | 0.985 | 1.000 | 0.985 [0.956, 1.000] |
| multilingual-minilm | 整段向量 | 0.569 [0.550, 0.587] | 0.912 | 0.971 | 0.882 [0.809, 0.956] |
| multilingual-minilm | 各句向量平均 | 0.468 [0.450, 0.486] | 0.971 | 1.000 | 0.971 [0.926, 1.000] |

sent_match 的匹配句是否含否定线索（极性项）：

| 模型 | D+ 被 Q+ 匹配到否定句 | D- 被 Q+ 匹配到否定句 | D+ 被 Q- 匹配到否定句 | D- 被 Q- 匹配到否定句 |
|---|---|---|---|---|
| bge-small-zh | 0.000 | 0.985 | 0.000 | 1.000 |
| bge-base-zh | 0.000 | 0.971 | 0.000 | 1.000 |
| multilingual-minilm | 0.000 | 0.868 | 0.000 | 1.000 |

修正结果（方向来自 361 条未审核候选）：

| 模型 | 作用范围 | 文档侧判断 | 方法与 λ | 普通 nDCG@10 | pair_ok |
|---|---|---|---|---|---|
| bge-small-zh | both | passage | add_neg λ=0.25 | 0.704 | 0.926 |
| bge-small-zh | both | sent_frac | add_neg λ=0.25 | 0.713 | 0.809 |
| bge-small-zh | both | sent_frac | add_neg λ=0.5 | 0.695 | 0.941 |
| bge-small-zh | both | passage | bipolar λ=0.25 | 0.582 | 0.971 |
| bge-small-zh | both | sent_frac | bipolar λ=0.25 | 0.680 | 0.971 |
| bge-small-zh | both | sent_match | add_neg λ=0.25 | 0.712 | 1.000 |
| bge-small-zh | both | sent_pool | add_neg λ=0.25 | 0.618 | 0.971 |
| bge-small-zh | doc_only | passage | bipolar λ=0.25 | 0.709 | 0.809 |
| bge-small-zh | doc_only | sent_frac | add_neg λ=0.25 | 0.714 | 0.662 |
| bge-small-zh | doc_only | sent_match | bipolar λ=0.25 | 0.714 | 0.926 |
| bge-small-zh | doc_only | sent_match | bipolar λ=0.5 | 0.703 | 0.941 |
| bge-base-zh | both | passage | add_neg λ=0.25 | 0.850 | 0.897 |
| bge-base-zh | both | sent_frac | add_neg λ=0.25 | 0.852 | 0.838 |
| bge-base-zh | both | sent_frac | add_neg λ=0.5 | 0.837 | 0.926 |
| bge-base-zh | both | passage | bipolar λ=0.25 | 0.742 | 0.971 |
| bge-base-zh | both | sent_frac | bipolar λ=0.25 | 0.824 | 0.971 |
| bge-base-zh | both | sent_match | add_neg λ=0.25 | 0.851 | 0.985 |
| bge-base-zh | both | sent_pool | add_neg λ=0.25 | 0.713 | 0.956 |
| bge-base-zh | doc_only | passage | bipolar λ=0.25 | 0.851 | 0.824 |
| bge-base-zh | doc_only | sent_frac | add_neg λ=0.25 | 0.853 | 0.750 |
| bge-base-zh | doc_only | sent_match | bipolar λ=0.25 | 0.853 | 0.868 |
| bge-base-zh | doc_only | sent_match | bipolar λ=0.5 | 0.844 | 0.868 |
| multilingual-minilm | both | passage | add_neg λ=0.25 | 0.554 | 1.000 |
| multilingual-minilm | both | sent_frac | add_neg λ=0.25 | 0.565 | 0.971 |
| multilingual-minilm | both | sent_frac | add_neg λ=0.5 | 0.550 | 0.971 |
| multilingual-minilm | both | passage | bipolar λ=0.25 | 0.450 | 1.000 |
| multilingual-minilm | both | sent_frac | bipolar λ=0.25 | 0.534 | 1.000 |
| multilingual-minilm | both | sent_match | add_neg λ=0.25 | 0.564 | 1.000 |
| multilingual-minilm | both | sent_pool | add_neg λ=0.25 | 0.460 | 0.956 |
| multilingual-minilm | doc_only | passage | bipolar λ=0.25 | 0.548 | 0.897 |
| multilingual-minilm | doc_only | sent_frac | add_neg λ=0.25 | 0.563 | 0.897 |
| multilingual-minilm | doc_only | sent_match | bipolar λ=0.25 | 0.560 | 0.926 |
| multilingual-minilm | doc_only | sent_match | bipolar λ=0.5 | 0.546 | 0.824 |

## 4. 和 T2Retrieval 的对照

T2 上的对应数字见 README 中 2026-12-17 和 2026-12-18 两节。这里只记方向是否一致。

1. 无修正时，BGE 仍然不对称，但没有 T2 那么严重。bge-small-zh 的 pair_ok 为 0.456（T2 为 0.237），bge-base-zh 为 0.588（T2 为 0.201）。否定查询选对否定段落的比例仍接近 1，肯定查询选对原段落的比例分别是 0.456 和 0.632，高于 T2 的 0.245 和 0.209。multilingual-minilm 的 pair_ok 为 0.882，仍高于两个 BGE，普通检索 nDCG@10 为 0.569。
2. 查询和文档都做 bipolar 修正，仍然明显损伤普通检索。bge-small-zh 上 bipolar λ=0.25 时，pair_ok 从 0.456 升到 0.971，nDCG@10 从 0.719 降到 0.582。只修正查询、bipolar λ=0.5 时，pair_ok 同为 0.971，nDCG@10 为 0.680，代价小于两边都修正，但仍低于无修正。
3. 按句子比例判断，并没有在 MMarco 上全面优于按整段判断。bge-small-zh 上查询和文档都用 add_neg λ=0.25 时，sent_frac 的 pair_ok 为 0.809，低于整段判断的 0.926；nDCG@10 为 0.713，高于整段判断的 0.704。bge-base-zh 上同一设置，sent_frac 的 pair_ok 为 0.838，也低于整段判断的 0.897。换成 bipolar λ=0.25 时，sent_frac 与整段判断的 pair_ok 相同（bge-small-zh 都是 0.971），但普通检索损失更小：bge-small-zh 的 nDCG@10 为 0.680，整段判断为 0.582；bge-base-zh 为 0.824，整段判断为 0.742。
4. 只修正文档、并用与查询最相似的那一句判断时，bge-small-zh 上 bipolar λ=0.25 的 pair_ok 为 0.926，nDCG@10 为 0.714，接近无修正的 nDCG@10 0.719。这个设置在 T2 上也较好，但极性查询仍是从段落中取出的句子。bge-small-zh 上，D+ 被 Q+ 匹配到的句子含否定线索的比例为 0，D- 被 Q+ 匹配到的为 0.985，所以高分仍可能依赖这种构造。
5. 把文档向量换成各句向量的平均、不做修正，仍然提高 BGE 的极性检索并降低普通检索。bge-small-zh 的 pair_ok 从 0.456 升到 0.926，nDCG@10 从 0.719 降到 0.622。bge-base-zh 的 pair_ok 从 0.588 升到 0.985，nDCG@10 从 0.855 降到 0.719。
6. 极性项只有 68 个，pair_ok 的置信区间较宽。这些设置是在看到结果后比较的，不是预先指定的。MMarco 是机器翻译语料，和 T2 的真实中文段落不完全同类。
