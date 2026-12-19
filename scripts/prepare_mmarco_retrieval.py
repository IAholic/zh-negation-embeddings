"""准备 MMarcoRetrieval 中文检索子集（2026-12-19），用于复核 2026-12-17/18 在 T2Retrieval 上的结论。

数据：C-MTEB/MMarcoRetrieval（mMARCO 中文部分，机器翻译）的 corpus / queries / dev qrels，
本地文件 data/raw/retrieval/mmarco_*.parquet，不提交。

抽样和极性项构造完全沿用 scripts/prepare_retrieval.py（T2，种子 20261217）的规则和参数，只换成 MMarco 数据，
并为 MMarco 单独抽样，种子 20261219。

与 T2 不同的一点（预先决定，在运行任何模型之前）：子语料大小由 4000 段改为 32000 段。原因：MMarco 的 dev 标注几乎每个查询
只有 1 个相关段落，而且候选段落分散在 10 万多段语料中。按 T2 的 4000 段抽样时，普通查询只有 281 个，自动构造的极性项只有 9 个，
无法比较 pair_ok。32000 段约为长度合格段落的 30%，预计得到约 90 个极性项。长度过滤和极性项构造规则没有放宽。
1. 段落先去掉 HTML 标签并合并空白。
2. 候选池 = 清洗后长度在 [30, 300] 字的段落。
3. 从候选池均匀随机抽 32000 段，构成子语料（T2 为 4000 段）。
4. 普通检索查询 = dev 查询中至少有一段相关段落落在子语料内的查询（qrels 只保留子语料内的段落）。
极性项规则见 prepare_retrieval.py 的文档字符串和 candidate_sentence，本脚本直接调用同一函数，不改参数。

输出（data/derived/retrieval/，只含 id、查询和构造出的句子，不含原始段落全文）：
- mmarco_subset_corpus_ids.json
- mmarco_subset_queries.json
- mmarco_negation_items.jsonl（自动筛选结果，未经人工审核）
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_retrieval as pr  # noqa: E402

RAW = pr.RAW
OUT = pr.OUT
SEED = 20261219
N_CORPUS = 32000  # T2 为 4000；见文档字符串
MIN_LEN, MAX_LEN = pr.MIN_LEN, pr.MAX_LEN
MIN_COVER = pr.MIN_COVER


def load_raw():
    corpus = {x["id"]: pr.clean(x["text"]) for x in pq.read_table(RAW / "mmarco_corpus.parquet").to_pylist()}
    queries = {x["id"]: x["text"].strip() for x in pq.read_table(RAW / "mmarco_queries.parquet").to_pylist()}
    rel = defaultdict(list)
    for x in pq.read_table(RAW / "mmarco_qrels_dev.parquet").to_pylist():
        if x["score"] > 0:
            rel[x["qid"]].append(x["pid"])
    return corpus, queries, rel


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    corpus, queries, rel = load_raw()
    pool = sorted((k for k, t in corpus.items() if MIN_LEN <= len(t) <= MAX_LEN), key=int)
    rng = random.Random(SEED)
    subset = sorted(rng.sample(pool, N_CORPUS), key=int)
    S = set(subset)
    qids = sorted((qq for qq, ps in rel.items() if any(p in S for p in ps)), key=int)
    sub_q = []
    for qq in qids:
        rels = sorted({p for p in rel[qq] if p in S}, key=int)
        sub_q.append({"qid": qq, "query": queries[qq], "rel": rels, "n_rel_full": len(set(rel[qq]))})

    items = []
    for row in sub_q:
        cq = pr.content(row["query"])
        if len(cq) < 3:
            continue
        best = None
        for p in row["rel"]:
            for s, _ in pr.sentences(corpus[p]):
                cs = pr.candidate_sentence(s)
                if cs is None:
                    continue
                s2, (a, b) = cs
                if corpus[p].count(s2) != 1:
                    continue
                cov = len(cq & pr.content(s2)) / len(cq)
                if cov < MIN_COVER:
                    continue
                if best is None or cov > best[0]:
                    best = (cov, p, s2, a, b)
        if best is None:
            continue
        cov, p, s2, a, b = best
        items.append({
            "item_id": f"mmneg-{len(items)+1:04d}",
            "qid": row["qid"], "pid": p, "query": row["query"],
            "sentence_pos": s2, "sentence_neg": s2.replace(a, b, 1),
            "cue_pos": a, "cue_neg": b, "query_cover": round(cov, 3),
            "passage_len": len(corpus[p]),
        })

    (OUT / "mmarco_subset_corpus_ids.json").write_text(json.dumps({
        "dataset": "C-MTEB/MMarcoRetrieval", "seed": SEED, "n_corpus": len(subset),
        "pool_rule": f"cleaned length in [{MIN_LEN},{MAX_LEN}], pool size {len(pool)}",
        "ids": subset}, ensure_ascii=False), encoding="utf-8")
    (OUT / "mmarco_subset_queries.json").write_text(json.dumps(sub_q, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "mmarco_negation_items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"pool={len(pool)} corpus={len(subset)} queries={len(sub_q)} negation_items={len(items)}")


if __name__ == "__main__":
    main()
