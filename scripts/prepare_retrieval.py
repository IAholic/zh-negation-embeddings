"""准备中文检索子集（2026-12-17）。

数据：C-MTEB/T2Retrieval（源自 THUIR/T2Ranking，Apache-2.0）的 corpus / queries，
以及 C-MTEB/T2Retrieval-qrels 的 dev 标注。原始 parquet 放在 data/raw/retrieval/，不提交。
下载见 scripts/download_retrieval.sh。

抽样（种子 20261217）：
1. 段落先去掉 HTML 标签（<br>、<img> 等）并合并空白。
2. 候选池 = 清洗后长度在 [30, 300] 字的段落。限定长度有两个原因：CPU 编码时间；
   后面构造否定段落时只改其中一句，段落太长会稀释改动。
3. 从候选池均匀随机抽 N_CORPUS 段，构成子语料。
4. 普通检索查询 = dev 查询中至少有一段相关段落落在子语料内的查询（qrels 只保留子语料内的段落）。

否定检索项（构造，NevIR 风格）：
- 对每个查询，在它的相关段落（且该段落在子语料内）中找陈述句 S+：
  * 去掉句首编号/符号后长度 8–45 字；
  * 不含否定字（不/没/未/无/非/别/勿/莫/否/难以/禁止/严禁/免）；
  * 不含条件、疑问、引导语等（如果/若/假如/只要/一旦/否则/是否/的话/越/可能/吗/呢/么/什么/哪/怎/谁/几/多少/希望/感兴趣/请问/小编）；
  * 不含字母和数字；
  * 恰好含一个可替换的情态/关系词：可以→不可以、能够→不能够、需要→不需要、应该→不应该、
    适合→不适合、属于→不属于、包括→不包括。
  * 查询内容字（去掉疑问词和虚字）在 S+ 中的覆盖率 >= 0.5。
- 每个查询只保留覆盖率最高的一句（并列取先出现的）。
- S- = 把该词替换为否定形式。D+ = 原段落，D- = 把段落中的 S+ 换成 S-。
- 极性查询：Q+ = S+，Q- = S-。Q+ 应更接近 D+，Q- 应更接近 D-。

输出（data/derived/retrieval/，体积小，可提交；只含 id 与构造出的句子，不含原始段落全文）：
- t2_subset_corpus_ids.json
- t2_subset_queries.json
- t2_negation_items.jsonl（自动筛选结果，未经人工审核）
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "retrieval"
OUT = ROOT / "data" / "derived" / "retrieval"

SEED = 20261217
N_CORPUS = 4000
MIN_LEN, MAX_LEN = 30, 300
MIN_COVER = 0.5

NEG = re.compile("不|没|未|无|非|别|勿|莫|否|难以|禁止|严禁|免")
BAD = re.compile(r"如果|若|假如|只要|一旦|否则|是否|的话|越|可能|吗|呢|么|什么|哪|怎|谁|几|多少|希望|感兴趣|请问|小编")
MAP = [("可以", "不可以"), ("能够", "不能够"), ("需要", "不需要"), ("应该", "不应该"),
       ("适合", "不适合"), ("属于", "不属于"), ("包括", "不包括")]
STOP = set("怎么怎样如何什么为什么吗呢的了是在有和与或也就都还要会能可以是否哪些哪个多少几哪里哪儿谁为用以对把被让给这那些个上下中不没请问呀啊吧哦嘛,，?？。 ")


def clean(t: str) -> str:
    t = re.sub(r"<[^>]*>", " ", t)
    t = t.replace("&nbsp;", " ").replace("&quot;", '"')
    return re.sub(r"\s+", " ", t).strip()


def sentences(t: str):
    """返回 [(句子, 在 t 中的起点)]，句子为原文切片。"""
    out = []
    start = 0
    for m in re.finditer(r"[。！？!?；;\n]|\.(?=\s|$)", t):
        out.append((t[start:m.start()], start))
        start = m.end()
    out.append((t[start:], start))
    return [(s, i) for s, i in out if s.strip()]


def content(s: str) -> set[str]:
    return {ch for ch in s if ch not in STOP and ch.isalnum()}


def load_raw():
    corpus = {x["id"]: clean(x["text"]) for x in pq.read_table(RAW / "t2_corpus.parquet").to_pylist()}
    queries = {x["id"]: x["text"].strip() for x in pq.read_table(RAW / "t2_queries.parquet").to_pylist()}
    rel = defaultdict(list)
    for x in pq.read_table(RAW / "t2_qrels_dev.parquet").to_pylist():
        if x["score"] > 0:
            rel[x["qid"]].append(x["pid"])
    return corpus, queries, rel


def candidate_sentence(s: str):
    s2 = re.sub(r"^[\s\d\W_]+", "", s).strip()
    if not (8 <= len(s2) <= 45):
        return None
    if NEG.search(s2) or BAD.search(s2) or re.search(r"[A-Za-z0-9]", s2):
        return None
    m = [(a, b) for a, b in MAP if a in s2]
    if len(m) != 1 or s2.count(m[0][0]) != 1:
        return None
    return s2, m[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    corpus, queries, rel = load_raw()
    pool = sorted(k for k, t in corpus.items() if MIN_LEN <= len(t) <= MAX_LEN)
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
        cq = content(row["query"])
        if len(cq) < 3:
            continue
        best = None
        for p in row["rel"]:
            for s, _ in sentences(corpus[p]):
                cs = candidate_sentence(s)
                if cs is None:
                    continue
                s2, (a, b) = cs
                if corpus[p].count(s2) != 1:
                    continue
                cov = len(cq & content(s2)) / len(cq)
                if cov < MIN_COVER:
                    continue
                if best is None or cov > best[0]:
                    best = (cov, p, s2, a, b)
        if best is None:
            continue
        cov, p, s2, a, b = best
        items.append({
            "item_id": f"t2neg-{len(items)+1:04d}",
            "qid": row["qid"], "pid": p, "query": row["query"],
            "sentence_pos": s2, "sentence_neg": s2.replace(a, b, 1),
            "cue_pos": a, "cue_neg": b, "query_cover": round(cov, 3),
            "passage_len": len(corpus[p]),
        })

    (OUT / "t2_subset_corpus_ids.json").write_text(json.dumps({
        "dataset": "C-MTEB/T2Retrieval", "seed": SEED, "n_corpus": len(subset),
        "pool_rule": f"cleaned length in [{MIN_LEN},{MAX_LEN}], pool size {len(pool)}",
        "ids": subset}, ensure_ascii=False), encoding="utf-8")
    (OUT / "t2_subset_queries.json").write_text(json.dumps(sub_q, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "t2_negation_items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"pool={len(pool)} corpus={len(subset)} queries={len(sub_q)} negation_items={len(items)}")


if __name__ == "__main__":
    main()
