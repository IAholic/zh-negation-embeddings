"""由 results/retrieval/retrieval_results.json 生成 results/retrieval/retrieval_summary.md。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "retrieval"


def f(x, n=3):
    return f"{x:.{n}f}"


def ci(c, n=3):
    return f"[{c[0]:.{n}f}, {c[1]:.{n}f}]"


def delta(d):
    return f"{d['diff']:+.3f} {ci(d['ci95'])}"


def main():
    r = json.loads((OUT / "retrieval_results.json").read_text(encoding="utf-8"))
    meta = r["meta"]
    L = []
    L.append("# 中文检索语料上的否定盲区与否定方向修正：结果汇总\n")
    L.append("由 scripts/summarize_retrieval.py 从 results/retrieval/retrieval_results.json 生成。\n")
    L.append(f"数据：{meta['dataset']} 子集，段落 {meta['n_corpus']}，普通查询 {meta['n_queries']}；"
             f"构造极性项自动筛选 {meta['n_neg_items_auto']}，人工剔除 {meta['n_neg_items_rejected']}，保留 {meta['n_neg_items_kept']}。")
    L.append(f"环境：numpy {meta['numpy']}，运行 {meta['seconds']} 秒（含编码；缓存命中时更短）。\n")
    cs = meta["cue_stats"]; ss = meta["strict_detector_stats"]
    L.append(f"否定线索：普通查询含原线索 {cs['queries_with_cue']}/{meta['n_queries']}，含较严格线索 {ss['queries_strict_detector']}；"
             f"段落含原线索 {cs['docs_with_cue']}/{meta['n_corpus']}，含较严格线索 {ss['docs_strict_detector']}。")
    L.append(f"极性项中被判为含否定线索的数量（原线索）：{cs['polarity_flags']}；（较严格线索）：{ss['polarity_strict_flags']}。\n")

    L.append("## 1. 普通检索（无修正）\n")
    L.append("| 系统 | 查询设置 | nDCG@10 | Recall@10 | Recall@100 | MRR@10 |")
    L.append("|---|---|---|---|---|---|")
    names = {"bge-small-zh": "查询加 BGE 检索指令", "bge-small-zh-noinstr": "查询不加指令",
             "bge-base-zh": "查询加 BGE 检索指令", "multilingual-minilm": "无指令（模型卡未要求）",
             "multilingual-e5-small": "query: / passage: 前缀"}
    for m, e in r["models"].items():
        o = e["baseline"]["ordinary"]
        L.append(f"| {m} | {names[m]} | {f(o['ndcg@10'],4)} {ci(o['ndcg@10_ci95'],4)} | {f(o['recall@10'])} | {f(o['recall@100'])} | {f(o['mrr@10'])} |")
    L.append("")
    L.append("按查询是否含否定线索切片（nDCG@10）：\n")
    L.append("| 系统 | 含原线索的查询 | 不含原线索的查询 | 含较明确否定词的查询 |")
    L.append("|---|---|---|---|")
    for m, e in r["models"].items():
        b = e["baseline"]
        a, c, s = b["ordinary_query_with_cue"], b["ordinary_query_without_cue"], b["ordinary_query_strict_neg"]
        L.append(f"| {m} | {f(a['ndcg@10'])}（{a['n']}） | {f(c['ndcg@10'])}（{c['n']}） | {f(s['ndcg@10'])}（{s['n']}） |")
    L.append("")

    L.append("## 2. 构造的极性检索（无修正，人工审核后保留的项）\n")
    L.append("pos_q_ok：Q+ 把 D+ 排在 D- 前；neg_q_ok：Q- 把 D- 排在 D+ 前；pair_ok：两者都成立。rr_pos / rr_neg：在「子语料 + 全部 D-」中正确段落的平均倒数排名。\n")
    L.append("| 系统 | pos_q_ok | neg_q_ok | pair_ok | rr_pos | rr_neg |")
    L.append("|---|---|---|---|---|---|")
    for k, v in r["lexical"].items():
        L.append(f"| {k}（词面） | {f(v['pos_q_ok'])} | {f(v['neg_q_ok'])} | {f(v['pair_ok'])} {ci(v['pair_ok_ci95'])} | — | — |")
    for m, e in r["models"].items():
        p = e["baseline"]["polarity"]
        L.append(f"| {m} | {f(p['pos_q_ok'])} | {f(p['neg_q_ok'])} | {f(p['pair_ok'])} {ci(p['pair_ok_ci95'])} | {f(p['rr_pos'])} | {f(p['rr_neg'])} |")
    L.append("")

    L.append("## 3. 否定方向修正：λ 网格\n")
    L.append("方向来源：unreviewed361 = 未审核 negationminpairs 候选 361 条；templates = 自建模板 236 对。")
    L.append("作用范围：both = 查询和文档都修正（2026-12-16 的原方法）；query_only = 只修正查询；doc_only = 只修正文档。")
    L.append("线索：orig = 2026-12-16 的线索表；strict = 排除若干非否定常用词和正反问后的线索（事后补充）。")
    L.append("Δ 为相对同模型无修正基线的配对差，括号为 bootstrap 95% 区间。\n")
    for m in ["bge-small-zh", "bge-base-zh", "multilingual-minilm"]:
        for fit, variants in r["models"][m]["correction"].items():
            for var, grid in variants.items():
                L.append(f"### {m}，方向 {fit}，{var}\n")
                L.append("| 方法 | λ | 普通 nDCG@10 | Δ nDCG@10 | pair_ok | Δ pair_ok | pos_q_ok | neg_q_ok | rr_pos |")
                L.append("|---|---|---|---|---|---|---|---|---|")
                for g in grid:
                    if g["method"] == "baseline" and var != "both/orig":
                        continue
                    lam = "—" if g["method"] == "project_out" else f"{g['lambda']:g}"
                    dn = "—" if g["method"] == "baseline" else delta(g["delta_ndcg@10_vs_baseline"])
                    dp = "—" if g["method"] == "baseline" else delta(g["delta_pair_ok_vs_baseline"])
                    p = g["polarity"]
                    L.append(f"| {g['method']} | {lam} | {f(g['ordinary']['ndcg@10'])} | {dn} | {f(p['pair_ok'])} | {dp} | "
                             f"{f(p['pos_q_ok'])} | {f(p['neg_q_ok'])} | {f(p['rr_pos'])} |")
                L.append("")
    (OUT / "retrieval_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT / "retrieval_summary.md")


if __name__ == "__main__":
    main()
