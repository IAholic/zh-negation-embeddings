"""由 results/sentence_doc_negation/sentence_doc_results.json 生成 results/sentence_doc_negation/sentence_doc_summary.md。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sentence_doc_negation"

MODE_DESC = {
    "passage": "整段含线索则记为否定（2026-12-17 的做法）",
    "sent_frac": "按含线索句子的比例 s 修正",
    "sent_match": "按与查询最相似的那一句是否含线索修正",
    "sent_pool": "文档向量改为各句向量平均，只修正含线索的句子",
}


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def delta(d):
    return f"{d['diff']:+.3f} {ci(d['ci95'])}"


def main():
    r = json.loads((OUT / "sentence_doc_results.json").read_text(encoding="utf-8"))
    meta = r["meta"]
    ds = meta["doc_stats"]
    L = []
    L.append("# 文档侧否定判断改为按句子：结果汇总\n")
    L.append("由 scripts/summarize_sentence_doc_negation.py 从 results/sentence_doc_negation/sentence_doc_results.json 生成。\n")
    L.append(f"数据：{meta['dataset']}，段落 {meta['n_corpus']}，普通查询 {meta['n_queries']}，极性项 {meta['n_items']}。")
    L.append(f"环境：numpy {meta['numpy']}，运行 {meta['seconds']} 秒。")
    L.append(f"切句：{meta['sentence_split']}。共 {ds['n_sentences_docs']} 句，平均每段 {ds['mean_sentences_per_doc']:.2f} 句。\n")
    L.append(f"整段判断含否定线索的段落：{ds['docs_passage_flag']}/{meta['n_corpus']}。"
             f"按句比例 s：s=0 的段落 {ds['docs_sent_frac_zero']}，s=1 的 {ds['docs_sent_frac_one']}，0<s<1 的 {ds['docs_sent_frac_between']}，"
             f"平均 s={ds['mean_sent_frac_docs']:.3f}。\n")
    L.append("文档侧判断方式：\n")
    for k, v in MODE_DESC.items():
        L.append(f"- {k}：{v}")
    L.append("\n查询侧始终用 2026-12-17 的整句判断。作用范围：both = 查询和文档都修正；doc_only = 只修正文档。"
             "sent_pool 改变了文档表示，Δ 相对它自己的无修正基线。\n")

    L.append("## 1. 无修正基线\n")
    L.append("| 模型 | 文档表示 | 普通 nDCG@10 | pos_q_ok | neg_q_ok | pair_ok |")
    L.append("|---|---|---|---|---|---|")
    for m, v in r["models"].items():
        for key, label in (("passage_embedding", "整段向量"), ("sent_pool_embedding", "各句向量平均")):
            b = v["baseline"][key]
            o, p = b["ordinary"], b["polarity"]
            L.append(f"| {m} | {label} | {o['ndcg@10']:.3f} {ci(o['ndcg@10_ci95'])} | {p['pos_q_ok']:.3f} | {p['neg_q_ok']:.3f} | {p['pair_ok']:.3f} {ci(p['pair_ok_ci95'])} |")
    L.append("")
    L.append("sent_match 的匹配句是否含否定线索（极性项）：\n")
    L.append("| 模型 | D+ 被 Q+ 匹配到否定句 | D- 被 Q+ 匹配到否定句 | D+ 被 Q- 匹配到否定句 | D- 被 Q- 匹配到否定句 |")
    L.append("|---|---|---|---|---|")
    for m, v in r["models"].items():
        s = v["matched_stats"]
        L.append(f"| {m} | {s['Dp_matched_by_Qp_neg_rate']:.3f} | {s['Dn_matched_by_Qp_neg_rate']:.3f} | {s['Dp_matched_by_Qn_neg_rate']:.3f} | {s['Dn_matched_by_Qn_neg_rate']:.3f} |")
    L.append("")

    L.append("## 2. 修正结果（λ 网格）\n")
    L.append("Δ 为相对各自无修正基线的配对差，括号为 bootstrap 95% 区间。\n")
    for m, v in r["models"].items():
        for fit, c in v["correction"].items():
            for key, rows in c.items():
                L.append(f"### {m}，方向 {fit}，{key}\n")
                L.append("| 方法 | λ | 普通 nDCG@10 | Δ nDCG@10 | pair_ok | Δ pair_ok | pos_q_ok | neg_q_ok |")
                L.append("|---|---|---|---|---|---|---|---|")
                for row in rows:
                    base = row["method"] == "baseline"
                    lam = "—" if row["method"] == "project_out" else f"{row['lambda']:g}"
                    dn = "—" if base else delta(row["delta_ndcg@10_vs_own_baseline"])
                    dp = "—" if base else delta(row["delta_pair_ok_vs_own_baseline"])
                    p = row["polarity"]
                    L.append(f"| {row['method']} | {lam} | {row['ordinary']['ndcg@10']:.3f} | {dn} | {p['pair_ok']:.3f} | {dp} | {p['pos_q_ok']:.3f} | {p['neg_q_ok']:.3f} |")
                L.append("")
    (OUT / "sentence_doc_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT / "sentence_doc_summary.md")


if __name__ == "__main__":
    main()
