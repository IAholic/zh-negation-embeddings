"""把 results/pooling/pooling_results.json 整理成 results/pooling/pooling_summary.md。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results" / "pooling"
data = json.loads((D / "pooling_results.json").read_text(encoding="utf-8"))
R = data["results"]


def ci(v):
    return f"[{v[0]:.3f}, {v[1]:.3f}]"


def sci(v):
    return f"[{v[0]:+.3f}, {v[1]:+.3f}]"


lines = ["# 池化方式对照结果汇总", "",
         "由 scripts/summarize_pooling.py 从 results/pooling/pooling_results.json 生成。",
         f"环境：{json.dumps(data['meta'], ensure_ascii=False)}", "",
         "不带后缀的系统使用模型默认池化（BGE 为 [CLS]，两个多语言模型为平均池化）；后缀 -mean / -cls 表示改用另一种池化。",
         "multilingual-e5-small 的两个版本都加 “query: ” 前缀。", ""]

names = {"zh_templates": "自建中文模板三元组",
         "zh_negminpairs_reviewed": "negationminpairs 中文（人工审核后的子集）",
         "zh_negminpairs_all_candidates": "negationminpairs 中文全部候选（未审核）",
         "en_jina_negation_test": "jinaai/negation-dataset 英文 test（对照）"}
for d, title in names.items():
    lines += [f"## {title}", "",
              "| 系统 | 池化 | 默认 | n | acc_anchor | 95% CI | acc_para | 95% CI | cos(a,p) | cos(a,n) | cos(p,n) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R[d]:
        lines.append(f"| {r['system']} | {r['pooling']} | {'是' if r['is_default_pooling'] else '否'} | {r['n']} | "
                     f"{r['triplet_acc_anchor']:.3f} | {ci(r['triplet_acc_anchor_ci95'])} | "
                     f"{r['triplet_acc_para']:.3f} | {ci(r['triplet_acc_para_ci95'])} | "
                     f"{r['mean_cos_anchor_para']:.3f} | {r['mean_cos_anchor_neg']:.3f} | {r['mean_cos_para_neg']:.3f} |")
    lines += ["", "配对比较（同一模型、同一批样本：另一种池化 − 默认池化；配对 bootstrap 95% 区间，p 为双侧 bootstrap p 值，未做多重比较校正）：", "",
              "| 模型 | 默认池化 | Δ acc_anchor | 95% CI | p | Δ acc_para | 95% CI | p |",
              "|---|---|---|---|---|---|---|---|"]
    for model, c in data["paired_comparisons"][d].items():
        a, p = c["acc_anchor"], c["acc_para"]
        lines.append(f"| {model} | {c['default_pooling']} | {a['diff']:+.3f} | {sci(a['ci95'])} | {a['p_boot']:.4f} | "
                     f"{p['diff']:+.3f} | {sci(p['ci95'])} | {p['p_boot']:.4f} |")
    ag = data["pooling_agreement"][d]
    lines += ["", "同一句话在两种池化下的句向量余弦（去重后的句子）：" +
              "；".join(f"{m} {v['mean_cos_cls_vs_mean']:.3f}（{v['n_texts']} 句）" for m, v in ag.items()), ""]

lines += ["## 自建模板：否定查询的六个方向", "",
          "| 系统 | 查询 A，正确 P，干扰 ¬A | 查询 A，正确 P，干扰 ¬P | 查询 P，正确 A，干扰 ¬A | 查询 ¬A，正确 ¬P，干扰 P | 查询 ¬A，正确 ¬P，干扰 A | 查询 ¬P，正确 ¬A，干扰 A |",
          "|---|---|---|---|---|---|---|"]
keys = ["query_A__correct_P__distractor_negA", "query_A__correct_P__distractor_negP", "query_P__correct_A__distractor_negA",
        "query_negA__correct_negP__distractor_P", "query_negA__correct_negP__distractor_A", "query_negP__correct_negA__distractor_A"]
for r in R["zh_templates_negquery"]:
    lines.append(f"| {r['system']} | " + " | ".join(f"{r[k]['acc']:.3f}" for k in keys) + " |")

lines += ["", "## 自建模板：按否定类型的 acc_anchor", ""]
groups = list(R["zh_templates"][0]["by_group"])
lines += ["| 系统 | " + " | ".join(f"{g}（{R['zh_templates'][0]['by_group'][g]['n']}）" for g in groups) + " |",
          "|---|" + "---|" * len(groups)]
for r in R["zh_templates"]:
    lines.append(f"| {r['system']} | " + " | ".join(f"{r['by_group'][g]['triplet_acc_anchor']:.3f}" for g in groups) + " |")

lines += ["", "## 与多模型对比结果核对（默认池化）", "",
          "| 数据 | 系统 | 多模型对比 acc_anchor | 本次 acc_anchor | 多模型对比 acc_para | 本次 acc_para | 一致 |",
          "|---|---|---|---|---|---|---|"]
for c in data["previous_checks"]:
    lines.append(f"| {c['dataset']} | {c['system']} | {c['previous_acc_anchor']:.4f} | {c['rerun_acc_anchor']:.4f} | "
                 f"{c['previous_acc_para']:.4f} | {c['rerun_acc_para']:.4f} | {'是' if c['match'] else '否'} |")
lines.append("")
(D / "pooling_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("wrote", D / "pooling_summary.md")
