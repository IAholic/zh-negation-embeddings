"""把 results/baseline_results.json 整理成 results/baseline_summary.md。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "results/baseline_results.json").read_text(encoding="utf-8"))
R = data["results"]


def ci(v):
    return f"[{v[0]:.3f}, {v[1]:.3f}]"


lines = ["# 基线结果汇总", "",
         "由 scripts/summarize_results.py 从 results/baseline_results.json 生成。",
         f"环境：{json.dumps(data['meta'], ensure_ascii=False)}", "",
         "指标说明：",
         "- acc_anchor：cos(anchor, paraphrase) > cos(anchor, negative) 的比例。",
         "- acc_para：cos(paraphrase, anchor) > cos(paraphrase, negative) 的比例。",
         "- 余弦列依次为 anchor–paraphrase、anchor–negative、paraphrase–negative 的平均相似度。", ""]

names = {"zh_templates": "自建中文模板三元组",
         "zh_negminpairs_reviewed": "negationminpairs 中文（人工审核后的子集）",
         "en_jina_negation_test": "jinaai/negation-dataset 英文 test（对照）"}
for d, title in names.items():
    lines += [f"## {title}", "",
              "| 系统 | n | acc_anchor | 95% CI | acc_para | 95% CI | cos(a,p) | cos(a,n) | cos(p,n) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for x in R[d]:
        lines.append(f"| {x['system']} | {x['n']} | {x['triplet_acc_anchor']:.3f} | {ci(x['triplet_acc_anchor_ci95'])} | "
                     f"{x['triplet_acc_para']:.3f} | {ci(x['triplet_acc_para_ci95'])} | {x['mean_cos_anchor_para']:.3f} | "
                     f"{x['mean_cos_anchor_neg']:.3f} | {x['mean_cos_para_neg']:.3f} |")
    g = R[d][0]["by_group"]
    if len(g) > 1:
        lines += ["", f"按组分解（{R[d][0]['system']}，acc_anchor）：", "",
                  "| 组 | n | acc_anchor | cos(a,p) | cos(a,n) |", "|---|---|---|---|---|"]
        for k, v in g.items():
            lines.append(f"| {k} | {v['n']} | {v['triplet_acc_anchor']:.3f} | {v['mean_cos_anchor_para']:.3f} | {v['mean_cos_anchor_neg']:.3f} |")
    lines.append("")

nq = R["zh_templates_negquery"]
lines += ["## 自建模板：不同查询方向", "",
          "A=锚句（肯定），P=同义改写，¬A=锚句的否定，¬P=改写句的否定。", "",
          "| 设置 | " + " | ".join(x["system"] for x in nq) + " |",
          "|---|" + "---|" * len(nq)]
labels = {
    "query_A__correct_P__distractor_negA": "查询 A，正确 P，干扰 ¬A",
    "query_A__correct_P__distractor_negP": "查询 A，正确 P，干扰 ¬P",
    "query_P__correct_A__distractor_negA": "查询 P，正确 A，干扰 ¬A",
    "query_negA__correct_negP__distractor_P": "查询 ¬A，正确 ¬P，干扰 P",
    "query_negA__correct_negP__distractor_A": "查询 ¬A，正确 ¬P，干扰 A",
    "query_negP__correct_negA__distractor_A": "查询 ¬P，正确 ¬A，干扰 A",
}
for k, lab in labels.items():
    cells = []
    for x in nq:
        v = x[k]
        cells.append(f"{v['acc']:.3f} {ci(v['ci95'])}")
    lines.append(f"| {lab} | " + " | ".join(cells) + " |")
lines.append("")
(ROOT / "results/baseline_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
