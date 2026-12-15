"""把 results/more_models/more_models_results.json 整理成 results/more_models/more_models_summary.md。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results" / "more_models"
data = json.loads((D / "more_models_results.json").read_text(encoding="utf-8"))
R = data["results"]


def ci(v):
    return f"[{v[0]:.3f}, {v[1]:.3f}]"


def sci(v):
    return f"[{v[0]:+.3f}, {v[1]:+.3f}]"


lines = ["# 多模型对比结果汇总", "",
         "由 scripts/summarize_more_models.py 从 results/more_models/more_models_results.json 生成。",
         f"环境：{json.dumps(data['meta'], ensure_ascii=False)}", "",
         "multilingual-e5-small 默认加 “query: ” 前缀；multilingual-e5-small-noprefix 不加前缀。", ""]

names = {"zh_templates": "自建中文模板三元组",
         "zh_negminpairs_reviewed": "negationminpairs 中文（人工审核后的子集）",
         "zh_negminpairs_all_candidates": "negationminpairs 中文全部候选（未审核）",
         "en_jina_negation_test": "jinaai/negation-dataset 英文 test（对照）"}
for d, title in names.items():
    lines += [f"## {title}", "",
              "| 系统 | n | acc_anchor | 95% CI | acc_para | 95% CI | cos(a,p) | cos(a,n) | cos(p,n) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for x in R[d]:
        lines.append(f"| {x['system']} | {x['n']} | {x['triplet_acc_anchor']:.3f} | {ci(x['triplet_acc_anchor_ci95'])} | "
                     f"{x['triplet_acc_para']:.3f} | {ci(x['triplet_acc_para_ci95'])} | {x['mean_cos_anchor_para']:.3f} | "
                     f"{x['mean_cos_anchor_neg']:.3f} | {x['mean_cos_para_neg']:.3f} |")
    lines.append("")
    comps = data["paired_comparisons"][d]
    ref = next(iter(comps.values()))["ref"]
    lines += [f"配对比较（同一批样本，系统 − {ref}；配对 bootstrap 95% 区间，p 为双侧 bootstrap p 值，未做多重比较校正）：", "",
              "| 系统 | Δ acc_anchor | 95% CI | p | Δ acc_para | 95% CI |", "|---|---|---|---|---|---|"]
    for k, c in comps.items():
        lines.append(f"| {k} | {c['acc_anchor']['diff']:+.3f} | {sci(c['acc_anchor']['ci95'])} | {c['acc_anchor']['p_boot']:.4f} | "
                     f"{c['acc_para']['diff']:+.3f} | {sci(c['acc_para']['ci95'])} |")
    lines.append("")

lines += ["## 自建模板：按否定类型分解（acc_anchor）", ""]
groups = list(R["zh_templates"][0]["by_group"])
lines += ["| 系统 | " + " | ".join(f"{g}（{R['zh_templates'][0]['by_group'][g]['n']}）" for g in groups) + " |",
          "|---|" + "---|" * len(groups)]
for x in R["zh_templates"]:
    lines.append(f"| {x['system']} | " + " | ".join(f"{x['by_group'][g]['triplet_acc_anchor']:.3f}" for g in groups) + " |")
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
    lines.append(f"| {lab} | " + " | ".join(f"{x[k]['acc']:.3f}" for x in nq) + " |")
lines.append("")

lines += ["## 与已发布基线核对", "", "| 数据 | 系统 | 基线 acc_anchor | 重跑 acc_anchor | 基线 acc_para | 重跑 acc_para | 一致 |",
          "|---|---|---|---|---|---|---|"]
for c in data["baseline_checks"]:
    lines.append(f"| {c['dataset']} | {c['system']} | {c['baseline_acc_anchor']:.4f} | {c['rerun_acc_anchor']:.4f} | "
                 f"{c['baseline_acc_para']:.4f} | {c['rerun_acc_para']:.4f} | {'是' if c['match'] else '否'} |")
lines.append("")
(D / "more_models_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
