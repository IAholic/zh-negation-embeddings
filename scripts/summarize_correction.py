"""把 results/correction/correction_results.json 整理成 results/correction/correction_summary.md。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results" / "correction"
data = json.loads((D / "correction_results.json").read_text(encoding="utf-8"))


def ci(v):
    return f"[{v[0]:.3f}, {v[1]:.3f}]"


def sci(v):
    return f"[{v[0]:+.3f}, {v[1]:+.3f}]"


def row_line(r, with_delta=True, with_fei=False):
    ib = r["inbatch_para_retrieval"]
    lam = "—" if r.get("lambda") is None else f"{r['lambda']}"
    parts = [
        r["method"],
        lam,
        f"{r['triplet_acc_anchor']:.3f}",
        f"{r['triplet_acc_para']:.3f}",
        f"{r['mean_cos_anchor_para']:.3f}",
        f"{r['mean_cos_para_neg']:.3f}",
        f"{ib['recall_at_1']:.3f}",
        f"{ib['mrr']:.3f}",
    ]
    if with_delta and r.get("delta_vs_baseline"):
        da, dp = r["delta_vs_baseline"]["acc_anchor"], r["delta_vs_baseline"]["acc_para"]
        parts += [f"{da['diff']:+.3f} {sci(da['ci95'])}", f"{dp['diff']:+.3f} {sci(dp['ci95'])}"]
    elif with_delta:
        parts += ["—", "—"]
    if with_fei:
        fei = r.get("by_group", {}).get("并非")
        if fei:
            parts.append(f"{fei['triplet_acc_anchor']:.3f}（n={fei['n']}）")
        else:
            parts.append("—")
    return "| " + " | ".join(parts) + " |"


lines = [
    "# 训练无关否定修正：结果汇总",
    "",
    "由 scripts/summarize_correction.py 从 results/correction/correction_results.json 生成。",
    f"环境：{json.dumps({k: data['meta'][k] for k in data['meta'] if k != 'zh_cues'}, ensure_ascii=False)}",
    "",
    "主报告交叉协议（估方向与选 λ 的集合 ≠ 报告评测集合）：",
    "",
    "1. **fit_templates → eval reviewed**：用自建模板的 (肯定, 否定) 对估计方向，在模板上选 λ，在审核子集上报告。",
    "2. **fit_unreviewed → eval reviewed**：用未进入审核的 361 条候选估计方向并选 λ，在审核子集上报告（更干净的交叉）。",
    "3. **fit_reviewed / fit_unreviewed → eval templates**：看模板与「并非」切片是否改善。",
    "",
    "方法：`baseline` 无修正；`add_neg` 仅对含否定线索的句子加 λd；`bipolar` 含线索 +λd、否则 −λd；`project_out` 去掉沿 d 的分量。",
    "副作用：仓库内没有普通中文检索语料，用 cos(anchor, paraphrase) 与批内改写检索（每个 anchor 在全部 paraphrase 中找自己的那条）近似。",
    "",
]

# baseline checks
lines += ["## 与多模型对比结果核对（无修正）", "",
          "| 数据 | 系统 | 多模型对比 acc_anchor | 本次 | 多模型对比 acc_para | 本次 | 一致 |",
          "|---|---|---|---|---|---|---|"]
for c in data["baseline_checks"]:
    lines.append(
        f"| {c['dataset']} | {c['system']} | {c.get('previous_acc_anchor', float('nan')):.4f} | "
        f"{c['rerun_acc_anchor']:.4f} | {c.get('previous_acc_para', float('nan')):.4f} | "
        f"{c['rerun_acc_para']:.4f} | {'是' if c.get('match') else '否'} |"
    )

lines += ["", "## 否定线索覆盖率", "",
          "| 数据 | n | negative 含线索 | paraphrase 含线索 | anchor 含线索 |",
          "|---|---|---|---|---|"]
for name, c in data["cue_coverage"].items():
    lines.append(
        f"| {name} | {c['n']} | {c['frac_negative_has_cue']:.3f} | "
        f"{c['frac_paraphrase_has_cue']:.3f} | {c['frac_anchor_has_cue']:.3f} |"
    )

# Primary tables for bge-small-zh
primary = [
    ("bge-small-zh__fit_templates", "zh_negminpairs_reviewed", "bge-small-zh：模板估方向 → 审核子集"),
    ("bge-small-zh__fit_unreviewed", "zh_negminpairs_reviewed", "bge-small-zh：未审核候选估方向 → 审核子集"),
    ("bge-small-zh__fit_unreviewed", "zh_templates", "bge-small-zh：未审核候选估方向 → 自建模板（含并非）"),
    ("bge-base-zh__fit_unreviewed", "zh_negminpairs_reviewed", "bge-base-zh：未审核候选估方向 → 审核子集"),
    ("multilingual-e5-small__fit_unreviewed", "zh_negminpairs_reviewed", "multilingual-e5-small：未审核候选估方向 → 审核子集"),
    ("multilingual-minilm__fit_templates", "zh_negminpairs_reviewed", "multilingual-minilm：模板估方向 → 审核子集"),
]

for proto_key, eval_name, title in primary:
    proto = data["direction_protocols"][proto_key]
    dm = proto["direction_meta"]
    lines += ["", f"## {title}", "",
              f"估计对数量 n_pairs={dm['n_pairs']}；差分与 d 的平均对齐余弦={dm['mean_align_cos']:.3f}；"
              f"修正前 mean cos(pos,neg)={dm['mean_cos_pos_neg_before']:.3f}。",
              f"在估计集上选的 λ：{json.dumps(proto['chosen_lambda'], ensure_ascii=False)}",
              "",
              "| 方法 | λ | acc_anchor | acc_para | cos(a,p) | cos(p,n) | 批内 R@1 | 批内 MRR | Δ acc_anchor | Δ acc_para |"
              + (" | 并非 acc_anchor |" if eval_name == "zh_templates" else ""),
              "|---|---|---|---|---|---|---|---|---|---|" + ("---|" if eval_name == "zh_templates" else "")]
    runs = proto["eval"][eval_name]
    # show baseline, chosen methods, project_out
    show = []
    for r in runs:
        if r["method"] == "baseline" or r.get("chosen") or r["method"] == "project_out":
            show.append(r)
    for r in show:
        lines.append(row_line(r, with_fei=(eval_name == "zh_templates")))

# Full λ grid for main protocol
lines += ["", "## bge-small-zh：fit_unreviewed → reviewed 的 λ 网格", "",
          "| 方法 | λ | acc_anchor | acc_para | cos(a,p) | cos(p,n) | 批内 R@1 | Δ acc_para |",
          "|---|---|---|---|---|---|---|---|"]
runs = data["direction_protocols"]["bge-small-zh__fit_unreviewed"]["eval"]["zh_negminpairs_reviewed"]
for r in runs:
    if r["method"] == "project_out":
        continue
    ib = r["inbatch_para_retrieval"]
    dp = r.get("delta_vs_baseline", {}).get("acc_para", {})
    dps = f"{dp['diff']:+.3f}" if dp else "—"
    lines.append(
        f"| {r['method']} | {r['lambda']} | {r['triplet_acc_anchor']:.3f} | {r['triplet_acc_para']:.3f} | "
        f"{r['mean_cos_anchor_para']:.3f} | {r['mean_cos_para_neg']:.3f} | {ib['recall_at_1']:.3f} | {dps} |"
    )

# reweight
lines += ["", "## 否定词位置加权池化（探索；chosen 在同一评测集上按 acc_para 选取，偏乐观）", "",
          "对 BGE，默认是 [CLS]；加权池化改为对 token 隐状态做加权平均，因此 w=1 也不等于默认 [CLS]。",
          "",
          "| 模型 | 数据 | 设置 | 权重 | acc_anchor | acc_para | cos(a,p) | 批内 R@1 |",
          "|---|---|---|---|---|---|---|---|"]
for model, evs in data["reweight"].items():
    for ename, runs in evs.items():
        for r in runs:
            if r["method"] == "default_pooling" or r.get("chosen"):
                ib = r["inbatch_para_retrieval"]
                lines.append(
                    f"| {model} | {ename} | {r['method']} | {r.get('weight')} | "
                    f"{r['triplet_acc_anchor']:.3f} | {r['triplet_acc_para']:.3f} | "
                    f"{r['mean_cos_anchor_para']:.3f} | {ib['recall_at_1']:.3f} |"
                )

lines += ["", "## 简要结论", "",
          "1. 交叉协议下，否定方向修正能大幅抬高审核子集上的 acc_para（bge-small-zh 从 0.056 升到约 0.69–0.81），"
          "「并非」切片的 acc_anchor 也可从 0.167 升到 0.917。",
          "2. project_out 会加重盲区，说明有用的是沿否定方向拉开，而不是抹掉该方向。",
          "3. 副作用真实存在：批内改写 R@1 与 cos(anchor, paraphrase) 下降；λ 越大，否定诊断越好、普通相似度越差。",
          "4. 否定词加权池化有帮助但弱于方向修正；审核子集上线索覆盖不全（negative 约 75%）会限制依赖线索的方法。",
          ""]

(D / "correction_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("wrote", D / "correction_summary.md")
