"""否定敏感性基线评测。

三元组格式：anchor / paraphrase（与 anchor 同义或被 anchor 蕴含）/ negative（与 anchor 矛盾，且与 paraphrase 主要差别在否定）。

指标：
- triplet_acc_anchor：cos(anchor, paraphrase) > cos(anchor, negative) 的比例。
- triplet_acc_para：cos(paraphrase, anchor) > cos(paraphrase, negative) 的比例。
  在 jina 数据中，negative 与 paraphrase 句法非常接近，这一项更难。
- mean_cos_anchor_para / mean_cos_anchor_neg / mean_cos_para_neg：平均余弦相似度。
- triplet_acc_negquery（仅自建模板，另写了改写句的否定形式 ¬P）：
  查询为否定句 ¬A 时，cos(¬A, ¬P) > cos(¬A, P) 的比例；
  以及查询为 P 时，cos(P, A) > cos(P, ¬A) 的比例（即 triplet_acc_para）。
- 置信区间：按样本 bootstrap（10000 次，种子 20261215）的 95% 百分位区间。

用法：
  python scripts/evaluate.py            # 运行全部数据集与系统
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEED = 20261215
N_BOOT = 10000


# ---------- 数据 ----------

def load_templates():
    rows = []
    with open(ROOT / "data/templates/zh_negation_templates.tsv", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            t, a, p, n = line.rstrip("\n").split("\t")
            rows.append({"id": f"tmpl-{len(rows)+1:03d}", "group": t, "anchor": a, "paraphrase": p, "negative": n})
    return rows


def load_negated_paraphrases():
    path = ROOT / "data/templates/zh_negation_templates_negated_paraphrase.txt"
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_negminpairs(reviewed_only=True):
    cand_path = ROOT / "data/raw/negminpairs_zh_candidates.jsonl"
    if not cand_path.exists():
        raise FileNotFoundError("请先运行 scripts/download_data.sh 和 scripts/prepare_negminpairs.py")
    cands = {r["pair_id"]: r for r in map(json.loads, cand_path.read_text(encoding="utf-8").splitlines())}
    rows = []
    with open(ROOT / "data/derived/negminpairs_zh_review.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if reviewed_only and r["decision"] != "keep":
                continue
            c = cands[r["pair_id"]]
            rows.append({"id": c["pair_id"], "group": c["changed"], "anchor": c["anchor"],
                         "paraphrase": c["entailment"], "negative": c["negative"]})
    return rows


def load_jina():
    rows = []
    with open(ROOT / "data/raw/jina_negation_eval.tsv", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            rows.append({"id": f"jina-{i:03d}", "group": "en", "anchor": r["anchor"],
                         "paraphrase": r["entailment"], "negative": r["negative"]})
    return rows


# ---------- 相似度系统 ----------

def _chars(s: str) -> list[str]:
    return [c for c in s.lower() if c.isalnum()]


def lexical_jaccard(a: str, b: str) -> float:
    sa, sb = set(_chars(a)), set(_chars(b))
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


def lexical_bigram_dice(a: str, b: str) -> float:
    def grams(s):
        cs = _chars(s)
        return set(zip(cs, cs[1:])) if len(cs) > 1 else set(cs)
    ga, gb = grams(a), grams(b)
    return 2 * len(ga & gb) / (len(ga) + len(gb)) if ga or gb else 0.0


class DenseSystem:
    def __init__(self, model: str, quantized: bool = False):
        from zhneg.encode import CachedEncoder, OnnxSentenceEncoder
        self.enc = CachedEncoder(OnnxSentenceEncoder(model, quantized=quantized))
        self.name = self.enc.name

    def sim_matrix(self, rows):
        texts = [r[k] for r in rows for k in ("anchor", "paraphrase", "negative")]
        v = self.enc.encode(texts).reshape(len(rows), 3, -1)
        a, p, n = v[:, 0], v[:, 1], v[:, 2]
        return (a * p).sum(1), (a * n).sum(1), (p * n).sum(1)


class LexicalSystem:
    def __init__(self, fn, name):
        self.fn, self.name = fn, name

    def sim_matrix(self, rows):
        f = self.fn
        return (np.array([f(r["anchor"], r["paraphrase"]) for r in rows]),
                np.array([f(r["anchor"], r["negative"]) for r in rows]),
                np.array([f(r["paraphrase"], r["negative"]) for r in rows]))


# ---------- 统计 ----------

def boot_ci(values: np.ndarray, rng) -> tuple[float, float]:
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(system, rows):
    s_ap, s_an, s_pn = system.sim_matrix(rows)
    # 平局记 0.5
    acc_anchor = np.where(s_ap > s_an, 1.0, np.where(s_ap < s_an, 0.0, 0.5))
    acc_para = np.where(s_ap > s_pn, 1.0, np.where(s_ap < s_pn, 0.0, 0.5))
    rng = np.random.default_rng(SEED)
    res = {
        "system": system.name,
        "n": len(rows),
        "triplet_acc_anchor": float(acc_anchor.mean()),
        "triplet_acc_anchor_ci95": boot_ci(acc_anchor, rng),
        "triplet_acc_para": float(acc_para.mean()),
        "triplet_acc_para_ci95": boot_ci(acc_para, rng),
        "ties_anchor": int((s_ap == s_an).sum()),
        "mean_cos_anchor_para": float(s_ap.mean()),
        "mean_cos_anchor_neg": float(s_an.mean()),
        "mean_cos_para_neg": float(s_pn.mean()),
        "mean_diff_para_minus_neg": float((s_ap - s_an).mean()),
        "mean_diff_para_minus_neg_ci95": boot_ci(s_ap - s_an, rng),
        "frac_neg_pair_above_0.8": float((s_an > 0.8).mean()),
    }
    per_item = [{"id": r["id"], "group": r["group"], "sim_anchor_para": float(x), "sim_anchor_neg": float(y),
                 "sim_para_neg": float(z)} for r, x, y, z in zip(rows, s_ap, s_an, s_pn)]
    groups = {}
    for g in sorted({r["group"] for r in rows}):
        m = np.array([r["group"] == g for r in rows])
        if m.sum() >= 5:
            groups[g] = {"n": int(m.sum()), "triplet_acc_anchor": float(acc_anchor[m].mean()),
                         "mean_cos_anchor_para": float(s_ap[m].mean()), "mean_cos_anchor_neg": float(s_an[m].mean())}
    res["by_group"] = groups
    return res, per_item


def evaluate_negquery(system, rows, neg_para):
    """四个方向的三元组准确率，模板数据专用。
    A=锚句（肯定），P=改写，¬A=锚句的否定，¬P=改写的否定。
    """
    A = system_encode(system, [r["anchor"] for r in rows])
    P = system_encode(system, [r["paraphrase"] for r in rows])
    NA = system_encode(system, [r["negative"] for r in rows])
    NP = system_encode(system, neg_para)
    def acc(q, pos, neg):
        sp, sn = (q * pos).sum(1), (q * neg).sum(1)
        return np.where(sp > sn, 1.0, np.where(sp < sn, 0.0, 0.5)), sp, sn
    rng = np.random.default_rng(SEED)
    out = {"system": system.name, "n": len(rows)}
    settings = {
        # 查询为肯定句 A：正确 P，干扰 ¬A（¬A 与 A 字面接近）
        "query_A__correct_P__distractor_negA": acc(A, P, NA),
        # 查询为肯定句 A：正确 P，干扰 ¬P（¬P 与 P 字面接近）
        "query_A__correct_P__distractor_negP": acc(A, P, NP),
        # 查询为改写 P：正确 A，干扰 ¬A
        "query_P__correct_A__distractor_negA": acc(P, A, NA),
        # 查询为否定句 ¬A：正确 ¬P，干扰 P
        "query_negA__correct_negP__distractor_P": acc(NA, NP, P),
        # 查询为否定句 ¬A：正确 ¬P，干扰 A（A 与 ¬A 字面接近）
        "query_negA__correct_negP__distractor_A": acc(NA, NP, A),
        # 查询为 ¬P：正确 ¬A，干扰 A
        "query_negP__correct_negA__distractor_A": acc(NP, NA, A),
    }
    for k, (a, sp, sn) in settings.items():
        out[k] = {"acc": float(a.mean()), "ci95": boot_ci(a, rng),
                  "mean_sim_correct": float(sp.mean()), "mean_sim_distractor": float(sn.mean())}
    return out


def system_encode(system, texts):
    if isinstance(system, DenseSystem):
        return system.enc.encode(texts)
    raise TypeError("negquery evaluation is implemented for dense systems; lexical handled separately")


def lexical_encode_sim(fn, xs, ys):
    return np.array([fn(x, y) for x, y in zip(xs, ys)])


def evaluate_negquery_lexical(fn, name, rows, neg_para):
    A = [r["anchor"] for r in rows]; P = [r["paraphrase"] for r in rows]
    NA = [r["negative"] for r in rows]; NP = neg_para
    rng = np.random.default_rng(SEED)
    def acc(q, pos, neg):
        sp, sn = lexical_encode_sim(fn, q, pos), lexical_encode_sim(fn, q, neg)
        return np.where(sp > sn, 1.0, np.where(sp < sn, 0.0, 0.5)), sp, sn
    out = {"system": name, "n": len(rows)}
    settings = {
        "query_A__correct_P__distractor_negA": acc(A, P, NA),
        "query_A__correct_P__distractor_negP": acc(A, P, NP),
        "query_P__correct_A__distractor_negA": acc(P, A, NA),
        "query_negA__correct_negP__distractor_P": acc(NA, NP, P),
        "query_negA__correct_negP__distractor_A": acc(NA, NP, A),
        "query_negP__correct_negA__distractor_A": acc(NP, NA, A),
    }
    for k, (a, sp, sn) in settings.items():
        out[k] = {"acc": float(a.mean()), "ci95": boot_ci(a, rng),
                  "mean_sim_correct": float(sp.mean()), "mean_sim_distractor": float(sn.mean())}
    return out


def main():
    outdir = ROOT / "results"
    outdir.mkdir(exist_ok=True)
    datasets = {
        "zh_templates": load_templates(),
        "zh_negminpairs_reviewed": load_negminpairs(True),
        "en_jina_negation_test": load_jina(),
    }
    systems_for = {
        "zh_templates": [DenseSystem("bge-small-zh"), DenseSystem("bge-small-zh", True)],
        "zh_negminpairs_reviewed": [DenseSystem("bge-small-zh"), DenseSystem("bge-small-zh", True)],
        "en_jina_negation_test": [DenseSystem("bge-small-en"), DenseSystem("bge-small-en", True)],
    }
    all_results = {}
    for dname, rows in datasets.items():
        systems = systems_for[dname] + [LexicalSystem(lexical_jaccard, "lexical-char-jaccard"),
                                        LexicalSystem(lexical_bigram_dice, "lexical-char-bigram-dice")]
        all_results[dname] = []
        for s in systems:
            res, per_item = evaluate(s, rows)
            all_results[dname].append(res)
            with open(outdir / f"per_item__{dname}__{s.name}.jsonl", "w", encoding="utf-8") as f:
                for it in per_item:
                    # 公开数据的逐条结果只保留 ID 和分数，不写入原句
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
            print(f"{dname:26s} {s.name:26s} n={res['n']:4d} acc_anchor={res['triplet_acc_anchor']:.3f} "
                  f"acc_para={res['triplet_acc_para']:.3f} cos(a,p)={res['mean_cos_anchor_para']:.3f} "
                  f"cos(a,n)={res['mean_cos_anchor_neg']:.3f} cos(p,n)={res['mean_cos_para_neg']:.3f}")
    # 自建模板：加入改写句的否定形式，检查“查询本身是否定句”时的表现
    neg_para = load_negated_paraphrases()
    rows = datasets["zh_templates"]
    assert len(neg_para) == len(rows), (len(neg_para), len(rows))
    nq = [evaluate_negquery(DenseSystem("bge-small-zh"), rows, neg_para),
          evaluate_negquery(DenseSystem("bge-small-zh", True), rows, neg_para),
          evaluate_negquery_lexical(lexical_jaccard, "lexical-char-jaccard", rows, neg_para),
          evaluate_negquery_lexical(lexical_bigram_dice, "lexical-char-bigram-dice", rows, neg_para)]
    for res in nq:
        print("negquery", res["system"])
        for k, v in res.items():
            if isinstance(v, dict):
                print(f"    {k:45s} acc={v['acc']:.3f} ci=[{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] "
                      f"sim_correct={v['mean_sim_correct']:.3f} sim_distractor={v['mean_sim_distractor']:.3f}")
    all_results["zh_templates_negquery"] = nq

    meta = {"seed": SEED, "n_boot": N_BOOT, "numpy": np.__version__}
    try:
        import onnxruntime, tokenizers
        meta.update({"onnxruntime": onnxruntime.__version__, "tokenizers": tokenizers.__version__})
    except Exception:
        pass
    with open(outdir / "baseline_results.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": all_results}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
