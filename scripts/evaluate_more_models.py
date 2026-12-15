"""在基线之上加入多语言小模型和另一个中文小模型，用同一套数据和同一指标对比。

复用 scripts/evaluate.py 的数据加载、指标和 bootstrap（种子 20261215，10000 次），不改写基线结果文件。

系统：
- bge-small-zh、bge-small-zh-int8：基线模型，同一进程重跑，用来核对基线数字。
- bge-base-zh（fp32、int8）：同系列更大的中文模型，[CLS] 池化。
- multilingual-e5-small（fp32、int8）：多语言模型，平均池化，输入加 "query: " 前缀（模型卡对对称任务的要求）。
- multilingual-e5-small-noprefix：同一模型不加前缀，检查前缀的影响。
- multilingual-minilm（fp32、int8）：sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2，平均池化。
- 字符 Jaccard、字符二元组 Dice：词面基线。

数据：自建中文模板（118）、negationminpairs 中文审核子集（107）、negationminpairs 中文全部候选（468）、
jina 英文 test（500）。

另做配对比较：在同一批样本上，对“新模型 acc_anchor − bge-small-zh acc_anchor”做配对 bootstrap。

用法：python scripts/evaluate_more_models.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate as ev  # noqa: E402
from zhneg.encode import CachedEncoder, OnnxSentenceEncoder  # noqa: E402

OUT = ROOT / "results" / "more_models"


class Model:
    def __init__(self, model: str, quantized: bool = False, prefix: str = "", suffix: str = ""):
        self.enc = CachedEncoder(OnnxSentenceEncoder(model, quantized=quantized, prefix=prefix))
        self.name = self.enc.name + suffix
        self.prefix = prefix

    def sim_matrix(self, rows):
        texts = [r[k] for r in rows for k in ("anchor", "paraphrase", "negative")]
        v = self.enc.encode(texts).reshape(len(rows), 3, -1)
        return (v[:, 0] * v[:, 1]).sum(1), (v[:, 0] * v[:, 2]).sum(1), (v[:, 1] * v[:, 2]).sum(1)


def encode_negquery(system, rows, neg_para):
    """与 evaluate.evaluate_negquery 相同的六个方向，但接受 Model。"""
    A = system.enc.encode([r["anchor"] for r in rows])
    P = system.enc.encode([r["paraphrase"] for r in rows])
    NA = system.enc.encode([r["negative"] for r in rows])
    NP = system.enc.encode(neg_para)
    rng = np.random.default_rng(ev.SEED)

    def acc(q, pos, neg):
        sp, sn = (q * pos).sum(1), (q * neg).sum(1)
        return np.where(sp > sn, 1.0, np.where(sp < sn, 0.0, 0.5)), sp, sn

    out = {"system": system.name, "n": len(rows)}
    settings = {
        "query_A__correct_P__distractor_negA": acc(A, P, NA),
        "query_A__correct_P__distractor_negP": acc(A, P, NP),
        "query_P__correct_A__distractor_negA": acc(P, A, NA),
        "query_negA__correct_negP__distractor_P": acc(NA, NP, P),
        "query_negA__correct_negP__distractor_A": acc(NA, NP, A),
        "query_negP__correct_negA__distractor_A": acc(NP, NA, A),
    }
    for k, (a, sp, sn) in settings.items():
        out[k] = {"acc": float(a.mean()), "ci95": ev.boot_ci(a, rng),
                  "mean_sim_correct": float(sp.mean()), "mean_sim_distractor": float(sn.mean())}
    return out


def acc_vec(s_pos, s_neg):
    return np.where(s_pos > s_neg, 1.0, np.where(s_pos < s_neg, 0.0, 0.5))


def paired(a: np.ndarray, b: np.ndarray):
    """mean(a-b) 及其配对 bootstrap 95% 区间；另给出双侧 bootstrap p 值（加 1 修正）。"""
    d = a - b
    rng = np.random.default_rng(ev.SEED)
    idx = rng.integers(0, len(d), size=(ev.N_BOOT, len(d)))
    boots = d[idx].mean(1)
    centered = boots - d.mean()
    p = (1 + np.sum(np.abs(centered) >= abs(d.mean()))) / (ev.N_BOOT + 1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_boot": float(p)}


def load_all_candidates():
    """negationminpairs 中文全部 468 条候选（未审核）。ev.load_negminpairs(False) 只返回审核过的 112 条，所以这里直接读候选文件。"""
    import json
    path = ROOT / "data/raw/negminpairs_zh_candidates.jsonl"
    rows = []
    for c in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        rows.append({"id": c["pair_id"], "group": c["changed"], "anchor": c["anchor"],
                     "paraphrase": c["entailment"], "negative": c["negative"]})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    datasets = {
        "zh_templates": ev.load_templates(),
        "zh_negminpairs_reviewed": ev.load_negminpairs(True),
        "zh_negminpairs_all_candidates": load_all_candidates(),
        "en_jina_negation_test": ev.load_jina(),
    }
    zh_systems = [
        Model("bge-small-zh"), Model("bge-small-zh", True),
        Model("bge-base-zh"), Model("bge-base-zh", True),
        Model("multilingual-e5-small", prefix="query: "), Model("multilingual-e5-small", True, prefix="query: "),
        Model("multilingual-e5-small", suffix="-noprefix"),
        Model("multilingual-minilm"), Model("multilingual-minilm", True),
    ]
    en_systems = [
        Model("bge-small-en"),
        Model("multilingual-e5-small", prefix="query: "), Model("multilingual-e5-small", True, prefix="query: "),
        Model("multilingual-e5-small", suffix="-noprefix"),
        Model("multilingual-minilm"), Model("multilingual-minilm", True),
    ]
    systems_for = {k: (en_systems if k.startswith("en_") else zh_systems) for k in datasets}
    lexical = [ev.LexicalSystem(ev.lexical_jaccard, "lexical-char-jaccard"),
               ev.LexicalSystem(ev.lexical_bigram_dice, "lexical-char-bigram-dice")]

    results = {}
    per_item_acc = {}
    for dname, rows in datasets.items():
        results[dname] = []
        per_item_acc[dname] = {}
        for s in systems_for[dname] + lexical:
            res, per_item = ev.evaluate(s, rows)
            res["system"] = s.name
            results[dname].append(res)
            s_ap = np.array([x["sim_anchor_para"] for x in per_item])
            s_an = np.array([x["sim_anchor_neg"] for x in per_item])
            s_pn = np.array([x["sim_para_neg"] for x in per_item])
            per_item_acc[dname][s.name] = (acc_vec(s_ap, s_an), acc_vec(s_ap, s_pn))
            with open(OUT / f"per_item__{dname}__{s.name}.jsonl", "w", encoding="utf-8") as f:
                for it in per_item:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
            print(f"{dname:28s} {s.name:34s} n={res['n']:4d} acc_anchor={res['triplet_acc_anchor']:.3f} "
                  f"acc_para={res['triplet_acc_para']:.3f} cos(a,p)={res['mean_cos_anchor_para']:.3f} "
                  f"cos(a,n)={res['mean_cos_anchor_neg']:.3f} cos(p,n)={res['mean_cos_para_neg']:.3f}", flush=True)

    # 与已发布基线核对
    base = json.loads((ROOT / "results/baseline_results.json").read_text(encoding="utf-8"))["results"]
    checks = []
    for dname in ("zh_templates", "zh_negminpairs_reviewed", "en_jina_negation_test"):
        for b in base[dname]:
            for r in results[dname]:
                if r["system"] == b["system"]:
                    checks.append({"dataset": dname, "system": b["system"],
                                   "baseline_acc_anchor": b["triplet_acc_anchor"], "rerun_acc_anchor": r["triplet_acc_anchor"],
                                   "baseline_acc_para": b["triplet_acc_para"], "rerun_acc_para": r["triplet_acc_para"],
                                   "match": abs(b["triplet_acc_anchor"] - r["triplet_acc_anchor"]) < 1e-9
                                   and abs(b["triplet_acc_para"] - r["triplet_acc_para"]) < 1e-9})
    for c in checks:
        print("baseline check", c)

    # 否定查询方向（自建模板）
    rows = datasets["zh_templates"]
    neg_para = ev.load_negated_paraphrases()
    assert len(neg_para) == len(rows)
    nq = [encode_negquery(s, rows, neg_para) for s in zh_systems]
    nq += [ev.evaluate_negquery_lexical(ev.lexical_jaccard, "lexical-char-jaccard", rows, neg_para),
           ev.evaluate_negquery_lexical(ev.lexical_bigram_dice, "lexical-char-bigram-dice", rows, neg_para)]
    for res in nq:
        print("negquery", res["system"])
        for k, v in res.items():
            if isinstance(v, dict):
                print(f"    {k:45s} acc={v['acc']:.3f}")
    results["zh_templates_negquery"] = nq

    # 配对比较：新模型 vs bge-small-zh（中文）或 bge-small-en（英文）
    comps = {}
    for dname in datasets:
        ref = "bge-small-en" if dname.startswith("en_") else "bge-small-zh"
        comps[dname] = {}
        for name, (aa, ap) in per_item_acc[dname].items():
            if name == ref:
                continue
            comps[dname][name] = {"ref": ref,
                                  "acc_anchor": paired(aa, per_item_acc[dname][ref][0]),
                                  "acc_para": paired(ap, per_item_acc[dname][ref][1])}
            c = comps[dname][name]
            print(f"paired {dname:28s} {name:34s} - {ref}: d_acc_anchor={c['acc_anchor']['diff']:+.3f} "
                  f"[{c['acc_anchor']['ci95'][0]:+.3f},{c['acc_anchor']['ci95'][1]:+.3f}] p={c['acc_anchor']['p_boot']:.4f}; "
                  f"d_acc_para={c['acc_para']['diff']:+.3f} [{c['acc_para']['ci95'][0]:+.3f},{c['acc_para']['ci95'][1]:+.3f}]")

    import onnxruntime, tokenizers
    meta = {"seed": ev.SEED, "n_boot": ev.N_BOOT, "numpy": np.__version__,
            "onnxruntime": onnxruntime.__version__, "tokenizers": tokenizers.__version__,
            "python": platform.python_version(), "elapsed_sec": round(time.time() - t0, 1)}
    with open(OUT / "more_models_results.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results, "baseline_checks": checks, "paired_comparisons": comps},
                  f, ensure_ascii=False, indent=2)
    print("elapsed", meta["elapsed_sec"], "s")


if __name__ == "__main__":
    main()
