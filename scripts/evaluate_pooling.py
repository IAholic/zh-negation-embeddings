"""池化方式对照：同一个模型只换池化方式（[CLS] 或平均池化），看否定敏感性是否随之改变。

背景：多模型对比中，paraphrase-multilingual-MiniLM（平均池化）在“正确句与否定句只差否定词”的
acc_para 上明显高于 bge-small-zh（[CLS] 池化）。两者的池化方式、训练目标和词表都不同，
这里固定模型权重，只改变池化方式，作为其中一个因素的对照。

复用 scripts/evaluate.py 的数据加载、指标和 bootstrap（种子 20261215，10000 次），
以及 scripts/evaluate_more_models.py 的配对比较和全部候选加载。不改写已有结果文件。

系统（每个模型两种池化）：
- bge-small-zh、bge-base-zh：默认 [CLS]，对照平均池化。
- multilingual-minilm、multilingual-e5-small（加 "query: " 前缀）：默认平均池化，对照 [CLS]。
名称后缀 -cls / -mean 表示本次使用的池化；不带后缀的是模型默认池化。

用法：python scripts/evaluate_pooling.py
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
import evaluate_more_models as mm  # noqa: E402
from zhneg.encode import POOLING, CachedEncoder, OnnxSentenceEncoder  # noqa: E402

OUT = ROOT / "results" / "pooling"


class PoolModel(mm.Model):
    def __init__(self, model: str, pooling: str, prefix: str = ""):
        self.enc = CachedEncoder(OnnxSentenceEncoder(model, prefix=prefix, pooling=pooling))
        self.model = model
        self.pooling = pooling
        self.default = POOLING[model]
        self.name = model + ("" if pooling == self.default else f"-{pooling}")
        self.prefix = prefix

    def vectors(self, texts):
        return self.enc.encode(texts)


MODELS = [("bge-small-zh", ""), ("bge-base-zh", ""), ("multilingual-minilm", ""), ("multilingual-e5-small", "query: ")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    datasets = {
        "zh_templates": ev.load_templates(),
        "zh_negminpairs_reviewed": ev.load_negminpairs(True),
        "zh_negminpairs_all_candidates": mm.load_all_candidates(),
        "en_jina_negation_test": ev.load_jina(),
    }
    systems = []
    for model, prefix in MODELS:
        for pooling in ("cls", "mean"):
            systems.append(PoolModel(model, pooling, prefix))
    zh_systems = systems
    en_names = {"multilingual-minilm", "multilingual-e5-small"}

    results, per_item_acc, pool_agreement = {}, {}, {}
    for dname, rows in datasets.items():
        results[dname] = []
        per_item_acc[dname] = {}
        pool_agreement[dname] = {}
        vecs = {}
        for s in systems:
            if dname.startswith("en_") and s.model not in en_names:
                continue
            res, per_item = ev.evaluate(s, rows)
            res["system"] = s.name
            res["model"] = s.model
            res["pooling"] = s.pooling
            res["is_default_pooling"] = s.pooling == s.default
            results[dname].append(res)
            s_ap = np.array([x["sim_anchor_para"] for x in per_item])
            s_an = np.array([x["sim_anchor_neg"] for x in per_item])
            s_pn = np.array([x["sim_para_neg"] for x in per_item])
            per_item_acc[dname][s.name] = (mm.acc_vec(s_ap, s_an), mm.acc_vec(s_ap, s_pn))
            with open(OUT / f"per_item__{dname}__{s.name}.jsonl", "w", encoding="utf-8") as f:
                for it in per_item:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
            texts = list(dict.fromkeys(r[k] for r in rows for k in ("anchor", "paraphrase", "negative")))
            vecs[s.name] = (texts, s.vectors(texts))
            print(f"{dname:28s} {s.name:28s} pooling={s.pooling:4s} n={res['n']:4d} "
                  f"acc_anchor={res['triplet_acc_anchor']:.3f} acc_para={res['triplet_acc_para']:.3f} "
                  f"cos(a,p)={res['mean_cos_anchor_para']:.3f} cos(a,n)={res['mean_cos_anchor_neg']:.3f} "
                  f"cos(p,n)={res['mean_cos_para_neg']:.3f}", flush=True)
        # 同一句话在两种池化下的向量余弦（衡量两种池化给出的表示差多少）
        for model, _ in MODELS:
            if dname.startswith("en_") and model not in en_names:
                continue
            a = model
            b = model + ("-mean" if POOLING[model] == "cls" else "-cls")
            ta, va = vecs[a]
            tb, vb = vecs[b]
            assert ta == tb
            pool_agreement[dname][model] = {"n_texts": len(ta), "mean_cos_cls_vs_mean": float((va * vb).sum(1).mean())}
            print(f"  agreement {dname} {model}: cos(cls, mean) = {pool_agreement[dname][model]['mean_cos_cls_vs_mean']:.3f}")

    # 与多模型对比结果核对：默认池化的数字应与 results/more_models/more_models_results.json 一致
    prev = json.loads((ROOT / "results/more_models/more_models_results.json").read_text(encoding="utf-8"))["results"]
    checks = []
    for dname in datasets:
        for p in prev[dname]:
            for r in results[dname]:
                if r["system"] == p["system"]:
                    checks.append({"dataset": dname, "system": r["system"],
                                   "previous_acc_anchor": p["triplet_acc_anchor"], "rerun_acc_anchor": r["triplet_acc_anchor"],
                                   "previous_acc_para": p["triplet_acc_para"], "rerun_acc_para": r["triplet_acc_para"],
                                   "match": abs(p["triplet_acc_anchor"] - r["triplet_acc_anchor"]) < 1e-9
                                   and abs(p["triplet_acc_para"] - r["triplet_acc_para"]) < 1e-9})
    for c in checks:
        print("previous check", c["dataset"], c["system"], c["match"])

    # 否定查询方向（自建模板）
    rows = datasets["zh_templates"]
    neg_para = ev.load_negated_paraphrases()
    assert len(neg_para) == len(rows)
    nq = [mm.encode_negquery(s, rows, neg_para) for s in zh_systems]
    for res in nq:
        print("negquery", res["system"], " ".join(f"{v['acc']:.3f}" for v in res.values() if isinstance(v, dict)))
    results["zh_templates_negquery"] = nq

    # 配对比较：同一模型，非默认池化 − 默认池化
    comps = {}
    for dname in datasets:
        comps[dname] = {}
        for model, _ in MODELS:
            alt = model + ("-mean" if POOLING[model] == "cls" else "-cls")
            if model not in per_item_acc[dname]:
                continue
            comps[dname][model] = {
                "default_pooling": POOLING[model],
                "alt": alt,
                "acc_anchor": mm.paired(per_item_acc[dname][alt][0], per_item_acc[dname][model][0]),
                "acc_para": mm.paired(per_item_acc[dname][alt][1], per_item_acc[dname][model][1]),
            }
            c = comps[dname][model]
            print(f"paired {dname:28s} {alt:28s} - {model:22s}: d_acc_anchor={c['acc_anchor']['diff']:+.3f} "
                  f"[{c['acc_anchor']['ci95'][0]:+.3f},{c['acc_anchor']['ci95'][1]:+.3f}] p={c['acc_anchor']['p_boot']:.4f}; "
                  f"d_acc_para={c['acc_para']['diff']:+.3f} [{c['acc_para']['ci95'][0]:+.3f},{c['acc_para']['ci95'][1]:+.3f}] "
                  f"p={c['acc_para']['p_boot']:.4f}")

    import onnxruntime, tokenizers
    meta = {"seed": ev.SEED, "n_boot": ev.N_BOOT, "numpy": np.__version__,
            "onnxruntime": onnxruntime.__version__, "tokenizers": tokenizers.__version__,
            "python": platform.python_version(), "elapsed_sec": round(time.time() - t0, 1)}
    with open(OUT / "pooling_results.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results, "pooling_agreement": pool_agreement,
                   "previous_checks": checks, "paired_comparisons": comps}, f, ensure_ascii=False, indent=2)
    print("elapsed", meta["elapsed_sec"], "s")


if __name__ == "__main__":
    main()
