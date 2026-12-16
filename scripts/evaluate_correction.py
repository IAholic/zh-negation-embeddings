"""训练无关的否定修正：否定方向估计与否定词加权池化。

做法：
1. 从一组「肯定句 / 其否定句」估计否定方向 d = normalize(mean(emb(neg) - emb(pos)))。
2. 在另一组数据上评测（交叉数据，避免用同一批样本既估方向又调参再报告）。
3. 三种基于 d 的修正（λ 为强度）：
   - add_neg：仅当句中含否定线索时，e' = normalize(e + λ d)
   - bipolar：含否定线索则 +λ d，否则 −λ d，再归一化
   - project_out：e' = normalize(e − ⟨e, d⟩ d)（去掉沿 d 的分量；预期会更难区分正否）
4. 另试否定词位置加权池化（不依赖 d）：对与否定线索重叠的 token 提高池化权重，再做加权平均。
5. 副作用：仓库内没有普通中文检索语料。用两组就近对照——
   (a) mean cos(anchor, paraphrase) 是否下降；
   (b) 批内改写检索：每个 anchor 在全部 paraphrase 中找自己的那条，看 Recall@1 / MRR。

复用 scripts/evaluate.py 的数据加载与 bootstrap（种子 20261215，10000 次）。
不改写 results/ 下已有基线 / 多模型 / 池化结果文件。

用法：python scripts/evaluate_correction.py
"""
from __future__ import annotations

import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate as ev  # noqa: E402
from zhneg.encode import CachedEncoder, OnnxSentenceEncoder, MODEL_DIRS, PAD, POOLING  # noqa: E402

OUT = ROOT / "results" / "correction"

# 中文否定线索：长的在前，避免「并非」被拆成「非」
ZH_CUES = ["并非", "不是", "没有", "无法", "不会", "不能", "不该", "不要", "不用", "没", "未", "无", "非", "别", "勿", "莫", "否", "不"]
# 英文（jina 对照用，本实验主报告仍以中文交叉为主）
EN_CUES = ["n't", "not", "never", "neither", "nobody", "nothing", "nowhere", "nor", "without", "no"]

LAMBDAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
REWEIGHTS = [1.0, 2.0, 3.0, 5.0, 8.0]


def has_negation(text: str, lang: str = "zh") -> bool:
    cues = ZH_CUES if lang == "zh" else EN_CUES
    t = text.lower() if lang == "en" else text
    return any(c in t for c in cues)


def cue_char_spans(text: str, lang: str = "zh") -> list[tuple[int, int]]:
    """返回互不重叠的否定线索字符区间（贪心：从左到右匹配最长线索）。"""
    cues = ZH_CUES if lang == "zh" else EN_CUES
    t = text.lower() if lang == "en" else text
    spans = []
    i = 0
    while i < len(t):
        hit = None
        for c in cues:
            if lang == "en":
                # 英文按词边界粗匹配
                if c.startswith("'"):
                    if t[i:].startswith(c):
                        hit = c
                        break
                else:
                    if t[i:i + len(c)] == c:
                        # 简单边界：前后非字母
                        left_ok = i == 0 or not t[i - 1].isalpha()
                        right_ok = i + len(c) >= len(t) or not t[i + len(c)].isalpha()
                        if left_ok and right_ok:
                            hit = c
                            break
            else:
                if t[i:i + len(c)] == c:
                    hit = c
                    break
        if hit:
            spans.append((i, i + len(hit)))
            i += len(hit)
        else:
            i += 1
    return spans


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def apply_direction(vecs: np.ndarray, texts: list[str], d: np.ndarray, method: str, lam: float, lang: str) -> np.ndarray:
    """对一批已 L2 归一化的向量做方向修正。"""
    if method == "baseline" or lam == 0.0 and method != "project_out":
        if method == "baseline":
            return vecs
        if method != "project_out":
            return vecs
    out = vecs.copy()
    d = d.astype(np.float32)
    for i, t in enumerate(texts):
        neg = has_negation(t, lang)
        if method == "add_neg":
            if neg:
                out[i] = out[i] + lam * d
        elif method == "bipolar":
            out[i] = out[i] + lam * (1.0 if neg else -1.0) * d
        elif method == "project_out":
            proj = float(np.dot(out[i], d))
            out[i] = out[i] - proj * d
        else:
            raise ValueError(method)
    return l2(out)


class EncoderBundle:
    """包装 OnnxSentenceEncoder，额外支持按 token 加权平均池化。"""

    def __init__(self, model: str, prefix: str = ""):
        self.base = OnnxSentenceEncoder(model, quantized=False, prefix=prefix)
        self.name = self.base.name + ("" if not prefix else "")
        if prefix:
            # evaluate_more 里 e5 的 name 不含 prefix 标记；这里与默认一致
            pass
        self.prefix = prefix
        self.model = model
        self.cache: dict[str, np.ndarray] = {}
        self.hidden_cache: dict[str, tuple[np.ndarray, list[tuple[int, int]], np.ndarray]] = {}

    def encode_default(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            vecs = self.base.encode(missing)
            for t, v in zip(missing, vecs):
                self.cache[t] = v
        return np.stack([self.cache[t] for t in texts])

    def _run_hidden(self, text: str):
        if text in self.hidden_cache:
            return self.hidden_cache[text]
        batch = [self.prefix + text]
        enc = self.base.tokenizer.encode_batch(batch)[0]
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.base.input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self.base.session.run(None, feed)[0][0]  # (seq, dim)
        offsets = list(enc.offsets)
        self.hidden_cache[text] = (hidden.astype(np.float32), offsets, mask[0])
        return self.hidden_cache[text]

    def encode_reweight(self, texts: list[str], weight: float, lang: str) -> np.ndarray:
        out = []
        pref_len = len(self.prefix)
        for text in texts:
            hidden, offsets, mask = self._run_hidden(text)
            spans = cue_char_spans(text, lang)
            # offsets 相对的是 prefix+text；把线索区间平移
            spans_pref = [(s + pref_len, e + pref_len) for s, e in spans]
            weights = []
            for j, (a, b) in enumerate(offsets):
                if mask[j] == 0 or a == b:  # pad 或特殊空偏移
                    weights.append(0.0)
                    continue
                # 是否与任一否定区间重叠（在原文上的区间）
                overlap = any(not (b <= s or a >= e) for s, e in spans_pref)
                # 若 prefix 段，不加权
                if b <= pref_len:
                    weights.append(1.0)
                else:
                    weights.append(weight if overlap else 1.0)
            w = np.array(weights, dtype=np.float32)
            if w.sum() < 1e-9:
                vec = hidden[0]
            else:
                vec = (hidden * w[:, None]).sum(0) / w.sum()
            out.append(l2(vec[None, :])[0])
        return np.stack(out)


def estimate_direction(enc: EncoderBundle, pairs: list[tuple[str, str]]) -> dict:
    """pairs: (positive/affirmative, negated)。返回单位方向与诊断量。"""
    if not pairs:
        raise ValueError("empty pairs for direction estimate")
    pos = enc.encode_default([p for p, _ in pairs])
    neg = enc.encode_default([n for _, n in pairs])
    diffs = neg - pos
    mean_diff = diffs.mean(0)
    d = l2(mean_diff[None, :])[0]
    # 一致性：每条差分与 d 的余弦
    diff_norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    unit_diffs = diffs / np.clip(diff_norms, 1e-12, None)
    align = (unit_diffs * d).sum(1)
    return {
        "n_pairs": len(pairs),
        "direction": d,
        "mean_diff_norm": float(np.linalg.norm(mean_diff)),
        "mean_pair_diff_norm": float(np.linalg.norm(diffs, axis=1).mean()),
        "mean_align_cos": float(align.mean()),
        "frac_align_cos_gt_0.1": float((align > 0.1).mean()),
        "mean_cos_pos_neg_before": float((pos * neg).sum(1).mean()),
    }


def build_pairs_templates(rows, neg_para) -> list[tuple[str, str]]:
    pairs = [(r["anchor"], r["negative"]) for r in rows]
    pairs += [(r["paraphrase"], np_) for r, np_ in zip(rows, neg_para)]
    return pairs


def build_pairs_negmin(rows) -> list[tuple[str, str]]:
    # paraphrase 与 negative 主要差在否定
    return [(r["paraphrase"], r["negative"]) for r in rows]


def metrics_from_sims(s_ap, s_an, s_pn, rows):
    acc_anchor = np.where(s_ap > s_an, 1.0, np.where(s_ap < s_an, 0.0, 0.5))
    acc_para = np.where(s_ap > s_pn, 1.0, np.where(s_ap < s_pn, 0.0, 0.5))
    rng = np.random.default_rng(ev.SEED)
    res = {
        "n": len(rows),
        "triplet_acc_anchor": float(acc_anchor.mean()),
        "triplet_acc_anchor_ci95": ev.boot_ci(acc_anchor, rng),
        "triplet_acc_para": float(acc_para.mean()),
        "triplet_acc_para_ci95": ev.boot_ci(acc_para, rng),
        "mean_cos_anchor_para": float(s_ap.mean()),
        "mean_cos_anchor_neg": float(s_an.mean()),
        "mean_cos_para_neg": float(s_pn.mean()),
        "acc_anchor_vec": acc_anchor,
        "acc_para_vec": acc_para,
    }
    groups = {}
    for g in sorted({r["group"] for r in rows}):
        m = np.array([r["group"] == g for r in rows])
        if m.sum() >= 5:
            groups[g] = {
                "n": int(m.sum()),
                "triplet_acc_anchor": float(acc_anchor[m].mean()),
                "triplet_acc_para": float(acc_para[m].mean()),
                "mean_cos_anchor_para": float(s_ap[m].mean()),
                "mean_cos_anchor_neg": float(s_an[m].mean()),
                "mean_cos_para_neg": float(s_pn[m].mean()),
            }
    res["by_group"] = groups
    return res


def inbatch_paraphrase_retrieval(A: np.ndarray, P: np.ndarray) -> dict:
    """每个 anchor 在全部 paraphrase 中检索自己的那条。"""
    # scores[i,j] = cos(A_i, P_j)
    scores = A @ P.T
    n = scores.shape[0]
    ranks = []
    for i in range(n):
        order = np.argsort(-scores[i])
        rank = int(np.where(order == i)[0][0]) + 1
        ranks.append(rank)
    ranks = np.array(ranks)
    return {
        "n": n,
        "recall_at_1": float((ranks == 1).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "mean_rank": float(ranks.mean()),
    }


def evaluate_vectors(A, P, N, rows):
    s_ap = (A * P).sum(1)
    s_an = (A * N).sum(1)
    s_pn = (P * N).sum(1)
    res = metrics_from_sims(s_ap, s_an, s_pn, rows)
    res["inbatch_para_retrieval"] = inbatch_paraphrase_retrieval(A, P)
    return res, s_ap, s_an, s_pn


def load_all_candidates():
    path = ROOT / "data/raw/negminpairs_zh_candidates.jsonl"
    rows = []
    for c in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        rows.append({
            "id": c["pair_id"], "group": c["changed"], "anchor": c["anchor"],
            "paraphrase": c["entailment"], "negative": c["negative"],
        })
    return rows


def paired_delta(a: np.ndarray, b: np.ndarray):
    d = a - b
    rng = np.random.default_rng(ev.SEED)
    idx = rng.integers(0, len(d), size=(ev.N_BOOT, len(d)))
    boots = d[idx].mean(1)
    centered = boots - d.mean()
    p = (1 + np.sum(np.abs(centered) >= abs(d.mean()))) / (ev.N_BOOT + 1)
    return {
        "diff": float(d.mean()),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "p_boot": float(p),
    }


def pick_lambda(grid_results: list[dict], key_acc="triplet_acc_para", secondary="triplet_acc_anchor"):
    """在估计集上选 λ：先最大化 key_acc，再最大化 secondary，再取较小 λ。"""
    best = None
    for r in grid_results:
        if r["lambda"] == 0.0 and r["method"] != "project_out":
            # 0 等价 baseline，仍参与比较
            pass
        score = (r[key_acc], r[secondary], -r["lambda"])
        if best is None or score > (best[key_acc], best[secondary], -best["lambda"]):
            best = r
    return best


def run_direction_protocol(enc: EncoderBundle, model_label: str, fit_name: str, fit_pairs, fit_rows_for_tune,
                           eval_specs: list[tuple[str, list, str]], lang_fit="zh"):
    """估 d，在 fit_rows_for_tune 上扫 λ，再应用到各 eval 集。"""
    dir_info = estimate_direction(enc, fit_pairs)
    d = dir_info["direction"]
    dir_meta = {k: v for k, v in dir_info.items() if k != "direction"}
    dir_meta["fit_set"] = fit_name
    dir_meta["model"] = model_label

    # 在 fit 调参集上扫 λ（用三元组指标）
    methods = ["add_neg", "bipolar", "project_out"]
    tune_rows = fit_rows_for_tune
    A0 = enc.encode_default([r["anchor"] for r in tune_rows])
    P0 = enc.encode_default([r["paraphrase"] for r in tune_rows])
    N0 = enc.encode_default([r["negative"] for r in tune_rows])
    texts_a = [r["anchor"] for r in tune_rows]
    texts_p = [r["paraphrase"] for r in tune_rows]
    texts_n = [r["negative"] for r in tune_rows]

    tune_grid = []
    # baseline once
    base_tune, _, _, _ = evaluate_vectors(A0, P0, N0, tune_rows)
    tune_grid.append({
        "method": "baseline", "lambda": 0.0,
        "triplet_acc_anchor": base_tune["triplet_acc_anchor"],
        "triplet_acc_para": base_tune["triplet_acc_para"],
        "mean_cos_anchor_para": base_tune["mean_cos_anchor_para"],
        "mean_cos_para_neg": base_tune["mean_cos_para_neg"],
        "inbatch_recall_at_1": base_tune["inbatch_para_retrieval"]["recall_at_1"],
        "inbatch_mrr": base_tune["inbatch_para_retrieval"]["mrr"],
    })
    for method in methods:
        for lam in LAMBDAS:
            if method != "project_out" and lam == 0.0:
                continue
            if method == "project_out" and lam != 0.0:
                # project_out 无 λ，只跑一次
                if lam != LAMBDAS[0]:
                    continue
                lam_eff = 0.0
            else:
                lam_eff = lam
            A = apply_direction(A0, texts_a, d, method, lam_eff, lang_fit)
            P = apply_direction(P0, texts_p, d, method, lam_eff, lang_fit)
            N = apply_direction(N0, texts_n, d, method, lam_eff, lang_fit)
            m, _, _, _ = evaluate_vectors(A, P, N, tune_rows)
            tune_grid.append({
                "method": method, "lambda": lam_eff if method != "project_out" else None,
                "triplet_acc_anchor": m["triplet_acc_anchor"],
                "triplet_acc_para": m["triplet_acc_para"],
                "mean_cos_anchor_para": m["mean_cos_anchor_para"],
                "mean_cos_para_neg": m["mean_cos_para_neg"],
                "inbatch_recall_at_1": m["inbatch_para_retrieval"]["recall_at_1"],
                "inbatch_mrr": m["inbatch_para_retrieval"]["mrr"],
            })

    # 为 add_neg / bipolar 各选一个 λ
    chosen = {}
    for method in ["add_neg", "bipolar"]:
        subset = [r for r in tune_grid if r["method"] == method]
        # 也允许和 baseline 比：若全不如 baseline，仍报告最佳 λ 的结果
        best = pick_lambda(subset)
        chosen[method] = best

    # 在各评测集上跑：baseline + 各方法全 λ 网格 + 标注 chosen
    eval_out = {}
    for eval_name, eval_rows, lang in eval_specs:
        A0e = enc.encode_default([r["anchor"] for r in eval_rows])
        P0e = enc.encode_default([r["paraphrase"] for r in eval_rows])
        N0e = enc.encode_default([r["negative"] for r in eval_rows])
        ta = [r["anchor"] for r in eval_rows]
        tp = [r["paraphrase"] for r in eval_rows]
        tn = [r["negative"] for r in eval_rows]

        runs = []
        base_m, _, _, _ = evaluate_vectors(A0e, P0e, N0e, eval_rows)
        base_rec = {
            "method": "baseline", "lambda": 0.0, "chosen": False,
            **{k: base_m[k] for k in [
                "n", "triplet_acc_anchor", "triplet_acc_anchor_ci95",
                "triplet_acc_para", "triplet_acc_para_ci95",
                "mean_cos_anchor_para", "mean_cos_anchor_neg", "mean_cos_para_neg", "by_group",
            ]},
            "inbatch_para_retrieval": base_m["inbatch_para_retrieval"],
            "acc_anchor_vec": base_m["acc_anchor_vec"],
            "acc_para_vec": base_m["acc_para_vec"],
        }
        runs.append(base_rec)

        for method in methods:
            lam_list = [None] if method == "project_out" else LAMBDAS
            for lam in lam_list:
                if method != "project_out" and lam == 0.0:
                    continue
                lam_eff = 0.0 if method == "project_out" else lam
                A = apply_direction(A0e, ta, d, method, lam_eff, lang)
                P = apply_direction(P0e, tp, d, method, lam_eff, lang)
                N = apply_direction(N0e, tn, d, method, lam_eff, lang)
                m, _, _, _ = evaluate_vectors(A, P, N, eval_rows)
                is_chosen = (
                    method in chosen
                    and chosen[method] is not None
                    and method != "project_out"
                    and abs((chosen[method]["lambda"] or -1) - lam_eff) < 1e-9
                )
                runs.append({
                    "method": method,
                    "lambda": None if method == "project_out" else lam_eff,
                    "chosen": is_chosen,
                    **{k: m[k] for k in [
                        "n", "triplet_acc_anchor", "triplet_acc_anchor_ci95",
                        "triplet_acc_para", "triplet_acc_para_ci95",
                        "mean_cos_anchor_para", "mean_cos_anchor_neg", "mean_cos_para_neg", "by_group",
                    ]},
                    "inbatch_para_retrieval": m["inbatch_para_retrieval"],
                    "acc_anchor_vec": m["acc_anchor_vec"],
                    "acc_para_vec": m["acc_para_vec"],
                    "delta_vs_baseline": {
                        "acc_anchor": paired_delta(m["acc_anchor_vec"], base_m["acc_anchor_vec"]),
                        "acc_para": paired_delta(m["acc_para_vec"], base_m["acc_para_vec"]),
                    },
                })

        # 去掉巨大的 vec 再存
        slim = []
        for r in runs:
            rr = {k: v for k, v in r.items() if k not in ("acc_anchor_vec", "acc_para_vec")}
            slim.append(rr)
        eval_out[eval_name] = slim

        # 打印 chosen 与 baseline
        print(f"  [{model_label}] fit={fit_name} -> eval={eval_name}  baseline "
              f"a={base_m['triplet_acc_anchor']:.3f} p={base_m['triplet_acc_para']:.3f} "
              f"cos(a,p)={base_m['mean_cos_anchor_para']:.3f} "
              f"inbatchR@1={base_m['inbatch_para_retrieval']['recall_at_1']:.3f}")
        for method, ch in chosen.items():
            # find matching run
            match = [r for r in runs if r["method"] == method and r.get("chosen")]
            if match:
                r = match[0]
                print(f"    chosen {method} λ={r['lambda']}: a={r['triplet_acc_anchor']:.3f} "
                      f"p={r['triplet_acc_para']:.3f} cos(a,p)={r['mean_cos_anchor_para']:.3f} "
                      f"inbatchR@1={r['inbatch_para_retrieval']['recall_at_1']:.3f} "
                      f"Δa={r['delta_vs_baseline']['acc_anchor']['diff']:+.3f} "
                      f"Δp={r['delta_vs_baseline']['acc_para']['diff']:+.3f}")
        po = [r for r in runs if r["method"] == "project_out"][0]
        print(f"    project_out: a={po['triplet_acc_anchor']:.3f} p={po['triplet_acc_para']:.3f} "
              f"Δa={po['delta_vs_baseline']['acc_anchor']['diff']:+.3f} "
              f"Δp={po['delta_vs_baseline']['acc_para']['diff']:+.3f}")

    return {
        "direction_meta": dir_meta,
        "tune_grid": tune_grid,
        "chosen_lambda": {m: {"lambda": chosen[m]["lambda"], "tune_acc_anchor": chosen[m]["triplet_acc_anchor"],
                              "tune_acc_para": chosen[m]["triplet_acc_para"]} for m in chosen},
        "eval": eval_out,
    }


def run_reweight(enc: EncoderBundle, model_label: str, eval_specs):
    out = {}
    for eval_name, eval_rows, lang in eval_specs:
        runs = []
        # baseline = default pooling
        A0 = enc.encode_default([r["anchor"] for r in eval_rows])
        P0 = enc.encode_default([r["paraphrase"] for r in eval_rows])
        N0 = enc.encode_default([r["negative"] for r in eval_rows])
        base_m, _, _, _ = evaluate_vectors(A0, P0, N0, eval_rows)
        runs.append({
            "method": "default_pooling", "weight": 1.0, "chosen": False,
            **{k: base_m[k] for k in [
                "n", "triplet_acc_anchor", "triplet_acc_anchor_ci95",
                "triplet_acc_para", "triplet_acc_para_ci95",
                "mean_cos_anchor_para", "mean_cos_anchor_neg", "mean_cos_para_neg", "by_group",
            ]},
            "inbatch_para_retrieval": base_m["inbatch_para_retrieval"],
        })
        best = None
        for w in REWEIGHTS:
            A = enc.encode_reweight([r["anchor"] for r in eval_rows], w, lang)
            P = enc.encode_reweight([r["paraphrase"] for r in eval_rows], w, lang)
            N = enc.encode_reweight([r["negative"] for r in eval_rows], w, lang)
            m, _, _, _ = evaluate_vectors(A, P, N, eval_rows)
            rec = {
                "method": "neg_token_reweight", "weight": w, "chosen": False,
                **{k: m[k] for k in [
                    "n", "triplet_acc_anchor", "triplet_acc_anchor_ci95",
                    "triplet_acc_para", "triplet_acc_para_ci95",
                    "mean_cos_anchor_para", "mean_cos_anchor_neg", "mean_cos_para_neg", "by_group",
                ]},
                "inbatch_para_retrieval": m["inbatch_para_retrieval"],
                "delta_vs_baseline": {
                    "acc_anchor": paired_delta(m["acc_anchor_vec"], base_m["acc_anchor_vec"]),
                    "acc_para": paired_delta(m["acc_para_vec"], base_m["acc_para_vec"]),
                },
            }
            # strip vecs
            runs.append(rec)
            score = (m["triplet_acc_para"], m["triplet_acc_anchor"], -w)
            if best is None or score > best[0]:
                best = (score, len(runs) - 1, w)
            print(f"  [{model_label}] reweight w={w} eval={eval_name}: "
                  f"a={m['triplet_acc_anchor']:.3f} p={m['triplet_acc_para']:.3f} "
                  f"cos(a,p)={m['mean_cos_anchor_para']:.3f} "
                  f"R@1={m['inbatch_para_retrieval']['recall_at_1']:.3f}")
        if best:
            runs[best[1]]["chosen"] = True
        # 注意：reweight 的 delta 里不能含 vec；上面已只存 delta
        # 但 metrics_from_sims 的 vec 已在 evaluate_vectors 返回的 m 里用过；rec 未存 vec。OK
        # 修复：evaluate_vectors 返回的 m 含 vec，我们已不放入 rec。但 delta 计算用了 m 的 vec。好。
        # 然而 runs 里 default 没有 delta；reweight 有。需要从 rec 里确保没有 acc_*_vec——没有。
        out[eval_name] = runs
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    templates = ev.load_templates()
    neg_para = ev.load_negated_paraphrases()
    assert len(neg_para) == len(templates)
    reviewed = ev.load_negminpairs(True)
    all_cand = load_all_candidates()
    reviewed_ids = {r["id"] for r in reviewed}
    holdout_fit = [r for r in all_cand if r["id"] not in reviewed_ids]

    models = [
        ("bge-small-zh", "bge-small-zh", ""),
        ("bge-base-zh", "bge-base-zh", ""),
        ("multilingual-e5-small", "multilingual-e5-small", "query: "),
        ("multilingual-minilm", "multilingual-minilm", ""),
    ]

    previous = json.loads((ROOT / "results/more_models/more_models_results.json").read_text(encoding="utf-8"))
    prev_map = {}
    for dname, lst in previous["results"].items():
        if dname.endswith("negquery"):
            continue
        for r in lst:
            prev_map[(dname, r["system"])] = r

    all_out = {
        "direction_protocols": {},
        "reweight": {},
        "baseline_checks": [],
        "cue_coverage": {},
    }

    # 线索覆盖率
    for name, rows, lang in [
        ("zh_templates", templates, "zh"),
        ("zh_negminpairs_reviewed", reviewed, "zh"),
        ("zh_negminpairs_all_candidates", all_cand, "zh"),
    ]:
        neg_hit = sum(has_negation(r["negative"], lang) for r in rows)
        para_hit = sum(has_negation(r["paraphrase"], lang) for r in rows)
        anc_hit = sum(has_negation(r["anchor"], lang) for r in rows)
        all_out["cue_coverage"][name] = {
            "n": len(rows),
            "frac_negative_has_cue": neg_hit / len(rows),
            "frac_paraphrase_has_cue": para_hit / len(rows),
            "frac_anchor_has_cue": anc_hit / len(rows),
        }

    for label, model, prefix in models:
        print(f"\n=== model {label} ===", flush=True)
        enc = EncoderBundle(model, prefix=prefix)

        # 基线核对（默认编码，无修正）
        for dname, rows in [("zh_templates", templates), ("zh_negminpairs_reviewed", reviewed)]:
            A = enc.encode_default([r["anchor"] for r in rows])
            P = enc.encode_default([r["paraphrase"] for r in rows])
            N = enc.encode_default([r["negative"] for r in rows])
            m, _, _, _ = evaluate_vectors(A, P, N, rows)
            key = (dname, label)
            prev = prev_map.get(key)
            check = {
                "dataset": dname, "system": label,
                "rerun_acc_anchor": m["triplet_acc_anchor"],
                "rerun_acc_para": m["triplet_acc_para"],
            }
            if prev:
                check["previous_acc_anchor"] = prev["triplet_acc_anchor"]
                check["previous_acc_para"] = prev["triplet_acc_para"]
                check["match"] = (
                    abs(prev["triplet_acc_anchor"] - m["triplet_acc_anchor"]) < 1e-9
                    and abs(prev["triplet_acc_para"] - m["triplet_acc_para"]) < 1e-9
                )
            all_out["baseline_checks"].append(check)
            print(f"  check {dname}: a={m['triplet_acc_anchor']:.4f} p={m['triplet_acc_para']:.4f} "
                  f"match={check.get('match')}")

        eval_specs = [
            ("zh_templates", templates, "zh"),
            ("zh_negminpairs_reviewed", reviewed, "zh"),
        ]

        # 协议 1：模板估方向 → 评测审核子集（及模板自身，仅作参考，λ 在模板上选）
        pairs_tmpl = build_pairs_templates(templates, neg_para)
        proto1 = run_direction_protocol(
            enc, label, "zh_templates_pairs", pairs_tmpl, templates,
            eval_specs=[("zh_negminpairs_reviewed", reviewed, "zh"), ("zh_templates", templates, "zh")],
        )
        all_out["direction_protocols"][f"{label}__fit_templates"] = proto1

        # 协议 2：审核子集估方向 → 评测模板
        pairs_rev = build_pairs_negmin(reviewed)
        proto2 = run_direction_protocol(
            enc, label, "zh_negminpairs_reviewed_pairs", pairs_rev, reviewed,
            eval_specs=[("zh_templates", templates, "zh"), ("zh_negminpairs_reviewed", reviewed, "zh")],
        )
        all_out["direction_protocols"][f"{label}__fit_reviewed"] = proto2

        # 协议 3：未进审核的候选估方向 → 评测审核子集（更干净的交叉）
        if len(holdout_fit) >= 50:
            pairs_hold = build_pairs_negmin(holdout_fit)
            proto3 = run_direction_protocol(
                enc, label, "zh_negminpairs_unreviewed_pairs", pairs_hold, holdout_fit,
                eval_specs=[("zh_negminpairs_reviewed", reviewed, "zh"), ("zh_templates", templates, "zh")],
            )
            all_out["direction_protocols"][f"{label}__fit_unreviewed"] = proto3

        # 否定词加权（不交叉估方向；在各评测集上扫权重，报告全网格，chosen 仅作探索）
        print(f"  reweight {label}...", flush=True)
        all_out["reweight"][label] = run_reweight(enc, label, eval_specs)

    # 序列化：direction 向量不写入（可复现自数据）；meta 已不含向量
    meta = {
        "seed": ev.SEED,
        "n_boot": ev.N_BOOT,
        "lambdas": LAMBDAS,
        "reweights": REWEIGHTS,
        "zh_cues": ZH_CUES,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "seconds": round(time.time() - t0, 2),
        "note": "仓库内无普通中文检索语料；副作用用 cos(anchor,paraphrase) 与批内改写检索近似。",
    }
    try:
        import onnxruntime, tokenizers
        meta["onnxruntime"] = onnxruntime.__version__
        meta["tokenizers"] = tokenizers.__version__
    except Exception:
        pass

    # JSON：把 numpy 类型转干净；acc vec 已去掉
    def convert(o):
        if isinstance(o, dict):
            return {k: convert(v) for k, v in o.items()}
        if isinstance(o, list):
            return [convert(v) for v in o]
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    payload = convert({"meta": meta, **all_out})
    out_path = OUT / "correction_results.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path} in {meta['seconds']}s")


if __name__ == "__main__":
    main()
