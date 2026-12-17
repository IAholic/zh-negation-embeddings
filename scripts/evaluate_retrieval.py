"""中文检索语料上的否定盲区与否定方向修正（2026-12-17）。

问题：
1. 在抽样的真实中文检索语料（C-MTEB/T2Retrieval 子集）上，普通检索质量如何？
2. 构造的极性查询（NevIR 风格）能否被模型区分：肯定查询 Q+ 是否把原段落 D+ 排在否定改写 D- 前面，
   否定查询 Q- 是否把 D- 排在 D+ 前面？
3. 2026-12-16 的训练无关否定方向修正，对极性检索有没有帮助？对普通检索 nDCG@10 有多大副作用？

输入：scripts/prepare_retrieval.py 的输出 + 人工审核 data/derived/retrieval/t2_negation_items_review.tsv。
否定方向 d 只用仓库已有的否定数据估计（未审核 negationminpairs 候选（去掉审核保留的 107 条，共 361 条，与 2026-12-16 相同），
或自建模板），不用检索数据。

用法：python scripts/evaluate_retrieval.py
输出：results/retrieval/retrieval_results.json、per-query 文件、缓存 results/cache/retrieval/（不提交）。
"""
from __future__ import annotations

import csv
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
import evaluate_correction as ec  # noqa: E402
from prepare_retrieval import load_raw  # noqa: E402
from zhneg.encode import OnnxSentenceEncoder  # noqa: E402

DER = ROOT / "data" / "derived" / "retrieval"
OUT = ROOT / "results" / "retrieval"
CACHE = ROOT / "results" / "cache" / "retrieval"

SEED = 20261217
N_BOOT = 10000
LAMBDAS = ec.LAMBDAS
BGE_INSTR = "为这个句子生成表示以用于检索相关文章："

MODELS = [
    # label, model, 查询前缀, 文档前缀
    ("bge-small-zh", "bge-small-zh", BGE_INSTR, ""),
    ("bge-small-zh-noinstr", "bge-small-zh", "", ""),
    ("bge-base-zh", "bge-base-zh", BGE_INSTR, ""),
    ("multilingual-minilm", "multilingual-minilm", "", ""),
    ("multilingual-e5-small", "multilingual-e5-small", "query: ", "passage: "),
]
MAIN_MODELS = ["bge-small-zh", "bge-base-zh", "multilingual-minilm"]

# 查询中较明确表示否定意义的线索（用于普通查询的切片，只做描述）
STRICT_NEG_Q = ["不能", "不会", "无法", "没有", "不可以", "不可", "不得", "禁止", "严禁", "不再", "并非", "没什么", "没法"]

# 较严格的否定线索（只用于检验“线索误报是否导致修正副作用”，事后设计，不是预先指定的主设置）。
# 与 zh_cues 相同的线索表，但排除一些并不表示否定的常见词，以及“是不是 / 有没有”这类正反问。
STRICT_EXCLUDE = [
    "不过", "不仅", "不但", "不断", "不错", "不久", "不止", "不如", "不管", "不然", "不同", "不一", "差不多",
    "也许", "许多", "特别", "区别", "分别", "别人", "级别", "差别", "识别", "性别", "个别", "别人",
    "是否", "否则", "非常", "无非", "无论", "无数", "无比", "无线", "无名", "未来", "非洲",
    "莫西", "莫名", "莫大", "约莫",
]
A_NOT_A = ["是不是", "有没有", "能不能", "会不会", "要不要", "可不可以", "好不好", "行不行", "对不对"]


def _excluded_positions(text: str) -> set[int]:
    bad = set()
    for w in STRICT_EXCLUDE + A_NOT_A:
        start = 0
        while True:
            k = text.find(w, start)
            if k < 0:
                break
            bad.update(range(k, k + len(w)))
            start = k + 1
    return bad


def has_negation_strict(text: str) -> bool:
    bad = _excluded_positions(text)
    for s0, e0 in ec.cue_char_spans(text, "zh"):
        if any(k not in bad for k in range(s0, e0)):
            return True
    return False


def log(*a):
    print(*a, flush=True)


def encode_cached(model: str, prefix: str, texts: list[str], tag: str) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{tag}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        if list(z["texts"]) == [prefix + t for t in texts]:
            return z["vecs"]
    enc = OnnxSentenceEncoder(model)
    bs = 32
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = None
    t0 = time.time()
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        v = enc.encode([prefix + texts[i] for i in idx], batch_size=bs)
        if out is None:
            out = np.zeros((len(texts), v.shape[1]), dtype=np.float32)
        out[idx] = v
    log(f"  encoded {tag}: {len(texts)} texts in {time.time()-t0:.1f}s")
    np.savez(path, texts=np.array([prefix + t for t in texts], dtype=object), vecs=out)
    del enc
    return out


def boot_ci(x: np.ndarray, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    b = x[idx].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def paired(a: np.ndarray, b: np.ndarray):
    d = a - b
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boots = d[idx].mean(1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


# ---------------- 普通检索 ----------------

def retrieval_metrics(Q: np.ndarray, D: np.ndarray, rel_idx: list[np.ndarray]):
    """返回每个查询的 ndcg@10, recall@10, recall@100, rr@10。平局按文档下标顺序。"""
    S = Q @ D.T
    n_q = S.shape[0]
    ndcg = np.zeros(n_q); r10 = np.zeros(n_q); r100 = np.zeros(n_q); rr = np.zeros(n_q)
    top = min(100, D.shape[0])
    part = np.argpartition(-S, top - 1, axis=1)[:, :top]
    for i in range(n_q):
        cand = part[i]
        order = cand[np.lexsort((cand, -S[i, cand]))]
        rel = set(rel_idx[i].tolist())
        hits = np.array([1.0 if j in rel else 0.0 for j in order])
        disc = 1.0 / np.log2(np.arange(2, 12))
        dcg = float((hits[:10] * disc).sum())
        idcg = float(disc[: min(10, len(rel))].sum())
        ndcg[i] = dcg / idcg if idcg > 0 else 0.0
        r10[i] = hits[:10].sum() / len(rel)
        r100[i] = hits[:100].sum() / len(rel)
        pos = np.where(hits[:10] > 0)[0]
        rr[i] = 1.0 / (pos[0] + 1) if len(pos) else 0.0
    return {"ndcg@10": ndcg, "recall@10": r10, "recall@100": r100, "mrr@10": rr}


def summarize_metrics(m: dict, mask: np.ndarray | None = None) -> dict:
    out = {}
    for k, v in m.items():
        vv = v if mask is None else v[mask]
        out[k] = float(vv.mean())
    n = len(m["ndcg@10"]) if mask is None else int(mask.sum())
    out["n"] = n
    vv = m["ndcg@10"] if mask is None else m["ndcg@10"][mask]
    out["ndcg@10_ci95"] = boot_ci(vv)
    return out


# ---------------- 极性检索 ----------------

def polarity_eval(Qp, Qn, Dp, Dn, C_plus_neg, idx_dp, idx_dn):
    """每个极性项：
    - pos_q_ok：cos(Q+, D+) > cos(Q+, D-)
    - neg_q_ok：cos(Q-, D-) > cos(Q-, D+)
    - pair_ok：两者都成立（NevIR 的配对准确率）
    - rr_pos / rr_neg：在「子语料 + 全部 D-」中，Q+ 检索 D+、Q- 检索 D- 的倒数排名
    平局记 0.5。
    """
    def cmp(x, y):
        return np.where(x > y, 1.0, np.where(x < y, 0.0, 0.5))
    a = (Qp * Dp).sum(1); b = (Qp * Dn).sum(1)
    c = (Qn * Dp).sum(1); d = (Qn * Dn).sum(1)
    pos_ok = cmp(a, b); neg_ok = cmp(d, c)
    pair = np.where((pos_ok == 1) & (neg_ok == 1), 1.0, np.where((pos_ok == 0.5) | (neg_ok == 0.5), 0.5, 0.0))
    Sp = Qp @ C_plus_neg.T
    Sn = Qn @ C_plus_neg.T
    rr_pos = []; rr_neg = []; rank_dp_negq = []
    for i in range(len(idx_dp)):
        # 排名 = 分数严格更高的文档数 + 1
        rr_pos.append(1.0 / (1 + int((Sp[i] > Sp[i, idx_dp[i]]).sum())))
        rr_neg.append(1.0 / (1 + int((Sn[i] > Sn[i, idx_dn[i]]).sum())))
    return {"pos_q_ok": pos_ok, "neg_q_ok": neg_ok, "pair_ok": pair,
            "rr_pos": np.array(rr_pos), "rr_neg": np.array(rr_neg),
            "margin_pos": a - b, "margin_neg": d - c}


def summarize_pol(p: dict) -> dict:
    out = {"n": int(len(p["pair_ok"]))}
    for k in ["pos_q_ok", "neg_q_ok", "pair_ok", "rr_pos", "rr_neg"]:
        out[k] = float(p[k].mean())
    out["pair_ok_ci95"] = boot_ci(p["pair_ok"])
    out["mean_margin_pos"] = float(p["margin_pos"].mean())
    out["mean_margin_neg"] = float(p["margin_neg"].mean())
    return out


def lexical_polarity(items, Dp_t, Dn_t, fn):
    def cmp(x, y):
        return np.where(x > y, 1.0, np.where(x < y, 0.0, 0.5))
    qp = [it["sentence_pos"] for it in items]; qn = [it["sentence_neg"] for it in items]
    a = np.array([fn(x, y) for x, y in zip(qp, Dp_t)]); b = np.array([fn(x, y) for x, y in zip(qp, Dn_t)])
    c = np.array([fn(x, y) for x, y in zip(qn, Dp_t)]); d = np.array([fn(x, y) for x, y in zip(qn, Dn_t)])
    pos = cmp(a, b); neg = cmp(d, c)
    pair = np.where((pos == 1) & (neg == 1), 1.0, np.where((pos == 0.5) | (neg == 0.5), 0.5, 0.0))
    return {"n": len(items), "pos_q_ok": float(pos.mean()), "neg_q_ok": float(neg.mean()),
            "pair_ok": float(pair.mean()), "pair_ok_ci95": boot_ci(pair)}


# ---------------- 修正 ----------------

def direction_for(model: str, qprefix: str, dprefix: str, fit: str):
    """估计否定方向。与 2026-12-16 一致：d = normalize(mean(emb(neg) - emb(pos)))。
    查询侧用查询前缀编码，文档侧用文档前缀编码（BGE 文档侧无前缀，e5 文档侧为 "passage: "）。
    """
    if fit == "unreviewed361":
        # 与 2026-12-16 一致：只去掉审核保留的 107 条，剩 361 条
        reviewed_ids = {r["id"] for r in ev.load_negminpairs(True)}
        rows = [r for r in ec.load_all_candidates() if r["id"] not in reviewed_ids]
        pairs = ec.build_pairs_negmin(rows)
    elif fit == "templates":
        rows = ev.load_templates()
        pairs = ec.build_pairs_templates(rows, ev.load_negated_paraphrases())
    else:
        raise ValueError(fit)
    pos = [p for p, _ in pairs]; neg = [n for _, n in pairs]
    res = {}
    for side, pref in [("query", qprefix), ("doc", dprefix)]:
        P = encode_cached(model, pref, pos, f"dir-{fit}-{model}-{side}-pos")
        N = encode_cached(model, pref, neg, f"dir-{fit}-{model}-{side}-neg")
        diff = N - P
        d = ec.l2(diff.mean(0)[None, :])[0]
        unit = diff / np.clip(np.linalg.norm(diff, axis=1, keepdims=True), 1e-12, None)
        res[side] = {"d": d, "n_pairs": len(pairs), "mean_align_cos": float((unit * d).sum(1).mean())}
    return res


def negate_flags(texts):
    return np.array([ec.has_negation(t, "zh") for t in texts])


def apply_corr(V: np.ndarray, flags: np.ndarray, d: np.ndarray, method: str, lam: float) -> np.ndarray:
    if method == "baseline":
        return V
    out = V.copy()
    if method == "add_neg":
        out[flags] = out[flags] + lam * d
    elif method == "bipolar":
        sign = np.where(flags, 1.0, -1.0).astype(np.float32)[:, None]
        out = out + lam * sign * d
    elif method == "project_out":
        out = out - np.outer(out @ d, d)
    else:
        raise ValueError(method)
    return ec.l2(out)


# 修正的作用范围与线索检测。both/orig 是 2026-12-16 的原方法；其余为事后补充的对照。
VARIANTS = [
    ("both", "orig"),        # 查询和文档都修正，原线索表（主设置）
    ("query_only", "orig"),  # 只修正查询
    ("doc_only", "orig"),    # 只修正文档
    ("both", "strict"),      # 两边都修正，较严格的线索
    ("query_only", "strict"),
]


def side_flags(texts, detector):
    if detector == "orig":
        return negate_flags(texts)
    return np.array([has_negation_strict(t) for t in texts])


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    corpus, queries, rel = load_raw()
    ids = json.loads((DER / "t2_subset_corpus_ids.json").read_text(encoding="utf-8"))["ids"]
    sub_q = json.loads((DER / "t2_subset_queries.json").read_text(encoding="utf-8"))
    items_all = [json.loads(l) for l in (DER / "t2_negation_items.jsonl").read_text(encoding="utf-8").splitlines()]
    review = {}
    with open(DER / "t2_negation_items_review.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            review[r["item_id"]] = r
    items = [it for it in items_all if it["item_id"] not in review]
    log(f"corpus={len(ids)} queries={len(sub_q)} negation items auto={len(items_all)} rejected={len(review)} kept={len(items)}")

    docs = [corpus[i] for i in ids]
    pos_of = {p: i for i, p in enumerate(ids)}
    qtexts = [r["query"] for r in sub_q]
    rel_idx = [np.array([pos_of[p] for p in r["rel"]]) for r in sub_q]
    q_cue = negate_flags(qtexts)
    q_strict = np.array([any(c in t for c in STRICT_NEG_Q) for t in qtexts])
    d_cue = negate_flags(docs)

    # 极性项
    Dp_t = [corpus[it["pid"]] for it in items]
    Dn_t = [corpus[it["pid"]].replace(it["sentence_pos"], it["sentence_neg"], 1) for it in items]
    Qp_t = [it["sentence_pos"] for it in items]
    Qn_t = [it["sentence_neg"] for it in items]
    idx_dp = np.array([pos_of[it["pid"]] for it in items])
    idx_dn = np.arange(len(ids), len(ids) + len(items))
    pol_flags = {
        "Qp": negate_flags(Qp_t), "Qn": negate_flags(Qn_t),
        "Dp": negate_flags(Dp_t), "Dn": negate_flags(Dn_t),
    }
    log("polarity cue flags:", {k: int(v.sum()) for k, v in pol_flags.items()}, "of", len(items))
    log("ordinary: queries with cue", int(q_cue.sum()), "strict", int(q_strict.sum()), "docs with cue", int(d_cue.sum()))
    strict_stats = {"queries_strict_detector": int(sum(has_negation_strict(t) for t in qtexts)),
                    "docs_strict_detector": int(sum(has_negation_strict(t) for t in docs)),
                    "polarity_strict_flags": {k: int(sum(has_negation_strict(t) for t in v)) for k, v in
                                              [("Qp", Qp_t), ("Qn", Qn_t), ("Dp", Dp_t), ("Dn", Dn_t)]}}
    log("strict detector:", strict_stats)

    results = {
        "meta": {
            "seed_sampling": 20261217, "seed_boot": SEED, "n_boot": N_BOOT, "lambdas": LAMBDAS,
            "dataset": "C-MTEB/T2Retrieval (dev qrels)",
            "n_corpus": len(ids), "n_queries": len(sub_q),
            "n_neg_items_auto": len(items_all), "n_neg_items_rejected": len(review), "n_neg_items_kept": len(items),
            "bge_query_instruction": BGE_INSTR,
            "strict_exclude": STRICT_EXCLUDE, "a_not_a": A_NOT_A,
            "variants": [f"{a}/{b}" for a, b in VARIANTS],
            "strict_detector_stats": strict_stats,
            "cue_stats": {"queries_with_cue": int(q_cue.sum()), "queries_strict_neg": int(q_strict.sum()),
                          "docs_with_cue": int(d_cue.sum()),
                          "polarity_flags": {k: int(v.sum()) for k, v in pol_flags.items()}},
            "numpy": np.__version__, "platform": platform.platform(),
        },
        "lexical": {
            "char-jaccard": lexical_polarity(items, Dp_t, Dn_t, ev.lexical_jaccard),
            "char-bigram-dice": lexical_polarity(items, Dp_t, Dn_t, ev.lexical_bigram_dice),
        },
        "models": {},
    }
    per_query = {}

    for label, model, qpref, dpref in MODELS:
        log(f"== {label}")
        D = encode_cached(model, dpref, docs, f"{label}-docs")
        Q = encode_cached(model, qpref, qtexts, f"{label}-queries")
        Qp = encode_cached(model, qpref, Qp_t, f"{label}-polQp")
        Qn = encode_cached(model, qpref, Qn_t, f"{label}-polQn")
        Dn = encode_cached(model, dpref, Dn_t, f"{label}-polDn")
        Dp = D[idx_dp]
        C_ext = np.concatenate([D, Dn])
        cext_flags = np.concatenate([d_cue, pol_flags["Dn"]])

        m = retrieval_metrics(Q, D, rel_idx)
        base = {
            "ordinary": summarize_metrics(m),
            "ordinary_query_with_cue": summarize_metrics(m, q_cue),
            "ordinary_query_without_cue": summarize_metrics(m, ~q_cue),
            "ordinary_query_strict_neg": summarize_metrics(m, q_strict),
        }
        p = polarity_eval(Qp, Qn, Dp, Dn, C_ext, idx_dp, idx_dn)
        base["polarity"] = summarize_pol(p)
        # 未审核（含被剔除项）的极性结果，作为敏感性对照
        per_query[label] = {"baseline": {k: v.tolist() for k, v in m.items()}}
        entry = {"baseline": base, "directions": {}, "correction": {}}

        if label in MAIN_MODELS:
            for fit in ["unreviewed361", "templates"]:
                dirs = direction_for(model, qpref, dpref, fit)
                entry["directions"][fit] = {s: {k: v for k, v in dirs[s].items() if k != "d"} for s in dirs}
                for scope, detector in VARIANTS:
                    grid = []
                    settings = [("baseline", 0.0)]
                    for meth in ["add_neg", "bipolar"]:
                        settings += [(meth, lam) for lam in LAMBDAS if lam > 0]
                    settings.append(("project_out", 0.0))
                    qf = side_flags(qtexts, detector)
                    df = side_flags(docs, detector)
                    pf = {k: side_flags(v, detector) for k, v in
                          [("Qp", Qp_t), ("Qn", Qn_t), ("Dp", Dp_t), ("Dn", Dn_t)]}
                    for meth, lam in settings:
                        dq, dd = dirs["query"]["d"], dirs["doc"]["d"]
                        q_m = "baseline" if scope == "doc_only" else meth
                        d_m = "baseline" if scope == "query_only" else meth
                        Qc = apply_corr(Q, qf, dq, q_m, lam)
                        Dc = apply_corr(D, df, dd, d_m, lam)
                        mm = retrieval_metrics(Qc, Dc, rel_idx)
                        Qpc = apply_corr(Qp, pf["Qp"], dq, q_m, lam)
                        Qnc = apply_corr(Qn, pf["Qn"], dq, q_m, lam)
                        Dnc = apply_corr(Dn, pf["Dn"], dd, d_m, lam)
                        Dpc = Dc[idx_dp]
                        Cext_c = np.concatenate([Dc, Dnc])
                        pp = polarity_eval(Qpc, Qnc, Dpc, Dnc, Cext_c, idx_dp, idx_dn)
                        rec = {"scope": scope, "detector": detector, "method": meth, "lambda": lam,
                               "ordinary": summarize_metrics(mm),
                               "ordinary_query_with_cue": summarize_metrics(mm, q_cue),
                               "ordinary_query_without_cue": summarize_metrics(mm, ~q_cue),
                               "polarity": summarize_pol(pp),
                               "delta_ndcg@10_vs_baseline": paired(mm["ndcg@10"], m["ndcg@10"]),
                               "delta_pair_ok_vs_baseline": paired(pp["pair_ok"], p["pair_ok"])}
                        grid.append(rec)
                        log(f"  {fit} [{scope}/{detector}] {meth} λ={lam}: nDCG@10={rec['ordinary']['ndcg@10']:.4f} "
                            f"pair={rec['polarity']['pair_ok']:.3f} pos={rec['polarity']['pos_q_ok']:.3f} neg={rec['polarity']['neg_q_ok']:.3f}")
                    entry["correction"].setdefault(fit, {})[f"{scope}/{detector}"] = grid
        results["models"][label] = entry
        log(f"  baseline ordinary nDCG@10={base['ordinary']['ndcg@10']:.4f} polarity pair={base['polarity']['pair_ok']:.3f}")

    results["meta"]["seconds"] = round(time.time() - t0, 1)
    (OUT / "retrieval_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "per_query_baseline.json").write_text(json.dumps(
        {"qids": [r["qid"] for r in sub_q], "query_has_cue": q_cue.tolist(), "query_strict_neg": q_strict.tolist(),
         "metrics": per_query}, ensure_ascii=False), encoding="utf-8")
    log(f"done in {results['meta']['seconds']}s")


if __name__ == "__main__":
    main()
