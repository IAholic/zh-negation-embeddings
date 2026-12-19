"""文档侧否定判断改为按句子（2026-12-18）。

背景：2026-12-17 在 T2Retrieval 子集上，对查询和文档都做否定方向修正（both）能提高极性检索，
但普通检索 nDCG@10 大幅下降。原因之一是文档侧按整段判断：4000 段中 74.7% 被判为含否定线索。
README“下一步”提出：改进文档侧的否定判断，按句子而不是按整段判断是否定。

本脚本在同一子集、同一批极性项（139 项，审核保留）上比较四种文档侧判断，查询侧始终用 2026-12-17 的整句判断：
- passage（对照）：整段含线索则记为否定，与 2026-12-17 相同。
- sent_frac：把段落按句末标点切句，s = 含线索的句子数 / 句子数。
    add_neg：v' = normalize(v + λ·s·d)；bipolar：v' = normalize(v + λ·(2s−1)·d)。
    s=0 或 1 时与 passage 相同，介于两者之间时按比例。
- sent_match：对查询和每个文档，找与查询余弦最相似的句子（句子单独编码，前缀与文档相同），
    用这一句是否含线索作为该文档相对该查询的否定判断。极性项中 Q+ 与 Q- 各自匹配。
    普通查询和极性查询都这样匹配。
- sent_pool：文档向量改为各句向量的平均（再 L2 归一化），修正只加在含线索的句子上，再平均：
    add_neg：mean_i(s_i + λ·1[句 i 含线索]·d)；bipolar：mean_i(s_i + λ·(2·1[句 i 含线索]−1)·d)，然后归一化。
    这一设置的文档表示本身变了，所以单独报告它自己的无修正基线。
极性项的 D- 是把 D+ 中的一句换成否定形式，按同样方式切句、编码、判断。
否定方向、方法、λ 网格、指标与 2026-12-17 相同；方向只用 unreviewed361（主）与 templates。
作用范围：both（查询按原方法修正，文档按上述判断修正）、doc_only。

用法：python scripts/evaluate_sentence_doc_negation.py
输出：results/sentence_doc_negation/sentence_doc_results.json；句子向量缓存 results/cache/sentence_doc_negation/（不提交）。
不写 results/retrieval/。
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

import evaluate_correction as ec  # noqa: E402
import evaluate_retrieval as er  # noqa: E402
from prepare_retrieval import load_raw, sentences  # noqa: E402

DER = ROOT / "data" / "derived" / "retrieval"
OUT = ROOT / "results" / "sentence_doc_negation"
SCACHE = ROOT / "results" / "cache" / "sentence_doc_negation"
LAMBDAS = er.LAMBDAS
MODELS = [m for m in er.MODELS if m[0] in er.MAIN_MODELS]
DOC_MODES = ["passage", "sent_frac", "sent_match", "sent_pool"]
SCOPES = ["both", "doc_only"]
FITS = ["unreviewed361", "templates"]


def log(*a):
    print(*a, flush=True)


def split(text: str) -> list[str]:
    ss = [s.strip() for s, _ in sentences(text)]
    ss = [s for s in ss if s]
    return ss or [text]


def encode_sentences(model, prefix, groups: list[list[str]], tag: str):
    """groups：每个文档的句子列表。返回 (展平后的句子向量, 每个文档的起止下标)。"""
    SCACHE.mkdir(parents=True, exist_ok=True)
    flat = [s for g in groups for s in g]
    bounds = np.zeros((len(groups), 2), dtype=np.int64)
    k = 0
    for i, g in enumerate(groups):
        bounds[i] = (k, k + len(g))
        k += len(g)
    path = SCACHE / f"{tag}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        if list(z["texts"]) == [prefix + t for t in flat]:
            return z["vecs"], bounds
    V = er.encode_cached(model, prefix, flat, f"sent-{tag}")
    # encode_cached 把缓存写在 results/cache/retrieval/；这里另存一份到本实验目录，便于区分
    np.savez(path, texts=np.array([prefix + t for t in flat], dtype=object), vecs=V)
    return V, bounds


def group_mean(V, bounds):
    out = np.stack([V[a:b].mean(0) for a, b in bounds])
    return ec.l2(out)


def frac_flags(groups):
    return np.array([np.mean([ec.has_negation(s, "zh") for s in g]) for g in groups], dtype=np.float32)


def sent_flags(groups):
    return np.concatenate([[ec.has_negation(s, "zh") for s in g] for g in groups]).astype(bool)


def matched_flags(Q, SV, bounds):
    """每个查询、每个文档：与查询最相似的句子是否含线索。返回 [n_q, n_docs] bool。"""
    S = Q @ SV.T  # [n_q, n_sent]
    n_docs = len(bounds)
    best = np.full((Q.shape[0], n_docs), -np.inf, dtype=np.float32)
    arg = np.zeros((Q.shape[0], n_docs), dtype=np.int64)
    for j, (a, b) in enumerate(bounds):
        blk = S[:, a:b]
        k = blk.argmax(1)
        arg[:, j] = k + a
        best[:, j] = blk[np.arange(Q.shape[0]), k]
    return arg


def corrected_pool(SV, bounds, sflags, d, method, lam):
    if method == "baseline":
        V = SV
    elif method == "add_neg":
        V = SV + lam * sflags[:, None] * d
    elif method == "bipolar":
        sign = np.where(sflags, 1.0, -1.0).astype(np.float32)[:, None]
        V = SV + lam * sign * d
    elif method == "project_out":
        V = SV - np.outer(SV @ d, d)
    else:
        raise ValueError(method)
    return group_mean(V, bounds)


def apply_weighted(V, s, d, method, lam):
    """s ∈ [0,1]：文档的否定程度。add_neg 按 s 加权；bipolar 的符号强度为 2s−1。"""
    if method == "baseline":
        return V
    out = V.copy()
    if method == "add_neg":
        out = out + lam * s[:, None] * d
    elif method == "bipolar":
        out = out + lam * (2.0 * s - 1.0)[:, None] * d
    elif method == "project_out":
        out = out - np.outer(out @ d, d)
    else:
        raise ValueError(method)
    return ec.l2(out)


def matched_scores(Qs: np.ndarray, V: np.ndarray, mflags: np.ndarray, d: np.ndarray, method: str, lam: float,
                   chunk: int = 256) -> np.ndarray:
    """逐查询的文档修正下，查询与文档的余弦分数 [n_q, n_docs]。
    mflags [n_q, n_docs]：文档相对该查询的否定判断（与查询最相似的句子是否含线索）。
    按查询分块计算，避免一次展开 [n_q, n_docs, dim]。
    """
    if method == "project_out":
        V = ec.l2(V - np.outer(V @ d, d))
    out = np.zeros((Qs.shape[0], V.shape[0]), dtype=np.float32)
    vd = V @ d
    for a in range(0, Qs.shape[0], chunk):
        q = Qs[a:a + chunk]
        base = q @ V.T
        if method in ("baseline", "project_out"):
            out[a:a + chunk] = base
            continue
        qd = q @ d
        if method == "add_neg":
            f = mflags[a:a + chunk].astype(np.float32)
            num = base + lam * f * qd[:, None]
            den = np.sqrt(np.clip(1.0 + 2 * lam * f * vd[None, :] + (lam * f) ** 2, 1e-12, None))
        elif method == "bipolar":
            g = np.where(mflags[a:a + chunk], 1.0, -1.0).astype(np.float32)
            num = base + lam * g * qd[:, None]
            den = np.sqrt(np.clip(1.0 + 2 * lam * g * vd[None, :] + lam ** 2, 1e-12, None))
        else:
            raise ValueError(method)
        out[a:a + chunk] = num / den
    return out


def retrieval_metrics_q(S, rel_idx):
    """S [n_q, n_docs] 分数矩阵。与 er.retrieval_metrics 相同的指标。"""
    n_q, n_d = S.shape
    ndcg = np.zeros(n_q); r10 = np.zeros(n_q); r100 = np.zeros(n_q); rr = np.zeros(n_q)
    top = min(100, n_d)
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


def polarity_scores_q(Sp, Sn, idx_dp, idx_dn):
    """Sp/Sn [n_items, n_docs_ext]：极性查询对扩展语料（子语料 + 全部 D-）的分数。"""
    def cmp(x, y):
        return np.where(x > y, 1.0, np.where(x < y, 0.0, 0.5))
    n = len(idx_dp)
    a = Sp[np.arange(n), idx_dp]; b = Sp[np.arange(n), idx_dn]
    c = Sn[np.arange(n), idx_dp]; d = Sn[np.arange(n), idx_dn]
    pos_ok = cmp(a, b); neg_ok = cmp(d, c)
    pair = np.where((pos_ok == 1) & (neg_ok == 1), 1.0, np.where((pos_ok == 0.5) | (neg_ok == 0.5), 0.5, 0.0))
    rr_pos = np.array([1.0 / (1 + int((Sp[i] > a[i]).sum())) for i in range(n)])
    rr_neg = np.array([1.0 / (1 + int((Sn[i] > d[i]).sum())) for i in range(n)])
    return {"pos_q_ok": pos_ok, "neg_q_ok": neg_ok, "pair_ok": pair, "rr_pos": rr_pos, "rr_neg": rr_neg,
            "margin_pos": a - b, "margin_neg": d - c}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    corpus, queries, rel = load_raw()
    ids = json.loads((DER / "t2_subset_corpus_ids.json").read_text(encoding="utf-8"))["ids"]
    sub_q = json.loads((DER / "t2_subset_queries.json").read_text(encoding="utf-8"))
    items_all = [json.loads(l) for l in (DER / "t2_negation_items.jsonl").read_text(encoding="utf-8").splitlines()]
    rejected = set()
    with open(DER / "t2_negation_items_review.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rejected.add(r["item_id"])
    items = [it for it in items_all if it["item_id"] not in rejected]
    docs = [corpus[i] for i in ids]
    pos_of = {p: i for i, p in enumerate(ids)}
    qtexts = [r["query"] for r in sub_q]
    rel_idx = [np.array([pos_of[p] for p in r["rel"]]) for r in sub_q]
    Dp_t = [corpus[it["pid"]] for it in items]
    Dn_t = [corpus[it["pid"]].replace(it["sentence_pos"], it["sentence_neg"], 1) for it in items]
    Qp_t = [it["sentence_pos"] for it in items]
    Qn_t = [it["sentence_neg"] for it in items]
    idx_dp = np.array([pos_of[it["pid"]] for it in items])
    n_items = len(items)
    idx_dn = np.arange(len(ids), len(ids) + n_items)

    doc_groups = [split(t) for t in docs]
    dn_groups = [split(t) for t in Dn_t]
    frac_docs = frac_flags(doc_groups)
    frac_dn = frac_flags(dn_groups)
    pass_docs = er.negate_flags(docs)
    stats = {
        "n_sentences_docs": int(sum(len(g) for g in doc_groups)),
        "mean_sentences_per_doc": float(np.mean([len(g) for g in doc_groups])),
        "docs_passage_flag": int(pass_docs.sum()),
        "docs_sent_frac_zero": int((frac_docs == 0).sum()),
        "docs_sent_frac_one": int((frac_docs == 1).sum()),
        "docs_sent_frac_between": int(((frac_docs > 0) & (frac_docs < 1)).sum()),
        "mean_sent_frac_docs": float(frac_docs.mean()),
        "Dp_passage_flag": int(er.negate_flags(Dp_t).sum()),
        "Dn_passage_flag": int(er.negate_flags(Dn_t).sum()),
        "mean_sent_frac_Dp": float(frac_flags([split(t) for t in Dp_t]).mean()),
        "mean_sent_frac_Dn": float(frac_dn.mean()),
        "consistency_passage_vs_any_sentence": int(((frac_docs > 0) == pass_docs).sum()),
    }
    log("corpus", len(ids), "queries", len(sub_q), "items", n_items)
    log("stats", stats)

    qf = er.negate_flags(qtexts)
    qpf = {"Qp": er.negate_flags(Qp_t), "Qn": er.negate_flags(Qn_t)}

    settings = [("baseline", 0.0)]
    for meth in ["add_neg", "bipolar"]:
        settings += [(meth, lam) for lam in LAMBDAS if lam > 0]
    settings.append(("project_out", 0.0))

    results = {"meta": {
        "date": "2026-12-18", "dataset": "C-MTEB/T2Retrieval dev 子集（与 2026-12-17 相同）",
        "n_corpus": len(ids), "n_queries": len(sub_q), "n_items": n_items,
        "lambdas": LAMBDAS, "doc_modes": DOC_MODES, "scopes": SCOPES, "fits": FITS,
        "sentence_split": "prepare_retrieval.sentences：按 。！？!?；; 换行 及句末 . 切分",
        "doc_stats": stats, "numpy": np.__version__, "platform": platform.platform(),
    }, "models": {}}

    for label, model, qpref, dpref in MODELS:
        log(f"== {label}")
        D = er.encode_cached(model, dpref, docs, f"{label}-docs")
        Q = er.encode_cached(model, qpref, qtexts, f"{label}-queries")
        Qp = er.encode_cached(model, qpref, Qp_t, f"{label}-polQp")
        Qn = er.encode_cached(model, qpref, Qn_t, f"{label}-polQn")
        Dn = er.encode_cached(model, dpref, Dn_t, f"{label}-polDn")
        SV, bounds = encode_sentences(model, dpref, doc_groups, f"{label}-docs")
        SVn, bounds_n = encode_sentences(model, dpref, dn_groups, f"{label}-polDn")
        sf_docs = sent_flags(doc_groups)
        sf_dn = sent_flags(dn_groups)
        pool_D = group_mean(SV, bounds)
        pool_Dn = group_mean(SVn, bounds_n)

        # 逐查询匹配句
        m_ord = matched_flags(Q, SV, bounds)          # [n_q, n_docs] 句子下标
        m_pp = matched_flags(Qp, SV, bounds)
        m_np = matched_flags(Qn, SV, bounds)
        m_pn = matched_flags(Qp, SVn, bounds_n)       # [n_items, n_Dn]
        m_nn = matched_flags(Qn, SVn, bounds_n)

        def ext_match(m_docs, m_dn):
            # m_docs 是 SV（子语料句子）中的下标，m_dn 是 SVn（D- 句子）中的下标
            return np.concatenate([sf_docs[m_docs], sf_dn[m_dn]], axis=1)
        match = {
            "ord": sf_docs[m_ord],
            "Qp": ext_match(m_pp, m_pn),
            "Qn": ext_match(m_np, m_nn),
        }
        # 匹配句判断的描述统计
        top1_doc_for_q = (Q @ D.T).argmax(1)
        stats_m = {
            "ordinary_pairs_matched_sentence_neg_rate": float(match["ord"].mean()),
            "ordinary_top1_doc_matched_sentence_neg_rate": float(match["ord"][np.arange(len(Q)), top1_doc_for_q].mean()),
            "Dp_matched_by_Qp_neg_rate": float(match["Qp"][np.arange(n_items), idx_dp].mean()),
            "Dn_matched_by_Qp_neg_rate": float(match["Qp"][np.arange(n_items), idx_dn].mean()),
            "Dp_matched_by_Qn_neg_rate": float(match["Qn"][np.arange(n_items), idx_dp].mean()),
            "Dn_matched_by_Qn_neg_rate": float(match["Qn"][np.arange(n_items), idx_dn].mean()),
        }
        log("  matched stats", {k: round(v, 3) for k, v in stats_m.items()})

        entry = {"matched_stats": stats_m, "baseline": {}, "correction": {}}
        # 无修正基线
        m0 = er.retrieval_metrics(Q, D, rel_idx)
        p0 = er.polarity_eval(Qp, Qn, D[idx_dp], Dn, np.concatenate([D, Dn]), idx_dp, idx_dn)
        entry["baseline"]["passage_embedding"] = {"ordinary": er.summarize_metrics(m0), "polarity": er.summarize_pol(p0)}
        mpool = er.retrieval_metrics(Q, pool_D, rel_idx)
        ppool = polarity_scores_q(Qp @ np.concatenate([pool_D, pool_Dn]).T, Qn @ np.concatenate([pool_D, pool_Dn]).T, idx_dp, idx_dn)
        entry["baseline"]["sent_pool_embedding"] = {"ordinary": er.summarize_metrics(mpool), "polarity": er.summarize_pol(ppool)}
        cos_pool = float((pool_D * D).sum(1).mean())
        entry["baseline"]["mean_cos_sentpool_vs_passage_doc"] = cos_pool
        log(f"  baseline passage nDCG@10={m0['ndcg@10'].mean():.4f} pair={p0['pair_ok'].mean():.3f}; "
            f"sent_pool nDCG@10={mpool['ndcg@10'].mean():.4f} pair={ppool['pair_ok'].mean():.3f}; cos={cos_pool:.3f}")

        C_pass = np.concatenate([D, Dn])

        for fit in FITS:
            dirs = er.direction_for(model, qpref, dpref, fit)
            dq, dd = dirs["query"]["d"], dirs["doc"]["d"]
            for scope in SCOPES:
                for mode in DOC_MODES:
                    grid = []
                    for meth, lam in settings:
                        q_m = "baseline" if scope == "doc_only" else meth
                        d_m = meth
                        Qc = er.apply_corr(Q, qf, dq, q_m, lam)
                        Qpc = er.apply_corr(Qp, qpf["Qp"], dq, q_m, lam)
                        Qnc = er.apply_corr(Qn, qpf["Qn"], dq, q_m, lam)
                        if mode in ("passage", "sent_frac"):
                            s_docs = pass_docs.astype(np.float32) if mode == "passage" else frac_docs
                            s_dn = (er.negate_flags(Dn_t) if mode == "passage" else frac_dn).astype(np.float32)
                            Dc = apply_weighted(D, s_docs, dd, d_m, lam)
                            Dnc = apply_weighted(Dn, s_dn, dd, d_m, lam)
                            mm = er.retrieval_metrics(Qc, Dc, rel_idx)
                            Cext = np.concatenate([Dc, Dnc])
                            pp = polarity_scores_q(Qpc @ Cext.T, Qnc @ Cext.T, idx_dp, idx_dn)
                            ref_m, ref_p = m0, p0
                        elif mode == "sent_pool":
                            Dc = corrected_pool(SV, bounds, sf_docs, dd, d_m, lam)
                            Dnc = corrected_pool(SVn, bounds_n, sf_dn, dd, d_m, lam)
                            mm = er.retrieval_metrics(Qc, Dc, rel_idx)
                            Cext = np.concatenate([Dc, Dnc])
                            pp = polarity_scores_q(Qpc @ Cext.T, Qnc @ Cext.T, idx_dp, idx_dn)
                            ref_m, ref_p = mpool, ppool
                        else:  # sent_match
                            mm = retrieval_metrics_q(matched_scores(Qc, D, match["ord"], dd, d_m, lam), rel_idx)
                            Sp = matched_scores(Qpc, C_pass, match["Qp"], dd, d_m, lam)
                            Sn = matched_scores(Qnc, C_pass, match["Qn"], dd, d_m, lam)
                            pp = polarity_scores_q(Sp, Sn, idx_dp, idx_dn)
                            ref_m, ref_p = m0, p0
                        rec = {"fit": fit, "scope": scope, "doc_mode": mode, "method": meth, "lambda": lam,
                               "ordinary": er.summarize_metrics(mm), "polarity": er.summarize_pol(pp),
                               "delta_ndcg@10_vs_own_baseline": er.paired(mm["ndcg@10"], ref_m["ndcg@10"]),
                               "delta_pair_ok_vs_own_baseline": er.paired(pp["pair_ok"], ref_p["pair_ok"])}
                        grid.append(rec)
                    entry["correction"].setdefault(fit, {})[f"{scope}/{mode}"] = grid
                    for rec in grid:
                        if rec["method"] in ("bipolar", "add_neg") and rec["lambda"] in (0.25, 0.5, 1.0):
                            log(f"  {fit} [{scope}/{mode}] {rec['method']} λ={rec['lambda']}: "
                                f"nDCG@10={rec['ordinary']['ndcg@10']:.4f} pair={rec['polarity']['pair_ok']:.3f} "
                                f"pos={rec['polarity']['pos_q_ok']:.3f} neg={rec['polarity']['neg_q_ok']:.3f}")
        results["models"][label] = entry

    results["meta"]["seconds"] = round(time.time() - t0, 1)
    (OUT / "sentence_doc_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"done in {results['meta']['seconds']}s")


if __name__ == "__main__":
    main()
