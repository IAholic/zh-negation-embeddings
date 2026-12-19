"""在 MMarcoRetrieval 子集上复核否定查询、训练无关修正与按句子判断文档否定（2026-12-19）。

输入：scripts/prepare_mmarco_retrieval.py 的输出 + 人工审核 data/derived/retrieval/mmarco_negation_items_review.tsv。
计算完全复用 2026-12-17 的 scripts/evaluate_retrieval.py 和 2026-12-18 的
scripts/evaluate_sentence_doc_negation.py 中的函数（指标、修正、方向、句子判断），只替换数据：
- 2026-12-17 部分：无修正基线；both/orig、query_only/orig、doc_only/orig、both/strict、query_only/strict；
  add_neg、bipolar、project_out；方向来源 unreviewed361、templates。另外跑 bge-small-zh 查询不加指令的基线。
- 2026-12-18 部分：文档侧判断 passage、sent_frac、sent_match、sent_pool；作用范围 both、doc_only。
bootstrap 与配对差的随机种子沿用 20261217，重采样 10000 次。

用法：python scripts/evaluate_mmarco_retrieval.py
输出：results/mmarco_retrieval/mmarco_results.json、mmarco_sentence_doc_results.json；
缓存 results/cache/mmarco_retrieval/、results/cache/mmarco_sentence_doc/（不提交）。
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
import evaluate_retrieval as er  # noqa: E402
import evaluate_sentence_doc_negation as es  # noqa: E402
from prepare_mmarco_retrieval import load_raw  # noqa: E402

DER = ROOT / "data" / "derived" / "retrieval"
OUT = ROOT / "results" / "mmarco_retrieval"
er.CACHE = ROOT / "results" / "cache" / "mmarco_retrieval"
es.SCACHE = ROOT / "results" / "cache" / "mmarco_sentence_doc"

BGE_INSTR = er.BGE_INSTR
MODELS = [
    ("bge-small-zh", "bge-small-zh", BGE_INSTR, ""),
    ("bge-small-zh-noinstr", "bge-small-zh", "", ""),
    ("bge-base-zh", "bge-base-zh", BGE_INSTR, ""),
    ("multilingual-minilm", "multilingual-minilm", "", ""),
]
MAIN_MODELS = er.MAIN_MODELS
LAMBDAS = er.LAMBDAS


def log(*a):
    print(*a, flush=True)


def load_data():
    corpus, queries, rel = load_raw()
    ids = json.loads((DER / "mmarco_subset_corpus_ids.json").read_text(encoding="utf-8"))["ids"]
    sub_q = json.loads((DER / "mmarco_subset_queries.json").read_text(encoding="utf-8"))
    items_all = [json.loads(l) for l in (DER / "mmarco_negation_items.jsonl").read_text(encoding="utf-8").splitlines()]
    rejected = set()
    with open(DER / "mmarco_negation_items_review.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rejected.add(r["item_id"])
    items = [it for it in items_all if it["item_id"] not in rejected]
    docs = [corpus[i] for i in ids]
    pos_of = {p: i for i, p in enumerate(ids)}
    d = {
        "ids": ids, "sub_q": sub_q, "items_all": items_all, "rejected": rejected, "items": items,
        "docs": docs,
        "qtexts": [r["query"] for r in sub_q],
        "rel_idx": [np.array([pos_of[p] for p in r["rel"]]) for r in sub_q],
        "Dp_t": [corpus[it["pid"]] for it in items],
        "Dn_t": [corpus[it["pid"]].replace(it["sentence_pos"], it["sentence_neg"], 1) for it in items],
        "Qp_t": [it["sentence_pos"] for it in items],
        "Qn_t": [it["sentence_neg"] for it in items],
        "idx_dp": np.array([pos_of[it["pid"]] for it in items]),
        "idx_dn": np.arange(len(ids), len(ids) + len(items)),
    }
    assert all(corpus[it["pid"]].count(it["sentence_pos"]) == 1 for it in items)
    return d


def settings_grid():
    s = [("baseline", 0.0)]
    for meth in ["add_neg", "bipolar"]:
        s += [(meth, lam) for lam in LAMBDAS if lam > 0]
    s.append(("project_out", 0.0))
    return s


def run_retrieval(d):
    """对应 2026-12-17 的 evaluate_retrieval.py。"""
    t0 = time.time()
    ids, sub_q, items, docs = d["ids"], d["sub_q"], d["items"], d["docs"]
    qtexts, rel_idx = d["qtexts"], d["rel_idx"]
    Qp_t, Qn_t, Dp_t, Dn_t, idx_dp, idx_dn = (d[k] for k in ["Qp_t", "Qn_t", "Dp_t", "Dn_t", "idx_dp", "idx_dn"])
    q_cue = er.negate_flags(qtexts)
    q_strict = np.array([any(c in t for c in er.STRICT_NEG_Q) for t in qtexts])
    d_cue = er.negate_flags(docs)
    pol_flags = {"Qp": er.negate_flags(Qp_t), "Qn": er.negate_flags(Qn_t),
                 "Dp": er.negate_flags(Dp_t), "Dn": er.negate_flags(Dn_t)}
    log("polarity cue flags:", {k: int(v.sum()) for k, v in pol_flags.items()}, "of", len(items))
    log("ordinary: queries with cue", int(q_cue.sum()), "strict", int(q_strict.sum()), "docs with cue", int(d_cue.sum()))
    strict_stats = {"queries_strict_detector": int(sum(er.has_negation_strict(t) for t in qtexts)),
                    "docs_strict_detector": int(sum(er.has_negation_strict(t) for t in docs)),
                    "polarity_strict_flags": {k: int(sum(er.has_negation_strict(t) for t in v)) for k, v in
                                              [("Qp", Qp_t), ("Qn", Qn_t), ("Dp", Dp_t), ("Dn", Dn_t)]}}
    log("strict detector:", strict_stats)
    results = {"meta": {
        "date": "2026-12-19", "seed_sampling": 20261219, "seed_boot": er.SEED, "n_boot": er.N_BOOT,
        "lambdas": LAMBDAS, "dataset": "C-MTEB/MMarcoRetrieval (dev qrels)",
        "n_corpus": len(ids), "n_queries": len(sub_q),
        "n_neg_items_auto": len(d["items_all"]), "n_neg_items_rejected": len(d["rejected"]),
        "n_neg_items_kept": len(items),
        "bge_query_instruction": BGE_INSTR,
        "variants": [f"{a}/{b}" for a, b in er.VARIANTS],
        "strict_detector_stats": strict_stats,
        "cue_stats": {"queries_with_cue": int(q_cue.sum()), "queries_strict_neg": int(q_strict.sum()),
                      "docs_with_cue": int(d_cue.sum()),
                      "polarity_flags": {k: int(v.sum()) for k, v in pol_flags.items()}},
        "numpy": np.__version__, "platform": platform.platform(),
    }, "lexical": {
        "char-jaccard": er.lexical_polarity(items, Dp_t, Dn_t, ev.lexical_jaccard),
        "char-bigram-dice": er.lexical_polarity(items, Dp_t, Dn_t, ev.lexical_bigram_dice),
    }, "models": {}}
    # 全部自动构造项（含被剔除项）的敏感性对照
    allit = d["items_all"]
    corpus, _, _ = load_raw()
    pos_of = {p: i for i, p in enumerate(ids)}

    for label, model, qpref, dpref in MODELS:
        log(f"== {label}")
        D = er.encode_cached(model, dpref, docs, f"{label}-docs")
        Q = er.encode_cached(model, qpref, qtexts, f"{label}-queries")
        Qp = er.encode_cached(model, qpref, Qp_t, f"{label}-polQp")
        Qn = er.encode_cached(model, qpref, Qn_t, f"{label}-polQn")
        Dn = er.encode_cached(model, dpref, Dn_t, f"{label}-polDn")
        Dp = D[idx_dp]
        C_ext = np.concatenate([D, Dn])
        m = er.retrieval_metrics(Q, D, rel_idx)
        base = {
            "ordinary": er.summarize_metrics(m),
            "ordinary_query_with_cue": er.summarize_metrics(m, q_cue),
            "ordinary_query_without_cue": er.summarize_metrics(m, ~q_cue),
            "ordinary_query_strict_neg": er.summarize_metrics(m, q_strict),
        }
        p = er.polarity_eval(Qp, Qn, Dp, Dn, C_ext, idx_dp, idx_dn)
        base["polarity"] = er.summarize_pol(p)
        base["per_item_polarity"] = {"item_ids": [it["item_id"] for it in items],
                                    **{k: p[k].tolist() for k in ["pos_q_ok", "neg_q_ok", "pair_ok"]}}
        # 敏感性：全部自动构造项
        Dp_a = [corpus[it["pid"]] for it in allit]
        Dn_a = [corpus[it["pid"]].replace(it["sentence_pos"], it["sentence_neg"], 1) for it in allit]
        Qpa = er.encode_cached(model, qpref, [it["sentence_pos"] for it in allit], f"{label}-polQp-all")
        Qna = er.encode_cached(model, qpref, [it["sentence_neg"] for it in allit], f"{label}-polQn-all")
        Dna = er.encode_cached(model, dpref, Dn_a, f"{label}-polDn-all")
        idp_a = np.array([pos_of[it["pid"]] for it in allit])
        idn_a = np.arange(len(ids), len(ids) + len(allit))
        pa = er.polarity_eval(Qpa, Qna, D[idp_a], Dna, np.concatenate([D, Dna]), idp_a, idn_a)
        base["polarity_all_auto_items"] = er.summarize_pol(pa)
        entry = {"baseline": base, "directions": {}, "correction": {}}

        if label in MAIN_MODELS:
            for fit in ["unreviewed361", "templates"]:
                dirs = er.direction_for(model, qpref, dpref, fit)
                entry["directions"][fit] = {s: {k: v for k, v in dirs[s].items() if k != "d"} for s in dirs}
                for scope, detector in er.VARIANTS:
                    grid = []
                    qf = er.side_flags(qtexts, detector)
                    df = er.side_flags(docs, detector)
                    pf = {k: er.side_flags(v, detector) for k, v in
                          [("Qp", Qp_t), ("Qn", Qn_t), ("Dp", Dp_t), ("Dn", Dn_t)]}
                    for meth, lam in settings_grid():
                        dq, dd = dirs["query"]["d"], dirs["doc"]["d"]
                        q_m = "baseline" if scope == "doc_only" else meth
                        d_m = "baseline" if scope == "query_only" else meth
                        Qc = er.apply_corr(Q, qf, dq, q_m, lam)
                        Dc = er.apply_corr(D, df, dd, d_m, lam)
                        mm = er.retrieval_metrics(Qc, Dc, rel_idx)
                        Qpc = er.apply_corr(Qp, pf["Qp"], dq, q_m, lam)
                        Qnc = er.apply_corr(Qn, pf["Qn"], dq, q_m, lam)
                        Dnc = er.apply_corr(Dn, pf["Dn"], dd, d_m, lam)
                        Dpc = Dc[idx_dp]
                        pp = er.polarity_eval(Qpc, Qnc, Dpc, Dnc, np.concatenate([Dc, Dnc]), idx_dp, idx_dn)
                        rec = {"scope": scope, "detector": detector, "method": meth, "lambda": lam,
                               "ordinary": er.summarize_metrics(mm),
                               "ordinary_query_with_cue": er.summarize_metrics(mm, q_cue),
                               "ordinary_query_without_cue": er.summarize_metrics(mm, ~q_cue),
                               "polarity": er.summarize_pol(pp),
                               "delta_ndcg@10_vs_baseline": er.paired(mm["ndcg@10"], m["ndcg@10"]),
                               "delta_pair_ok_vs_baseline": er.paired(pp["pair_ok"], p["pair_ok"])}
                        grid.append(rec)
                        if meth in ("bipolar", "add_neg") and lam in (0.25, 0.5, 1.0) or meth in ("baseline", "project_out"):
                            log(f"  {fit} [{scope}/{detector}] {meth} λ={lam}: nDCG@10={rec['ordinary']['ndcg@10']:.4f} "
                                f"pair={rec['polarity']['pair_ok']:.3f} pos={rec['polarity']['pos_q_ok']:.3f} neg={rec['polarity']['neg_q_ok']:.3f}")
                    entry["correction"].setdefault(fit, {})[f"{scope}/{detector}"] = grid
        results["models"][label] = entry
        b = base
        log(f"  baseline ordinary nDCG@10={b['ordinary']['ndcg@10']:.4f} polarity pair={b['polarity']['pair_ok']:.3f} "
            f"pos={b['polarity']['pos_q_ok']:.3f} neg={b['polarity']['neg_q_ok']:.3f} "
            f"all-auto pair={b['polarity_all_auto_items']['pair_ok']:.3f}")
    results["meta"]["seconds"] = round(time.time() - t0, 1)
    (OUT / "mmarco_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"retrieval part done in {results['meta']['seconds']}s")


def run_sentence_doc(d):
    """对应 2026-12-18 的 evaluate_sentence_doc_negation.py。"""
    t0 = time.time()
    ids, sub_q, items, docs = d["ids"], d["sub_q"], d["items"], d["docs"]
    qtexts, rel_idx = d["qtexts"], d["rel_idx"]
    Qp_t, Qn_t, Dp_t, Dn_t, idx_dp, idx_dn = (d[k] for k in ["Qp_t", "Qn_t", "Dp_t", "Dn_t", "idx_dp", "idx_dn"])
    n_items = len(items)
    doc_groups = [es.split(t) for t in docs]
    dn_groups = [es.split(t) for t in Dn_t]
    frac_docs = es.frac_flags(doc_groups)
    frac_dn = es.frac_flags(dn_groups)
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
        "mean_sent_frac_Dp": float(es.frac_flags([es.split(t) for t in Dp_t]).mean()),
        "mean_sent_frac_Dn": float(frac_dn.mean()),
        "consistency_passage_vs_any_sentence": int(((frac_docs > 0) == pass_docs).sum()),
    }
    log("corpus", len(ids), "queries", len(sub_q), "items", n_items)
    log("stats", stats)
    qf = er.negate_flags(qtexts)
    qpf = {"Qp": er.negate_flags(Qp_t), "Qn": er.negate_flags(Qn_t)}
    results = {"meta": {
        "date": "2026-12-19", "dataset": "C-MTEB/MMarcoRetrieval dev 子集（与本目录 mmarco_results.json 相同）",
        "n_corpus": len(ids), "n_queries": len(sub_q), "n_items": n_items,
        "lambdas": LAMBDAS, "doc_modes": es.DOC_MODES, "scopes": es.SCOPES, "fits": es.FITS,
        "sentence_split": "prepare_retrieval.sentences：按 。！？!?；; 换行 及句末 . 切分",
        "doc_stats": stats, "numpy": np.__version__, "platform": platform.platform(),
    }, "models": {}}

    for label, model, qpref, dpref in MODELS:
        if label not in MAIN_MODELS:
            continue
        log(f"== {label}")
        D = er.encode_cached(model, dpref, docs, f"{label}-docs")
        Q = er.encode_cached(model, qpref, qtexts, f"{label}-queries")
        Qp = er.encode_cached(model, qpref, Qp_t, f"{label}-polQp")
        Qn = er.encode_cached(model, qpref, Qn_t, f"{label}-polQn")
        Dn = er.encode_cached(model, dpref, Dn_t, f"{label}-polDn")
        SV, bounds = es.encode_sentences(model, dpref, doc_groups, f"{label}-docs")
        SVn, bounds_n = es.encode_sentences(model, dpref, dn_groups, f"{label}-polDn")
        sf_docs = es.sent_flags(doc_groups)
        sf_dn = es.sent_flags(dn_groups)
        pool_D = es.group_mean(SV, bounds)
        pool_Dn = es.group_mean(SVn, bounds_n)

        m_ord = es.matched_flags(Q, SV, bounds)
        m_pp = es.matched_flags(Qp, SV, bounds)
        m_np = es.matched_flags(Qn, SV, bounds)
        m_pn = es.matched_flags(Qp, SVn, bounds_n)
        m_nn = es.matched_flags(Qn, SVn, bounds_n)

        def ext_match(m_docs, m_dn):
            return np.concatenate([sf_docs[m_docs], sf_dn[m_dn]], axis=1)
        match = {"ord": sf_docs[m_ord], "Qp": ext_match(m_pp, m_pn), "Qn": ext_match(m_np, m_nn)}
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
        m0 = er.retrieval_metrics(Q, D, rel_idx)
        p0 = er.polarity_eval(Qp, Qn, D[idx_dp], Dn, np.concatenate([D, Dn]), idx_dp, idx_dn)
        entry["baseline"]["passage_embedding"] = {"ordinary": er.summarize_metrics(m0), "polarity": er.summarize_pol(p0)}
        mpool = er.retrieval_metrics(Q, pool_D, rel_idx)
        ppool = es.polarity_scores_q(Qp @ np.concatenate([pool_D, pool_Dn]).T, Qn @ np.concatenate([pool_D, pool_Dn]).T, idx_dp, idx_dn)
        entry["baseline"]["sent_pool_embedding"] = {"ordinary": er.summarize_metrics(mpool), "polarity": er.summarize_pol(ppool)}
        cos_pool = float((pool_D * D).sum(1).mean())
        entry["baseline"]["mean_cos_sentpool_vs_passage_doc"] = cos_pool
        log(f"  baseline passage nDCG@10={m0['ndcg@10'].mean():.4f} pair={p0['pair_ok'].mean():.3f}; "
            f"sent_pool nDCG@10={mpool['ndcg@10'].mean():.4f} pair={ppool['pair_ok'].mean():.3f}; cos={cos_pool:.3f}")
        C_pass = np.concatenate([D, Dn])

        for fit in es.FITS:
            dirs = er.direction_for(model, qpref, dpref, fit)
            dq, dd = dirs["query"]["d"], dirs["doc"]["d"]
            for scope in es.SCOPES:
                for mode in es.DOC_MODES:
                    grid = []
                    for meth, lam in settings_grid():
                        q_m = "baseline" if scope == "doc_only" else meth
                        d_m = meth
                        Qc = er.apply_corr(Q, qf, dq, q_m, lam)
                        Qpc = er.apply_corr(Qp, qpf["Qp"], dq, q_m, lam)
                        Qnc = er.apply_corr(Qn, qpf["Qn"], dq, q_m, lam)
                        if mode in ("passage", "sent_frac"):
                            s_docs = pass_docs.astype(np.float32) if mode == "passage" else frac_docs
                            s_dn = (er.negate_flags(Dn_t) if mode == "passage" else frac_dn).astype(np.float32)
                            Dc = es.apply_weighted(D, s_docs, dd, d_m, lam)
                            Dnc = es.apply_weighted(Dn, s_dn, dd, d_m, lam)
                            mm = er.retrieval_metrics(Qc, Dc, rel_idx)
                            Cext = np.concatenate([Dc, Dnc])
                            pp = es.polarity_scores_q(Qpc @ Cext.T, Qnc @ Cext.T, idx_dp, idx_dn)
                            ref_m, ref_p = m0, p0
                        elif mode == "sent_pool":
                            Dc = es.corrected_pool(SV, bounds, sf_docs, dd, d_m, lam)
                            Dnc = es.corrected_pool(SVn, bounds_n, sf_dn, dd, d_m, lam)
                            mm = er.retrieval_metrics(Qc, Dc, rel_idx)
                            Cext = np.concatenate([Dc, Dnc])
                            pp = es.polarity_scores_q(Qpc @ Cext.T, Qnc @ Cext.T, idx_dp, idx_dn)
                            ref_m, ref_p = mpool, ppool
                        else:
                            mm = es.retrieval_metrics_q(es.matched_scores(Qc, D, match["ord"], dd, d_m, lam), rel_idx)
                            Sp = es.matched_scores(Qpc, C_pass, match["Qp"], dd, d_m, lam)
                            Sn = es.matched_scores(Qnc, C_pass, match["Qn"], dd, d_m, lam)
                            pp = es.polarity_scores_q(Sp, Sn, idx_dp, idx_dn)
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
    (OUT / "mmarco_sentence_doc_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"sentence-doc part done in {results['meta']['seconds']}s")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_data()
    log(f"corpus={len(d['ids'])} queries={len(d['sub_q'])} negation items auto={len(d['items_all'])} "
        f"rejected={len(d['rejected'])} kept={len(d['items'])}")
    run_retrieval(d)
    run_sentence_doc(d)


if __name__ == "__main__":
    main()
