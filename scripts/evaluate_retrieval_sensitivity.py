"""极性检索的敏感性对照：包含被人工剔除项时（全部 169 项）以及仅被剔除的 30 项的结果。
依赖 scripts/evaluate_retrieval.py 生成的文档向量缓存。
用法：python scripts/evaluate_retrieval_sensitivity.py
"""
import json, sys, csv, numpy as np
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import evaluate_retrieval as er
from prepare_retrieval import load_raw
corpus,_,_=load_raw()
ids=json.load(open('data/derived/retrieval/t2_subset_corpus_ids.json'))['ids']
items_all=[json.loads(l) for l in open('data/derived/retrieval/t2_negation_items.jsonl')]
rej={r['item_id'] for r in csv.DictReader(open('data/derived/retrieval/t2_negation_items_review.tsv'),delimiter='\t')}
pos={p:i for i,p in enumerate(ids)}
out={}
for label,model,qp,dp in er.MODELS:
    D=er.encode_cached(model,dp,[corpus[i] for i in ids],f"{label}-docs")
    res={}
    for name,items in [('all_auto',items_all),('rejected',[it for it in items_all if it['item_id'] in rej])]:
        Qp=er.encode_cached(model,qp,[it['sentence_pos'] for it in items],f"sens-{label}-{name}-Qp")
        Qn=er.encode_cached(model,qp,[it['sentence_neg'] for it in items],f"sens-{label}-{name}-Qn")
        Dn=er.encode_cached(model,dp,[corpus[it['pid']].replace(it['sentence_pos'],it['sentence_neg'],1) for it in items],f"sens-{label}-{name}-Dn")
        idx=np.array([pos[it['pid']] for it in items]); Dp=D[idx]
        p=er.polarity_eval(Qp,Qn,Dp,Dn,np.concatenate([D,Dn]),idx,np.arange(len(ids),len(ids)+len(items)))
        res[name]=er.summarize_pol(p)
    # lexical on all
    out[label]=res
    print(label, {k:(v['n'], round(v['pos_q_ok'],3), round(v['neg_q_ok'],3), round(v['pair_ok'],3)) for k,v in res.items()})
for fn,nm in [(er.ev.lexical_jaccard,'jaccard'),(er.ev.lexical_bigram_dice,'dice')]:
    print(nm, 'all', er.lexical_polarity(items_all,[corpus[it['pid']] for it in items_all],[corpus[it['pid']].replace(it['sentence_pos'],it['sentence_neg'],1) for it in items_all],fn)['pair_ok'])
json.dump(out, open('results/retrieval/polarity_sensitivity_unreviewed.json','w'), ensure_ascii=False, indent=2)
