"""从 negationminpairs 的 XNLI 中文文件构造候选三元组（只在本地生成，不提交句子）。

原始数据每条最小对有 Orig 和 Mod 两个版本，Mod 是从 Orig 中删去否定标记得到的。
筛选规则：
1. 只有一句被改动（前提或假设），另一句在两个版本中相同；
2. 两个版本的 gold 标签一个是 contradiction、一个是 entailment；
3. 锚句 = 未被改动的那一句；
   正确候选 = 使标签为 entailment 的那个版本的被改动句；
   否定候选 = 使标签为 contradiction 的那个版本的被改动句；
4. 去掉原文中的分词空格。
输出 data/raw/negminpairs_zh_candidates.jsonl，字段含 pair_id，供人工审核后按 ID 取子集。
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "negminpairs_xnli_zh.test.jsonl"
OUT = ROOT / "data" / "raw" / "negminpairs_zh_candidates.jsonl"


def ns(s: str) -> str:
    return s.replace(" ", "")


def main():
    pairs = collections.defaultdict(dict)
    for line in SRC.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        pid, ver = r["pairID"].rsplit("_", 1)
        pairs[pid][ver] = r
    out = []
    stats = collections.Counter()
    for pid, v in pairs.items():
        if set(v) != {"Orig", "Mod"}:
            continue
        o, m = v["Orig"], v["Mod"]
        c1 = ns(o["sentence1"]) != ns(m["sentence1"])
        c2 = ns(o["sentence2"]) != ns(m["sentence2"])
        if c1 == c2:
            stats["skip_changed_both_or_neither"] += 1
            continue
        if {o["gold_label"], m["gold_label"]} != {"contradiction", "entailment"}:
            stats["skip_labels"] += 1
            continue
        neg_ver, pos_ver = (o, m) if o["gold_label"] == "contradiction" else (m, o)
        if c2:
            anchor = ns(o["sentence1"])
            pos, neg = ns(pos_ver["sentence2"]), ns(neg_ver["sentence2"])
        else:
            anchor = ns(o["sentence2"])
            pos, neg = ns(pos_ver["sentence1"]), ns(neg_ver["sentence1"])
        out.append({
            "pair_id": pid,
            "changed": "hypothesis" if c2 else "premise",
            "anchor": anchor,
            "entailment": pos,
            "negative": neg,
            "orig_label": o["gold_label"],
            "mod_label": m["gold_label"],
        })
    out.sort(key=lambda x: int(x["pair_id"]))
    with OUT.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("pairs total:", len(pairs), "candidates:", len(out), dict(stats))
    print(collections.Counter(r["changed"] for r in out))


if __name__ == "__main__":
    main()
