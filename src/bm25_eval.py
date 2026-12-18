import json, re, time
import numpy as np
from rank_bm25 import BM25Okapi

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def tokenize(text):
    return re.findall(r"\w+", text.lower())

corpus = load_jsonl("data/corpus.jsonl")
questions = load_jsonl("data/questions.jsonl")
titles = [p["title"] for p in corpus]

# Index: each passage is title + text, split into lowercase words
bm25 = BM25Okapi([tokenize(p["title"] + " " + p["text"]) for p in corpus])

K = 20
recall_at = {1: [], 5: [], 10: [], 20: []}
rr = []

start = time.time()
for q in questions:
    scores = bm25.get_scores(tokenize(q["question"]))
    top = np.argsort(scores)[::-1][:K]
    ranked_titles = [titles[i] for i in top]
    gold = set(q["gold_titles"])

    for k in recall_at:
        found = len(gold & set(ranked_titles[:k]))
        recall_at[k].append(found / len(gold))   # fraction of gold passages found

    rank = next((r + 1 for r, t in enumerate(ranked_titles) if t in gold), None)
    rr.append(1 / rank if rank else 0.0)

print(f"Time: {time.time() - start:.1f}s")
for k, v in recall_at.items():
    print(f"BM25 Recall@{k}: {np.mean(v):.3f}")
print(f"BM25 MRR@{K}: {np.mean(rr):.3f}")