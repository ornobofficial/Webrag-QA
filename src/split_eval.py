import os, json, re
os.environ["HF_HOME"] = r"D:\AI_Work\Projects\Webrag-QA\data\hf_cache"

import numpy as np
from sentence_transformers import SentenceTransformer

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

corpus = load_jsonl("data/corpus.jsonl")
questions = load_jsonl("data/questions.jsonl")
titles = [p["title"] for p in corpus]
K = 20

passage_emb = np.load("data/passage_embeddings.npy")
bm25_s = np.load("data/bm25_scores.npy")          # cached by hybrid_eval.py
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
q_emb = model.encode([q["question"] for q in questions], batch_size=64,
                     normalize_embeddings=True)
dense_s = q_emb @ passage_emb.T

def minmax(s):
    mn, mx = s.min(1, keepdims=True), s.max(1, keepdims=True)
    return (s - mn) / (mx - mn + 1e-9)

def evaluate(scores, idx):
    top = np.argsort(-scores[idx], axis=1)[:, :K]
    rec = {1: [], 5: [], 10: [], 20: []}
    rr = []
    for qi, ids in zip(idx, top):
        ranked = [titles[i] for i in ids]
        gold = set(questions[qi]["gold_titles"])
        for k in rec:
            rec[k].append(len(gold & set(ranked[:k])) / len(gold))
        rank = next((r + 1 for r, t in enumerate(ranked) if t in gold), None)
        rr.append(1 / rank if rank else 0.0)
    out = {f"R@{k}": float(np.mean(v)) for k, v in rec.items()}
    out["MRR"] = float(np.mean(rr))
    return out

dev = np.arange(0, 500)
test = np.arange(500, 1000)

nb, nd = minmax(bm25_s), minmax(dense_s)
alphas = [round(a, 2) for a in np.arange(0.1, 0.95, 0.1)]

# Choose alpha on DEV only, using MRR
dev_scores = {a: evaluate(a * nd + (1 - a) * nb, dev)["MRR"] for a in alphas}
best_alpha = max(dev_scores, key=dev_scores.get)
print("Dev MRR per alpha:", {a: round(v, 3) for a, v in dev_scores.items()})
print("Best alpha chosen on dev:", best_alpha)

# Report on TEST
rank_b = np.argsort(np.argsort(-bm25_s, axis=1), axis=1)
rank_d = np.argsort(np.argsort(-dense_s, axis=1), axis=1)
rrf = 1 / (60 + rank_b + 1) + 1 / (60 + rank_d + 1)

results = {
    "BM25": evaluate(bm25_s, test),
    "Dense": evaluate(dense_s, test),
    "Hybrid-RRF": evaluate(rrf, test),
    f"Hybrid-w(alpha={best_alpha})": evaluate(best_alpha * nd + (1 - best_alpha) * nb, test),
}

print("\nTEST SET (questions 500-999)")
print(f"{'Method':22s} R@1    R@5    R@10   R@20   MRR")
for name, r in results.items():
    print(f"{name:22s} {r['R@1']:.3f}  {r['R@5']:.3f}  {r['R@10']:.3f}  {r['R@20']:.3f}  {r['MRR']:.3f}")

with open("results/split_results.json", "w") as f:
    json.dump({"best_alpha": best_alpha, "dev_mrr": dev_scores, "test": results}, f, indent=2)