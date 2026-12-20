import os, json
os.environ["HF_HOME"] = r"D:\AI_Work\Projects\Webrag-QA\data\hf_cache"

import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def tokenize(text):
    return re.findall(r"\w+", text.lower())

corpus = load_jsonl("data/corpus.jsonl")
questions = load_jsonl("data/questions.jsonl")
titles = [p["title"] for p in corpus]
K = 20

# Dense scores: reuse the saved passage embeddings
passage_emb = np.load("data/passage_embeddings.npy")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
q_emb = model.encode([q["question"] for q in questions], batch_size=64,
                     normalize_embeddings=True)
dense_s = q_emb @ passage_emb.T                      # cosine similarity matrix

# BM25 scores: computed once, then cached
bm25_path = "data/bm25_scores.npy"
if os.path.exists(bm25_path):
    bm25_s = np.load(bm25_path)
else:
    bm25 = BM25Okapi([tokenize(p["title"] + " " + p["text"]) for p in corpus])
    bm25_s = np.array([bm25.get_scores(tokenize(q["question"])) for q in questions])
    np.save(bm25_path, bm25_s)

def minmax(s):
    mn, mx = s.min(1, keepdims=True), s.max(1, keepdims=True)
    return (s - mn) / (mx - mn + 1e-9)

def evaluate(scores):
    top = np.argsort(-scores, axis=1)[:, :K]
    rec = {1: [], 5: [], 10: [], 20: []}
    rr = []
    for q, ids in zip(questions, top):
        ranked = [titles[i] for i in ids]
        gold = set(q["gold_titles"])
        for k in rec:
            rec[k].append(len(gold & set(ranked[:k])) / len(gold))
        rank = next((r + 1 for r, t in enumerate(ranked) if t in gold), None)
        rr.append(1 / rank if rank else 0.0)
    out = {f"R@{k}": float(np.mean(v)) for k, v in rec.items()}
    out["MRR"] = float(np.mean(rr))
    return out

results = {}
results["BM25"] = evaluate(bm25_s)
results["Dense"] = evaluate(dense_s)

# Reciprocal Rank Fusion: combine rankings, not raw scores
rank_b = np.argsort(np.argsort(-bm25_s, axis=1), axis=1)
rank_d = np.argsort(np.argsort(-dense_s, axis=1), axis=1)
results["Hybrid-RRF"] = evaluate(1 / (60 + rank_b + 1) + 1 / (60 + rank_d + 1))

# Weighted fusion: alpha = weight on dense, (1 - alpha) on BM25
nb, nd = minmax(bm25_s), minmax(dense_s)
for a in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    results[f"Hybrid-w(alpha={a})"] = evaluate(a * nd + (1 - a) * nb)

print(f"{'Method':22s} R@1    R@5    R@10   R@20   MRR")
for name, r in results.items():
    print(f"{name:22s} {r['R@1']:.3f}  {r['R@5']:.3f}  {r['R@10']:.3f}  {r['R@20']:.3f}  {r['MRR']:.3f}")

os.makedirs("results", exist_ok=True)
with open("results/retrieval_results.json", "w") as f:
    json.dump(results, f, indent=2)