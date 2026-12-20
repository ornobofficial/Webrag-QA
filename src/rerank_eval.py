import os, json, re, time
os.environ["HF_HOME"] = r"D:\AI_Work\Projects\Webrag-QA\data\hf_cache"

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

corpus = load_jsonl("data/corpus.jsonl")
questions = load_jsonl("data/questions.jsonl")
titles = [p["title"] for p in corpus]
texts = [p["title"] + ". " + p["text"] for p in corpus]
K = 20
ALPHA = json.load(open("results/split_results.json"))["best_alpha"]

passage_emb = np.load("data/passage_embeddings.npy")
bm25_s = np.load("data/bm25_scores.npy")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
q_emb = model.encode([q["question"] for q in questions], batch_size=64,
                     normalize_embeddings=True)
dense_s = q_emb @ passage_emb.T

def minmax(s):
    mn, mx = s.min(1, keepdims=True), s.max(1, keepdims=True)
    return (s - mn) / (mx - mn + 1e-9)

hybrid = ALPHA * minmax(dense_s) + (1 - ALPHA) * minmax(bm25_s)

test = range(500, 1000)
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def metrics(rankings):
    rec = {1: [], 5: [], 10: [], 20: []}
    rr = []
    for qi, ranked in rankings:
        gold = set(questions[qi]["gold_titles"])
        for k in rec:
            rec[k].append(len(gold & set(ranked[:k])) / len(gold))
        rank = next((r + 1 for r, t in enumerate(ranked) if t in gold), None)
        rr.append(1 / rank if rank else 0.0)
    out = {f"R@{k}": float(np.mean(v)) for k, v in rec.items()}
    out["MRR"] = float(np.mean(rr))
    return out

before, after = [], []
start = time.time()
for qi in test:
    cand = np.argsort(-hybrid[qi])[:K]
    before.append((qi, [titles[i] for i in cand]))
    pairs = [(questions[qi]["question"], texts[i]) for i in cand]
    scores = ce.predict(pairs, batch_size=32, show_progress_bar=False)
    order = np.argsort(-scores)
    after.append((qi, [titles[cand[j]] for j in order]))
print(f"Rerank time for 500 questions: {time.time() - start:.0f}s")

res = {"Hybrid (no rerank)": metrics(before), "Hybrid + cross-encoder": metrics(after)}
print(f"{'Method':24s} R@1    R@5    R@10   R@20   MRR")
for name, r in res.items():
    print(f"{name:24s} {r['R@1']:.3f}  {r['R@5']:.3f}  {r['R@10']:.3f}  {r['R@20']:.3f}  {r['MRR']:.3f}")

with open("results/rerank_results.json", "w") as f:
    json.dump(res, f, indent=2)