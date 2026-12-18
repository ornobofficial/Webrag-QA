import os, json, time
os.environ["HF_HOME"] = r"D:\AI_Work\Projects\Webrag-QA\data\hf_cache"

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

corpus = load_jsonl("data/corpus.jsonl")
questions = load_jsonl("data/questions.jsonl")
titles = [p["title"] for p in corpus]

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL)

# 1. Turn every passage into a vector (the slow step, saved for reuse)
emb_path = "data/passage_embeddings.npy"
if os.path.exists(emb_path):
    passage_emb = np.load(emb_path)
else:
    texts = [p["title"] + ". " + p["text"] for p in corpus]
    passage_emb = model.encode(texts, batch_size=64, show_progress_bar=True,
                               normalize_embeddings=True)
    np.save(emb_path, passage_emb)

# 2. Build the FAISS index (inner product on normalized vectors = cosine similarity)
index = faiss.IndexFlatIP(passage_emb.shape[1])
index.add(passage_emb.astype("float32"))

# 3. Embed the questions and search
q_emb = model.encode([q["question"] for q in questions], batch_size=64,
                     normalize_embeddings=True)
K = 20
start = time.time()
_, top_ids = index.search(q_emb.astype("float32"), K)
print(f"Search time: {time.time() - start:.2f}s")

recall_at = {1: [], 5: [], 10: [], 20: []}
rr = []
for q, ids in zip(questions, top_ids):
    ranked_titles = [titles[i] for i in ids]
    gold = set(q["gold_titles"])
    for k in recall_at:
        recall_at[k].append(len(gold & set(ranked_titles[:k])) / len(gold))
    rank = next((r + 1 for r, t in enumerate(ranked_titles) if t in gold), None)
    rr.append(1 / rank if rank else 0.0)

for k, v in recall_at.items():
    print(f"Dense Recall@{k}: {np.mean(v):.3f}")
print(f"Dense MRR@{K}: {np.mean(rr):.3f}")