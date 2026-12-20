import os, json, time
os.environ["HF_HOME"] = r"D:\AI_Work\Projects\Webrag-QA\data\hf_cache"

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from datasets import load_dataset

RUN_RERANK = True   # False skips the reranker (about 9 minutes the first time, cached afterwards)
K = 20
B = 10000           # bootstrap resamples

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

corpus = load_jsonl("data/corpus.jsonl")
questions = load_jsonl("data/questions.jsonl")
titles = [p["title"] for p in corpus]
texts = [p["title"] + ". " + p["text"] for p in corpus]
t2i = {t: i for i, t in enumerate(titles)}
ALPHA = json.load(open("results/split_results.json"))["best_alpha"]
test = np.arange(500, 1000)

# ---- scores (same as the earlier scripts) ----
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
rank_b = np.argsort(np.argsort(-bm25_s, axis=1), axis=1)
rank_d = np.argsort(np.argsort(-dense_s, axis=1), axis=1)
rrf = 1 / (60 + rank_b + 1) + 1 / (60 + rank_d + 1)

def titles_of(scores):
    top = np.argsort(-scores[test], axis=1)[:, :K]
    return [[titles[i] for i in row] for row in top]

HYB = f"Hybrid-w(alpha={ALPHA})"
R = {"BM25": titles_of(bm25_s), "Dense": titles_of(dense_s),
     "Hybrid-RRF": titles_of(rrf), HYB: titles_of(hybrid)}

if RUN_RERANK:
    rr_path = "results/rerank_rankings.json"
    if os.path.exists(rr_path):
        R["Hybrid + cross-encoder"] = json.load(open(rr_path))
    else:
        ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        reranked, t0 = [], time.time()
        for qi, cand in zip(test, R[HYB]):
            pairs = [(questions[qi]["question"], texts[t2i[t]]) for t in cand]
            sc = ce.predict(pairs, batch_size=32, show_progress_bar=False)
            reranked.append([cand[j] for j in np.argsort(-sc)])
        print(f"Reranking took {time.time() - t0:.0f}s")
        json.dump(reranked, open(rr_path, "w"))
        R["Hybrid + cross-encoder"] = reranked

# ---- per-question metrics ----
def per_question(rankings):
    out = {m: [] for m in ["R@1", "R@5", "R@10", "R@20", "MRR"]}
    for qi, ranked in zip(test, rankings):
        gold = set(questions[qi]["gold_titles"])
        for k in (1, 5, 10, 20):
            out[f"R@{k}"].append(len(gold & set(ranked[:k])) / len(gold))
        rank = next((r + 1 for r, t in enumerate(ranked) if t in gold), None)
        out["MRR"].append(1 / rank if rank else 0.0)
    return {m: np.array(v) for m, v in out.items()}

PQ = {name: per_question(r) for name, r in R.items()}
results = {}

# ======== Analysis 1: complementarity of BM25 and dense ========
print("\n=== 1. Complementarity (every gold passage in the 500 test questions) ===")
results["complementarity"] = {}
for k in (5, 10, 20):
    c = dict(both=0, bm25_only=0, dense_only=0, neither=0)
    h_b = h_d = total = 0
    for qi, rb, rd, rh in zip(test, R["BM25"], R["Dense"], R[HYB]):
        for g in set(questions[qi]["gold_titles"]):
            total += 1
            b, d, h = g in rb[:k], g in rd[:k], g in rh[:k]
            if b and d: c["both"] += 1
            elif b: c["bm25_only"] += 1; h_b += h
            elif d: c["dense_only"] += 1; h_d += h
            else: c["neither"] += 1
    print(f"\nTop-{k}: {total} gold passages")
    for key, v in c.items():
        print(f"  {key:11s} {v:5d}  ({100 * v / total:5.1f}%)")
    print(f"  union (BM25 or dense) recall: {100 * (total - c['neither']) / total:.1f}%")
    if c["bm25_only"]:
        print(f"  hybrid also found {100 * h_b / c['bm25_only']:.1f}% of the BM25-only passages")
    if c["dense_only"]:
        print(f"  hybrid also found {100 * h_d / c['dense_only']:.1f}% of the dense-only passages")
    results["complementarity"][f"top{k}"] = dict(
        total=total, **c, hybrid_found_bm25_only=int(h_b), hybrid_found_dense_only=int(h_d))

# ======== Analysis 2: bootstrap confidence intervals ========
rng = np.random.default_rng(0)
idx = rng.integers(0, len(test), size=(B, len(test)))

def ci(arr):
    means = arr[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)

print("\n=== 2a. Bootstrap 95% CIs (test set, 10,000 resamples) ===")
results["bootstrap_ci"] = {}
for name, pq in PQ.items():
    results["bootstrap_ci"][name] = {}
    parts = []
    for m in ["R@1", "R@5", "R@10", "R@20", "MRR"]:
        mean, lo, hi = ci(pq[m])
        results["bootstrap_ci"][name][m] = [mean, lo, hi]
        parts.append(f"{m} {mean:.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"{name}\n   " + "\n   ".join(parts))

print("\n=== 2b. Paired bootstrap differences (A minus B) ===")
pairs = [(HYB, "BM25"), (HYB, "Dense"), (HYB, "Hybrid-RRF"), ("Dense", "BM25")]
if RUN_RERANK:
    pairs.append(("Hybrid + cross-encoder", HYB))
results["paired_diff"] = {}
for a, b in pairs:
    for m in ["R@5", "MRR"]:
        d = PQ[a][m] - PQ[b][m]
        means = d[idx].mean(1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        share = float((means <= 0).mean())
        print(f"{a} - {b} on {m}: {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
              f"(resamples with difference <= 0: {100 * share:.1f}%)")
        results["paired_diff"][f"{a} - {b} | {m}"] = [float(d.mean()), float(lo), float(hi), share]

# ======== Analysis 3: breakdown by question type ========
print("\n=== 3. By HotpotQA question type (test set) ===")
ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation").select(range(1000))
qtype = np.array(ds["type"])[test]
results["by_type"] = {}
for t in sorted(set(qtype)):
    mask = qtype == t
    print(f"\n{t} ({int(mask.sum())} questions)")
    results["by_type"][t] = {"n": int(mask.sum())}
    for name, pq in PQ.items():
        r5, mrr = float(pq["R@5"][mask].mean()), float(pq["MRR"][mask].mean())
        print(f"   {name:24s} R@5 {r5:.3f}   MRR {mrr:.3f}")
        results["by_type"][t][name] = {"R@5": r5, "MRR": mrr}

os.makedirs("results", exist_ok=True)
json.dump(results, open("results/analysis_results.json", "w"), indent=2)
print("\nSaved results/analysis_results.json")