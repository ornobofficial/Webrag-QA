# WebRAG-QA

Comparing sparse (BM25), dense, and hybrid retrieval, plus a cross-encoder reranker, for retrieval-augmented question answering over web-style text (HotpotQA).

Course project for Web Mining, Sichuan University. The accompanying report is "A Comparative Study of Sparse, Dense, and Hybrid Retrieval for Retrieval-Augmented Question Answering over Web Data".

**Scope:** this repository evaluates the *retrieval stage* only. LLM answer generation (and EM/F1) is not implemented yet; see Roadmap.

## What it does

- Builds a pooled passage corpus from the first 1,000 HotpotQA (distractor, validation) questions: 9,769 unique passages.
- Retrieval methods: BM25 (`rank_bm25`), dense (`all-MiniLM-L6-v2` + FAISS), hybrid (weighted score fusion and Reciprocal Rank Fusion), and a cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) on the top 20.
- Protocol: the fusion weight is tuned on questions 1-500 (dev) and all results are reported on questions 501-1000 (test).
- Metrics: Recall@{1,5,10,20} and MRR@20, with bootstrap confidence intervals, a BM25/dense complementarity analysis, and a bridge/comparison breakdown.

## Results (test set, 500 questions)

| Method | R@1 | R@5 | R@10 | R@20 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.402 | 0.711 | 0.848 | 0.894 | 0.869 |
| Dense | 0.394 | 0.726 | 0.794 | 0.835 | 0.859 |
| Hybrid-RRF | 0.402 | 0.769 | 0.869 | 0.908 | 0.878 |
| Hybrid-weighted (alpha=0.7) | 0.420 | 0.784 | 0.867 | 0.906 | 0.901 |
| Hybrid + cross-encoder | 0.455 | 0.852 | 0.897 | 0.906 | 0.947 |

All numbers are in `results/*.json`; figures are in `results/figures/`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Developed with Python 3.13 on a CPU-only Windows laptop. Some scripts set `HF_HOME` / `MPLCONFIGDIR` to `D:\AI_Work\Projects\Webrag-QA\data\...` at the top; change those lines to a writable folder on your machine.

## Reproduce (run in this order)

```bash
python src/build_corpus.py       # data/corpus.jsonl, data/questions.jsonl
python src/bm25_eval.py          # BM25 baseline
python src/dense_eval.py         # dense baseline; saves data/passage_embeddings.npy (~4-5 min on CPU)
python src/hybrid_eval.py        # hybrid + alpha sweep; saves data/bm25_scores.npy
python src/split_eval.py         # dev/test split, picks alpha on dev, reports on test
python src/rerank_eval.py        # cross-encoder reranking (~8-9 min on CPU)
python src/make_figures.py       # figures and results table
python src/make_framework_fig.py # pipeline diagram
python src/analysis_eval.py      # bootstrap CIs, complementarity, question types
```

`data/` is not tracked; the scripts regenerate it. `src/inspect_data.py` just prints one example.

## Roadmap

- [ ] LLM answer generation, LLM-only baseline, EM/F1
- [ ] Chunk-size and retrieval-depth ablations on longer documents
- [ ] Larger encoders/rerankers; additional datasets (Natural Questions, MS MARCO)
- [ ] Qualitative error analysis, nDCG, significance tests for all comparisons