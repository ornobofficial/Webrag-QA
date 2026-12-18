import os, json
os.environ["HF_HOME"] = r"D:\AI_Work\Projects\Webrag-QA\data\hf_cache"

from datasets import load_dataset

N = 1000  # number of questions to use

ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
ds = ds.select(range(N))

passages = {}   # title -> passage text (a dict removes duplicates)
questions = []

for ex in ds:
    for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
        passages.setdefault(title, " ".join(sents).strip())
    questions.append({
        "id": ex["id"],
        "question": ex["question"],
        "answer": ex["answer"],
        "gold_titles": sorted(set(ex["supporting_facts"]["title"])),
    })

with open("data/corpus.jsonl", "w", encoding="utf-8") as f:
    for title, text in passages.items():
        f.write(json.dumps({"title": title, "text": text}) + "\n")

with open("data/questions.jsonl", "w", encoding="utf-8") as f:
    for q in questions:
        f.write(json.dumps(q) + "\n")

print("Questions:", len(questions))
print("Unique passages:", len(passages))
print("Avg passage length (words):", sum(len(t.split()) for t in passages.values()) // len(passages))