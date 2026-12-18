import os
os.environ["HF_HOME"] = r"D:\AI_Work\Projects\Webrag-QA\data\hf_cache"

from datasets import load_dataset

ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
print(ds)

ex = ds[0]
print("QUESTION:", ex["question"])
print("ANSWER:", ex["answer"])
print("GOLD TITLES:", ex["supporting_facts"]["title"])
print("PASSAGE TITLES:", ex["context"]["title"])
print("FIRST PASSAGE:", " ".join(ex["context"]["sentences"][0]))