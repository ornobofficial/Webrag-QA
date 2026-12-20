import os
os.environ["MPLCONFIGDIR"] = r"D:\AI_Work\Projects\Webrag-QA\data\mpl_cache"
import json, os
import matplotlib.pyplot as plt

with open("results/retrieval_results.json") as f:
    res = json.load(f)

os.makedirs("results/figures", exist_ok=True)

# Figure 1: alpha sweep
alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
plt.figure(figsize=(6, 4))
for metric in ["R@5", "R@10", "MRR"]:
    plt.plot(alphas, [res[f"Hybrid-w(alpha={a})"][metric] for a in alphas],
             marker="o", label=metric)
plt.xlabel("alpha (weight on dense score)")
plt.ylabel("score")
plt.title("Effect of fusion weight on retrieval quality")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("results/figures/alpha_sweep.png", dpi=200)
plt.close()

# Figure 2: method comparison across metrics
methods = ["BM25", "Dense", "Hybrid-RRF", "Hybrid-w(alpha=0.5)"]
metrics = ["R@1", "R@5", "R@10", "R@20", "MRR"]
width = 0.2
plt.figure(figsize=(8, 4))
for i, m in enumerate(methods):
    plt.bar([j + i * width for j in range(len(metrics))],
            [res[m][k] for k in metrics], width, label=m)
plt.xticks([j + 1.5 * width for j in range(len(metrics))], metrics)
plt.ylim(0.3, 1.0)
plt.ylabel("score"); plt.title("Sparse vs dense vs hybrid retrieval")
plt.legend(); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
plt.savefig("results/figures/method_comparison.png", dpi=200)
plt.close()

# Markdown table for the report
with open("results/main_table.md", "w") as f:
    f.write("| Method | R@1 | R@5 | R@10 | R@20 | MRR |\n|---|---|---|---|---|---|\n")
    for name, r in res.items():
        f.write(f"| {name} | " + " | ".join(f"{r[k]:.3f}" for k in metrics) + " |\n")
print("Saved figures and table in results/")