import os
os.environ["MPLCONFIGDIR"] = r"D:\AI_Work\Projects\Webrag-QA\data\mpl_cache"

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(14, 5))
ax.set_xlim(0, 14.2); ax.set_ylim(0, 5); ax.axis("off")

def box(x, y, w, h, text, dashed=False, fc="#EAF1FB"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc=fc, ec="#333333", lw=1.4,
                                ls="--" if dashed else "-"))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=10)

def arrow(x1, y1, x2, y2, dashed=False):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333",
                                ls="--" if dashed else "-"))

# Offline enclosure around both indexes
ax.add_patch(FancyBboxPatch((2.2, 0.9), 2.8, 3.6, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fill=False, ec="#777777", lw=1.2, ls="--"))
ax.text(3.6, 0.55, "Offline: corpus construction and indexing",
        ha="center", va="center", fontsize=9, style="italic")

box(0.2, 2.0, 1.6, 1.0, "Question")
box(2.4, 3.2, 2.4, 1.0, "BM25 index\n(sparse)")
box(2.4, 1.0, 2.4, 1.0, "Embedding model +\nvector index (dense)")
box(5.5, 2.0, 1.8, 1.0, "Score fusion\n(RRF or weighted)", fc="#FFF3D6")
box(7.9, 2.0, 1.5, 1.0, "Top-20\ncandidates")
box(10.0, 2.0, 1.8, 1.0, "Cross-encoder\nreranker (optional)", fc="#FFF3D6")
box(12.4, 2.0, 1.5, 1.0, "Ranked\npassages", fc="#E3F4E3")
box(12.4, 0.3, 1.5, 0.9, "LLM answer\ngenerator\n(not evaluated)", dashed=True, fc="white")

arrow(1.8, 2.5, 2.4, 3.7); arrow(1.8, 2.5, 2.4, 1.5)
arrow(4.8, 3.7, 5.5, 2.7); arrow(4.8, 1.5, 5.5, 2.3)
arrow(7.3, 2.5, 7.9, 2.5); arrow(9.4, 2.5, 10.0, 2.5)
arrow(11.8, 2.5, 12.4, 2.5)
arrow(13.15, 2.0, 13.15, 1.2, dashed=True)

plt.tight_layout()
os.makedirs("results/figures", exist_ok=True)
plt.savefig("results/figures/framework.png", dpi=250, bbox_inches="tight")
print("Saved results/figures/framework.png")