"""Fig. 2 of the paper: ablation ladder for GPT-6 Astra (chat) and GPT-6.2 Astra (API, 3 runs), with no-LLM rivals as their own rows."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#7a7a7a"   # validated categorical slots 1-2; neutral for no-LLM rivals
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#d9d9d9"
llm_rows = ["A  zero-shot", "C  16 example images", "B  practice scores", "D  images + practice", "F  + channel report"]
gpt6 = {0: [0.519], 1: [0.599], 2: [0.737], 3: [0.745], 4: [0.876, 0.865, 0.838]}
gpt62 = {0: [0.602, 0.651, 0.660], 1: [0.681, 0.750, 0.702], 2: [0.785, 0.797, 0.797],
         3: [0.819, 0.803, 0.820], 4: [0.831, 0.853, 0.858]}
search = {2: (0.713, 0.790), 3: (0.719, 0.790), 4: (0.704, 0.775)}   # matched best-of-N: median, 95th pct.
# no-LLM rivals: (label, value or (lo, hi) range)
rivals = [("Same CNN, gradient-trained\non the 782 practice images", 0.734),
          ("Same CNN, gradient-trained\non all 4,424 training images", 0.882),
          ("Random filters + selection\nrule (no training)", (0.776, 0.800)),
          ("Edge filters + selection\nrule (no training)", 0.893)]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
fig, ax = plt.subplots(figsize=(5.4, 4.0))
n_llm, n_riv, gap = len(llm_rows), len(rivals), 0.9
y_riv = np.arange(n_riv)[::-1].astype(float)
y_llm = (np.arange(n_llm)[::-1] + n_riv + gap).astype(float)
for i, yy in enumerate(y_llm):
    if i in search:
        lo, hi = search[i]
        ax.add_patch(plt.Rectangle((lo, yy - 0.32), hi - lo, 0.64, color=BAND, lw=0, zorder=1))
    for vals, off, col, mk in ((gpt6[i], 0.14, BLUE, "o"), (gpt62[i], -0.14, ORANGE, "s")):
        v = np.array(vals)
        ax.scatter(v, np.full(len(v), yy + off), s=10, color=col, marker=mk, alpha=0.45, lw=0, zorder=3)
        m = v.mean()
        if len(v) > 1:
            sd = v.std(ddof=1)
            ax.plot([m - sd, m + sd], [yy + off] * 2, color=col, lw=1.6, zorder=3, solid_capstyle="round")
        ax.scatter([m], [yy + off], s=30, color=col, marker=mk, edgecolor="white", lw=1.2, zorder=4)
for (lab, val), yy in zip(rivals, y_riv):
    if isinstance(val, tuple):
        ax.plot(val, [yy, yy], color=GREY, lw=2.2, zorder=3, solid_capstyle="round")
        ax.text(val[1] + 0.010, yy, f"{val[0]:.3f}–{val[1]:.3f}", va="center", fontsize=6, color=INK2)
    else:
        ax.plot([val, val], [-0.6, y_llm[0] + 0.45], color=GREY, lw=0.6, ls=(0, (2, 3)), zorder=0.5)
        ax.scatter([val], [yy], s=30, color=GREY, marker="D", edgecolor="white", lw=1.0, zorder=4)
        left = abs(val - 0.882) < 1e-6          # keep the label clear of the 0.893 guide line
        ax.text(val + (-0.012 if left else 0.012), yy, f"{val:.3f}", va="center", ha="right" if left else "left", fontsize=6, color=INK2)
sep = n_riv - 0.5 + gap / 2
ax.axhline(sep, color=INK2, lw=0.6)
ax.text(-0.02, y_llm[0] + 0.6, "LLM writes the weights", fontsize=6.8, color=INK, fontweight="bold", transform=ax.get_yaxis_transform(), ha="right")
ax.text(-0.02, y_riv[0] + 0.6, "No LLM (rivals)", fontsize=6.8, color=INK, fontweight="bold", transform=ax.get_yaxis_transform(), ha="right")
ax.set_yticks(np.r_[y_llm, y_riv]); ax.set_yticklabels(llm_rows + [r[0] for r in rivals], color=INK)
ax.set_xlim(0.48, 0.96); ax.set_ylim(-0.6, y_llm[0] + 1.0)
ax.set_xlabel("Test AUROC (official test folder, n = 618)", color=INK)
ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(INK2); ax.tick_params(colors=INK2, length=0)
h = [plt.Line2D([], [], marker="o", color=BLUE, ls="", ms=6, label="GPT-6 Astra (chat)"),
     plt.Line2D([], [], marker="s", color=ORANGE, ls="", ms=6, label="GPT-6.2 Astra (API, 3 runs)"),
     plt.Rectangle((0, 0), 1, 1, color=BAND, label="matched random search"),
     plt.Line2D([], [], marker="D", color=GREY, ls="", ms=5, label="no LLM")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6.2, frameon=False, handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.05, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figures/ladder_both.{ext}", dpi=300)
print("ok")
