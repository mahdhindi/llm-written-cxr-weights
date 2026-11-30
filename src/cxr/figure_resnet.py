"""Fig. 3 of the paper: writing (G) and editing (E, H) a ResNet-50 last layer, against no-LLM rivals."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#7a7a7a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})

# Each row: label, kind ("llm" or "rival"), GPT-6 setup value(s), GPT-6.2 setup value(s), 95% CI for a single grey value
G = [("G  LLM writes the layer\n(+ feature report)", "llm", [0.902], [0.899, 0.900, 0.911]),
     ("Selection rule", "rival", 0.883, (0.853, 0.905)),
     ("Random layers (max of 100)", "range", (0.787, 0.800), None),
     ("Linear probe, 782\npractice images", "rival", 0.928, (0.905, 0.946)),
     ("Linear probe, 4,424\ntraining images", "rival", 0.947, (0.926, 0.963))]
EH = [("E  LLM edits the layer\n(scores only)", "llm", [0.954], [0.965, 0.966, 0.965]),
      ("H  LLM edits the layer\n(+ feature report)", "llm", [0.976], [0.977, 0.982, 0.974]),
      ("Unedited network", "ckpt", [0.954], [0.965]),
      ("Last layer re-trained on the\n306 practice images", "ckpt", [0.985], [0.982])]

def draw(ax, rows, xlim, xlabel, title):
    n = len(rows)
    y = np.arange(n)[::-1].astype(float)
    n_llm = sum(r[1] == "llm" for r in rows)
    for (lab, kind, a, b), yy in zip(rows, y):
        if kind in ("llm", "ckpt"):
            mk6, mk62 = ("o", "s") if kind == "llm" else ("D", "D")
            for vals, off, col, mk in ((a, 0.14, BLUE, mk6), (b, -0.14, ORANGE, mk62)):
                v = np.array(vals); m = v.mean()
                if len(v) > 1:
                    ax.scatter(v, np.full(len(v), yy + off), s=10, color=col, marker=mk, alpha=0.45, lw=0, zorder=3)
                    sd = v.std(ddof=1)
                    ax.plot([m - sd, m + sd], [yy + off] * 2, color=col, lw=1.6, zorder=3, solid_capstyle="round")
                face = col if kind == "llm" else "white"
                ax.scatter([m], [yy + off], s=30 if kind == "llm" else 22, facecolor=face, edgecolor=col if kind == "ckpt" else "white",
                           marker=mk, lw=1.2, zorder=4)
                ax.text(m + (xlim[1] - xlim[0]) * 0.025 + (v.std(ddof=1) if len(v) > 1 else 0), yy + off,
                        f"{m:.3f}", va="center", fontsize=5.8, color=INK2)
        elif kind == "rival":
            lo, hi = b
            ax.plot([lo, hi], [yy, yy], color=GREY, lw=0.9, zorder=2)
            ax.scatter([a], [yy], s=30, color=GREY, marker="D", edgecolor="white", lw=1.0, zorder=4)
            ax.text(hi + (xlim[1] - xlim[0]) * 0.02, yy, f"{a:.3f}", va="center", fontsize=5.8, color=INK2)
        else:  # range
            ax.plot(a, [yy, yy], color=GREY, lw=2.2, zorder=3, solid_capstyle="round")
            ax.text(a[1] + (xlim[1] - xlim[0]) * 0.02, yy, f"{a[0]:.3f}–{a[1]:.3f}", va="center", fontsize=5.8, color=INK2)
    ax.axhline(y[n_llm - 1] - 0.5, color=INK2, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.set_xlim(*xlim); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_title(title, loc="left", fontsize=7.2, color=INK, fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2); ax.tick_params(colors=INK2, length=0)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.0, 4.3), gridspec_kw={"height_ratios": [5, 4]})
draw(a1, G, (0.76, 0.99), "Test AUROC (official test folder, n = 618)",
     "(a) Frozen ImageNet ResNet-50: layer written from zeros")
draw(a2, EH, (0.945, 0.995), "Test AUROC (scoring half of the test folder, n = 312)",
     "(b) Fine-tuned ResNet-50: last layer edited")
h = [plt.Line2D([], [], marker="o", color=BLUE, ls="", ms=6, label="GPT-6 Astra (chat)"),
     plt.Line2D([], [], marker="s", color=ORANGE, ls="", ms=6, label="GPT-6.2 Astra (API, 3 runs)"),
     plt.Line2D([], [], marker="D", color=GREY, ls="", ms=5, label="no LLM"),
     plt.Line2D([], [], marker="D", mfc="white", mec=INK2, ls="", ms=5, label="no LLM, same checkpoint as\nthe GPT-6 / GPT-6.2 runs")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6, frameon=False, handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.6)
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figures/resnet_both.{ext}", dpi=300)
print("ok")
