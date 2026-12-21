"""Explainability of the LLM-written small CNNs (journal version, step 4).

Three questions, for the 12 condition-F networks (GPT-6 chat, GPT-6.2, Claude Fable 5.2, Kimi K3.1 Pro; 3 runs
each) with the two gradient-trained CNNs as reference:

1. What does each first-layer filter detect?  `filters`: measured from its 5x5 weights alone, by the fixed
   rules in measure() below. The rules were written and committed BEFORE any LLM's stated filter roles were
   read or coded, so the matching cannot be tuned to the claims.
2. Where does each network look, and which channels carry the decision?  `regions` (needs the images): the
   logit is split EXACTLY into the 16 grid cells and the 32 conv2 channels (fc weight x pooled activation; the
   parts sum to the logit minus the bias), on the Kermany test folder and on RSNA. Zeroing a conv2 channel
   removes exactly its part, so its ablation AUROC needs no extra forward pass; conv1 filters are ablated by
   a forward pass each.
3. Are the LLMs' own explanations true?  Scored by explain_score.py from the hand-coded claims.

    python -m cxr.explain filters                   # weights only, no images
    python -m cxr.explain regions --runs runs        # Kermany test + RSNA (data/external from cxr.external)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path("results/explain")
F_RUNS = {  # model -> final weight files of its three condition-F runs
    "GPT-6 (chat)": [f"astra/practice_F{r}/weights_diag_final.py" for r in (1, 2, 3)],
    "GPT-6.2": [f"results/api_gpt62/api_runs/F_r{r}/final.py" for r in (1, 2, 3)],
    "Claude Fable 5.2": [f"results/api_fable52/api_runs/F_r{r}/final.py" for r in (1, 2, 3)],
    "Kimi K3.1 Pro": [f"results/api_kimi31/api_runs/F_r{r}/final.py" for r in (1, 2, 3)],
}
TRAINED = {"trained CNN, 4,424 images, seed 42": "runs/writtencnn__abl-none__frac-1__seed-42/best.pt",
           "trained CNN, 4,424 images, seed 43": "runs/writtencnn__abl-none__frac-1__seed-43/best.pt"}

# ----------------------------------------------------------------------------- 1. measured filter type
# FIXED RULES (do not change after claims are coded). Image axes: x = column (left to right), y = row (top to
# bottom). "Orientation" is the direction of the structure the filter responds to (the edge or line itself):
# 0 deg = horizontal, 90 deg = vertical, 45 deg = rising to the right, 135 deg = falling to the right.
DEAD_ENERGY = 1e-8          # sum of squared weights below this -> "unused"
MINORITY_SIGN = 0.10        # share of energy in the minority sign below this, and not mostly odd -> "brightness" (one-signed smoother)
ISO_R = 0.30                # orientation concentration below this -> isotropic -> "blob"
ODD_EDGE = 0.5              # share of (zero-mean) energy that is odd-symmetric above this -> "edge", else "line"
TEXTURE_FLIPS = 3           # sign alternations across the structure (profile along the gradient) >= this -> "texture"
PROFILE_FLOOR = 0.10        # profile values below this share of its largest |value| are ignored when counting
TYPES = ("unused", "brightness", "edge", "line", "texture", "blob")


# POST-HOC REVISION (added after scoring, reported only as a sensitivity analysis beside the frozen rules):
# two defects showed up when the frozen rules met the networks, both independent of what any LLM claimed:
#  (a) a zero-sum centre-surround (sharp centre minus a wide Gaussian) is one-signed in most of its energy and was
#      typed "brightness", although it gives no response on uniform areas -> brightness now also needs |sum| / (5
#      * norm) >= ZERO_SUM;
#  (b) odd (antisymmetric) diagonal derivatives with a spread-out spectrum were typed "blob" by the isotropy test,
#      although a blob is even -> the edge test now comes before the isotropy test.
ZERO_SUM = 0.10              # a single-pixel sampler scores 0.20, a zero-sum filter 0


def measure(k, rules="frozen"):
    """Descriptors and type of one 5x5 kernel by the fixed rules above (rules="revised": the post-hoc revision)."""
    k = np.asarray(k, dtype=np.float64).reshape(5, 5)
    energy = float((k ** 2).sum()); dc = float(k.sum())
    d = dict(energy=energy, dc=dc, dc_ratio=0.0, concentration=0.0, odd_share=0.0, freq=0.0, flips=0, minority_share=0.0, orientation=np.nan, type="unused", sign="")
    if energy < DEAD_ENERGY:
        return d
    d["dc_ratio"] = abs(dc) / (5 * np.sqrt(energy))
    pos, neg = float((k[k > 0] ** 2).sum()), float((k[k < 0] ** 2).sum())
    d["minority_share"] = min(pos, neg) / energy
    z = k - k.mean()
    ez = float((z ** 2).sum())
    if ez > 0:
        odd = (z - np.rot90(z, 2)) / 2
        d["odd_share"] = float((odd ** 2).sum() / ez)
        P = np.abs(np.fft.fft2(z, s=(32, 32))) ** 2
        f = np.fft.fftfreq(32)
        fx, fy = np.meshgrid(f, f)                 # fx: along columns (x), fy: along rows (y)
        rad = np.hypot(fx, fy); m = rad > 0
        phi = np.arctan2(fy, fx)                   # direction of the wave vector (the gradient direction)
        w = P * m
        d["concentration"] = float(np.abs((w * np.exp(2j * phi)).sum()) / w.sum())
        grad_dir = 0.5 * np.angle((w * np.exp(2j * phi)).sum())       # mean gradient direction (mod 180)
        # structure (edge/line) runs perpendicular to the gradient; flip y so that angles read as on screen
        d["orientation"] = float((np.degrees(-grad_dir) + 90) % 180)
        d["freq"] = float((w * rad).sum() / w.sum())
        # profile across the structure: mean of the zero-mean kernel at each distance t along the gradient direction
        X, Y = np.meshgrid(np.arange(5) - 2, np.arange(5) - 2)
        t = np.rint(X * np.cos(grad_dir) + Y * np.sin(grad_dir)).astype(int)
        prof = np.array([z[t == v].mean() for v in range(t.min(), t.max() + 1)])
        keep = prof[np.abs(prof) >= PROFILE_FLOOR * np.abs(prof).max()]
        d["flips"] = int((np.sign(keep[1:]) != np.sign(keep[:-1])).sum())
    bright_ok = d["minority_share"] < MINORITY_SIGN and d["odd_share"] <= ODD_EDGE
    if rules == "revised":
        bright_ok = bright_ok and d["dc_ratio"] >= ZERO_SUM
    if bright_ok:
        d["type"] = "brightness"; d["sign"] = "bright" if dc > 0 else "dark"
    elif rules == "revised" and d["odd_share"] > ODD_EDGE:
        d["type"] = "edge"
    elif d["concentration"] < ISO_R:
        d["type"] = "blob"; d["sign"] = "bright centre" if k[2, 2] > 0 else "dark centre"
    elif d["odd_share"] > ODD_EDGE:
        d["type"] = "edge"
    elif d["flips"] >= TEXTURE_FLIPS:
        d["type"] = "texture"
    else:
        d["type"] = "line"; d["sign"] = "bright line" if k[2, 2] > 0 else "dark line"
    if d["type"] in ("brightness", "blob"):
        d["orientation"] = np.nan
    return d


ORIENT_TOL = 22.5            # stated vs measured orientation within this (deg, mod 180) -> orientation matches
LENIENT = {"texture": "line"}  # lenient score: a periodic line detector and a single line detector count as one type


def orient_diff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def score_claim(stated_type, stated_orient, measured):
    """Frozen scoring of one coded claim against measure()'s output.

    type_match: stated type == measured type. lenient_type: the same after mapping LENIENT.
    orient_match: only for edge/line/texture claims that state an orientation, and only when the type matches
    leniently; NaN otherwise (not scored). A claim of "unused" matches only a measured "unused" filter.
    """
    mt = measured["type"]
    out = dict(type_match=stated_type == mt,
               lenient_type=LENIENT.get(stated_type, stated_type) == LENIENT.get(mt, mt), orient_match=np.nan)
    if (stated_type in ("edge", "line", "texture") and stated_orient is not None and not np.isnan(stated_orient)
            and out["lenient_type"] and not np.isnan(measured["orientation"])):
        out["orient_match"] = orient_diff(stated_orient, measured["orientation"]) <= ORIENT_TOL
    return out


def nearest_textbook(k):
    """Best |cosine| with the 16 textbook filters (checks.gabor_bank) and which one."""
    from .checks import gabor_bank
    from .readout import FILTER_NAMES
    bank = gabor_bank().numpy()[:, 0].reshape(16, -1)
    v = np.asarray(k, dtype=np.float64).reshape(-1)
    if not np.any(v):
        return 0.0, ""
    cos = bank @ v / (np.linalg.norm(bank, axis=1) * np.linalg.norm(v))
    i = int(np.argmax(np.abs(cos)))
    return float(abs(cos[i])), FILTER_NAMES[i]


def _conv1(model_or_file):
    import torch
    from . import written
    from .models import WrittenCNN
    if str(model_or_file).endswith(".pt"):
        m = WrittenCNN(); m.load_state_dict(torch.load(model_or_file, map_location="cpu"))
        return m.conv1.weight.detach().numpy()[:, 0], m.conv1.bias.detach().numpy()
    w = written.load_weights(model_or_file)
    return np.asarray(w["conv1.weight"])[:, 0], np.asarray(w["conv1.bias"])


def cmd_filters(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, kernels = [], {}
    nets = [(m, r + 1, f) for m, fs in F_RUNS.items() for r, f in enumerate(fs)]
    nets += [(m, 0, f) for m, f in TRAINED.items() if Path(f).exists()]
    for model, run, f in nets:
        W, b = _conv1(f)
        kernels[f"{model}|{run}"] = W
        for i in range(W.shape[0]):
            d = measure(W[i]); cos, name = nearest_textbook(W[i]); r = measure(W[i], "revised")
            rows.append(dict(model=model, run=run, filter=i, bias=float(b[i]), nearest_textbook=name, nearest_cos=cos, **d,
                             type_revised=r["type"], orientation_revised=r["orientation"]))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "filters_measured.csv", index=False)
    np.savez(OUT / "conv1_kernels.npz", **kernels)
    print(df.groupby("model").type.value_counts().unstack(fill_value=0).to_string())


# ----------------------------------------------------------------------------- 2. regions and channels
def decompose(model, images, rows, dev, batch=256):
    """Per image: logit, the 16 grid-cell parts and the 32 channel parts (parts sum to logit - bias)."""
    import torch, torch.nn.functional as F
    from torch.utils.data import DataLoader
    from .dataset import CachedCXR, build_transform
    model = model.to(dev).eval()
    wfc = model.fc.weight.detach().reshape(32, 4, 4).double()
    bias = float(model.fc.bias.item())
    cells, chans, logits = [], [], []
    with torch.no_grad():
        for x, _ in DataLoader(CachedCXR(images, rows, build_transform(224, False, None)), batch, shuffle=False, num_workers=2):
            x = x.to(dev)
            g = x[:, :1] * 0.229 + 0.485                            # as WrittenCNN.forward: back to one channel in [0, 1]
            h = F.max_pool2d(F.relu(model.conv1(g)), 2)
            h = F.max_pool2d(F.relu(model.conv2(h)), 2)
            p = model.pool(h).double()                              # [B, 32, 4, 4]; float64 so the parts add exactly
            part = p * wfc                                          # [B, 32, 4, 4]
            cells.append(part.sum(1).reshape(len(x), 16).cpu().numpy())
            chans.append(part.sum((2, 3)).cpu().numpy())
            logits.append((part.sum((1, 2, 3)) + bias).cpu().numpy())
    return np.concatenate(logits), np.concatenate(cells), np.concatenate(chans), bias


def conv1_ablation(model, images, rows, dev, y):
    """AUROC drop when one conv1 filter's output is zeroed (its weights and bias set to 0), one filter at a time."""
    import copy, torch
    from .external import cnn_scores, auroc
    base = auroc(y, cnn_scores(model, images, rows, dev)); out = []
    for i in range(16):
        m = copy.deepcopy(model)
        with torch.no_grad():
            m.conv1.weight[i].zero_(); m.conv1.bias[i].zero_()
        out.append(base - auroc(y, cnn_scores(m, images, rows, dev)))
    return base, out


def cmd_regions(a):
    import pandas as pd, torch
    from . import written
    from .dataset import load_index
    from .external import auroc, cnn_scores
    from .models import WrittenCNN
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    df, ki = load_index(a.data, 224); kte = df[df.split == "test"].reset_index(drop=True)
    sites = {"Kermany": (ki, kte)}
    ext = Path(a.ext)
    if (ext / "rsna_index.csv").exists():
        sites["RSNA"] = (np.load(ext / "rsna_224.npy", mmap_mode="r"), pd.read_csv(ext / "rsna_index.csv"))
    else:
        print(f"  !! no RSNA images in {ext}: Kermany only")
    nets = [(m, r + 1, f) for m, fs in F_RUNS.items() for r, f in enumerate(fs)]
    nets += [(m, 0, str(Path(a.runs) / Path(f).relative_to("runs"))) for m, f in TRAINED.items()]
    rows, worst, rel = [], 0.0, 0.0
    for model_name, run, f in nets:
        if f.endswith(".pt"):
            if not Path(f).exists():
                print(f"  !! missing {f}"); continue
            m = WrittenCNN(); m.load_state_dict(torch.load(f, map_location="cpu"))
        else:
            m = written.build(written.load_weights(f))
        for site, (imgs, idx) in sites.items():
            y = idx.label.to_numpy().astype(int)
            logit, cells, chans, bias = decompose(m, imgs, idx, dev)
            mod = cnn_scores(m, imgs, idx, dev)                     # the model's own float32 logit
            rel = max(rel, float((np.abs(logit - mod) / np.maximum(1.0, np.abs(mod))).max()))
            worst = max(worst, float(np.abs(cells.sum(1) + bias - logit).max()), float(np.abs(chans.sum(1) + bias - logit).max()))
            base = auroc(y, logit)
            common = dict(model=model_name, run=run, site=site, auroc=base)
            for c in range(16):
                rows.append(dict(common, kind="cell", index=c, row=c // 4, col=c % 4, mean_normal=cells[y == 0, c].mean(),
                                 mean_pneumonia=cells[y == 1, c].mean(), mean_abs=np.abs(cells[:, c]).mean(),
                                 auroc_drop=base - auroc(y, logit - cells[:, c])))
            for c in range(32):
                rows.append(dict(common, kind="channel", index=c, mean_normal=chans[y == 0, c].mean(), mean_pneumonia=chans[y == 1, c].mean(),
                                 mean_abs=np.abs(chans[:, c]).mean(), auroc_drop=base - auroc(y, logit - chans[:, c])))
            if site == "Kermany":
                _, drops = conv1_ablation(m, imgs, idx, dev, y)
                for c, dd in enumerate(drops):
                    rows.append(dict(common, kind="filter", index=c, auroc_drop=dd))
        print(f"  {model_name} r{run}: done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "regions_channels.csv", index=False)
    (OUT / "decomposition_check.json").write_text(json.dumps(dict(parts_sum_max_abs_error=worst, vs_model_max_rel_error=rel)))
    print(f"[explain] parts + bias = logit within {worst:.1e} (float64); vs the model's float32 logit within {rel:.1e} (relative)")
    if worst > 1e-5 or rel > 1e-4:
        raise SystemExit("decomposition check failed")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("filters")
    p = sub.add_parser("regions"); p.add_argument("--data", default="data"); p.add_argument("--runs", default="runs")
    p.add_argument("--ext", default="data/external")
    a = ap.parse_args(argv)
    {"filters": cmd_filters, "regions": cmd_regions}[a.cmd](a)


if __name__ == "__main__":
    main()
