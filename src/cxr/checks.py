"""Extra analyses requested in review (Nov 2026). No LLM is called here.

  python -m cxr.checks shortcuts    # item 4: AUROC of simple image features alone, practice set and test folder
  python -m cxr.checks filterbank   # item 2: non-LLM rivals for F given the same kind of channel report
  python -m cxr.checks probe782     # item 3: G linear probe trained on the 782 practice images only
  python -m cxr.checks bootstrap    # item 5: paired bootstraps (H vs unedited; G LLM vs selection rule)
  python -m cxr.checks nopad        # item 4: score the existing F networks on images WITHOUT black-bar padding

Data-matched small CNN (item 3) and the trained CNN without padding (item 4) use train.py:
  python -m src.cxr.train --model writtencnn --seed 42 --train_pool practice
  python -m src.cxr.train --model writtencnn --seed 42 --resize stretch      (needs the stretch cache: prepare_data --resize stretch)

Every command writes results/checks_<name>.json and .md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import CachedCXR, build_transform, load_index
from .metrics import compute_metrics

R = Path("results")
N_BOOT = 2000


# ------------------------------------------------------------------ helpers
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def boot_ci(y, s, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(auroc(y[i], s[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def paired_boot(y, s1, s2, n=N_BOOT, seed=0):
    """AUROC(s1) - AUROC(s2) on the same images; CI and one-sided share of resamples with difference <= 0."""
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(auroc(y[i], s1[i]) - auroc(y[i], s2[i]))
    d = np.array(d)
    return dict(delta=auroc(y, s1) - auroc(y, s2), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                p_le_0=float((d <= 0).mean()), n_boot=int(len(d)))


def save(name, out, md):
    R.mkdir(exist_ok=True)
    (R / f"checks_{name}.json").write_text(json.dumps(out, indent=2))
    (R / f"checks_{name}.md").write_text(md)
    print(md)


def gray_batches(images, rows, batch=128):
    """Images as [B,1,224,224] floats in [0,1] (no augmentation, no ImageNet normalisation)."""
    idx = rows.cache_idx.to_numpy()
    for k in range(0, len(idx), batch):
        x = torch.from_numpy(np.stack([np.array(images[i]) for i in idx[k:k + batch]])).float().div(255).unsqueeze(1)
        yield x


SOBEL_X = torch.tensor([[1., 0, -1], [2, 0, -2], [1, 0, -1]]) / 4


def edge_strength(x):
    gx = F.conv2d(x, SOBEL_X.view(1, 1, 3, 3), padding=1)
    gy = F.conv2d(x, SOBEL_X.t().contiguous().view(1, 1, 3, 3), padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2)


# ------------------------------------------------------------------ item 4: shortcuts
def cmd_shortcuts(a):
    df, pad = load_index(a.data, 224, "pad")
    try:
        _, stretch = load_index(a.data, 224, "stretch")
    except FileNotFoundError:
        stretch = None
        print("[shortcuts] no stretch cache: brightness/edges measured on the padded images, excluding the black bars")
    rows_out = []
    for split, name in (("val", "practice set (n=782)"), ("test", "test folder (n=618)")):
        t = df[df.split == split].reset_index(drop=True)
        y = t.label.to_numpy().astype(int)
        w, h = t.width.to_numpy().astype(float), t.height.to_numpy().astype(float)
        feats = {"original height (px)": h, "original width (px)": w, "aspect ratio (width / height)": w / h,
                 "padding fraction (black-bar share of the square)": 1 - np.minimum(w, h) / np.maximum(w, h)}
        src = stretch if stretch is not None else pad
        bright, edge = [], []
        for x in gray_batches(src, t):
            m = x > 0 if stretch is None else torch.ones_like(x, dtype=torch.bool)
            bright.append(((x * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp(min=1)).numpy())
            e = edge_strength(x)
            edge.append(((e * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp(min=1)).numpy())
        feats["mean brightness"] = np.concatenate(bright)
        feats["mean edge strength (Sobel magnitude)"] = np.concatenate(edge)
        for f, v in feats.items():
            au = auroc(y, v)
            rows_out.append(dict(set=name, feature=f, auroc=au, auroc_ci=boot_ci(y, v),
                                 direction="higher on pneumonia" if au >= 0.5 else "higher on normal",
                                 separation=max(au, 1 - au)))
    lines = ["| Set | Feature alone | AUROC [95% CI] | max(AUROC, 1-AUROC) | Direction |", "|---|---|---|---|---|"]
    for r in rows_out:
        lines.append(f"| {r['set']} | {r['feature']} | {r['auroc']:.3f} [{r['auroc_ci'][0]:.3f}, {r['auroc_ci'][1]:.3f}] | "
                     f"{r['separation']:.3f} | {r['direction']} |")
    save("shortcuts", dict(stretch_cache=stretch is not None, rows=rows_out),
         "# Simple features alone (no model)\n\n" + "\n".join(lines) + "\n")


# ------------------------------------------------------------------ item 2: filter-bank rivals for F
def gabor_bank():
    """16 fixed 5x5 filters: mean (brightness), Sobel x/y, Laplacian, and 12 Gabor filters
    (4 orientations x 3 wavelengths, even phase). Each filter has zero mean except the brightness filter."""
    k = []
    k.append(torch.full((5, 5), 1 / 25))
    sx = torch.zeros(5, 5); sx[1:4, 1:4] = SOBEL_X; k += [sx, sx.t().contiguous()]
    lap = torch.zeros(5, 5); lap[1:4, 1:4] = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]]) / 4; k.append(lap)
    yy, xx = torch.meshgrid(torch.arange(-2., 3), torch.arange(-2., 3), indexing="ij")
    for lam in (2.5, 4.0, 6.0):
        for th in np.arange(4) * np.pi / 4:
            xr = xx * np.cos(th) + yy * np.sin(th); yr = -xx * np.sin(th) + yy * np.cos(th)
            g = torch.exp(-(xr ** 2 + yr ** 2) / (2 * 1.5 ** 2)) * torch.cos(2 * np.pi * xr / lam)
            g = g - g.mean(); k.append(g / g.abs().sum())
    return torch.stack(k).unsqueeze(1)                      # [16,1,5,5]


def random_bank(seed):
    torch.manual_seed(seed)
    return torch.nn.Conv2d(1, 16, 5, stride=2, padding=2).weight.detach().clone()


def bank_features(images, rows, bank):
    """Same geometry as conv1 of WrittenCNN: 5x5 stride-2 conv, ReLU, 2x2 max-pool, then a 4x4 grid average
    -> 16 filters x 16 cells = 256 features per image (the F network's readout also sees a 4x4 grid)."""
    out = []
    with torch.no_grad():
        for x in gray_batches(images, rows):
            h = F.max_pool2d(F.relu(F.conv2d(x, bank, stride=2, padding=2)), 2)
            out.append(F.adaptive_avg_pool2d(h, 4).reshape(len(x), -1).numpy())
    return np.concatenate(out)


def separation(x, y):
    from scipy.stats import rankdata
    r = rankdata(x, axis=0)
    n1, n0 = int(y.sum()), int((y == 0).sum())
    sep = (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    sep[np.ptp(x, axis=0) < 1e-12] = 0.5
    return sep


def selection_rule(xp, yp, ks=(4, 16, 64, 256)):
    """Mechanical 'read the report, keep what separates' (as in G): top-k features by |separation - 0.5| on the
    practice images, weight sign(sep - 0.5) / (k * sd), k chosen on practice. No gradients."""
    sep = separation(xp, yp); sd = xp.std(0) + 1e-6; best = None
    for k in ks:
        top = np.argsort(-np.abs(sep - 0.5))[:k]
        w = np.zeros(xp.shape[1]); w[top] = np.sign(sep[top] - 0.5) / (k * sd[top])
        au = auroc(yp, xp @ w)
        if best is None or au > best[0]:
            best = (au, k, w)
    return dict(practice_auroc=best[0], k=best[1], w=best[2])


def logreg_cv(xp, yp, Cs=(0.001, 0.01, 0.1, 1.0, 10.0)):
    """Logistic regression on the practice images, C by 5-fold CV on those images only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    best = None
    for C in Cs:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        cv = cross_val_score(pipe, xp, yp, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc").mean()
        if best is None or cv > best[0]:
            best = (cv, C)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=5000)).fit(xp, yp)
    return dict(cv_auroc=float(best[0]), C=best[1], model=pipe)


def cmd_filterbank(a):
    df, images = load_index(a.data, 224, a.resize)
    pr, te = df[df.split == "val"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    yp, yt = pr.label.to_numpy().astype(int), te.label.to_numpy().astype(int)
    banks = {"Sobel/Gabor bank": gabor_bank()}
    for s in (0, 1, 2):
        banks[f"random bank (seed {s})"] = random_bank(s)
    rows_out = []
    for name, bank in banks.items():
        xp, xt = bank_features(images, pr, bank), bank_features(images, te, bank)
        sel = selection_rule(xp, yp)
        st = xt @ sel["w"]
        rows_out.append(dict(bank=name, readout=f"selection rule (top-{sel['k']} of 256, no gradients)",
                             practice_auroc=sel["practice_auroc"], test_auroc=auroc(yt, st), test_ci=boot_ci(yt, st)))
        lr = logreg_cv(xp, yp)
        st = lr["model"].predict_proba(xt)[:, 1]
        rows_out.append(dict(bank=name, readout=f"logistic regression on 782 practice images (C={lr['C']}, 5-fold CV)",
                             practice_auroc=lr["cv_auroc"], test_auroc=auroc(yt, st), test_ci=boot_ci(yt, st)))
        print(f"  {name}: done")
    lines = ["| Fixed filter bank | Readout | Practice AUROC | Test AUROC [95% CI] |", "|---|---|---|---|"]
    for r in rows_out:
        lines.append(f"| {r['bank']} | {r['readout']} | {r['practice_auroc']:.3f} | {r['test_auroc']:.3f} "
                     f"[{r['test_ci'][0]:.3f}, {r['test_ci'][1]:.3f}] |")
    save(f"filterbank{'_' + a.resize if a.resize != 'pad' else ''}", dict(resize=a.resize, rows=rows_out),
         f"# Non-LLM rivals for F: fixed filter bank + readout (resize={a.resize}; test n={len(yt)})\n\n" + "\n".join(lines) + "\n")


# ------------------------------------------------------------------ item 3: G probe on 782 practice images
def cmd_probe782(a):
    from .head import FEAT
    z = np.load(FEAT)
    lr = logreg_cv(z["val_x"], z["val_y"])
    st = lr["model"].predict_proba(z["test_x"])[:, 1]
    yt = z["test_y"]
    out = dict(C=lr["C"], cv_auroc=lr["cv_auroc"], test_auroc=auroc(yt, st), test_ci=boot_ci(yt, st),
               features_zero_on_all_training_images=int((np.abs(z["train_x"]).max(0) == 0).sum()))
    print(f"[probe782] features that are 0 on every training image: {out['features_zero_on_all_training_images']} "
          "(explains '2,047 features used' in Table 3 if 1)")
    save("probe782", out, "# G linear probe trained on the 782 practice images only (frozen ImageNet ResNet-50)\n\n"
         f"C = {out['C']} (5-fold CV on practice, AUROC {out['cv_auroc']:.3f}); test AUROC {out['test_auroc']:.3f} "
         f"[{out['test_ci'][0]:.3f}, {out['test_ci'][1]:.3f}], n = {len(yt)}\n")


# ------------------------------------------------------------------ item 5: paired bootstraps
def cmd_bootstrap(a):
    from . import edit, head
    lines = ["| Comparison | Images | AUROC A | AUROC B | A - B [95% CI] | share of resamples with A - B <= 0 |",
             "|---|---|---|---|---|---|"]
    out = {}
    # H vs unedited, scoring half of the test folder
    z = np.load(edit.FEAT)
    _, (xs, ys) = edit.pools(z, "test_half", a.data)
    w0, b0 = z["w"], float(z["b"][0])
    w1, b1 = edit.apply_edit(a.h_edit, w0, b0)
    s0, s1 = xs @ w0 + b0, xs @ w1 + b1
    out["H_vs_unedited"] = paired_boot(ys, s1, s0)
    # G: LLM head vs selection rule, full test folder (rule rebuilt exactly as in head.py with the same passes)
    zg = np.load(head.FEAT)
    passes = sum(1 for _ in Path(a.g_log).open())
    wg, bg = head.load_head(a.g_head)
    sel = head.selection_rule(zg["val_x"], zg["val_y"], passes)
    out["G_llm_vs_selection"] = paired_boot(zg["test_y"], zg["test_x"] @ wg + bg, zg["test_x"] @ sel["w"] + sel["b"])
    out["G_llm_vs_selection"]["passes"] = passes
    a1, a0 = auroc(ys, s1), auroc(ys, s0)
    sg, ss = zg["test_x"] @ wg + bg, zg["test_x"] @ sel["w"] + sel["b"]
    for name, n, A, B, r in (("H edit vs unedited fine-tuned ResNet-50", len(ys), a1, a0, out["H_vs_unedited"]),
                             (f"G LLM head vs selection rule ({passes} passes)", len(zg["test_y"]), auroc(zg["test_y"], sg),
                              auroc(zg["test_y"], ss), out["G_llm_vs_selection"])):
        lines.append(f"| {name} | {n} | {A:.3f} | {B:.3f} | {r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['p_le_0']:.3f} |")
    save("bootstrap", out, f"# Paired bootstraps ({N_BOOT} resamples of images)\n\n" + "\n".join(lines) + "\n")


# ------------------------------------------------------------------ item 4: F networks without padding
def cmd_nopad(a):
    from .written import build, load_weights, scores
    df, images = load_index(a.data, 224, "stretch")
    _, padded = load_index(a.data, 224, "pad")
    te = df[df.split == "test"]
    lines = ["| Network | Test AUROC, padded (as published) | Test AUROC, no padding (stretched) |", "|---|---|---|"]
    out = []
    for f in a.weights:
        m = build(load_weights(f))
        p1, y = scores(m, padded, te); p2, _ = scores(m, images, te)
        out.append(dict(weights=f, padded=auroc(y, p1), stretched=auroc(y, p2), stretched_ci=boot_ci(y, p2)))
        lines.append(f"| {f} | {out[-1]['padded']:.3f} | {out[-1]['stretched']:.3f} [{out[-1]['stretched_ci'][0]:.3f}, {out[-1]['stretched_ci'][1]:.3f}] |")
    save("nopad", out, "# Existing F networks scored without black-bar padding (no new chat, no change of weights)\n\n" + "\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("shortcuts", "filterbank", "probe782", "bootstrap", "nopad"):
        p = sub.add_parser(n); p.add_argument("--data", default="data")
    sub.choices["filterbank"].add_argument("--resize", choices=["pad", "stretch"], default="pad")
    sub.choices["bootstrap"].add_argument("--h_edit", default="astra/edit_h/edit_final.py")
    sub.choices["bootstrap"].add_argument("--g_head", default="astra/head/head_final.py")
    sub.choices["bootstrap"].add_argument("--g_log", default="astra/practice_log_G1.jsonl")
    sub.choices["nopad"].add_argument("--weights", nargs="+", default=[
        "astra/practice_F1/weights_diag_final.py", "astra/practice_F2/weights_diag_final.py",
        "astra/practice_F3/weights_diag_final.py", "fable/practice_F1/weights_diag_final.py"])
    a = ap.parse_args(argv)
    {"shortcuts": cmd_shortcuts, "filterbank": cmd_filterbank, "probe782": cmd_probe782,
     "bootstrap": cmd_bootstrap, "nopad": cmd_nopad}[a.cmd](a)


if __name__ == "__main__":
    main()
