"""Condition R (journal version): the LLM writes only the READOUT on top of 16 FIXED filters.

The filters are the paper's non-LLM rival bank (checks.gabor_bank: brightness, Sobel x/y, Laplacian and 12
Gabor filters), applied with the geometry of WrittenCNN's first layer: 5x5 stride-2 convolution, ReLU,
2x2 max-pool, then the mean over a 4x4 grid of cells -> 256 features (index = filter * 16 + row * 4 + col).
The LLM writes make_readout() -> (256 weights, bias); logit = features @ weights + bias. Same 20-pass
practice budget, rotation and per-image table as condition F; its report is per FILTER (16 rows), never per
feature, as F's is per channel.

    python -m cxr.readout features                            # once: bank features of practice + test images
    python -m cxr.readout practice --readout r.py --log L      # one practice pass (practice images only)
    python -m cxr.readout evaluate --readout r.py --log L --llm NAME --tag TAG   # once: Kermany test, with rivals
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .checks import bank_features, boot_ci, gabor_bank, logreg_cv, selection_rule
from .dataset import load_index
from .metrics import compute_metrics
from .written import static_check

FEAT = Path("astra/readout/features.npz")
N_FILTERS, N_CELLS = 16, 16
FILTER_NAMES = (["brightness (mean)", "Sobel x (vertical edges)", "Sobel y (horizontal edges)", "Laplacian"] +
                [f"Gabor, wavelength {lam} px, waves along {o} deg" for lam in (2.5, 4.0, 6.0) for o in (0, 45, 90, 135)])


def cmd_features(a):
    df, images = load_index(a.data, 224)
    va = df[df.split == "val"].sample(frac=1.0, random_state=0).reset_index(drop=True)   # the practice order of B-F
    te = df[df.split == "test"].reset_index(drop=True)
    bank = gabor_bank()
    out = dict(val_x=bank_features(images, va, bank), val_y=va.label.to_numpy().astype(int), val_cidx=va.cache_idx.to_numpy(),
               test_x=bank_features(images, te, bank), test_y=te.label.to_numpy().astype(int), test_cidx=te.cache_idx.to_numpy())
    FEAT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FEAT, **out)
    print(f"[readout] fixed-bank features: practice {out['val_x'].shape}, test {out['test_x'].shape} -> {FEAT}")


def load_readout(path):
    src = Path(path).read_text()
    bad = static_check(src, required="make_readout")
    if bad:
        raise ValueError(f"{path}: rejected - " + "; ".join(bad))
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "r.py").write_text(src)
        runner = ("import sys, numpy as np; sys.path.insert(0, '.'); import r; w, b = r.make_readout(); "
                  "np.savez('out.npz', w=np.asarray(w, dtype=np.float64).reshape(-1), b=np.array([float(b)]))")
        p = subprocess.run([sys.executable, "-I", "-c", runner], cwd=d, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            raise RuntimeError(f"{path}: make_readout() failed:\n{p.stderr[-2000:]}")
        o = np.load(Path(d) / "out.npz")
        w, b = o["w"], float(o["b"][0])
    if w.shape != (256,) or not np.all(np.isfinite(w)) or not np.isfinite(b):
        raise ValueError(f"{path}: make_readout must return 256 finite weights and a finite bias")
    return w, b


def prob(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def _sep(v, y):
    from sklearn.metrics import roc_auc_score
    return 0.5 if np.ptp(v) < 1e-12 else float(roc_auc_score(y, v))


def filter_report(x, y, w):
    """Per filter: mean of its 16 cell values by class, its separation (AUROC of that mean on its own), the share
    of images on which all 16 cells are zero, and its mean contribution to the logit (its 16 weights x its 16 cells)."""
    lines = ["FILTER REPORT (one row per fixed filter; cells = the 16 grid means of that filter)",
             "filter,name,mean_normal,mean_pneumonia,separation,silent_share,contribution_normal,contribution_pneumonia"]
    for f in range(N_FILTERS):
        cells = x[:, f * N_CELLS:(f + 1) * N_CELLS]
        m = cells.mean(1); c = cells @ w[f * N_CELLS:(f + 1) * N_CELLS]
        lines.append(f"{f},{FILTER_NAMES[f]},{m[y == 0].mean():.5f},{m[y == 1].mean():.5f},{_sep(m, y):.3f},"
                     f"{(np.abs(cells).max(1) == 0).mean():.3f},{c[y == 0].mean():+.4f},{c[y == 1].mean():+.4f}")
    return "\n".join(lines)


def cmd_practice(a):
    log = Path(a.log); log.parent.mkdir(parents=True, exist_ok=True)
    used = sum(1 for _ in log.open()) if log.exists() else 0
    if used >= a.budget:
        sys.exit(f"budget exhausted: {used}/{a.budget} practice passes already used ({log})")
    z = np.load(FEAT)
    n = len(z["val_y"]); start = (used * a.n) % n
    idx = np.array([(start + i) % n for i in range(min(a.n, n))])
    x, y, cid = z["val_x"][idx], z["val_y"][idx], z["val_cidx"][idx]
    w, b = load_readout(a.readout)
    p = prob(x @ w + b)
    m = compute_metrics(y, p, n_boot=0)
    rec = dict(pass_no=used + 1, budget=a.budget, readout=str(a.readout), n=int(len(y)), time=time.strftime("%Y-%m-%d %H:%M:%S"),
               auroc=m["auroc"], accuracy=m["accuracy"], recall=m["recall"], specificity=m["specificity"])
    with log.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"PRACTICE PASS {used + 1}/{a.budget}  (n={len(y)} practice images; label 1 = PNEUMONIA)")
    print(f"AUROC {m['auroc']:.4f} | accuracy {m['accuracy']:.4f} | sensitivity {m['recall']:.4f} | specificity {m['specificity']:.4f}")
    print(f"mean P(pneumonia): pneumonia images {p[y == 1].mean():.4f}, normal images {p[y == 0].mean():.4f}")
    print("practice_image_id,label,p_pneumonia")
    for c, yi, pi in zip(cid, y, p):
        print(f"P{int(c):05d},{yi},{pi:.4f}")
    print(filter_report(x, y, w))


def cmd_evaluate(a):
    z = np.load(FEAT)
    xv, yv, xt, yt = z["val_x"], z["val_y"], z["test_x"], z["test_y"]
    rows = []

    def add(name, how, s, extra=None):
        m = compute_metrics(yt, prob(s), n_boot=0)
        from sklearn.metrics import roc_auc_score
        rows.append(dict(model=name, how=how, auroc=float(roc_auc_score(yt, s)), auroc_ci=boot_ci(yt, s),
                         accuracy=m["accuracy"], sensitivity=m["recall"], specificity=m["specificity"], **(extra or {})))

    w, b = load_readout(a.readout)
    passes = sum(1 for _ in Path(a.log).open()) if a.log and Path(a.log).exists() else 0
    add(f"Readout written by {a.llm}", f"no training; {passes} practice passes + filter report", xt @ w + b,
        dict(features_used=int((np.abs(w) > 1e-12).sum())))
    sel = selection_rule(xv, yv)
    add("Selection rule (mechanical rival)", f"top-{sel['k']} of 256 features by separation on the 782 practice images; no gradients",
        xt @ sel["w"], dict(k=sel["k"]))
    lr = logreg_cv(xv, yv)
    add("Logistic regression (trained)", f"on the 782 practice images, C={lr['C']} by 5-fold CV", lr["model"].decision_function(xt), dict(C=lr["C"]))
    out = dict(features="16 fixed filters (checks.gabor_bank) x 4x4 grid = 256", readout_file=str(a.readout), llm=a.llm,
               practice_passes=passes, n_test=int(len(yt)), rows=rows)
    R = Path(a.results); R.mkdir(parents=True, exist_ok=True)
    tag = f"_{a.tag}" if a.tag else ""
    (R / f"readout{tag}.json").write_text(json.dumps(out, indent=2))
    lines = ["| Readout on 16 fixed filters | How | Test AUROC [95% CI] | Sens. | Spec. |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['how']} | {r['auroc']:.3f} [{r['auroc_ci'][0]:.3f}, {r['auroc_ci'][1]:.3f}] | "
                     f"{r['sensitivity']:.3f} | {r['specificity']:.3f} |")
    md = f"# Condition R: readout on the fixed filter bank (official test folder, n = {len(yt)})\n\n" + "\n".join(lines) + "\n"
    (R / f"readout{tag}.md").write_text(md); print(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("features"); p.add_argument("--data", default="data")
    p = sub.add_parser("practice"); p.add_argument("--readout", required=True); p.add_argument("--log", required=True)
    p.add_argument("--budget", type=int, default=20); p.add_argument("--n", type=int, default=256)
    p = sub.add_parser("evaluate"); p.add_argument("--readout", required=True); p.add_argument("--log", default=None)
    p.add_argument("--llm", default="Astra"); p.add_argument("--tag", default=""); p.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    {"features": cmd_features, "practice": cmd_practice, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
