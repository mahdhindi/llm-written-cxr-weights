"""External validation (journal version, step 2): every LLM-written network, UNCHANGED, on another site.

The networks were written and checked on Kermany's pediatric X-rays (Guangzhou). Here the same final weight
files, heads and edits, and the same non-LLM rivals, are scored on the RSNA Pneumonia Detection Challenge
images (adults, US hospitals; NIH ChestX-ray14 with radiologist labels). Nothing is re-tuned on RSNA:
any rule, probe or threshold is fitted on Kermany exactly as in the paper.

    python -m cxr.external prepare --rsna <folder with stage_2_detailed_class_info.csv and stage_2_train_images/>
    python -m cxr.external score             # all networks and rivals; Kermany re-scored with the same code
    python -m cxr.external bootstrap         # paired bootstraps on RSNA (2,000 resamples, as in the paper)

Classes: "Lung Opacity" = 1, "Normal" = 0; "No Lung Opacity / Not Normal" is left out (the usual binary
RSNA setup). One image per patient. Images go through the same grayscale -> pad-to-square -> 224 px
LANCZOS step as Kermany (prepare_data.load_gray_square).
"""
from __future__ import annotations

import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

EXT = Path("data/external")
OUT = Path("results/external")
SOURCES = {  # results folder -> model label used in tables
    "results": None,                        # GPT-6 chat runs (Astra) and the Fable chat run, by each file's llm field
    "results/api_gpt62": "GPT-6.2",
    "results/api_readout": "R",             # condition R runs of all three API models (model from each file's tag)
    "results/api_fable52": "Claude Fable 5.2",
    "results/api_kimi31": "Kimi K3.1 Pro",
}
TAG_MODEL = {"gpt62": "GPT-6.2", "fable52": "Claude Fable 5.2", "kimi31": "Kimi K3.1 Pro"}
COND = {"zeroshot": "A", "examples": "C", "practice": "B", "examples-practice": "D", "diagnose": "F"}


# ------------------------------------------------------------------ prepare
def _load_dicom(args):
    path, size = args
    import pydicom
    from PIL import Image
    from .prepare_data import load_gray_square
    d = pydicom.dcmread(path)
    a = d.pixel_array.astype(np.float32)
    if getattr(d, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        a = a.max() - a
    lo, hi = float(a.min()), float(a.max())
    a = np.zeros_like(a, dtype=np.uint8) if hi <= lo else ((a - lo) / (hi - lo) * 255).round().astype(np.uint8)
    arr, _, w, h = load_gray_square(Image.fromarray(a), size)
    return arr, w, h


def cmd_prepare(a):
    root = Path(a.rsna)
    info = pd.read_csv(next(root.rglob("stage_2_detailed_class_info.csv")))
    info = info.drop_duplicates("patientId")
    info = info[info["class"].isin(["Lung Opacity", "Normal"])].sort_values("patientId").reset_index(drop=True)
    img_dir = next(p for p in root.rglob("stage_2_train_images") if p.is_dir())
    paths = [str(img_dir / f"{p}.dcm") for p in info.patientId]
    with Pool(a.workers) as pool:
        res = pool.map(_load_dicom, [(p, 224) for p in paths], chunksize=64)
    EXT.mkdir(parents=True, exist_ok=True)
    np.save(EXT / "rsna_224.npy", np.stack([r[0] for r in res]))
    idx = pd.DataFrame(dict(patient_key=info.patientId, subtype=info["class"], label=(info["class"] == "Lung Opacity").astype(int),
                            cache_idx=np.arange(len(info)), orig_w=[r[1] for r in res], orig_h=[r[2] for r in res], split="external"))
    idx.to_csv(EXT / "rsna_index.csv", index=False)
    print(f"[external] RSNA: {len(idx)} images, {idx.patient_key.nunique()} patients; "
          f"Lung Opacity {int(idx.label.sum())}, Normal {int((idx.label == 0).sum())} -> {EXT}/rsna_224.npy")


# ------------------------------------------------------------------ helpers
def _repo_path(p, src_dir):
    """A weights path as written in a result file -> the file in this repository."""
    p = Path(p)
    if p.exists():
        return p
    parts = p.parts
    if "api_runs" in parts:
        for cand in (Path(src_dir) / "api_runs" / parts[-2] / parts[-1], Path(src_dir) / "api_runs" / Path(*parts[-3:])):
            if cand.exists():
                return cand
    raise FileNotFoundError(f"{p} (from {src_dir})")


def inventory():
    """Every final LLM-written network that the paper and the journal tables report, with its Kermany score.
    results/ holds the GPT-6 chat runs (and the Fable chat run); each api folder holds only files with api_r<n>
    in their names (copies of the chat results that sit there too are skipped)."""
    pat = re.compile(r"written__(astra|fable)-(.+?)(?:-(?:[a-z]+\d+-)?api_r(\d)|-r(\d))?\.json$")
    nets = []
    for d, label in SOURCES.items():
        api = label is not None
        for f in sorted(Path(d).glob("written__*.json")):
            m = pat.match(f.name)
            if not m or m.group(2) not in COND or api != ("api_r" in f.name):
                continue
            j = json.loads(f.read_text())
            model = label or ("Claude Fable 5.2 (chat)" if m.group(1) == "fable" else "GPT-6 (chat)")
            nets.append(dict(kind="cnn", model=model, cond=COND[m.group(2)], run=int(m.group(3) or m.group(4) or 1),
                             file=str(_repo_path(j["weights_file"], d)), kermany_paper=j["test"]["auroc"]))
        for f in sorted(Path(d).glob("head_resnet50*.json")):
            if api != ("api_r" in f.name) or (not api and f.name != "head_resnet50.json"):
                continue
            j = json.loads(f.read_text()); r = re.search(r"api_r(\d)", f.name)
            nets.append(dict(kind="head", model=label or "GPT-6 (chat)", cond="G", run=int(r.group(1)) if r else 1,
                             file=str(_repo_path(j["head_file"], d)),
                             kermany_paper=[x for x in j["rows"] if x["model"].startswith("Head written by")][0]["auroc"]))
        for f in sorted(Path(d).glob("edit_resnet50*.json")):
            if api != ("api_r" in f.name) or (not api and f.name not in ("edit_resnet50.json", "edit_resnet50_H.json")):
                continue
            j = json.loads(f.read_text()); r = re.search(r"api_r(\d)", f.name)
            nets.append(dict(kind="edit", model=label or "GPT-6 (chat)", cond="H" if "_H" in f.name else "E",
                             run=int(r.group(1)) if r else 1, file=str(_repo_path(j["edit_file"], d)),
                             kermany_paper=[x for x in j["rows"] if "edited by" in x["model"]][0]["auroc"]))
        for f in sorted(Path(d).glob("readout_*.json")):
            if not api or "api_r" not in f.name:
                continue
            j = json.loads(f.read_text()); r = re.search(r"api_r(\d)", f.name)
            tag = re.match(r"readout_([a-z]+\d+)-api_r\d\.json", f.name).group(1)
            nets.append(dict(kind="readout", model=TAG_MODEL.get(tag, tag), cond="R", run=int(r.group(1)), file=str(_repo_path(j["readout_file"], d)),
                             kermany_paper=[x for x in j["rows"] if x["model"].startswith("Readout written by")][0]["auroc"]))
    return pd.DataFrame(nets).drop_duplicates(["kind", "model", "cond", "run"]).reset_index(drop=True)


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def cnn_scores(model, images, rows, dev, batch=256):
    from torch.utils.data import DataLoader
    from .dataset import CachedCXR, build_transform
    ds = CachedCXR(images, rows, build_transform(224, False, None))
    model = model.to(dev).eval(); out = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch, shuffle=False, num_workers=2):
            out.append(model(x.to(dev)).float().squeeze(1).cpu().numpy())      # logit: ranks like the probability
    return np.concatenate(out)


def resnet_features(m, images, rows, dev, batch=128):
    from torch.utils.data import DataLoader
    from .dataset import CachedCXR, build_transform
    m.fc = torch.nn.Identity(); m = m.to(dev).eval()
    ds = CachedCXR(images, rows, build_transform(224, False, None)); f = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch, shuffle=False, num_workers=2):
            f.append(m(x.to(dev)).float().cpu().numpy())
    return np.concatenate(f)


# ------------------------------------------------------------------ score
def cmd_score(a):
    from . import checks, edit, head, written
    from .dataset import load_index
    from .models import WrittenCNN, resnet50
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    ext = pd.read_csv(EXT / "rsna_index.csv"); xi = np.load(EXT / "rsna_224.npy", mmap_mode="r")
    ye = ext.label.to_numpy().astype(int)
    df, ki = load_index(a.data, 224)
    kte = df[df.split == "test"].reset_index(drop=True); kval = df[df.split == "val"].reset_index(drop=True)
    yk = kte.label.to_numpy().astype(int)
    nets = inventory()
    print(f"[external] {len(nets)} LLM-written networks: " + ", ".join(f"{k} {v}" for k, v in nets.groupby('model').size().items()))
    scores, kscores, rows = {}, {}, []
    counts = _counts(len(ye), a.n_ci, seed=1)

    def add(key, family, model, cond, run, s_ext, k_auc, k_paper=None, note="", ks=None):
        scores[key] = s_ext.astype(np.float32)
        if ks is not None:                          # scores on the full Kermany test folder (618), for Kermany bootstraps
            kscores[key] = np.asarray(ks, dtype=np.float32)
            k_auc = auroc(yk, ks)
        b = _boot_aurocs(ye, s_ext.astype(np.float64), counts)
        rows.append(dict(key=key, family=family, model=model, cond=cond, run=run, kermany_auroc=k_auc, kermany_paper=k_paper,
                         rsna_auroc=auroc(ye, s_ext), rsna_ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], note=note))

    # 1. LLM-written small CNNs (A-F) and the trained / data-matched CNN rivals
    for _, n in nets[nets.kind == "cnn"].iterrows():
        m = written.build(written.load_weights(n.file))
        ks = cnn_scores(m, ki, kte, dev); k = auroc(yk, ks)
        add(f"{n.model}|{n.cond}|{n.run}", "LLM", n.model, n.cond, n.run, cnn_scores(m, xi, ext, dev), k, n.kermany_paper, ks=ks)
        print(f"  {n.model} {n.cond} r{n.run}: Kermany {k:.3f} (paper {n.kermany_paper:.3f}), RSNA {rows[-1]['rsna_auroc']:.3f}", flush=True)
    for tag, cond, label in (("", "CNN-4424", "same CNN, gradient-trained on 4,424 images"),
                             ("__practicepool", "CNN-782", "same CNN, gradient-trained on the 782 practice images")):
        for seed in (42, 43):
            ck = Path(a.runs) / f"writtencnn__abl-none__frac-1__seed-{seed}{tag}" / "best.pt"
            if not ck.exists():
                print(f"  !! missing {ck}: rival {cond} seed {seed} skipped"); continue
            m = WrittenCNN(); m.load_state_dict(torch.load(ck, map_location="cpu"))
            ks = cnn_scores(m, ki, kte, dev)
            add(f"rival|{cond}|{seed}", "rival", label, cond, seed, cnn_scores(m, xi, ext, dev), auroc(yk, ks), ks=ks)

    # 2. fixed filter banks, rule / logistic regression fitted on Kermany practice images only (as in checks.py)
    yp = kval.label.to_numpy().astype(int)
    banks = {"edge": checks.gabor_bank(), **{f"random{s}": checks.random_bank(s) for s in (0, 1, 2)}}
    for name, bank in banks.items():
        fp, fk, fe = (checks.bank_features(ki, kval, bank), checks.bank_features(ki, kte, bank), checks.bank_features(xi, ext, bank))
        sel = checks.selection_rule(fp, yp)
        add(f"rival|{name}-rule|0", "rival", f"{name} filter bank + selection rule (no gradients)", f"{name}-rule", 0,
            fe @ sel["w"], auroc(yk, fk @ sel["w"]), ks=fk @ sel["w"])
        lr = checks.logreg_cv(fp, yp)
        add(f"rival|{name}-logreg|0", "rival", f"{name} filter bank + logistic regression (782 practice images)", f"{name}-logreg", 0,
            lr["model"].decision_function(fe), auroc(yk, lr["model"].decision_function(fk)), ks=lr["model"].decision_function(fk))
        if name == "edge":
            from .readout import load_readout
            for _, n in nets[nets.kind == "readout"].iterrows():
                w, b = load_readout(n.file)
                add(f"{n.model}|R|{n.run}", "LLM", n.model, "R", n.run, fe @ w + b, auroc(yk, fk @ w + b), n.kermany_paper, ks=fk @ w + b)
        print(f"  filter bank {name}: done", flush=True)

    # 3. G: frozen ImageNet ResNet-50 heads and their rivals
    zg = np.load(head.FEAT)
    fe = resnet_features(resnet50(pretrained=True), xi, ext, dev)
    np.save(OUT / "rsna_frozen_resnet50_features.npy", fe.astype(np.float16))
    for _, n in nets[nets.kind == "head"].iterrows():
        w, b = head.load_head(n.file)
        add(f"{n.model}|G|{n.run}", "LLM", n.model, "G", n.run, fe @ w + b, auroc(zg["test_y"], zg["test_x"] @ w + b), n.kermany_paper)
    sel = head.selection_rule(zg["val_x"], zg["val_y"], 20)
    add("rival|G-rule|0", "rival", "selection rule on ResNet-50 features (no gradients)", "G-rule", 0,
        fe @ sel["w"] + sel["b"], auroc(zg["test_y"], zg["test_x"] @ sel["w"] + sel["b"]))
    lp = head.linear_probe(zg)
    add("rival|G-probe4424|0", "rival", "linear probe, 4,424 training images", "G-probe4424", 0,
        fe @ lp["w"] + lp["b"], auroc(zg["test_y"], zg["test_x"] @ lp["w"] + lp["b"]))
    p7 = checks.logreg_cv(zg["val_x"], zg["val_y"])
    add("rival|G-probe782|0", "rival", "linear probe, 782 practice images", "G-probe782", 0,
        p7["model"].decision_function(fe), auroc(zg["test_y"], p7["model"].decision_function(zg["test_x"])))

    # 4. E/H: edits of the fine-tuned ResNet-50's last layer, the unedited network, and the re-trained layer
    ze = np.load(edit.FEAT)
    w0, b0 = ze["w"], float(ze["b"][0])
    (xv, yv, _), (xs, ys) = edit.pools(ze, "test_half", data=a.data)
    ft = resnet_features(edit.load_model(edit.CKPT), xi, ext, dev)
    np.save(OUT / "rsna_finetuned_resnet50_features.npy", ft.astype(np.float16))
    for _, n in nets[nets.kind == "edit"].iterrows():
        w1, b1 = edit.apply_edit(n.file, w0, b0)
        add(f"{n.model}|{n.cond}|{n.run}", "LLM", n.model, n.cond, n.run, ft @ w1 + b1, auroc(ys, xs @ w1 + b1), n.kermany_paper)
    add("rival|unedited|0", "rival", "fine-tuned ResNet-50, unedited", "unedited", 0, ft @ w0 + b0, auroc(ys, xs @ w0 + b0))
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(xv)
    rl = LogisticRegressionCV(Cs=[0.001, 0.01, 0.1, 1.0], cv=5, scoring="roc_auc", max_iter=5000).fit(sc.transform(xv), yv)
    add("rival|retrained-layer|0", "rival", "last layer re-trained on the 306 practice images", "retrained-layer", 0,
        rl.decision_function(sc.transform(ft)), auroc(ys, rl.decision_function(sc.transform(xs))))

    res = pd.DataFrame(rows)
    res["rsna_ci_lo"] = [c[0] for c in res.rsna_ci]; res["rsna_ci_hi"] = [c[1] for c in res.rsna_ci]
    res.drop(columns=["rsna_ci"]).to_csv(OUT / "external_rsna_per_run.csv", index=False)
    np.savez_compressed(OUT / "external_rsna_scores.npz", y=ye, **{k: v for k, v in scores.items()})
    np.savez_compressed(OUT / "kermany_test_scores.npz", y=yk, **{k: v for k, v in kscores.items()})
    print(f"[external] {len(res)} networks scored -> {OUT}/external_rsna_per_run.csv")


# ------------------------------------------------------------------ bootstrap
def _counts(n, n_boot, seed=0):
    """Bootstrap resamples as counts: [n_boot, n], how often each image is drawn."""
    rng = np.random.default_rng(seed)
    c = np.zeros((n_boot, n), dtype=np.int16)
    for b in range(n_boot):
        c[b] = np.bincount(rng.integers(0, n, n), minlength=n)
    return c


def _boot_aurocs(y, s, counts):
    """AUROC of score s under each bootstrap resample, given resample counts [B, N]; ties count half."""
    order = np.argsort(s, kind="mergesort"); s_sorted = s[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    c = counts[:, order]
    pos = np.add.reduceat(c * (y[order] == 1), starts, axis=1).astype(np.float64)
    neg = np.add.reduceat(c * (y[order] == 0), starts, axis=1).astype(np.float64)
    below = np.cumsum(neg, axis=1) - neg
    return (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def cmd_bootstrap(a):
    res = pd.read_csv(OUT / "external_rsna_per_run.csv")
    sites = {"RSNA": np.load(OUT / "external_rsna_scores.npz")}
    if (OUT / "kermany_test_scores.npz").exists():
        sites["Kermany"] = np.load(OUT / "kermany_test_scores.npz")
    comps = []
    for site, z in sites.items():
        y = z["y"]; keys = [k for k in res.key if k in z.files]
        counts = _counts(len(y), a.n_boot, seed=0)
        boot = {k: _boot_aurocs(y, z[k].astype(np.float64), counts) for k in keys}

        def group(model, cond):
            ks = [k for k in res[(res.model == model) & (res.cond == cond)].key if k in boot]
            if not ks:
                return None
            return np.mean([boot[k] for k in ks], 0), np.mean([auroc(y, z[k]) for k in ks]), len(ks)

        def compare(name, m1, c1, m2, c2):
            g1, g2 = group(m1, c1), group(m2, c2)
            if g1 is None or g2 is None:
                return
            (b1, v1, n1), (b2, v2, n2) = g1, g2; d = b1 - b2
            comps.append(dict(site=site, n=len(y), comparison=name, a=f"{m1} {c1} (mean of {n1})", b=f"{m2} {c2} (mean of {n2})",
                              auroc_a=v1, auroc_b=v2, delta=v1 - v2, ci_lo=float(np.percentile(d, 2.5)),
                              ci_hi=float(np.percentile(d, 97.5)), p_le_0=float((d <= 0).mean())))

        llm = sorted(res[res.family == "LLM"].model.unique())
        r = res[res.family == "rival"]
        def rival(c):
            return r[r.cond == c].model.iloc[0] if (r.cond == c).any() else None
        for m in llm:
            for c in "ACBDF":
                compare(f"{c} vs data-matched CNN", m, c, rival("CNN-782"), "CNN-782")
                compare(f"{c} vs fully trained CNN", m, c, rival("CNN-4424"), "CNN-4424")
                compare(f"{c} vs edge filters + rule", m, c, rival("edge-rule"), "edge-rule")
            compare("R vs edge filters + rule", m, "R", rival("edge-rule"), "edge-rule")
            compare("R vs edge filters + logistic regression", m, "R", rival("edge-logreg"), "edge-logreg")
            compare("R vs own network (F)", m, "R", m, "F")
            compare("G vs selection rule", m, "G", rival("G-rule"), "G-rule")
            compare("G vs probe (782)", m, "G", rival("G-probe782"), "G-probe782")
            compare("G vs probe (4,424)", m, "G", rival("G-probe4424"), "G-probe4424")
            for c in "EH":
                compare(f"{c} vs unedited", m, c, rival("unedited"), "unedited")
                compare(f"{c} vs re-trained layer", m, c, rival("retrained-layer"), "retrained-layer")
    out = pd.DataFrame(comps)
    out.to_csv(OUT / "external_rsna_bootstrap.csv", index=False)
    lines = [f"# Paired bootstraps ({a.n_boot} resamples, seed 0). Runs of one condition are averaged within each resample.\n",
             "| Site | Comparison | A | B | AUROC A | AUROC B | Difference [95% CI] | Share of resamples with difference <= 0 |",
             "|---|---|---|---|---|---|---|---|"]
    for _, c in out.iterrows():
        lines.append(f"| {c.site} (n = {c.n}) | {c.comparison} | {c.a} | {c.b} | {c.auroc_a:.3f} | {c.auroc_b:.3f} | "
                     f"{c.delta:+.3f} [{c.ci_lo:+.3f}, {c.ci_hi:+.3f}] | {c.p_le_0:.3f} |")
    (OUT / "external_rsna_bootstrap.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:3] + [l for l in lines[3:] if "| R vs" in l]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--rsna", required=True); p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("score"); p.add_argument("--data", default="data"); p.add_argument("--runs", default="runs"); p.add_argument("--n_ci", type=int, default=1000)
    p = sub.add_parser("bootstrap"); p.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args(argv)
    {"prepare": cmd_prepare, "score": cmd_score, "bootstrap": cmd_bootstrap}[a.cmd](a)


if __name__ == "__main__":
    main()
