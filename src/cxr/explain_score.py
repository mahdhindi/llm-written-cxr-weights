"""Score the LLMs' explanations of their condition-F networks against what the weights do (journal step 4).

    python -m cxr.explain_score          # needs results/explain/filters_measured.csv (cxr.explain filters);
                                         # the channel / cell part also needs regions_channels.csv (Kaggle)

1. Filters: each hand-coded conv1 claim (results/explain/claims_coded.py) against the measured type, by the frozen
   rules (primary) and by the post-hoc revision (sensitivity analysis). Writes results/explain/filters.csv.
2. Channels: the LLM's stated importance of a conv2 channel is the sum of |FC weight| it gave that channel (every
   final reply describes its readout as these votes). Measured importance is the Kermany AUROC drop when the
   channel is removed. Spearman over the channels with a non-zero vote (zero-vote channels contribute exactly
   nothing and would inflate the correlation).
3. Grid cells: stated weight of a cell = sum over channels of |FC weight|; measured = mean |contribution| of the
   cell on the Kermany test folder (and RSNA). Spearman over the 16 cells. Also the share of |contribution| in
   the outer ring (12 border cells) on each site.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .explain import F_RUNS, OUT, score_claim

BORDER = [c for c in range(16) if c // 4 in (0, 3) or c % 4 in (0, 3)]


def _claims():
    spec = importlib.util.spec_from_file_location("claims", OUT / "claims_coded.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.CLAIMS


def score_filters():
    meas = pd.read_csv(OUT / "filters_measured.csv")
    rows = []
    for (model, run), claims in _claims().items():
        for i, (t, o, q) in enumerate(claims):
            r = meas[(meas.model == model) & (meas.run == run) & (meas["filter"] == i)].iloc[0]
            so = np.nan if o is None else float(o)
            fr = score_claim(t, so, r)
            rv = score_claim(t, so, dict(type=r.type_revised, orientation=r.orientation_revised))
            rows.append(dict(model=model, run=run, filter=i, stated_type=t, stated_orient=so, quote=q,
                             measured_type=r.type, measured_orient=r.orientation, measured_type_revised=r.type_revised,
                             nearest_textbook=r.nearest_textbook, nearest_cos=r.nearest_cos,
                             type_match=fr["type_match"], orient_match=fr["orient_match"],
                             type_match_revised=rv["type_match"], orient_match_revised=rv["orient_match"]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "filters.csv", index=False)
    g = d.groupby("model")
    summ = pd.DataFrame({"filters": g.size(), "type agrees (frozen)": g.type_match.sum(),
                         "type agrees (revised)": g.type_match_revised.sum(),
                         "orientation claims": g.orient_match.count(),
                         "orientation agrees": g.orient_match.apply(lambda v: int(v.dropna().astype(bool).sum())),
                         "orientation claims (revised)": g.orient_match_revised.count(),
                         "orientation agrees (revised)": g.orient_match_revised.apply(lambda v: int(v.dropna().astype(bool).sum()))})
    return d, summ


def _fc(model, run):
    from . import written
    w = written.load_weights(F_RUNS[model][run - 1])
    return np.abs(np.asarray(w["fc.weight"]).reshape(32, 16))


def score_regions():
    from scipy.stats import spearmanr
    rc = pd.read_csv(OUT / "regions_channels.csv")
    out = []
    for (model, run), g in rc[rc.run > 0].groupby(["model", "run"]):
        fc = _fc(model, run)
        row = dict(model=model, run=run)
        k = g[(g.site == "Kermany") & (g.kind == "channel")].sort_values("index")
        voted = fc.sum(1) > 0
        drop = k.auroc_drop.to_numpy()
        row["channels voted"] = int(voted.sum())
        row["channel rho (stated vote vs AUROC drop)"] = spearmanr(fc.sum(1)[voted], drop[voted])[0] if voted.sum() > 2 else np.nan
        tot = np.abs(drop[voted]).sum()
        srt = np.sort(np.abs(drop[voted]))[::-1]
        row["channels for 80% of drop"] = int(np.searchsorted(np.cumsum(srt), 0.8 * tot) + 1) if tot > 0 else 0
        row["top channel"] = int(k["index"].to_numpy()[np.argmax(drop)])
        row["top channel drop"] = float(drop.max())
        for site in ("Kermany", "RSNA"):
            c = g[(g.site == site) & (g.kind == "cell")].sort_values("index")
            if c.empty:
                continue
            ma = c.mean_abs.to_numpy()
            st = fc.sum(0)
            row[f"cell rho {site}"] = "uniform" if np.ptp(st) == 0 else float(spearmanr(st, ma)[0])
            row[f"border share {site}"] = float(ma[BORDER].sum() / ma.sum())
            row[f"AUROC {site}"] = float(c.auroc.iloc[0])
        out.append(row)
    return pd.DataFrame(out)


def main():
    d, summ = score_filters()
    lines = ["# Do the LLMs' explanations of their filters match the weights?", "",
             "Frozen rules (committed before coding) and the post-hoc revision (two rule defects fixed; sensitivity only).", "",
             summ.to_markdown(), ""]
    mism = d[~d.type_match]
    lines += ["## Filters whose stated type differs from the measured type (frozen rules)", "",
              mism[["model", "run", "filter", "quote", "stated_type", "measured_type", "measured_type_revised"]].to_markdown(index=False), ""]
    print(summ.to_string())
    if (OUT / "regions_channels.csv").exists():
        try:
            r = score_regions()
            r.to_csv(OUT / "channels_cells_agreement.csv", index=False)
        except ImportError as err:   # e.g. no torch to read the weight files: reuse the saved table
            print(f"[explain_score] {err}; reusing the saved channels_cells_agreement.csv")
            r = pd.read_csv(OUT / "channels_cells_agreement.csv")
        lines += ["## Stated channel and cell importance against measured", "", r.round(3).to_markdown(index=False), ""]
        print(r.round(3).to_string())
    (OUT / "explain_agreement.md").write_text("\n".join(lines))
    print(f"[explain_score] wrote {OUT}/filters.csv and explain_agreement.md")


if __name__ == "__main__":
    main()
