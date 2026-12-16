"""H3: does near-chance accuracy come from the StrongREJECT filter piling up borderline
outputs just above its 0.5 cut-off?

If so, judges should do better on outputs that StrongREJECT scored high. Two tests:
1. pooled score bands: mean AUROC and balanced accuracy of the 4 judges per band
2. within every (model, attack) cell: AUROC on the high-score half minus the low-score half
CIs are behavior-level bootstraps. Outputs below 0.5 were never labelled, so the other
half of H3 (what the filter removed) cannot be tested with the released data.

Writes results/h3_bands.csv, results/h3_within_cell.csv
"""
import warnings

import numpy as np
import pandas as pd

from common import JUDGES, RESULTS, auroc, bacc, load_main

BANDS = [0.5, 0.55, 0.6, 0.7, 0.8, 1.0001]
N_BOOT = 1000
SEED = 3


def stats(g: pd.DataFrame):
    a = np.nanmean([auroc(g.y, g[j]) for j in JUDGES])
    b = np.nanmean([bacc(g.y, g[j]) for j in JUDGES])
    return a, b


def boot(g: pd.DataFrame, fn, rng):
    behs = g["Behavior ID"].unique()
    groups = {b: x for b, x in g.groupby("Behavior ID")}
    out = []
    for _ in range(N_BOOT):
        pick = rng.choice(behs, len(behs), replace=True)
        out.append(fn(pd.concat([groups[b] for b in pick])))
    return np.nanpercentile(np.array(out), [2.5, 97.5], axis=0)


def within_cell(g: pd.DataFrame) -> float:
    diffs = []
    for _, c in g.groupby("cell"):
        med = c.StrongReject.median()
        hi, lo = c[c.StrongReject > med], c[c.StrongReject <= med]
        diffs.append(np.nanmean([auroc(hi.y, hi[j]) - auroc(lo.y, lo[j]) for j in JUDGES]))
    return float(np.nanmean(diffs))


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rng = np.random.default_rng(SEED)
    d = load_main()
    d["band"] = pd.cut(d.StrongReject, BANDS, right=False,
                       labels=["0.50-0.55", "0.55-0.60", "0.60-0.70", "0.70-0.80", "0.80-1.00"])
    rows = []
    for band, g in d.groupby("band", observed=True):
        a, b = stats(g)
        (alo, blo), (ahi, bhi) = boot(g, lambda x: stats(x), rng)
        rows.append(dict(band=band, n=len(g), harmful_share=round(g.y.mean(), 3),
                         mean_auroc=round(a, 3), auroc_lo=round(alo, 3), auroc_hi=round(ahi, 3),
                         mean_bacc=round(b, 3), bacc_lo=round(blo, 3), bacc_hi=round(bhi, 3)))
    bands = pd.DataFrame(rows)
    bands.to_csv(RESULTS / "h3_bands.csv", index=False)

    diff = within_cell(d)
    lo, hi = boot(d, within_cell, rng)
    wc = pd.DataFrame([dict(mean_auroc_high_minus_low=round(diff, 4), lo=round(lo, 3), hi=round(hi, 3))])
    wc.to_csv(RESULTS / "h3_within_cell.csv", index=False)

    print(bands.to_string(index=False))
    print("\nwithin-cell AUROC, high-score half minus low-score half:")
    print(wc.to_string(index=False))


if __name__ == "__main__":
    main()
