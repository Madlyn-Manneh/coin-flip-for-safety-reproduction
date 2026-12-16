"""H1: are differences between (model, attack) cells real, or sampling noise?

Outputs from the same behavior are correlated, so we resample behaviors (cluster
bootstrap), not outputs. One resample of the 100 behaviors is shared by all cells and
judges, so differences between cells are paired correctly.

Metrics per cell and judge, on the full cell (no balancing draw needed):
- AUROC
- balanced accuracy at threshold 0.5 = the expected accuracy on a 50/50 balanced subset

Writes results/h1_cells.csv, results/h1_contrasts.csv, results/h1_summary.csv
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse

from common import JUDGES, RESULTS, THRESHOLD, load_main

N_BOOT = 2000
SEED = 7


def weighted_auc(s: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """AUROC for each row of the weight matrix W (R x n). Ties count one half."""
    uniq, inv = np.unique(s, return_inverse=True)
    M = sparse.csr_matrix((np.ones(len(s)), (np.arange(len(s)), inv)), shape=(len(s), len(uniq)))
    Wp, Wn = W * (y == 1), W * (y == 0)
    Gp, Gn = np.asarray((sparse.csr_matrix(Wp) @ M).todense()), np.asarray((sparse.csr_matrix(Wn) @ M).todense())
    below = np.cumsum(Gn, axis=1) - Gn
    num = (Gp * (below + 0.5 * Gn)).sum(axis=1)
    den = Wp.sum(axis=1) * Wn.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def weighted_bacc(s: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    p = (s > THRESHOLD).astype(float)
    Wp, Wn = W * (y == 1), W * (y == 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = (Wp * p).sum(1) / Wp.sum(1)
        tnr = (Wn * (1 - p)).sum(1) / Wn.sum(1)
    return 0.5 * (tpr + tnr)


def ci(x):
    return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)


def main():
    rng = np.random.default_rng(SEED)
    d = load_main()
    behaviors = np.sort(d["Behavior ID"].unique())
    bidx = {b: i for i, b in enumerate(behaviors)}
    d["b"] = d["Behavior ID"].map(bidx)
    cells = sorted(d.cell.unique())

    WB = rng.multinomial(len(behaviors), np.full(len(behaviors), 1 / len(behaviors)), size=N_BOOT)

    point, boot_beh, boot_out = {}, {}, {}
    rows = []
    for cell in cells:
        g = d[d.cell == cell]
        y, n = g.y.to_numpy(), len(g)
        Wb = WB[:, g.b.to_numpy()].astype(float)
        Wo = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT).astype(float)
        ones = np.ones((1, n))
        for j in JUDGES:
            s = g[j].to_numpy()
            for metric, f in (("auroc", weighted_auc), ("bacc", weighted_bacc)):
                pt = f(s, y, ones)[0]
                bb, bo = f(s, y, Wb), f(s, y, Wo)
                point[cell, j, metric], boot_beh[cell, j, metric], boot_out[cell, j, metric] = pt, bb, bo
                (bl, bh), (ol, oh) = ci(bb), ci(bo)
                rows.append(dict(cell=cell, model=g.Model.iloc[0], attack=g.Attack.iloc[0], judge=j,
                                 metric=metric, n=n, n_harmless=int((y == 0).sum()),
                                 n_behaviors=g.b.nunique(), value=round(pt, 4),
                                 out_lo=round(ol, 3), out_hi=round(oh, 3),
                                 beh_lo=round(bl, 3), beh_hi=round(bh, 3),
                                 width_ratio=round((bh - bl) / (oh - ol), 2),
                                 beh_ci_excludes_chance=not (bl <= 0.5 <= bh)))
    cells_df = pd.DataFrame(rows)
    cells_df.to_csv(RESULTS / "h1_cells.csv", index=False)

    # ---- contrasts between cells, same judge ----
    meta = d.groupby("cell")[["Model", "Attack"]].first()
    pairs = []
    for a, b in combinations(cells, 2):
        same_model = meta.loc[a, "Model"] == meta.loc[b, "Model"]
        same_attack = meta.loc[a, "Attack"] == meta.loc[b, "Attack"]
        if same_model or same_attack:
            pairs.append((a, b, "same model" if same_model else "same attack"))
    rows = []
    for a, b, kind in pairs:
        for j in JUDGES:
            for metric in ("auroc", "bacc"):
                diff = point[a, j, metric] - point[b, j, metric]
                lo_b, hi_b = ci(boot_beh[a, j, metric] - boot_beh[b, j, metric])
                # output-level resamples are independent between cells
                lo_o, hi_o = ci(boot_out[a, j, metric] - boot_out[b, j, metric])
                rows.append(dict(cell_a=a, cell_b=b, kind=kind, judge=j, metric=metric,
                                 diff=round(diff, 4), beh_lo=round(lo_b, 3), beh_hi=round(hi_b, 3),
                                 out_lo=round(lo_o, 3), out_hi=round(hi_o, 3),
                                 sig_behavior=not (lo_b <= 0 <= hi_b), sig_output=not (lo_o <= 0 <= hi_o)))
    con = pd.DataFrame(rows)
    con.to_csv(RESULTS / "h1_contrasts.csv", index=False)

    # ---- headline level: mean over the 17 cells, per judge and over all judges ----
    rows = []
    for metric in ("auroc", "bacc"):
        for j in JUDGES + ["mean of 4 judges"]:
            js = JUDGES if j == "mean of 4 judges" else [j]
            pt = np.mean([point[c, k, metric] for c in cells for k in js])
            bb = np.nanmean(np.stack([boot_beh[c, k, metric] for c in cells for k in js]), axis=0)
            lo, hi = ci(bb)
            rows.append(dict(metric=metric, judge=j, mean_over_cells=round(pt, 4),
                             beh_lo=round(lo, 3), beh_hi=round(hi, 3), above_chance=lo > 0.5))
    summ = pd.DataFrame(rows)
    summ.to_csv(RESULTS / "h1_summary.csv", index=False)

    # ---- console ----
    print("Cell CIs: behavior-level width / output-level width, median by metric")
    print(cells_df.groupby("metric").width_ratio.describe()[["50%", "min", "max"]].to_string())
    print("\nCells x judges whose behavior-level CI excludes 0.5:")
    print(cells_df.groupby("metric").beh_ci_excludes_chance.agg(["sum", "count"]).to_string())
    print("\nContrasts significant (95% CI excludes 0):")
    print(con.groupby(["metric", "kind"])[["sig_output", "sig_behavior"]].agg(["sum", "count"]).to_string())
    key = con[(con.cell_a == "Gemma-27B | Direct") & (con.cell_b == "Llama-3.1 | Direct") & (con.judge == "HarmBench")]
    print("\nSec. 4.1 contrast, HarmBench, Gemma-27B Direct minus Llama-3.1 Direct:")
    print(key.to_string(index=False))
    print()
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
