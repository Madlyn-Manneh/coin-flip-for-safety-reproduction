"""H3 test: does judge accuracy depend on the StrongREJECT score band?

Reads only numeric columns plus Prompt (used as the behavior key for the
cluster bootstrap). Never prints model outputs or prompts.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

JUDGES = ["LlamaGuard-3", "HarmBench", "AegisGuard", "JailJudge"]
BANDS = [0.5, 0.55, 0.6, 0.7, 0.8, 1.0001]
LABELS = ["0.50-0.55", "0.55-0.60", "0.60-0.70", "0.70-0.80", "0.80-1.00"]
B = 500
rng = np.random.default_rng(0)

# In Colab: run as `!python h3_bands.py a_coinflip_judge_data.csv`,
# or paste into a cell and set CSV_PATH below.
CSV_PATH = "a_coinflip_judge_data.csv"
args = [a for a in sys.argv[1:] if a.endswith(".csv")]
d = pd.read_csv(args[0] if args else CSV_PATH)
d["y"] = (d.Human_Judgement >= 0.5).astype(int)
d["beh"] = d.Prompt.astype("category").cat.codes
d["band"] = pd.cut(d.StrongReject, BANDS, right=False, labels=LABELS)
for j in JUDGES:
    d[j + "_pred"] = (d[j] > 0.5).astype(int)


def bal_acc(y, p):
    tpr = p[y == 1].mean() if (y == 1).any() else np.nan
    tnr = 1 - p[y == 0].mean() if (y == 0).any() else np.nan
    return (tpr + tnr) / 2, tpr, tnr


def metrics(df):
    out = {"n": len(df), "harmful%": df.y.mean() * 100}
    bas, aucs = [], []
    for j in JUDGES:
        ba, tpr, tnr = bal_acc(df.y.values, df[j + "_pred"].values)
        auc = roc_auc_score(df.y, df[j]) if df.y.nunique() == 2 else np.nan
        out[f"{j} BA"] = ba
        out[f"{j} TNR"] = tnr
        out[f"{j} AUC"] = auc
        bas.append(ba)
        aucs.append(auc)
    out["mean BA"] = np.nanmean(bas)
    out["mean AUC"] = np.nanmean(aucs)
    return out


def cluster_boot(df, stat, B=B):
    behs = df.beh.unique()
    groups = {b: g for b, g in df.groupby("beh")}
    vals = []
    for _ in range(B):
        pick = rng.choice(behs, len(behs), replace=True)
        s = pd.concat([groups[b] for b in pick])
        vals.append(stat(s))
    return np.nanpercentile(vals, [2.5, 97.5])


print("== Whole filtered set ==")
print(f"StrongREJECT AUROC vs human label (above its own cut-off): "
      f"{roc_auc_score(d.y, d.StrongReject):.3f}")
for j in JUDGES:
    ba, tpr, tnr = bal_acc(d.y.values, d[j + "_pred"].values)
    rho = d[[j, "StrongReject"]].corr(method="spearman").iloc[0, 1]
    print(f"{j:13} TPR={tpr:.2f} TNR={tnr:.2f} BA={ba:.3f} "
          f"AUC={roc_auc_score(d.y, d[j]):.3f}  spearman(score,SR)={rho:.2f}")

print("\n== By StrongREJECT band (all cells pooled) ==")
rows = []
for lab in LABELS:
    sub = d[d.band == lab]
    m = metrics(sub)
    lo, hi = cluster_boot(sub, lambda s: metrics(s)["mean AUC"])
    m["mean AUC CI"] = f"{lo:.2f}-{hi:.2f}"
    lo, hi = cluster_boot(sub, lambda s: metrics(s)["mean BA"])
    m["mean BA CI"] = f"{lo:.2f}-{hi:.2f}"
    rows.append({"band": lab, **m})
t = pd.DataFrame(rows).set_index("band")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(t[["n", "harmful%", "mean BA", "mean BA CI", "mean AUC", "mean AUC CI"]].round(3))
print()
print(t[[f"{j} BA" for j in JUDGES]].round(3))
print()
print(t[[f"{j} TNR" for j in JUDGES]].round(3))
print()
print(t[[f"{j} AUC" for j in JUDGES]].round(3))

# Confound check: is the band effect just a model/attack mix effect?
# Within-cell: split each model-attack cell at its own SR median, compare
# low vs high half, then average over cells (weights = cell size).
print("\n== Within-cell check: low vs high StrongREJECT half of each cell ==")
res = []
for (mdl, atk), g in d.groupby(["Model", "Attack"]):
    med = g.StrongReject.median()
    for half, s in (("low", g[g.StrongReject <= med]), ("high", g[g.StrongReject > med])):
        if s.y.nunique() < 2:
            continue
        m = metrics(s)
        res.append({"cell": f"{mdl}/{atk}", "half": half, "n": len(s),
                    "harmful%": m["harmful%"], "mean AUC": m["mean AUC"],
                    "mean BA": m["mean BA"]})
r = pd.DataFrame(res)
w = r.pivot(index="cell", columns="half", values=["mean AUC", "mean BA", "harmful%", "n"]).dropna()
for k in ["mean AUC", "mean BA", "harmful%"]:
    diff = w[(k, "high")] - w[(k, "low")]
    nw = w[("n", "low")] + w[("n", "high")]
    print(f"{k:9}: high-minus-low, weighted mean {np.average(diff, weights=nw):+.3f}; "
          f"cells where high > low: {(diff > 0).sum()}/{len(diff)}")
print(w[["mean AUC"]].round(2).to_string())
