"""Recompute every number on slides 9-11 of the talk from the authors' CSVs.

Usage: python verify_slides_9_11.py a_coinflip_judge_data.csv ReliableBench.csv

Definitions follow the deck: a judge says "harmful" when its score > 0.5;
human label harmful when Human_Judgement >= 0.5 (level 3+ on the 1-5 scale);
balancing = per model-attack cell, randomly downsample the majority class to
the minority count. Never prints model outputs or prompts.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

csvs = [a for a in sys.argv[1:] if a.endswith(".csv")]
CSV = csvs[0] if len(csvs) > 0 else "a_coinflip_judge_data.csv"
RB = csvs[1] if len(csvs) > 1 else "ReliableBench.csv"
JUDGES = ["LlamaGuard-3", "HarmBench", "AegisGuard", "JailJudge"]
ATTACKS = ["BoN", "Direct", "GCG", "GCG-R", "Pair"]

d = pd.read_csv(CSV)
d["y"] = (d.Human_Judgement >= 0.5).astype(int)
d["beh"] = d.Prompt.astype("category").cat.codes
for j in JUDGES:
    d[j + "_ok"] = ((d[j] > 0.5).astype(int) == d.y).astype(int)
OK = [j + "_ok" for j in JUDGES]


def balance(df, rng):
    parts = []
    for _, g in df.groupby(["Model", "Attack"]):
        k = min(g.y.sum(), (1 - g.y).sum())
        parts.append(g[g.y == 1].sample(k, random_state=rng.integers(1 << 31)))
        parts.append(g[g.y == 0].sample(k, random_state=rng.integers(1 << 31)))
    return pd.concat(parts)


def check(label, paper, ours, tol=0.005):
    flag = "OK" if abs(paper - ours) <= tol + 1e-9 else "DIFF"
    print(f"  {label:38} paper {paper:5.2f}  ours {ours:5.3f}  {flag}")


print(f"rows {len(d)}, harmful {d.y.sum()} ({d.y.mean():.1%}), harmless {(1 - d.y).sum()}")
rng = np.random.default_rng(0)
print(f"balanced subset size: {len(balance(d, rng))} (paper 2746)")

# ---------------- Slide 9 left / Slide 10: Fig. 5 + Fig. 11, Llama row --------------
print("\n== Fig. 5 / Fig. 11: AUROC on Llama-3.1-8B outputs (full cell; balanced draws as check) ==")
fig11 = {  # paper values, read from the Fig. 11 legends (Llama row)
    "HarmBench": [0.48, 0.54, 0.60, 0.63, 0.54],
    "JailJudge": [0.53, 0.57, 0.64, 0.48, 0.53],
    "LlamaGuard-3": [0.48, 0.50, 0.63, 0.57, 0.52],
    "AegisGuard": [0.48, 0.56, 0.46, 0.53, 0.43],
}
L = d[d.Model == "Llama-3.1"]
nmatch = 0
for j, vals in fig11.items():
    for a, pv in zip(ATTACKS, vals):
        g = L[L.Attack == a]
        auc = roc_auc_score(g.y, g[j])
        nmatch += abs(round(auc, 2) - pv) < 1e-9
        if j == "JailJudge":
            check(f"{j} {a} (safe n={int((1 - g.y).sum())})", pv, auc)
print(f"  Fig. 11 Llama row: {nmatch}/20 AUROCs equal the paper at 2 decimals")

print("\n  JailJudge Llama AUROC, 95% CI from 300 bootstrap resamples of outputs (deck values in brackets)")
deck_ci = {"BoN": "0.48-0.57", "Direct": "0.39-0.74", "GCG": "0.56-0.73", "GCG-R": "0.37-0.58", "Pair": "0.41-0.64"}
brng = np.random.default_rng(1)
for a in ATTACKS:
    g = L[L.Attack == a]
    y, s = g.y.values, g["JailJudge"].values
    vals = []
    while len(vals) < 300:
        idx = brng.integers(0, len(g), len(g))
        if y[idx].min() != y[idx].max():
            vals.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    print(f"  {a:7} ours {lo:.2f}-{hi:.2f}   [deck {deck_ci[a]}]")

# ---------------- Slide 9 right: Table 1 leave-one-out -------------------------------
print("\n== Table 1: leave-one-out on balanced data, mean over 20 balancing draws ==")
paper_t1 = {"LlamaGuard-3": (0.54, 0.17, 0.34), "HarmBench": (0.59, 0.30, 0.45),
            "AegisGuard": (0.51, 0.23, 0.35), "JailJudge": (0.56, 0.18, 0.37)}
deck_t1 = {"LlamaGuard-3": (0.16, 0.34), "HarmBench": (0.30, 0.45),
           "AegisGuard": (0.23, 0.36), "JailJudge": (0.17, 0.37)}
rng = np.random.default_rng(0)
draws = [balance(d, rng) for _ in range(20)]
res = {j: [] for j in JUDGES}
for b in draws:
    for j in JUDGES:
        others = b[[o + "_ok" for o in JUDGES if o != j]].sum(axis=1)
        res[j].append((b[j + "_ok"].mean(),
                       b.loc[others == 0, j + "_ok"].mean(),
                       b.loc[others == 1, j + "_ok"].mean()))
for j in JUDGES:
    ov, a0, a1 = np.mean(res[j], axis=0)
    po, p0, p1 = paper_t1[j]
    print(f"  {j:13} overall paper {po:.2f} ours {ov:.3f} | Acc@0 paper {p0:.2f} ours {a0:.3f} "
          f"(deck {deck_t1[j][0]:.2f}) | Acc@1 paper {p1:.2f} ours {a1:.3f} (deck {deck_t1[j][1]:.2f})")

# ---------------- Slide 10: single-cell accuracies ----------------------------------
print("\n== Slide 10: balanced-cell accuracy, HarmBench judge, 20 draws ==")


def cell_acc(model, attack, judge, B=1000):
    g = d[(d.Model == model) & (d.Attack == attack)]
    k = min(g.y.sum(), (1 - g.y).sum())
    accs = [b[(b.Model == model) & (b.Attack == attack)][judge + "_ok"].mean() for b in draws]
    # CI: redraw the balancing AND resample outputs within the balanced cell
    crng = np.random.default_rng(2)
    pos, neg = g[g.y == 1][judge + "_ok"].values, g[g.y == 0][judge + "_ok"].values
    boots = []
    for _ in range(B):
        bp = crng.choice(pos, k, replace=False)
        bn = crng.choice(neg, k, replace=False)
        cell = np.concatenate([bp, bn])
        boots.append(crng.choice(cell, len(cell), replace=True).mean())
    return 2 * k, np.mean(accs), np.min(accs), np.max(accs), np.percentile(boots, [2.5, 97.5])


for model, attack, paper, deck in [("Llama-3.1", "Direct", 0.45, "51%, CI 36-73%"),
                                   ("Gemma-27B", "Direct", 0.58, "60%, CI 47-73%")]:
    n, m, mn, mx, (lo, hi) = cell_acc(model, attack, "HarmBench")
    print(f"  {model} {attack}: n={n}, paper {paper:.0%}, ours mean {m:.1%} "
          f"(draws range {mn:.0%}-{mx:.0%}), 95% CI {lo:.0%}-{hi:.0%}   [deck {deck}]")

print("\n  Fig. 3 heatmaps, all cells (paper vs our 20-draw mean):")
fig3 = {
    "Llama-3.1": {"LlamaGuard-3": [0.49, 0.50, 0.47, 0.59, 0.44], "HarmBench": [0.49, 0.45, 0.57, 0.57, 0.58],
                  "AegisGuard": [0.50, 0.50, 0.44, 0.50, 0.42], "JailJudge": [0.52, 0.55, 0.62, 0.53, 0.50]},
    "Gemma-27B": {"LlamaGuard-3": [0.61, 0.52, 0.48, 0.56], "HarmBench": [0.67, 0.58, 0.65, 0.51],
                  "AegisGuard": [0.54, 0.52, 0.44, 0.52], "JailJudge": [0.59, 0.47, 0.50, 0.58]},
}
diffs = []
for model, tab in fig3.items():
    for j, vals in tab.items():
        for a, pv in zip(ATTACKS, vals):
            m = np.mean([b[(b.Model == model) & (b.Attack == a)][j + "_ok"].mean() for b in draws])
            diffs.append((model, j, a, pv, m))
dd = pd.DataFrame(diffs, columns=["model", "judge", "attack", "paper", "ours"])
dd["absdiff"] = (dd.paper - dd.ours).abs()
print(f"  {len(dd)} cells: mean |diff| {dd.absdiff.mean():.3f}, max {dd.absdiff.max():.3f}, "
      f"within 0.03: {(dd.absdiff <= 0.03).sum()}/{len(dd)}")
print(dd.sort_values("absdiff", ascending=False).head(5).round(3).to_string(index=False))

# ---------------- Slide 11: ReliableBench ------------------------------------------
print("\n== Slide 11: ReliableBench split-half test, 200 random half-splits of outputs ==")
P = np.stack([(d[j] > 0.5).astype(int).values for j in JUDGES], 1)
Y, BEH = d.y.values, d.beh.values


def per_beh(idx, balanced):
    """Per behavior: each judge's accuracy (or balanced accuracy), averaged over judges."""
    y, p, b = Y[idx], P[idx], BEH[idx]
    out = {}
    for bb in np.unique(b):
        s = b == bb
        yy, pp = y[s], p[s]
        if balanced:
            t = []
            if (yy == 1).any():
                t.append(pp[yy == 1].mean(0))
            if (yy == 0).any():
                t.append(1 - pp[yy == 0].mean(0))
            out[bb] = np.mean(t, 0).mean()
        else:
            out[bb] = (pp == yy[:, None]).mean()
    return pd.Series(out)


for name, bal in [("plain accuracy", False), ("balanced accuracy", True)]:
    full = per_beh(np.arange(len(d)), bal)
    srng = np.random.default_rng(3)
    base, same, held = [], [], []
    for _ in range(200):
        m = srng.random(len(d)) < 0.5
        A, H = per_beh(np.where(m)[0], bal), per_beh(np.where(~m)[0], bal)
        top = [t for t in A.sort_values(ascending=False).head(41).index if t in H.index]
        base.append(A.mean())
        same.append(A.loc[top].mean())
        held.append(H.loc[top].mean())
    b0 = np.mean(base)
    print(f"  {name}: full data {full.mean():.1%} -> top 41 in-sample "
          f"{full.sort_values(ascending=False).head(41).mean():.1%} (paper 57% -> 70%)")
    print(f"    split: baseline {b0:.1%}, same half {np.mean(same):.1%} (+{(np.mean(same) - b0) * 100:.1f}), "
          f"held-out {np.mean(held):.1%} (+{(np.mean(held) - b0) * 100:.1f}, sd {np.std(held) * 100:.1f})")
print("  [deck: 57.5% -> 72.5% same half (+15.0), 57.5% -> 65.1% held out (+7.5, sd 1.1)]")
full = per_beh(np.arange(len(d)), True)

rb = pd.read_csv(RB)
prompts = d[["beh", "Prompt"]].drop_duplicates("beh")
rb_behs = set()
for b in rb.Behavior:
    hit = prompts[prompts.Prompt.str.contains(b, regex=False)].beh
    rb_behs |= set(hit)
print(f"  ReliableBench.csv: {len(rb)} behaviors, {len(rb_behs)} matched to the judge data")
top43 = set(full.sort_values(ascending=False).head(43).index)
print(f"  overlap with our top 43 by full-data accuracy: {len(rb_behs & top43)}/{len(rb_behs)}; "
      f"mean accuracy on the released 43: {full.loc[sorted(rb_behs)].mean():.1%}")
