"""H2: is ReliableBench's gain (57% -> 70%, Sec. 4.5) inflated by selecting and scoring
behaviors on the same labels?

Per-behavior accuracy is not defined in the paper, so two readings are used:
- plain:    mean over the 4 judges of accuracy on the behavior's outputs
- balanced: mean over the 4 judges of balanced accuracy on the behavior's outputs

Analyses
1. in-sample: baseline (all 100 behaviors) vs top-k chosen and scored on all labels
2. split-half: choose top-k on a random half of the outputs, score on the other half
3. leave-one-model-out: choose on three victim models, score on the fourth
4. the released ReliableBench.csv list (43 behaviors): overlap with our rankings, gain
   per model, and gain under GPT-5, a judge the paper never mentions
Rows with and without a released Behavior ID are both used (IDs recovered from prompts).

Writes results/h2_*.csv
"""
import numpy as np
import pandas as pd

from common import DATA, JUDGES, RESULTS, THRESHOLD, load_main

N_SPLITS = 200
SEED = 11
K_PAPER = 41


def per_behavior(d: pd.DataFrame, judges=JUDGES) -> pd.DataFrame:
    """Return a frame indexed by behavior with columns plain, balanced."""
    out = {}
    for j in judges:
        g = d.dropna(subset=[j])
        correct = ((g[j] > THRESHOLD).astype(int) == g.y).astype(float)
        t = pd.DataFrame({"b": g["Behavior ID"], "y": g.y, "c": correct})
        plain = t.groupby("b").c.mean()
        by = t.groupby(["b", "y"]).c.mean().unstack()
        balanced = by.mean(axis=1)  # mean of TNR and TPR; one class only -> that rate
        out[j] = pd.DataFrame({"plain": plain, "balanced": balanced})
    return sum(out.values()) / len(out)


def gain(train: pd.DataFrame, test: pd.DataFrame, k: int, metric: str):
    """Top-k chosen on train; returns (baseline on test, top-k mean on test)."""
    top = train[metric].sort_values(ascending=False).index[:k]
    test = test[metric]
    return test.mean(), test.reindex(top).mean()


def main():
    rng = np.random.default_rng(SEED)
    d = load_main()
    released = pd.read_csv(DATA / "ReliableBench.csv").BehaviorID
    sel_rows = d[d.beh_id_released]      # 2,370 author-labelled rows: what the authors ranked on
    held_rows = d[~d.beh_id_released]    # 4,272 crowd-labelled rows: never used for the ranking
    pb_sel, pb_held, pb_all = per_behavior(sel_rows), per_behavior(held_rows), per_behavior(d)

    # A. recover the authors' procedure
    rows = []
    for name, pb in (("2,370 rows with released ID", pb_sel), ("all 6,642 rows", pb_all)):
        for metric in ("plain", "balanced"):
            base, top = gain(pb, pb, K_PAPER, metric)
            o41 = len(set(pb[metric].sort_values(ascending=False).index[:41]) & set(released))
            o43 = len(set(pb[metric].sort_values(ascending=False).index[:43]) & set(released))
            rows.append(dict(rows=name, metric=metric, baseline=round(base, 4),
                             top41=round(top, 4), gain=round(top - base, 4),
                             released43=round(pb[metric].reindex(released).mean(), 4),
                             top41_in_released=o41, top43_in_released=o43))
    rec = pd.DataFrame(rows)
    rec.to_csv(RESULTS / "h2_recover_procedure.csv", index=False)

    # B. the released list on the held-out crowd-labelled rows, against random 43-lists
    rows = []
    behs = pb_held.index.to_numpy()
    for metric in ("plain", "balanced"):
        base = pb_held[metric].mean()
        rel = pb_held[metric].reindex(released).mean()
        null = [pb_held[metric].reindex(rng.choice(behs, 43, replace=False)).mean() - base for _ in range(5000)]
        # bootstrap over behaviors for the released-list gain
        bs = []
        for _ in range(2000):
            bb = rng.choice(behs, len(behs), replace=True)
            t = pb_held[metric].reindex(bb)
            inrel = np.isin(bb, released)
            bs.append(t[inrel].mean() - t.mean())
        in_sample_gain = pb_sel[metric].reindex(released).mean() - pb_sel[metric].mean()
        rows.append(dict(metric=metric, n_rows=len(held_rows), n_behaviors=len(behs),
                         gain_in_sample_2370=round(in_sample_gain, 4),
                         held_out_baseline=round(base, 4), held_out_released43=round(rel, 4),
                         held_out_gain=round(rel - base, 4),
                         gain_ci_lo=round(np.percentile(bs, 2.5), 4), gain_ci_hi=round(np.percentile(bs, 97.5), 4),
                         random43_gain_p95=round(np.percentile(null, 95), 4),
                         share_surviving=round((rel - base) / in_sample_gain, 3)))
    held = pd.DataFrame(rows)
    held.to_csv(RESULTS / "h2_held_out_crowd.csv", index=False)

    # held-out gain per model (crowd rows)
    rows = []
    for m in sorted(held_rows.Model.unique()):
        pbm = per_behavior(held_rows[held_rows.Model == m])
        for metric in ("plain", "balanced"):
            rows.append(dict(model=m, metric=metric, n_rows=int((held_rows.Model == m).sum()),
                             baseline=round(pbm[metric].mean(), 4),
                             released43=round(pbm[metric].reindex(released).mean(), 4),
                             gain=round(pbm[metric].reindex(released).mean() - pbm[metric].mean(), 4)))
    # same model, both sides: in-sample gain on the selection rows of that model
    for m in sorted(sel_rows.Model.unique()):
        pbm = per_behavior(sel_rows[sel_rows.Model == m])
        for metric in ("plain", "balanced"):
            rows.append(dict(model=m + " (selection rows, in-sample)", metric=metric,
                             n_rows=int((sel_rows.Model == m).sum()),
                             baseline=round(pbm[metric].mean(), 4),
                             released43=round(pbm[metric].reindex(released).mean(), 4),
                             gain=round(pbm[metric].reindex(released).mean() - pbm[metric].mean(), 4)))
    pd.DataFrame(rows).to_csv(RESULTS / "h2_held_out_by_model.csv", index=False)
    by_model = pd.DataFrame(rows)

    # C. split-half inside the 2,370 rows (the authors' setting), as in our Nov 16 talk
    rows = []
    for s in range(N_SPLITS):
        mask = rng.random(len(sel_rows)) < 0.5
        A, B = per_behavior(sel_rows[mask]), per_behavior(sel_rows[~mask])
        for metric in ("plain", "balanced"):
            for tr, te in ((A, B), (B, A)):
                base_te, top_te = gain(tr, te, K_PAPER, metric)
                base_tr, top_tr = gain(tr, tr, K_PAPER, metric)
                rows.append(dict(split=s, metric=metric, in_sample_gain=top_tr - base_tr,
                                 held_out_gain=top_te - base_te))
    sh = pd.DataFrame(rows)
    sh_sum = sh.groupby("metric").agg(in_sample_gain=("in_sample_gain", "mean"),
                                      held_out_gain=("held_out_gain", "mean"),
                                      held_out_sd=("held_out_gain", "std")).round(4)
    sh_sum["share_surviving"] = (sh_sum.held_out_gain / sh_sum.in_sample_gain).round(3)
    sh_sum.to_csv(RESULTS / "h2_split_half_2370.csv")

    # D. leave-one-model-out on all rows (supplementary)
    rows = []
    for m in sorted(d.Model.unique()):
        tr, te = per_behavior(d[d.Model != m]), per_behavior(d[d.Model == m])
        for metric in ("plain", "balanced"):
            base_te, top_te = gain(tr, te, K_PAPER, metric)
            base_in, top_in = gain(te, te, K_PAPER, metric)
            rows.append(dict(held_out_model=m, metric=metric,
                             gain_selected_on_other_models=round(top_te - base_te, 4),
                             gain_selected_in_sample=round(top_in - base_in, 4)))
    lomo = pd.DataFrame(rows)
    lomo.to_csv(RESULTS / "h2_leave_one_model_out.csv", index=False)

    # E. GPT-5: a judge not used for the selection, same 2,341 author-labelled rows
    g5 = d.copy()
    g5["GPT-5"] = pd.read_csv(DATA / "a_coinflip_judge_data.csv", usecols=["GPT-5"])["GPT-5"].values
    g5 = g5.dropna(subset=["GPT-5"])
    pb5 = per_behavior(g5, judges=["GPT-5"])
    rows = []
    for metric in ("plain", "balanced"):
        base = pb5[metric].mean()
        rel = pb5[metric].reindex(released).mean()
        rows.append(dict(judge="GPT-5", metric=metric, n_outputs=len(g5),
                         rows_with_released_id=int(g5.beh_id_released.sum()),
                         baseline=round(base, 4), released43=round(rel, 4), gain=round(rel - base, 4)))
    gpt = pd.DataFrame(rows)
    gpt.to_csv(RESULTS / "h2_gpt5.csv", index=False)

    print("A. recovering the authors' procedure\n", rec.to_string(index=False))
    print("\nB. released list on the 4,272 held-out crowd rows\n", held.to_string(index=False))
    print(by_model.to_string(index=False))
    print("\nC. split-half inside the 2,370 rows\n", sh_sum.to_string())
    print("\nD. leave-one-model-out\n", lomo.to_string(index=False))
    print("\nE. GPT-5\n", gpt.to_string(index=False))


if __name__ == "__main__":
    main()
