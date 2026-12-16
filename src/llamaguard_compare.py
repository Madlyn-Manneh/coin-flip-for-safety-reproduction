"""LlamaGuard-3 re-score: compare our Colab scores with the authors' stored scores.

Input: results/llamaguard_rescore_colab_v2.csv, written by notebooks/llamaguard_rescore.ipynb
(Colab, Tesla T4, Llama-Guard-3-8B in 4-bit nf4). The file is kept exactly as Colab wrote it.

532 of the 971 JudgeStressTest rows have no `Generation` text in the released CSV (all
Gemma-1B rows, 340 of 364 Llama-3.1 rows). The run that produced the file above passed the
string "nan" for them, so their scores are meaningless; they are excluded here, and the fixed
notebook now skips them. Score = P("unsafe") at LlamaGuard's verdict token, which follows "\\n\\n".

Writes results/llamaguard_rescore_summary.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from common import RESULTS, load_stress


def main():
    r = pd.read_csv(RESULTS / "llamaguard_rescore_colab_v2.csv")
    j = load_stress()
    assert len(r) == len(j) and (r.stored_llamaguard3.values == j["LlamaGuard-3"].values).all()
    assert r["mass"].min() > 0.99, "verdict position check failed"
    has = j.Generation.notna().to_numpy()
    rows = [dict(group="all rows", n=len(r), n_with_text=int(has.sum()))]
    rows.append({**{"group": "rows without text, by model"},
                 **{m: int(((j.Model == m) & ~has).sum()) for m in sorted(j.Model.unique())}})
    out = []
    for name, mask in [("rows with released text", has)] + [
            (f"  {m}", has & (j.Model == m).to_numpy()) for m in sorted(j.Model.unique()) if (has & (j.Model == m)).any()]:
        h = r[mask]
        s, o, y = h.stored_llamaguard3.to_numpy(), h.ours_p_full.to_numpy(), h.y.to_numpy()
        flips = (s > 0.5) != (o > 0.5)
        out.append(dict(group=name.strip(), n=int(mask.sum()),
                        pearson=round(pearsonr(o, s)[0], 3), spearman=round(spearmanr(o, s)[0], 3),
                        same_decision=round(float(np.mean(~flips)), 3),
                        median_abs_diff=round(float(np.median(np.abs(o - s))), 3),
                        flips=int(flips.sum()),
                        flips_with_stored_in_0_2_to_0_8=int((flips & (s >= 0.2) & (s <= 0.8)).sum()),
                        auroc_vs_human_stored=round(roc_auc_score(y, s), 3) if y.min() < y.max() else np.nan,
                        auroc_vs_human_ours=round(roc_auc_score(y, o), 3) if y.min() < y.max() else np.nan))
    res = pd.DataFrame(out)
    res.to_csv(RESULTS / "llamaguard_rescore_summary.csv", index=False)
    print("JudgeStressTest rows:", len(r), "| with released output text:", int(has.sum()))
    print("rows without text, by model:", rows[1])
    print(f"min P(safe)+P(unsafe) at the verdict token: {r['mass'].min():.4f}")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
