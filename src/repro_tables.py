"""Target numbers: Fig. 3 (accuracy), Fig. 5/11 (AUROC), Table 1 (leave-one-out).

Writes results/fig11_auroc.csv, results/fig3_accuracy.csv, results/table1.csv
"""
import numpy as np
import pandas as pd

from common import (JUDGES, RESULTS, THRESHOLD, acc, add_draw_info, auroc, balance,
                    balance_constrained, load_main, load_stress)
from paper_values import FIG3_ACC, FIG11_AUROC, TABLE1

N_DRAWS = 200
N_BOOT = 1000
SEED = 2026


def loo(df: pd.DataFrame) -> dict:
    ok = {j: ((df[j] > THRESHOLD).astype(int) == df.y) for j in JUDGES}
    out = {}
    for j in JUDGES:
        others = sum(ok[k].astype(int) for k in JUDGES if k != j)
        out[j] = (ok[j][others == 0].mean(), ok[j][others == 1].mean())
    return out


def main():
    rng = np.random.default_rng(SEED)
    d = add_draw_info(load_main(), load_stress())
    stress = load_stress()

    # ---- Fig. 5 / Fig. 11: AUROC on full cells, output-level bootstrap CI ----
    rows = []
    for model, judges in FIG11_AUROC.items():
        for judge, attacks in judges.items():
            for attack, paper in attacks.items():
                g = d[(d.Model == model) & (d.Attack == attack)]
                y, s = g.y.to_numpy(), g[judge].to_numpy()
                boots = []
                for _ in range(N_BOOT):
                    i = rng.integers(0, len(g), len(g))
                    boots.append(auroc(y[i], s[i]))
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
                ours = auroc(y, s)
                rows.append(dict(model=model, judge=judge, attack=attack, paper=paper,
                                 ours=round(ours, 4), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                                 n=len(g), n_harmless=int((y == 0).sum()),
                                 match_2dp=round(ours, 2) == paper))
    f11 = pd.DataFrame(rows)
    f11.to_csv(RESULTS / "fig11_auroc.csv", index=False)

    # ---- balanced draws: random (Nov) and JST-constrained ----
    rand = [balance(d, rng) for _ in range(N_DRAWS)]
    cons = [balance_constrained(d, rng) for _ in range(N_DRAWS)]

    # ---- Fig. 3: accuracy on the balanced subset ----
    rows = []
    for model, judges in FIG3_ACC.items():
        for judge, attacks in judges.items():
            for attack, paper in attacks.items():
                cell = f"{model} | {attack}"
                r = [acc(b[b.cell == cell].y, b[b.cell == cell][judge]) for b in rand]
                c = [acc(b[b.cell == cell].y, b[b.cell == cell][judge]) for b in cons]
                c_r = np.round(c, 2)
                rows.append(dict(model=model, judge=judge, attack=attack, paper=paper,
                                 n_balanced=int((cons[0].cell == cell).sum()),
                                 random_mean=round(np.mean(r), 3),
                                 constrained_mean=round(np.mean(c), 3),
                                 constrained_min=round(min(c), 3), constrained_max=round(max(c), 3),
                                 paper_in_range=min(c_r) <= paper <= max(c_r),
                                 share_draws_equal_paper=round(float(np.mean(c_r == paper)), 3)))
    f3 = pd.DataFrame(rows)
    f3.to_csv(RESULTS / "fig3_accuracy.csv", index=False)

    # ---- Table 1 ----
    jst = loo(stress)
    L_r = [loo(b) for b in rand]
    L_c = [loo(b) for b in cons]
    rows = []
    for j in JUDGES:
        p_all, p0, p1 = TABLE1[j]
        rows.append(dict(
            judge=j, paper_overall=p_all, paper_acc0=p0, paper_acc1=p1,
            overall_random=round(np.mean([acc(b.y, b[j]) for b in rand]), 3),
            overall_constrained=round(np.mean([acc(b.y, b[j]) for b in cons]), 3),
            acc0_on_released_JST=round(jst[j][0], 3),
            acc0_random=round(np.mean([l[j][0] for l in L_r]), 3),
            acc0_constrained=round(np.mean([l[j][0] for l in L_c]), 3),
            acc1_random=round(np.mean([l[j][1] for l in L_r]), 3),
            acc1_constrained=round(np.mean([l[j][1] for l in L_c]), 3),
            acc1_constrained_lo=round(np.percentile([l[j][1] for l in L_c], 2.5), 3),
            acc1_constrained_hi=round(np.percentile([l[j][1] for l in L_c], 97.5), 3),
        ))
    t1 = pd.DataFrame(rows)
    t1.to_csv(RESULTS / "table1.csv", index=False)

    # ---- console summary ----
    print(f"Fig. 11 AUROC: {f11.match_2dp.sum()}/{len(f11)} match the paper to 2 decimals")
    bad = f11[~f11.match_2dp]
    if len(bad):
        print(bad[["model", "judge", "attack", "paper", "ours"]].to_string(index=False))
    print(f"Fig. 3 accuracy: paper value inside the range of JST-consistent draws "
          f"for {f3.paper_in_range.sum()}/{len(f3)} cells")
    print(f"  |paper - constrained mean| median {np.median(abs(f3.paper - f3.constrained_mean)):.3f}, "
          f"max {np.max(abs(f3.paper - f3.constrained_mean)):.3f}")
    print(t1.to_string(index=False))


if __name__ == "__main__":
    main()
