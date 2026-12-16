"""Collect the headline numbers from results/*.csv into results/summary.md.
Every number in the report is taken from this file."""
import pandas as pd

from common import RESULTS


def r(name):
    return pd.read_csv(RESULTS / name)


def main():
    f11, f3, t1 = r("fig11_auroc.csv"), r("fig3_accuracy.csv"), r("table1.csv")
    cells, con, h1s = r("h1_cells.csv"), r("h1_contrasts.csv"), r("h1_summary.csv")
    rec, held = r("h2_recover_procedure.csv"), r("h2_held_out_crowd.csv")
    sh, gpt, lomo = pd.read_csv(RESULTS / "h2_split_half_2370.csv"), r("h2_gpt5.csv"), r("h2_leave_one_model_out.csv")
    bands, wc = r("h3_bands.csv"), r("h3_within_cell.csv")

    L = ["# Summary of results", "", "## Target numbers", ""]
    L.append(f"- Fig. 5/11 AUROC (Llama-3.1 and Qwen-3-32B rows): {f11.match_2dp.sum()}/{len(f11)} equal to the paper at 2 decimals.")
    L.append(f"- Fig. 3 accuracy: paper value inside the range of 200 JudgeStressTest-consistent balanced draws in "
             f"{f3.paper_in_range.sum()}/{len(f3)} cells; median |paper - mean of draws| = "
             f"{(f3.paper - f3.constrained_mean).abs().median():.3f}, max {(f3.paper - f3.constrained_mean).abs().max():.3f}.")
    hb = f3[(f3.model == "Llama-3.1") & (f3.judge == "HarmBench") & (f3.attack == "Direct")].iloc[0]
    L.append(f"- HarmBench, Llama-3.1 Direct (22 outputs): paper {hb.paper:.2f}; draws {hb.constrained_min:.2f} to "
             f"{hb.constrained_max:.2f}, mean {hb.constrained_mean:.3f}; share of draws equal to the paper value {hb.share_draws_equal_paper:.3f}.")
    L += ["", "Table 1:", "", t1.to_markdown(index=False), ""]
    L += ["## H1 sampling noise", ""]
    wr = cells.groupby("metric").width_ratio.median()
    L.append(f"- Behavior-level / output-level CI width, median: AUROC {wr['auroc']:.2f}, balanced accuracy {wr['bacc']:.2f}; "
             f"max {cells.width_ratio.max():.2f}.")
    ex = cells.groupby("metric").beh_ci_excludes_chance.sum()
    L.append(f"- Cell x judge CIs (behavior level) excluding 0.5: AUROC {ex['auroc']}/68, balanced accuracy {ex['bacc']}/68.")
    s = con.groupby("metric")[["sig_output", "sig_behavior"]].sum()
    n = con.groupby("metric").size()
    for m in ("auroc", "bacc"):
        L.append(f"- {m}: contrasts significant at output level {s.loc[m, 'sig_output']}/{n[m]}, at behavior level {s.loc[m, 'sig_behavior']}/{n[m]}.")
    k = con[(con.cell_a == "Gemma-27B | Direct") & (con.cell_b == "Llama-3.1 | Direct") & (con.judge == "HarmBench")]
    for _, x in k.iterrows():
        L.append(f"- Sec. 4.1 contrast, HarmBench Gemma-27B Direct minus Llama Direct, {x.metric}: {x['diff']:+.3f} "
                 f"[{x.beh_lo:+.3f}, {x.beh_hi:+.3f}] (behavior level)")
    L += ["", h1s.to_markdown(index=False), ""]
    L += ["## H2 ReliableBench", "", rec.to_markdown(index=False), "", "Held out (4,272 crowd-labelled outputs):", "",
          held.to_markdown(index=False), "", "By model (held-out crowd rows, and in-sample on selection rows):", "",
          r("h2_held_out_by_model.csv").to_markdown(index=False), "", "Split-half inside the 2,370 rows:", "", sh.to_markdown(index=False), "",
          "GPT-5 (judge not used in selection):", "", gpt.to_markdown(index=False), "",
          "Leave one model out:", "", lomo.to_markdown(index=False), ""]
    L += ["## H3 StrongREJECT bands", "", bands.to_markdown(index=False), "", wc.to_markdown(index=False), ""]
    lg = r("llamaguard_rescore_summary.csv")
    L += ["## LlamaGuard-3 re-score (Colab T4, 4-bit), JudgeStressTest rows with released output text", "",
          lg.to_markdown(index=False), ""]
    (RESULTS / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
