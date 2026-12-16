# November 2026 session (Colab), before the 16 Nov talk

- `h3_bands.py` + `h3_bands_2026-11-15_1923.log`: first version of the H3 score-band test.
  Clusters by the `Prompt` column (100 unique values = the 100 behaviors). Its within-cell
  check weights cells by size (-0.03); `src/h3_bands.py` weights cells equally (-0.02).
- `verify_slides_9_11.py` + `verify_slides_9_11_results.txt`: numbers behind slides 9-11 of the talk.
  Run: `python verify_slides_9_11.py a_coinflip_judge_data.csv ReliableBench.csv` (CPU, ~5 s).
  The script was recovered from the 15 Nov chat on 16 Dec; re-running it gives output identical to the saved results file. Superseded by
  `results/`: Table 1 there uses unconstrained balancing draws (two Acc@0 values 0.01 off),
  and the ReliableBench split-half pools all 6,642 rows, which does not reproduce the
  paper's 57% -> 70% (see report Sec. 3.3).

Written with Claude (agent-assisted); outputs checked by hand.
