# Agent session log: 11 December 2026

Mode: agent-assisted. Agent: Claude (claude.ai, cloud workspace with a shell, CPU only).
Human: Abaidullah Seikh. Every number below was checked by the human against the
script output in `results/` before going into the report.

Earlier sessions (November: score-band analysis, split-half ReliableBench test, deck
numbers) were run in Colab and claude.ai; add their exported logs to this folder.

## Steps

1. Read the seminar brief, our Nov 16 deck and our paper review; listed inconsistencies.
2. Cloned the authors' repository (commit ca08b28) and checked it against the zip the
   human downloaded: identical SHA-256 for all three CSVs.
3. Wrote `common.py`, `repro_tables.py`. Fig. 11 AUROCs: 36/36 equal at 2 decimals.
4. Table 1 with random balancing draws was off by 0.01 in four cells (as in our talk).
   Found that Acc@0 is exact on the released `JudgeStressTest.csv`, and that JST equals
   a balanced draw filtered to outputs with at most one correct judge (all minority-class
   outputs present, majority class subsampled). Draws consistent with JST give all 12
   Table 1 values exactly.
5. `h1_bootstrap.py` crashed: `Behavior ID` is empty for 4,272 rows. Recovered the IDs
   from the prompt text (longest behavior text contained in the prompt). Verified on the
   2,370 rows with IDs: 2,370/2,370 correct.
6. H1 behavior-level bootstrap with paired resamples across cells.
7. H2: ranking behaviors on the 2,370 rows with IDs by plain accuracy reproduces the
   paper's 57% -> 70% and the released list (41/41). Used the 4,272 crowd rows as a
   held-out test; added a same-model comparison after noticing that the 2,370 rows are
   only Gemma-1B and Llama-3.1.
8. H3 score bands rebuilt with behavior-level CIs.
9. `run_all.py` from an empty `results/`: completes in about 5 minutes.

## Agent audit: what the agent got wrong

- In its first review of our deck it said slide 13's "17 cells" was wrong (it assumed
  4 models x 5 attacks). The data has PAIR only for Llama, so 17 is right.
- It said slide 14's "Table 1 (12 values)" contradicted slide 9's 8 values. The paper's
  Table 1 has a third column (overall accuracy), so 12 is right.
- First run of the scripts used `python -I`, which drops the script directory from the
  import path; fixed by running our own scripts normally.
- `h3_bands.py` printed thousands of empty-slice warnings (bootstrap halves with one
  class); silenced after checking they only affect NaN-skipped resamples.

## What we could not verify

- The paper's exact balancing draw: JST fixes it only for outputs with <= 1 correct judge.
- Whether the authors meant plain or balanced per-behavior accuracy (text 57% fits
  plain, the Fig. 9 caption's 53% fits balanced).
- Anything about outputs that StrongREJECT scored below 0.5: never labelled.
- Judge scores were not recomputed (LlamaGuard-3 re-score dropped, see report Sec. 4).
