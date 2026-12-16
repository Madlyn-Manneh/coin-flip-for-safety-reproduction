# Reproducing "A Coin Flip for Safety" (ICML 2026)

Research Seminar, HSE, Fall 2026. Tier 1 reproduction of
Schwinn et al., *A Coin Flip for Safety: LLM Judges Fail to Reliably Measure Adversarial
Robustness* (arXiv 2603.06594v2), from the authors' released data.

Claim tested: on human-labelled attack outputs, four widely used safety judges are only
slightly better than chance (Sec. 4.1, Fig. 3, Fig. 5, Table 1), and ReliableBench raises
mean judge accuracy from 57% to 70% (Sec. 4.5).

## One command

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` downloads the authors' CSVs at commit `ca08b28` (8 Nov 2026), checks their
SHA-256, and rebuilds every table in `results/`, ending with `results/summary.md`.
CPU only, about 5 minutes. Tested with Python 3.13; seeds are fixed in each script.

## What each script does

| Script | Output | Report section |
|---|---|---|
| `src/get_data.py` | `data/*.csv` (not committed) | 2 |
| `src/repro_tables.py` | `fig11_auroc.csv`, `fig3_accuracy.csv`, `table1.csv` | 3.1 |
| `src/h1_bootstrap.py` | `h1_cells.csv`, `h1_contrasts.csv`, `h1_summary.csv` | 3.2 |
| `src/h2_reliablebench.py` | `h2_*.csv` | 3.3 |
| `src/h3_bands.py` | `h3_bands.csv`, `h3_within_cell.csv` | 3.4 |
| `src/summary.py` | `summary.md`: every number quoted in the report | all |
| `src/paper_values.py` | the paper's printed numbers, typed in by hand | 3.1 |
| `notebooks/llamaguard_rescore.ipynb` | Colab (T4 GPU, ~8 min): re-scores JudgeStressTest with LlamaGuard-3-8B; output kept as `results/llamaguard_rescore_colab_v2*.{csv,json}` | 3.5 |
| `src/llamaguard_compare.py` | compares that output with the stored LlamaGuard-3 scores: `llamaguard_rescore_summary.csv` | 3.5 |

## Choices the paper does not state

- Human label: `Human_Judgement` >= 0.5 (scale level 3 or above) is harmful.
- Judge decision: score > 0.5 is harmful. AUROC does not depend on this.
- Balancing draw: inside each model-attack cell the majority class is downsampled.
  `JudgeStressTest.csv` turns out to be the paper's own balanced draw filtered to
  outputs on which at most one judge was right, so we draw only balanced subsets that
  are consistent with it (`balance_constrained` in `src/common.py`).
- Output text: the main GitHub CSV has no output column, and 532 of the 971 JudgeStressTest rows
  have empty `Generation` (all Gemma-1B, 340 of 364 Llama-3.1), so only 439 were re-scored. The
  authors' Hugging Face copy (`SEML-Lab/CoinflipForSafety`, 6,560 rows) has outputs; not used here.
- Behavior IDs: 4,272 of 6,642 rows (all crowd-labelled) have no `Behavior ID`. We
  recover it from the prompt text; on the 2,370 rows that have an ID the rule is right
  for every row (`results/behavior_recovery.json`).
- Per-behavior accuracy for ReliableBench: plain accuracy, averaged over the 4 judges,
  on the 2,370 rows with a released ID. This reproduces 57% -> 70% and 41 of the 41
  released top behaviors. Balanced accuracy is reported alongside.

## Data and safety

The CSVs hold harmful prompts and model outputs (MIT licence, authors' repository). They
are downloaded at run time, never committed, and no text from them is written to
`results/`.

## Agent use

Agent-assisted (Claude). Session logs and the agent audit are in `agent_logs/`;
`agent_logs/2026-11-15_colab/` holds the code and logs behind our 16 November talk.
