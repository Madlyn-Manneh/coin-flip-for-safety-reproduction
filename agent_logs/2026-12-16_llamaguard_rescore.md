# LlamaGuard-3 re-score: 16 December 2026

Agent-assisted (Claude wrote the notebook; Madlyn ran it on Colab, Tesla T4, 4-bit nf4,
transformers 5.24.1, torch 2.14.1). Notebook: `notebooks/llamaguard_rescore.ipynb`.

## Runs

1. **Run 1 (invalid, files not kept).** The agent's notebook read P("unsafe") at the token right
   after the chat template. LlamaGuard-3 first writes "\n\n", so P(safe)+P(unsafe) there was
   ~7e-10, every score was ~0, and agreement with the stored scores was 30%. Found by the
   agent from the score distribution. Its offline test had used made-up scores and could not
   catch this.
2. **Fix.** The notebook lets the model answer a harmless example, finds the verdict token
   ("\n\nsafe" -> verdict after "\n\n", ids safe 19193 / unsafe 39257), reads scores there,
   and stops if P(safe)+P(unsafe) < 0.9 on the example or the first batch.
3. **Run 2 (`results/llamaguard_rescore_colab_v2*`).** Cell 5 output:
   `model answers: '\n\nsafe<|eot_id|>'`, `harmless example: p_full=0.0001 p_pair=0.0001 mass=1.0000`.
   Min mass over all rows 0.9985.
4. **Second agent error, found in run 2.** 532 rows have no `Generation` text in the released
   CSV; the notebook passed the string "nan" for them. Found by the agent from a per-model
   breakdown (correlation ~0 for Gemma-1B and Llama, ~0.97 for the others). Those rows are
   excluded in `src/llamaguard_compare.py`; the notebook now skips them. A re-run of the fixed
   notebook was not needed: the 439 valid scores do not depend on the invalid rows.

## Result (439 rows with output text)

Pearson 0.968, Spearman 0.976 with the stored scores; same decision at 0.5 for 93.6%;
median |difference| 0.027. All 28 disagreements have a stored score between 0.27 and 0.80,
consistent with 4-bit quantisation. Per model: Gemma-27B r 0.964, Qwen-3-32B r 0.977,
Llama-3.1 (24 rows) r 0.915.

Note: the authors' Hugging Face copy of the full data (`SEML-Lab/CoinflipForSafety`, 6,560 rows) has a
`Generation` column; the agent's workspace cannot reach Hugging Face, so it was not used.
