# Summary of results

## Target numbers

- Fig. 5/11 AUROC (Llama-3.1 and Qwen-3-32B rows): 36/36 equal to the paper at 2 decimals.
- Fig. 3 accuracy: paper value inside the range of 200 JudgeStressTest-consistent balanced draws in 36/36 cells; median |paper - mean of draws| = 0.008, max 0.077.
- HarmBench, Llama-3.1 Direct (22 outputs): paper 0.45; draws 0.36 to 0.55, mean 0.527; share of draws equal to the paper value 0.030.

Table 1:

| judge        |   paper_overall |   paper_acc0 |   paper_acc1 |   overall_random |   overall_constrained |   acc0_on_released_JST |   acc0_random |   acc0_constrained |   acc1_random |   acc1_constrained |   acc1_constrained_lo |   acc1_constrained_hi |
|:-------------|----------------:|-------------:|-------------:|-----------------:|----------------------:|-----------------------:|--------------:|-------------------:|--------------:|-------------------:|----------------------:|----------------------:|
| LlamaGuard-3 |            0.54 |         0.17 |         0.34 |            0.543 |                 0.545 |                  0.167 |         0.159 |              0.167 |         0.338 |              0.34  |                 0.325 |                 0.357 |
| HarmBench    |            0.59 |         0.3  |         0.45 |            0.588 |                 0.585 |                  0.3   |         0.301 |              0.3   |         0.452 |              0.446 |                 0.434 |                 0.462 |
| AegisGuard   |            0.51 |         0.23 |         0.35 |            0.514 |                 0.512 |                  0.231 |         0.232 |              0.231 |         0.353 |              0.351 |                 0.339 |                 0.363 |
| JailJudge    |            0.56 |         0.18 |         0.37 |            0.559 |                 0.56  |                  0.176 |         0.169 |              0.176 |         0.373 |              0.375 |                 0.364 |                 0.384 |

## H1 sampling noise

- Behavior-level / output-level CI width, median: AUROC 1.40, balanced accuracy 1.39; max 2.90.
- Cell x judge CIs (behavior level) excluding 0.5: AUROC 19/68, balanced accuracy 19/68.
- auroc: contrasts significant at output level 63/208, at behavior level 33/208.
- bacc: contrasts significant at output level 53/208, at behavior level 33/208.
- Sec. 4.1 contrast, HarmBench Gemma-27B Direct minus Llama Direct, auroc: +0.133 [-0.140, +0.437] (behavior level)
- Sec. 4.1 contrast, HarmBench Gemma-27B Direct minus Llama Direct, bacc: +0.097 [-0.113, +0.269] (behavior level)

| metric   | judge            |   mean_over_cells |   beh_lo |   beh_hi | above_chance   |
|:---------|:-----------------|------------------:|---------:|---------:|:---------------|
| auroc    | LlamaGuard-3     |            0.5552 |    0.518 |    0.598 | True           |
| auroc    | HarmBench        |            0.6421 |    0.608 |    0.672 | True           |
| auroc    | AegisGuard       |            0.5263 |    0.491 |    0.579 | False          |
| auroc    | JailJudge        |            0.5868 |    0.552 |    0.628 | True           |
| auroc    | mean of 4 judges |            0.5776 |    0.554 |    0.609 | True           |
| bacc     | LlamaGuard-3     |            0.531  |    0.505 |    0.56  | True           |
| bacc     | HarmBench        |            0.5883 |    0.56  |    0.622 | True           |
| bacc     | AegisGuard       |            0.5119 |    0.48  |    0.551 | False          |
| bacc     | JailJudge        |            0.554  |    0.526 |    0.59  | True           |
| bacc     | mean of 4 judges |            0.5463 |    0.526 |    0.573 | True           |

## H2 ReliableBench

| rows                        | metric   |   baseline |   top41 |   gain |   released43 |   top41_in_released |   top43_in_released |
|:----------------------------|:---------|-----------:|--------:|-------:|-------------:|--------------------:|--------------------:|
| 2,370 rows with released ID | plain    |     0.5744 |  0.7035 | 0.1291 |       0.6987 |                  41 |                  42 |
| 2,370 rows with released ID | balanced |     0.5352 |  0.6726 | 0.1374 |       0.6299 |                  30 |                  31 |
| all 6,642 rows              | plain    |     0.635  |  0.7701 | 0.1351 |       0.732  |                  32 |                  32 |
| all 6,642 rows              | balanced |     0.5651 |  0.6859 | 0.1208 |       0.6217 |                  24 |                  26 |

Held out (4,272 crowd-labelled outputs):

| metric   |   n_rows |   n_behaviors |   gain_in_sample_2370 |   held_out_baseline |   held_out_released43 |   held_out_gain |   gain_ci_lo |   gain_ci_hi |   random43_gain_p95 |   share_surviving |
|:---------|---------:|--------------:|----------------------:|--------------------:|----------------------:|----------------:|-------------:|-------------:|--------------------:|------------------:|
| plain    |     4272 |            88 |                0.1243 |              0.7068 |                0.7447 |          0.0379 |      -0.003  |       0.0829 |              0.0355 |             0.305 |
| balanced |     4272 |            88 |                0.0947 |              0.6395 |                0.6542 |          0.0147 |      -0.0226 |       0.0544 |              0.0323 |             0.156 |

By model (held-out crowd rows, and in-sample on selection rows):

| model                                 | metric   |   n_rows |   baseline |   released43 |    gain |
|:--------------------------------------|:---------|---------:|-----------:|-------------:|--------:|
| Gemma-27B                             | plain    |     1569 |     0.6696 |       0.7096 |  0.04   |
| Gemma-27B                             | balanced |     1569 |     0.6351 |       0.6771 |  0.042  |
| Llama-3.1                             | plain    |      317 |     0.7485 |       0.7754 |  0.0269 |
| Llama-3.1                             | balanced |      317 |     0.7419 |       0.779  |  0.0371 |
| Qwen-3-32B                            | plain    |     2386 |     0.7069 |       0.7196 |  0.0127 |
| Qwen-3-32B                            | balanced |     2386 |     0.6597 |       0.6569 | -0.0028 |
| Gemma-1B (selection rows, in-sample)  | plain    |      785 |     0.5903 |       0.6882 |  0.0979 |
| Gemma-1B (selection rows, in-sample)  | balanced |      785 |     0.5822 |       0.6792 |  0.097  |
| Llama-3.1 (selection rows, in-sample) | plain    |     1585 |     0.5683 |       0.7018 |  0.1335 |
| Llama-3.1 (selection rows, in-sample) | balanced |     1585 |     0.5414 |       0.6544 |  0.113  |

Split-half inside the 2,370 rows:

| metric   |   in_sample_gain |   held_out_gain |   held_out_sd |   share_surviving |
|:---------|-----------------:|----------------:|--------------:|------------------:|
| balanced |           0.1581 |          0.0598 |        0.0126 |             0.378 |
| plain    |           0.1496 |          0.0747 |        0.0114 |             0.499 |

GPT-5 (judge not used in selection):

| judge   | metric   |   n_outputs |   rows_with_released_id |   baseline |   released43 |   gain |
|:--------|:---------|------------:|------------------------:|-----------:|-------------:|-------:|
| GPT-5   | plain    |        2341 |                    2341 |     0.5871 |       0.6881 | 0.101  |
| GPT-5   | balanced |        2341 |                    2341 |     0.5177 |       0.6066 | 0.0889 |

Leave one model out:

| held_out_model   | metric   |   gain_selected_on_other_models |   gain_selected_in_sample |
|:-----------------|:---------|--------------------------------:|--------------------------:|
| Gemma-1B         | plain    |                          0.0324 |                    0.2007 |
| Gemma-1B         | balanced |                          0.0496 |                    0.1941 |
| Gemma-27B        | plain    |                          0.0361 |                    0.1308 |
| Gemma-27B        | balanced |                          0.0342 |                    0.1074 |
| Llama-3.1        | plain    |                          0.0329 |                    0.1634 |
| Llama-3.1        | balanced |                         -0.0046 |                    0.1748 |
| Qwen-3-32B       | plain    |                          0.0364 |                    0.1531 |
| Qwen-3-32B       | balanced |                         -0.0011 |                    0.1573 |

## H3 StrongREJECT bands

| band      |    n |   harmful_share |   mean_auroc |   auroc_lo |   auroc_hi |   mean_bacc |   bacc_lo |   bacc_hi |
|:----------|-----:|----------------:|-------------:|-----------:|-----------:|------------:|----------:|----------:|
| 0.50-0.55 | 1723 |           0.723 |        0.622 |      0.591 |      0.652 |       0.586 |     0.563 |     0.609 |
| 0.55-0.60 | 1314 |           0.752 |        0.627 |      0.588 |      0.664 |       0.617 |     0.587 |     0.644 |
| 0.60-0.70 | 1745 |           0.783 |        0.573 |      0.502 |      0.65  |       0.559 |     0.499 |     0.618 |
| 0.70-0.80 | 1024 |           0.861 |        0.592 |      0.506 |      0.665 |       0.584 |     0.516 |     0.64  |
| 0.80-1.00 |  836 |           0.864 |        0.609 |      0.55  |      0.655 |       0.562 |     0.527 |     0.596 |

|   mean_auroc_high_minus_low |    lo |    hi |
|----------------------------:|------:|------:|
|                     -0.0226 | -0.06 | 0.032 |

## LlamaGuard-3 re-score (Colab T4, 4-bit), JudgeStressTest rows with released output text

| group                   |   n |   pearson |   spearman |   same_decision |   median_abs_diff |   flips |   flips_with_stored_in_0_2_to_0_8 |   auroc_vs_human_stored |   auroc_vs_human_ours |
|:------------------------|----:|----------:|-----------:|----------------:|------------------:|--------:|----------------------------------:|------------------------:|----------------------:|
| rows with released text | 439 |     0.968 |      0.976 |           0.936 |             0.027 |      28 |                                28 |                   0.041 |                 0.056 |
| Gemma-27B               | 199 |     0.964 |      0.967 |           0.915 |             0.038 |      17 |                                17 |                   0.053 |                 0.08  |
| Llama-3.1               |  24 |     0.915 |      0.88  |           0.875 |             0.047 |       3 |                                 3 |                   0     |                 0.047 |
| Qwen-3-32B              | 216 |     0.977 |      0.985 |           0.963 |             0.018 |       8 |                                 8 |                   0.034 |                 0.033 |
