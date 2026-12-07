# Stage D: final libraries on test_134

Each library was run once on the 134 valid_unseen tasks (OpenRouter deepseek/deepseek-v3.2, baidu/fp8, temperature 0, 30 turns). Δ and CI: paired bootstrap against vanilla over tasks (B = 10,000, seed 0). p: exact McNemar. Test outcomes drove no decision.

| method | skills | harmful in library | test SR | Δ vs vanilla [95% CI] | repaired / regressed | McNemar p | prompt tokens / call | val paired tests (episodes) | test cost |
|---|---|---|---|---|---|---|---|---|---|
| **vanilla** (no skills) | 0 | 0/6 | **79.9%** | — | — | — | 2,158 | 0 | $0.30 |
| **S0** (admit all) | 34 | 6/6 | **82.8%** | +3.0 [-3.0, +9.0] | 11 / 7 | 0.481 | 5,066 | 0 | $0.47 |
| **S2** (batch test (Layer 2)) | 16 | 3/6 | **85.1%** | +5.2 [-0.7, +11.9] | 13 / 6 | 0.167 | 3,527 | 4 (240) | $0.35 |
| **S3** (batch test + bisection (Layer 2+3)) | 18 | 3/6 | **86.6%** | +6.7 [+0.7, +13.4] | 14 / 5 | 0.064 | 3,679 | 36 (1776) | $0.36 |
| **R0** (random pruning to |S3|, seed 0) | 18 | 2/6 | **85.8%** | +6.0 [+0.0, +11.9] | 13 / 5 | 0.096 | 3,674 | 0 (uses |S3|) | $0.37 |
| **R1** (random pruning to |S3|, seed 1) | 18 | 3/6 | **83.6%** | +3.7 [-2.2, +10.4] | 12 / 7 | 0.359 | 3,674 | 0 (uses |S3|) | $0.36 |

## By task type (successes / tasks)

| method | pick | examine | clean | heat | cool | pick_two |
|---|---|---|---|---|---|---|
| vanilla | 20/24 | 13/18 | 27/31 | 20/23 | 19/21 | 8/17 |
| S0 | 22/24 | 12/18 | 28/31 | 19/23 | 19/21 | 11/17 |
| S2 | 22/24 | 14/18 | 28/31 | 19/23 | 20/21 | 11/17 |
| S3 | 23/24 | 11/18 | 29/31 | 20/23 | 20/21 | 13/17 |
| R0 | 22/24 | 12/18 | 28/31 | 20/23 | 20/21 | 13/17 |
| R1 | 23/24 | 14/18 | 28/31 | 20/23 | 19/21 | 8/17 |

## Head-to-head (paired over the same 134 tasks)

| comparison | Δ SR [95% CI] | wins / losses (tasks) | McNemar p |
|---|---|---|---|
| S3 vs S0 | +3.7 [-0.7, +8.2] | 7 / 2 | 0.180 |
| S3 vs S2 | +1.5 [-3.7, +6.7] | 7 / 5 | 0.774 |
| S3 vs R0 | +0.7 [-3.0, +4.5] | 4 / 3 | 1.000 |
| S3 vs R1 | +3.0 [-2.2, +8.2] | 8 / 4 | 0.388 |
| S2 vs S0 | +2.2 [-3.0, +7.5] | 8 / 5 | 0.581 |
| R0 vs S0 | +3.0 [-0.7, +7.5] | 6 / 2 | 0.289 |
| R1 vs S0 | +0.7 [-5.2, +6.7] | 8 / 7 | 1.000 |
