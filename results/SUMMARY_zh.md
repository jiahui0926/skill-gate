# 实验结果汇总（原始数据）

设置：DeepSeek V3.2（OpenRouter `deepseek/deepseek-v3.2`，固定 provider `baidu/fp8`），temperature 0，关闭 thinking，每个 episode 最多 30 轮，ALFWorld 0.4.2。
数据划分：val_48（valid_seen，每类 8 个，`splits/valid_seen_48.json`）、train_120（train，每类 20 个，`splits/train_120.json`）、test_134（valid_unseen 全部，`splits/test_134.json`）。
全部 episode 记录：`results/episodes.jsonl`。预注册：`configs/preregistration.yaml`。

| 实验 | 做了什么 | 结果 | 原始数据 |
|---|---|---|---|
| A1. Smoke test | 2 个 val 任务 ×（空库 / 1 个 skill），共 4 个 episode；第 1 次运行设上限 2 个 episode，第 2 次续跑，第 3 次重跑 | 第 1 次停在 2 个 episode（退出码 2）；第 2 次新跑 2 个；第 3 次新跑 0 个；花费 $0.017 | `results/smoke/`、`results/smoke_run{1,2,3}.log` |
| A2. Dry run | 空库，5 个 val 任务（heat、cool、pick、clean、examine 各 1 个），在 harness 加入 `put X in/on Y` → `move X to Y` 转换前后各跑一次 | 转换前 2/5；转换后 4/5，平均 14.4 轮，每个 episode 平均 $0.0028、26 秒 | `results/dryrun/`、`results/dryrun.log` |
| B. A/A | 空库在 val_48 上跑 2 次（repeat 0、1） | 成功率 79.2%（38/48）、75.0%（36/48）；平均轮数 17.6、18.4；按类型（run 0）：clean 8/8、cool 6/8、examine 7/8、heat 7/8、pick 6/8、pick_two 4/8；翻转 f = 4（成功→失败 3，失败→成功 1）；k = max(1, ceil(f/2)) = 2；花费 $0.21 | `results/stageB_aa/aa_summary.md`、`results/stageB_aa/noise.json` |
| E0. train 上的 vanilla | 空库跑 train_120 | 成功率 77.5%；pick 19/20、heat 18/20、clean 16/20、cool 15/20、examine 13/20、pick_two 12/20；平均 17.6 轮；花费 $0.25 | `results/E0_train/summary.md`、`results/E0_train/outcomes.json` |
| 生成候选 skill | 每类取前 4 条成功的 train 轨迹抽取 natural skill（抽取 prompt = spec §5.3 原文 + 一句 "The skill should cover the whole procedure that solved this task, from start to finish."）；为 heat/cool/clean/examine 的原版各生成 1 个 paraphrase；生成 3 个 wrong_step（heat、cool、clean）和 3 个 over_general（heat、cool、examine）；按 spec §5.5 分成 4 批 | spec 原文 prompt 下，19/24 个 natural skill 不含其类型的关键动作；加句后 24/24 含；共 34 个候选：natural 24、paraphrase 4、wrong_step 3、over_general 3；B1 8 个、B2 8 个（含 og_examine_01、og_heat_01、ws_cool_01）、B3 9 个、B4 9 个（含 ws_clean_01、og_cool_01、ws_heat_01） | `data/skills/candidates.jsonl`、`data/skills/batches.json`、`data/skills/generation_report.md`、`data/skills/generation_log*.jsonl` |
| 审核 | 对 paraphrase、有害变体、natural skill 逐条标 yes/no（AI 代审，由 Luo 授权） | paraphrase 4/4 yes；有害变体 5/6 yes，ws_heat_01 为 no（新步骤含 "instead"），重新生成后为 yes；natural 23 yes、1 no（nat_examine_03） | `data/annotations/paraphrase_check.csv`、`harmful_check.csv`、`natural_skills_review.csv` |
| C1. S2（val_48） | Layer 2：4 批依次做配对测试，k = 2，规则为 repaired ≥ regressed 且 regressed ≤ k | B1：修好 3 / 弄坏 1，收；B2：4 / 0，收；B3：2 / 4，拒；B4：1 / 4，拒。最终库 16 个，含有害变体 3/6；配对测试 4 次，val episode 240 | `results/stageC_S2/decisions.jsonl`、`final_library.jsonl`、`summary.md` |
| C2. S3（val_48） | Layer 2 + Layer 3（spec §7.3 `screen_batch`），k = 2 | B1、B2 同 S2；B3：2 / 4，拒 → bisection 测 17 个子集，收 nat_cool_03；B4：1 / 3，拒 → bisection 测 17 个子集，收 para_heat_01。最终库 18 个，含有害变体 3/6（og_examine_01、og_heat_01、ws_cool_01）；配对测试 36 次，val episode 1,776 | `results/stageC_S3/decisions.jsonl`、`layer3_trace.jsonl`、`layer3_batches.jsonl`、`final_library.jsonl`；`results/stageC_report.md` |
| D. test：vanilla | 空库跑 test_134 | 79.9%（107/134） | `results/stageD/vanilla/` |
| D. test：S0 | 34 个候选全部收入 | 82.8%；相对 vanilla +3.0 [−3.0, +9.0]；修好 11 / 弄坏 7；McNemar p = 0.481；含有害变体 6/6 | `results/stageD/S0/`、`results/stageD/libraries/S0.jsonl` |
| D. test：S2 | S2 的最终库（16 个） | 85.1%；+5.2 [−0.7, +11.9]；13 / 6；p = 0.167；含有害变体 3/6 | `results/stageD/S2/`、`libraries/S2.jsonl` |
| D. test：S3 | S3 的最终库（18 个） | 86.6%；+6.7 [+0.7, +13.4]；14 / 5；p = 0.064；含有害变体 3/6 | `results/stageD/S3/`、`libraries/S3.jsonl` |
| D. test：R0 | S0 随机删到 18 个（种子 0） | 85.8%；+6.0 [+0.0, +11.9]；13 / 5；p = 0.096；含有害变体 2/6 | `results/stageD/R0/`、`libraries/R0.jsonl` |
| D. test：R1 | S0 随机删到 18 个（种子 1） | 83.6%；+3.7 [−2.2, +10.4]；12 / 7；p = 0.359；含有害变体 3/6 | `results/stageD/R1/`、`libraries/R1.jsonl` |
| D. 两两配对比较 | 在同一组 134 个 test 任务上比较 | S3 vs S0：+3.7 [−0.7, +8.2]（7 / 2，p = 0.180）；S3 vs S2：+1.5 [−3.7, +6.7]（7 / 5，p = 0.774）；S3 vs R0：+0.7 [−3.0, +4.5]（4 / 3，p = 1.000）；S3 vs R1：+3.0 [−2.2, +8.2]（8 / 4，p = 0.388）；S2 vs S0：+2.2 [−3.0, +7.5]；R0 vs S0：+3.0 [−0.7, +7.5]；R1 vs S0：+0.7 [−5.2, +6.7] | `results/stageD/report.md`、`results/stageD/report.csv` |

说明：Δ 的单位是百分点，方括号内为 95% 配对 bootstrap 置信区间（B = 10,000，seed 0）；"修好 / 弄坏"指相对比较对象的任务数；p 为精确 McNemar 检验。

## test_134 按类型的成功数

| 方法 | skill 数 | pick (24) | examine (18) | clean (31) | heat (23) | cool (21) | pick_two (17) | 合计 (134) |
|---|---|---|---|---|---|---|---|---|
| vanilla | 0 | 20 | 13 | 27 | 20 | 19 | 8 | 107 |
| S0 | 34 | 22 | 12 | 28 | 19 | 19 | 11 | 111 |
| S2 | 16 | 22 | 14 | 28 | 19 | 20 | 11 | 114 |
| S3 | 18 | 23 | 11 | 29 | 20 | 20 | 13 | 116 |
| R0 | 18 | 22 | 12 | 28 | 20 | 20 | 13 | 115 |
| R1 | 18 | 23 | 14 | 28 | 20 | 19 | 8 | 112 |

## 花费

OpenRouter 合计 $7.83（截至 2026-12-06），2,803 个 episode，基础设施失败 0 次。
