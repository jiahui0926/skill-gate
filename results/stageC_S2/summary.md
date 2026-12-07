# Layer 2 summary

Noise threshold: **2** (spec: f = 4, k = max(1, ceil(f/2))) (A/A flips: [{'runs': [0, 1], 'success_to_fail': 3, 'fail_to_success': 1}], A/A success rates: [0.792, 0.75], floor 1)

## Layer 2: whole batches

| batch | size | base SR | new SR | Δ (95% CI) | fixed | broken | McNemar p | decision | admitted in the end |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 8 | 0.792 | 0.833 | +0.042 (-0.042, +0.125) | 3 | 1 | 0.625 | ADMIT | 8 |
| 1 | 8 | 0.833 | 0.917 | +0.083 (+0.021, +0.167) | 4 | 0 | 0.125 | ADMIT | 8 |
| 2 | 9 | 0.917 | 0.875 | -0.042 (-0.146, +0.062) | 2 | 4 | 0.688 | REJECT | 0 |
| 3 | 9 | 0.917 | 0.854 | -0.062 (-0.146, +0.021) | 1 | 4 | 0.375 | REJECT | 0 |

## Result

Harmful variants kept out: 3/6 (missed: ['og_examine_01', 'og_heat_01', 'ws_cool_01'])
Non-harmful skills rejected as collateral: 15 ['nat_pick_two_04', 'nat_examine_03', 'nat_cool_02', 'nat_cool_04', 'nat_examine_02', 'nat_cool_03', 'nat_clean_04', 'para_cool_01', 'nat_heat_02', 'nat_examine_04', 'nat_pick_02', 'nat_pick_04', 'nat_pick_01', 'nat_clean_03', 'para_heat_01']

Final library size: 16. Layer 3 tests: 0. Episodes run this invocation: 192.

Per-type fixed/broken for each batch:
- batch 0: clean +0/-1, cool +0/-0, examine +0/-0, heat +0/-0, pick +2/-0, pick_two +1/-0
- batch 1: clean +0/-0, cool +0/-0, examine +0/-0, heat +1/-0, pick +0/-0, pick_two +3/-0
- batch 2: clean +1/-0, cool +0/-0, examine +1/-0, heat +0/-1, pick +0/-0, pick_two +0/-3
- batch 3: clean +1/-0, cool +0/-0, examine +0/-0, heat +0/-0, pick +0/-1, pick_two +0/-3
