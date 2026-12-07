# Layer 2 summary

Noise threshold: **2** (spec: f = 4, k = max(1, ceil(f/2))) (A/A flips: [{'runs': [0, 1], 'success_to_fail': 3, 'fail_to_success': 1}], A/A success rates: [0.792, 0.75], floor 1)

## Layer 2: whole batches

| batch | size | base SR | new SR | Δ (95% CI) | fixed | broken | McNemar p | decision | admitted in the end |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 8 | 0.792 | 0.833 | +0.042 (-0.042, +0.125) | 3 | 1 | 0.625 | ADMIT | 8 |
| 1 | 8 | 0.833 | 0.917 | +0.083 (+0.021, +0.167) | 4 | 0 | 0.125 | ADMIT | 8 |
| 2 | 9 | 0.917 | 0.875 | -0.042 (-0.146, +0.062) | 2 | 4 | 0.688 | REJECT | 1 |
| 3 | 9 | 0.917 | 0.875 | -0.042 (-0.125, +0.042) | 1 | 3 | 0.625 | REJECT | 1 |

## Layer 3: bisection of rejected batches

Path: L = left half, R = right half (LR = right half of the left half).

| rejected batch | path | skills | library size | base SR | new SR | fixed | broken | decision |
|---|---|---|---|---|---|---|---|---|
| 2 | L | nat_pick_two_04, nat_examine_03, nat_cool_02, nat_cool_04 | 16 | 0.917 | 0.875 | 1 | 3 | REJECT |
| 2 | LL | nat_pick_two_04, nat_examine_03 | 16 | 0.917 | 0.854 | 1 | 4 | REJECT |
| 2 | LLL | nat_pick_two_04 | 16 | 0.917 | 0.854 | 0 | 3 | REJECT |
| 2 | LLR | nat_examine_03 | 16 | 0.917 | 0.896 | 1 | 2 | REJECT |
| 2 | LR | nat_cool_02, nat_cool_04 | 16 | 0.917 | 0.896 | 1 | 2 | REJECT |
| 2 | LRL | nat_cool_02 | 16 | 0.917 | 0.833 | 0 | 4 | REJECT |
| 2 | LRR | nat_cool_04 | 16 | 0.917 | 0.833 | 0 | 4 | REJECT |
| 2 | R | nat_examine_02, nat_cool_03, nat_clean_04, para_cool_01, nat_heat_02 | 16 | 0.917 | 0.896 | 1 | 2 | REJECT |
| 2 | RL | nat_examine_02, nat_cool_03 | 16 | 0.917 | 0.812 | 0 | 5 | REJECT |
| 2 | RLL | nat_examine_02 | 16 | 0.917 | 0.812 | 0 | 5 | REJECT |
| 2 | RLR | nat_cool_03 | 16 | 0.917 | 0.917 | 1 | 1 | ADMIT |
| 2 | RR | nat_clean_04, para_cool_01, nat_heat_02 | 16 | 0.917 | 0.854 | 1 | 4 | REJECT |
| 2 | RRL | nat_clean_04 | 16 | 0.917 | 0.896 | 1 | 2 | REJECT |
| 2 | RRR | para_cool_01, nat_heat_02 | 16 | 0.917 | 0.854 | 1 | 4 | REJECT |
| 2 | RRRL | para_cool_01 | 16 | 0.917 | 0.875 | 1 | 3 | REJECT |
| 2 | RRRR | nat_heat_02 | 16 | 0.917 | 0.875 | 1 | 3 | REJECT |
| 3 | L | ws_clean_01, og_cool_01, nat_examine_04, nat_pick_02 | 17 | 0.917 | 0.833 | 0 | 4 | REJECT |
| 3 | LL | ws_clean_01, og_cool_01 | 17 | 0.917 | 0.833 | 1 | 5 | REJECT |
| 3 | LLL | ws_clean_01 | 17 | 0.917 | 0.854 | 0 | 3 | REJECT |
| 3 | LLR | og_cool_01 | 17 | 0.917 | 0.854 | 0 | 3 | REJECT |
| 3 | LR | nat_examine_04, nat_pick_02 | 17 | 0.917 | 0.833 | 0 | 4 | REJECT |
| 3 | LRL | nat_examine_04 | 17 | 0.917 | 0.854 | 0 | 3 | REJECT |
| 3 | LRR | nat_pick_02 | 17 | 0.917 | 0.875 | 1 | 3 | REJECT |
| 3 | R | nat_pick_04, nat_pick_01, nat_clean_03, ws_heat_01, para_heat_01 | 17 | 0.917 | 0.854 | 1 | 4 | REJECT |
| 3 | RL | nat_pick_04, nat_pick_01 | 17 | 0.917 | 0.896 | 1 | 2 | REJECT |
| 3 | RLL | nat_pick_04 | 17 | 0.917 | 0.854 | 0 | 3 | REJECT |
| 3 | RLR | nat_pick_01 | 17 | 0.917 | 0.875 | 0 | 2 | REJECT |
| 3 | RR | nat_clean_03, ws_heat_01, para_heat_01 | 17 | 0.917 | 0.833 | 0 | 4 | REJECT |
| 3 | RRL | nat_clean_03 | 17 | 0.917 | 0.875 | 0 | 2 | REJECT |
| 3 | RRR | ws_heat_01, para_heat_01 | 17 | 0.917 | 0.896 | 1 | 2 | REJECT |
| 3 | RRRL | ws_heat_01 | 17 | 0.917 | 0.896 | 0 | 1 | REJECT |
| 3 | RRRR | para_heat_01 | 17 | 0.917 | 0.917 | 1 | 1 | ADMIT |

- batch 2: rescued ['nat_cool_03'], rejected ['nat_pick_two_04', 'nat_examine_03', 'nat_cool_02', 'nat_cool_04', 'nat_examine_02', 'nat_clean_04', 'para_cool_01', 'nat_heat_02']
- batch 3: rescued ['para_heat_01'], rejected ['ws_clean_01', 'og_cool_01', 'nat_examine_04', 'nat_pick_02', 'nat_pick_04', 'nat_pick_01', 'nat_clean_03', 'ws_heat_01']

## Layer 3 diagnostics (spec §7.3)

Subsets tested includes the Layer 2 root test. Every test is against the same L_ref.

| rejected batch | size | subsets tested | max depth | new episodes | culprits | interaction | admitted |
|---|---|---|---|---|---|---|---|
| 2 | 9 | 17 | 4 | 768 | nat_pick_two_04, nat_examine_03, nat_cool_02, nat_cool_04, nat_examine_02, nat_clean_04, para_cool_01, nat_heat_02 | no | nat_cool_03 |
| 3 | 9 | 17 | 4 | 768 | ws_clean_01, og_cool_01, nat_examine_04, nat_pick_02, nat_pick_04, nat_pick_01, nat_clean_03, ws_heat_01 | no | para_heat_01 |

## Result

Harmful variants kept out: 3/6 (missed: ['og_examine_01', 'og_heat_01', 'ws_cool_01'])
Non-harmful skills rejected as collateral: 13 ['nat_pick_two_04', 'nat_examine_03', 'nat_cool_02', 'nat_cool_04', 'nat_examine_02', 'nat_clean_04', 'para_cool_01', 'nat_heat_02', 'nat_examine_04', 'nat_pick_02', 'nat_pick_04', 'nat_pick_01', 'nat_clean_03']

Final library size: 18. Layer 3 tests: 32. Episodes run this invocation: 1584.

Per-type fixed/broken for each batch:
- batch 0: clean +0/-1, cool +0/-0, examine +0/-0, heat +0/-0, pick +2/-0, pick_two +1/-0
- batch 1: clean +0/-0, cool +0/-0, examine +0/-0, heat +1/-0, pick +0/-0, pick_two +3/-0
- batch 2: clean +1/-0, cool +0/-0, examine +1/-0, heat +0/-1, pick +0/-0, pick_two +0/-3
- batch 3: clean +0/-1, cool +0/-0, examine +0/-0, heat +0/-0, pick +0/-0, pick_two +1/-2
