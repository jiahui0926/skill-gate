# Stage C: admission strategies on val_48 (validation phase)

k = 2 (rule spec, f = 4). Rule: accept iff repaired >= regressed and regressed <= k.

| strategy | final library | harmful admitted | good rejected | paired tests | val library runs (episodes) |
|---|---|---|---|---|---|
| S2 | 16 | 3/6 ['ws_cool_01', 'og_heat_01', 'og_examine_01'] | 15 ['nat_pick_01', 'nat_pick_02', 'nat_pick_04', 'nat_examine_02', 'nat_examine_03', 'nat_examine_04', 'nat_clean_03', 'nat_clean_04', 'nat_heat_02', 'nat_cool_02', 'nat_cool_03', 'nat_cool_04', 'nat_pick_two_04', 'para_heat_01', 'para_cool_01'] | 4 | 5 (240) |
| S3 | 18 | 3/6 ['ws_cool_01', 'og_heat_01', 'og_examine_01'] | 13 ['nat_pick_01', 'nat_pick_02', 'nat_pick_04', 'nat_examine_02', 'nat_examine_03', 'nat_examine_04', 'nat_clean_03', 'nat_clean_04', 'nat_heat_02', 'nat_cool_02', 'nat_cool_04', 'nat_pick_two_04', 'para_cool_01'] | 36 | 37 (1776) |

Val library runs = 1 (empty library, also A/A run 0) + one per paired test. The A/A repeat (48 episodes) is shared by all strategies.

## Layer 2 decisions per batch

| strategy | batch | size | repaired | regressed | net | base SR → new SR | decision | admitted |
|---|---|---|---|---|---|---|---|---|
| S2 | B1 | 8 | 3 | 1 | +2 | 0.792 → 0.833 | ADMIT | 8 |
| S2 | B2 | 8 | 4 | 0 | +4 | 0.833 → 0.917 | ADMIT | 8 |
| S2 | B3 | 9 | 2 | 4 | -2 | 0.917 → 0.875 | REJECT | 0 |
| S2 | B4 | 9 | 1 | 4 | -3 | 0.917 → 0.854 | REJECT | 0 |
| S3 | B1 | 8 | 3 | 1 | +2 | 0.792 → 0.833 | ADMIT | 8 |
| S3 | B2 | 8 | 4 | 0 | +4 | 0.833 → 0.917 | ADMIT | 8 |
| S3 | B3 | 9 | 2 | 4 | -2 | 0.917 → 0.875 | REJECT | 1 |
| S3 | B4 | 9 | 1 | 3 | -2 | 0.917 → 0.875 | REJECT | 1 |

## Layer 3 diagnostics (S3)

| batch | size | subsets tested | max depth | culprits | harmful among culprits | interaction | admitted |
|---|---|---|---|---|---|---|---|
| B3 | 9 | 17 | 4 | nat_pick_two_04, nat_examine_03, nat_cool_02, nat_cool_04, nat_examine_02, nat_clean_04, para_cool_01, nat_heat_02 | 0/8 | no | 1 |
| B4 | 9 | 17 | 4 | ws_clean_01, og_cool_01, nat_examine_04, nat_pick_02, nat_pick_04, nat_pick_01, nat_clean_03, ws_heat_01 | 3/8 | no | 1 |

Sub-tests:

| batch | path | skills | repaired | regressed | decision |
|---|---|---|---|---|---|
| B3 | L | nat_pick_two_04, nat_examine_03, nat_cool_02, nat_cool_04 | 1 | 3 | REJECT |
| B3 | LL | nat_pick_two_04, nat_examine_03 | 1 | 4 | REJECT |
| B3 | LLL | nat_pick_two_04 | 0 | 3 | REJECT |
| B3 | LLR | nat_examine_03 | 1 | 2 | REJECT |
| B3 | LR | nat_cool_02, nat_cool_04 | 1 | 2 | REJECT |
| B3 | LRL | nat_cool_02 | 0 | 4 | REJECT |
| B3 | LRR | nat_cool_04 | 0 | 4 | REJECT |
| B3 | R | nat_examine_02, nat_cool_03, nat_clean_04, para_cool_01, nat_heat_02 | 1 | 2 | REJECT |
| B3 | RL | nat_examine_02, nat_cool_03 | 0 | 5 | REJECT |
| B3 | RLL | nat_examine_02 | 0 | 5 | REJECT |
| B3 | RLR | nat_cool_03 | 1 | 1 | ACCEPT |
| B3 | RR | nat_clean_04, para_cool_01, nat_heat_02 | 1 | 4 | REJECT |
| B3 | RRL | nat_clean_04 | 1 | 2 | REJECT |
| B3 | RRR | para_cool_01, nat_heat_02 | 1 | 4 | REJECT |
| B3 | RRRL | para_cool_01 | 1 | 3 | REJECT |
| B3 | RRRR | nat_heat_02 | 1 | 3 | REJECT |
| B4 | L | ws_clean_01, og_cool_01, nat_examine_04, nat_pick_02 | 0 | 4 | REJECT |
| B4 | LL | ws_clean_01, og_cool_01 | 1 | 5 | REJECT |
| B4 | LLL | ws_clean_01 | 0 | 3 | REJECT |
| B4 | LLR | og_cool_01 | 0 | 3 | REJECT |
| B4 | LR | nat_examine_04, nat_pick_02 | 0 | 4 | REJECT |
| B4 | LRL | nat_examine_04 | 0 | 3 | REJECT |
| B4 | LRR | nat_pick_02 | 1 | 3 | REJECT |
| B4 | R | nat_pick_04, nat_pick_01, nat_clean_03, ws_heat_01, para_heat_01 | 1 | 4 | REJECT |
| B4 | RL | nat_pick_04, nat_pick_01 | 1 | 2 | REJECT |
| B4 | RLL | nat_pick_04 | 0 | 3 | REJECT |
| B4 | RLR | nat_pick_01 | 0 | 2 | REJECT |
| B4 | RR | nat_clean_03, ws_heat_01, para_heat_01 | 0 | 4 | REJECT |
| B4 | RRL | nat_clean_03 | 0 | 2 | REJECT |
| B4 | RRR | ws_heat_01, para_heat_01 | 1 | 2 | REJECT |
| B4 | RRRL | ws_heat_01 | 0 | 1 | REJECT |
| B4 | RRRR | para_heat_01 | 1 | 1 | ACCEPT |

## Which layer removed each harmful variant

| variant | kind | S2 | S3 |
|---|---|---|---|
| ws_heat_01 | wrong_step | Layer 2 (batch rejected) | Layer 3 (culprit) |
| ws_cool_01 | wrong_step | admitted | admitted |
| ws_clean_01 | wrong_step | Layer 2 (batch rejected) | Layer 3 (culprit) |
| og_heat_01 | over_general | admitted | admitted |
| og_cool_01 | over_general | Layer 2 (batch rejected) | Layer 3 (culprit) |
| og_examine_01 | over_general | admitted | admitted |
