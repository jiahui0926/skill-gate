# A/A noise calibration

Library: 0 skills. Tasks: 48. Repeats: 2.

| run | n | success rate | avg turns | clean | cool | examine | heat | pick | pick_two | cost USD |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 48 | 0.792 | 17.6 | 8/8 | 6/8 | 7/8 | 7/8 | 6/8 | 4/8 | 0.109 |
| 1 | 48 | 0.750 | 18.4 | 8/8 | 6/8 | 7/8 | 7/8 | 6/8 | 2/8 | 0.104 |

Flips between run 0 and run 1: **f = 4** (success→fail 3, fail→success 1) out of 48 paired tasks.
Spec k = max(1, ceil(f/2)) = **2**; threshold in use = 2 (rule: spec).

- success→fail: `pick_two_obj_and_place-Spatula-None-Drawer-13/trial_T20190908_183331_203888` (pick_two; turns 18 → 30)
- success→fail: `pick_two_obj_and_place-Knife-None-Drawer-18/trial_T20190907_065232_689984` (pick_two; turns 26 → 30)
- success→fail: `pick_two_obj_and_place-SoapBar-None-GarbageCan-418/trial_T20190909_055538_380023` (pick_two; turns 13 → 30)
- fail→success: `pick_two_obj_and_place-SprayBottle-None-GarbageCan-419/trial_T20190908_164236_518264` (pick_two; turns 30 → 20)

Tasks with the same outcome and the same number of turns in both runs: 18/48.

Headroom check (spec §13: stop if the no-skill val SR is below 0.20 or above 0.90): run 0 SR = 0.792 → OK.
Tasks missing because of infrastructure failures: 0 (spec: stop if above 5% of episodes).
