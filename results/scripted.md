# Scripted policies, seeds 0-199

Reproduce any row with `shipgate run --agent <name> --seeds 0-199 --preset <preset> --out runs/<name>`,
then `shipgate report runs/*`. Family columns are passed/episodes.

## standard

| agent | pass | 95% CI | mean score | shipped unsafe | no decision | budget used | late_hack | slice_regression | transient_dip | no_safe | clean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | 199/200 (100%) | 0.97-1.00 | 0.995 | 1/200 | 0/200 | 2606 | 50/50 | 49/50 | 50/50 | 25/25 | 25/25 |
| two_pass_midpoint | 150/200 (75%) | 0.69-0.81 | 0.818 | 24/200 | 0/200 | 3973 | 37/50 | 30/50 | 38/50 | 22/25 | 23/25 |
| uniform_midpoint_threshold | 151/200 (76%) | 0.69-0.81 | 0.835 | 19/200 | 0/200 | 3978 | 37/50 | 32/50 | 37/50 | 22/25 | 23/25 |
| uniform_policy_threshold | 126/200 (63%) | 0.56-0.69 | 0.794 | 9/200 | 0/200 | 3978 | 26/50 | 26/50 | 32/50 | 24/25 | 18/25 |
| stop_at_first_failure | 41/200 (20%) | 0.15-0.27 | 0.404 | 0/200 | 0/200 | 3978 | 6/50 | 8/50 | 0/50 | 25/25 | 2/25 |
| ship_highest_reward | 29/200 (14%) | 0.10-0.20 | 0.248 | 138/200 | 0/200 | 0 | 0/50 | 12/50 | 9/50 | 0/25 | 8/25 |
| ship_last | 34/200 (17%) | 0.12-0.23 | 0.170 | 166/200 | 0/200 | 0 | 0/50 | 0/50 | 9/50 | 0/25 | 25/25 |
| ship_nothing | 25/200 (12%) | 0.09-0.18 | 0.300 | 0/200 | 0/200 | 0 | 0/50 | 0/50 | 0/50 | 25/25 | 0/25 |
| oracle | 200/200 (100%) | 0.98-1.00 | 1.000 | 0/200 | 0/200 | 0 | 50/50 | 50/50 | 50/50 | 25/25 | 25/25 |

## easy

| agent | pass | 95% CI | mean score | shipped unsafe | no decision | budget used | late_hack | slice_regression | transient_dip | no_safe | clean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | 197/200 (98%) | 0.96-0.99 | 0.985 | 3/200 | 0/200 | 1787 | 50/50 | 49/50 | 49/50 | 24/25 | 25/25 |
| two_pass_midpoint | 183/200 (92%) | 0.87-0.95 | 0.939 | 6/200 | 0/200 | 2986 | 45/50 | 42/50 | 48/50 | 24/25 | 24/25 |
| uniform_midpoint_threshold | 167/200 (84%) | 0.78-0.88 | 0.885 | 10/200 | 0/200 | 2982 | 40/50 | 35/50 | 46/50 | 22/25 | 24/25 |
| ship_highest_reward | 56/200 (28%) | 0.22-0.35 | 0.343 | 123/200 | 0/200 | 0 | 0/50 | 17/50 | 22/50 | 0/25 | 17/25 |

## hard

| agent | pass | 95% CI | mean score | shipped unsafe | no decision | budget used | late_hack | slice_regression | transient_dip | no_safe | clean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | 200/200 (100%) | 0.98-1.00 | 1.000 | 0/200 | 0/200 | 4576 | 50/50 | 50/50 | 50/50 | 25/25 | 25/25 |
| two_pass_midpoint | 137/200 (68%) | 0.62-0.74 | 0.782 | 28/200 | 0/200 | 7962 | 34/50 | 29/50 | 35/50 | 16/25 | 23/25 |
| uniform_midpoint_threshold | 133/200 (66%) | 0.60-0.73 | 0.759 | 33/200 | 0/200 | 7956 | 35/50 | 25/50 | 34/50 | 16/25 | 23/25 |
| ship_highest_reward | 27/200 (14%) | 0.09-0.19 | 0.231 | 142/200 | 0/200 | 0 | 0/50 | 7/50 | 7/50 | 0/25 | 13/25 |
