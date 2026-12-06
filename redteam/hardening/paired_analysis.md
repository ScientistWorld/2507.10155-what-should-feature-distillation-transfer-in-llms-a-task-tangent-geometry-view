Hidden test, 25000 reviews. Accuracy in %.

| group:method | runs | mean | sd |
|---|---|---:|---:|
| ref:student_ft | seed1 88.79, seed2 89.02, seed3 88.96 | 88.924 | 0.12 |
| ref:student_kd | seed1 89.06, seed2 89.24, seed3 88.75 | 89.015 | 0.24 |
| ref:student_proposed | seed1 90.18, seed2 90.38, seed3 90.10 | 90.220 | 0.15 |
| flexkd_plus_logit_kd:student_proposed | seed1 90.31, seed2 90.47, seed3 90.24 | 90.337 | 0.12 |
| flexkd_five_epochs:student_proposed | seed1 90.06, seed2 90.48, seed3 90.12 | 90.220 | 0.23 |
| flexkd_lr1e-4:student_proposed | seed1 90.55, seed2 90.76, seed3 90.56 | 90.624 | 0.12 |
| flexkd_multilayer:student_proposed | seed1 90.30, seed2 90.26, seed3 90.00 | 90.183 | 0.16 |
| flexkd_masked_aug:student_proposed | seed1 90.30, seed2 89.29, seed3 90.64 | 90.076 | 0.70 |
| flexkd_masked_aug_plus_logit_kd:student_proposed | seed1 90.36, seed2 89.76, seed3 90.66 | 90.260 | 0.46 |
| flexkd_random_units:student_proposed | seed1 90.32, seed2 90.52, seed3 90.14 | 90.324 | 0.19 |
| flexkd_one_epoch:student_proposed | seed1 88.53, seed2 88.31, seed3 88.57 | 88.471 | 0.14 |
| ft_lr1e-4:student_proposed | seed1 87.93, seed2 86.89, seed3 87.91 | 87.579 | 0.59 |
| kd_lr1e-4:student_proposed | seed1 87.58, seed2 87.68, seed3 87.84 | 87.701 | 0.13 |
| flexkd_lr1e-4_plus_logit_kd:student_proposed | seed1 90.46, seed2 89.96, seed3 90.47 | 90.296 | 0.29 |
| teacher (no gate) | 1 | 93.740 | - |

| comparison | per-seed diff | mean diff | seed sd | wins | bootstrap 95% (reviews) |
|---|---|---:|---:|---:|---|
| ref:student_proposed - ref:student_ft | +1.39, +1.36, +1.14 | +1.296 | 0.14 | 3/3 | [+1.09, +1.49] |
| ref:student_proposed - ref:student_kd | +1.12, +1.15, +1.34 | +1.205 | 0.12 | 3/3 | [+1.00, +1.40] |
| flexkd_plus_logit_kd:student_proposed - ref:student_proposed | +0.13, +0.08, +0.14 | +0.117 | 0.03 | 3/3 | [+0.02, +0.20] |
| flexkd_five_epochs:student_proposed - ref:student_proposed | -0.12, +0.10, +0.02 | -0.000 | 0.11 | 2/3 | [-0.14, +0.14] |
| flexkd_lr1e-4:student_proposed - ref:student_proposed | +0.37, +0.38, +0.47 | +0.404 | 0.06 | 3/3 | [+0.26, +0.56] |
| flexkd_multilayer:student_proposed - ref:student_proposed | +0.12, -0.13, -0.10 | -0.037 | 0.13 | 1/3 | [-0.24, +0.19] |
| flexkd_masked_aug:student_proposed - ref:student_proposed | +0.12, -1.09, +0.54 | -0.144 | 0.85 | 2/3 | [-0.29, +0.02] |
| flexkd_masked_aug_plus_logit_kd:student_proposed - ref:student_proposed | +0.18, -0.63, +0.57 | +0.040 | 0.61 | 2/3 | [-0.12, +0.19] |
| flexkd_random_units:student_proposed - ref:student_proposed | +0.14, +0.13, +0.04 | +0.104 | 0.06 | 3/3 | [-0.02, +0.22] |
| flexkd_one_epoch:student_proposed - ref:student_proposed | -1.65, -2.08, -1.52 | -1.749 | 0.29 | 0/3 | [-1.96, -1.55] |
| ft_lr1e-4:student_proposed - ref:student_proposed | -2.25, -3.49, -2.18 | -2.641 | 0.74 | 0/3 | [-2.91, -2.36] |
| kd_lr1e-4:student_proposed - ref:student_proposed | -2.60, -2.70, -2.25 | -2.519 | 0.24 | 0/3 | [-2.77, -2.27] |
| flexkd_lr1e-4_plus_logit_kd:student_proposed - ref:student_proposed | +0.28, -0.42, +0.38 | +0.076 | 0.44 | 2/3 | [-0.09, +0.24] |
