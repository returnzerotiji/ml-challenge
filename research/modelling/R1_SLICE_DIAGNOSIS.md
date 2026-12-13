# Round 1 slice diagnosis (OOF of `r1_e013_blend_lgb3_cnn10`, OOF macro-F1 0.96970)

Groups: **missed** = true class predicted healthy; **caught** = true class predicted correctly; **healthy ok** = healthy predicted healthy (same slice). Cells are p10 / median / p90. `lr_*` = fold-safe residual over the machine's predicted healthy level (log units).

## A. imbalance → healthy on compressor / conveyor_motor

All imbalance→healthy: 188.

| machine_type | n_imbalance | missed_as_healthy | miss_rate_% | missed_confident(p_true<.02) |
|---|---|---|---|---|
| compressor | 819.00 | 49.00 | 5.98 | 4.00 |
| conveyor_motor | 896.00 | 53.00 | 5.92 | 12.00 |
| fan | 996.00 | 36.00 | 3.61 | 6.00 |
| pump | 1234.00 | 50.00 | 4.05 | 11.00 |

### compressor

| feature (p10 / median / p90) | missed | caught | healthy ok |
|---|---|---|---|
| h_ord_1x | -3.321 / -2.869 / -2.477 | -2.533 / -1.924 / -1.300 | -3.664 / -3.166 / -2.690 |
| lr_h_ord_1x | 0.093 / 0.302 / 0.471 | 0.700 / 1.282 / 1.757 | -0.290 / -0.011 / 0.279 |
| h_ord_1x_snr | 4.135 / 4.640 / 5.014 | 4.986 / 5.633 / 6.295 | 3.828 / 4.316 / 4.881 |
| h_frac_1x | -0.353 / -0.229 / -0.117 | -0.126 / -0.045 / -0.015 | -0.640 / -0.400 / -0.206 |
| z_1x_rel_rms | 0.186 / 0.240 / 0.291 | 0.288 / 0.328 / 0.340 | 0.030 / 0.148 / 0.248 |
| h_harm2_12_rel1x | -1.093 / -0.744 / -0.329 | -2.316 / -1.651 / -1.038 | -0.917 / -0.360 / 0.033 |
| load_pct | 23.800 / 52.000 / 88.000 | 27.000 / 58.500 / 91.500 | 28.000 / 60.000 / 92.000 |
| power_kw | 1.500 / 11.000 / 75.000 | 3.000 / 15.000 / 75.000 | 3.000 / 15.000 / 55.000 |
| age_years | 1.080 / 4.400 / 9.060 | 1.450 / 4.400 / 9.700 | 1.500 / 4.400 / 10.100 |
| rpm | 2990.600 / 3208.000 / 3470.000 | 2958.500 / 3226.500 / 3509.500 | 2972.000 / 3229.000 / 3510.800 |
| f0_hat_hz | 49.976 / 53.453 / 57.887 | 49.281 / 53.736 / 58.481 | 49.482 / 53.847 / 58.498 |
| d_1x_50hz | 0.326 / 3.453 / 7.887 | 0.395 / 3.736 / 8.481 | 0.539 / 3.847 / 8.498 |
| d_2x_100hz | 0.652 / 6.907 / 15.774 | 0.790 / 7.471 / 16.963 | 1.078 / 7.694 / 16.996 |
| p_healthy | 0.562 / 0.766 / 0.915 | 0.002 / 0.004 / 0.050 | 0.850 / 0.961 / 0.984 |
| n | 49 | 766 | 1142 |

| load_pct | n_true_class | n_missed | miss_rate_% |
|---|---|---|---|
| (0, 30] | 110 | 7 | 6.36 |
| (30, 45] | 167 | 12 | 7.19 |
| (45, 60] | 151 | 13 | 8.61 |
| (60, 75] | 139 | 6 | 4.32 |
| (75, 100] | 252 | 11 | 4.37 |

| power_kw | n_true_class | n_missed | miss_rate_% |
|---|---|---|---|
| (0, 4] | 157 | 12 | 7.64 |
| (4, 10] | 165 | 9 | 5.45 |
| (10, 20] | 136 | 7 | 5.15 |
| (20, 40] | 170 | 8 | 4.71 |
| (40, 80] | 191 | 13 | 6.81 |

| age_years | n_true_class | n_missed | miss_rate_% |
|---|---|---|---|
| (-0.1, 2.0] | 139 | 9 | 6.47 |
| (2.0, 4.0] | 235 | 12 | 5.11 |
| (4.0, 6.0] | 185 | 9 | 4.86 |
| (6.0, 9.0] | 164 | 14 | 8.54 |
| (9.0, 40.0] | 96 | 5 | 5.21 |

| d_1x_50hz | n_true_class | n_missed | miss_rate_% |
|---|---|---|---|
| (-0.1, 1.0] | 168 | 11 | 6.55 |
| (1.0, 3.0] | 194 | 12 | 6.19 |
| (3.0, 10.0] | 457 | 26 | 5.69 |

| d_2x_100hz | n_true_class | n_missed | miss_rate_% |
|---|---|---|---|
| (-0.1, 1.0] | 104 | 8 | 7.69 |
| (1.0, 3.0] | 144 | 6 | 4.17 |
| (3.0, 10.0] | 247 | 17 | 6.88 |
| (10.0, 200.0] | 324 | 18 | 5.56 |

- AUC imbalance vs healthy within compressor, `h_ord_1x`: 0.9593
- AUC imbalance vs healthy within compressor, `lr_h_ord_1x`: 0.9874
- AUC imbalance vs healthy within compressor, `h_frac_1x`: 0.9703
- AUC imbalance vs healthy within compressor, `z_1x_rel_rms`: 0.9758

### conveyor_motor

| feature (p10 / median / p90) | missed | caught | healthy ok |
|---|---|---|---|
| h_ord_1x | -3.011 / -2.517 / -2.128 | -2.163 / -1.508 / -0.859 | -3.223 / -2.766 / -2.298 |
| lr_h_ord_1x | -0.093 / 0.257 / 0.435 | 0.666 / 1.268 / 1.775 | -0.314 / -0.016 / 0.283 |
| h_ord_1x_snr | 4.088 / 4.576 / 4.919 | 4.913 / 5.613 / 6.352 | 3.875 / 4.329 / 4.888 |
| h_frac_1x | -0.392 / -0.237 / -0.134 | -0.124 / -0.040 / -0.014 | -0.603 / -0.398 / -0.191 |
| z_1x_rel_rms | 0.161 / 0.223 / 0.278 | 0.286 / 0.328 / 0.341 | 0.045 / 0.148 / 0.252 |
| h_harm2_12_rel1x | -1.102 / -0.598 / -0.262 | -2.265 / -1.590 / -0.932 | -0.945 / -0.296 / 0.055 |
| load_pct | 28.000 / 53.000 / 86.800 | 28.000 / 59.000 / 91.000 | 28.000 / 59.000 / 91.000 |
| power_kw | 3.000 / 15.000 / 55.000 | 1.500 / 11.000 / 55.000 | 3.000 / 11.000 / 75.000 |
| age_years | 1.840 / 4.700 / 10.320 | 1.560 / 4.200 / 9.100 | 1.500 / 4.400 / 9.700 |
| rpm | 774.800 / 1095.000 / 1333.800 | 775.600 / 1103.000 / 1412.800 | 779.000 / 1108.000 / 1416.000 |
| f0_hat_hz | 12.888 / 18.263 / 22.321 | 12.925 / 18.353 / 23.525 | 12.948 / 18.501 / 23.550 |
| d_1x_50hz | 27.679 / 31.737 / 37.112 | 26.475 / 31.647 / 37.075 | 26.450 / 31.499 / 37.052 |
| d_2x_100hz | 55.357 / 63.474 / 74.224 | 52.951 / 63.293 / 74.149 | 52.900 / 62.998 / 74.105 |
| p_healthy | 0.591 / 0.821 / 0.973 | 0.003 / 0.005 / 0.046 | 0.841 / 0.964 / 0.986 |
| n | 53 | 837 | 1215 |

| load_pct | n_true_class | n_missed | miss_rate_% |
|---|---|---|---|
| (0, 30] | 112 | 11 | 9.82 |
| (30, 45] | 186 | 11 | 5.91 |
| (45, 60] | 179 | 9 | 5.03 |
| (60, 75] | 166 | 10 | 6.02 |
| (75, 100] | 253 | 12 | 4.74 |

| power_kw | n_true_class | n_missed | miss_rate_% |
|---|---|---|---|
| (0, 4] | 182 | 9 | 4.95 |
| (4, 10] | 187 | 9 | 4.81 |
| (10, 20] | 181 | 11 | 6.08 |
| (20, 40] | 172 | 15 | 8.72 |
| (40, 80] | 174 | 9 | 5.17 |

| age_years | n_true_class | n_missed | miss_rate_% |
|---|---|---|---|
| (-0.1, 2.0] | 151 | 7 | 4.64 |
| (2.0, 4.0] | 264 | 16 | 6.06 |
| (4.0, 6.0] | 200 | 8 | 4.00 |
| (6.0, 9.0] | 182 | 13 | 7.14 |
| (9.0, 40.0] | 99 | 9 | 9.09 |

| d_1x_50hz | n_true_class | n_missed | miss_rate_% |
|---|---|---|---|
| (10.0, 100.0] | 896 | 53 | 5.92 |

| d_2x_100hz | n_true_class | n_missed | miss_rate_% |
|---|---|---|---|
| (10.0, 200.0] | 896 | 53 | 5.92 |

- AUC imbalance vs healthy within conveyor_motor, `h_ord_1x`: 0.9550
- AUC imbalance vs healthy within conveyor_motor, `lr_h_ord_1x`: 0.9796
- AUC imbalance vs healthy within conveyor_motor, `h_frac_1x`: 0.9664
- AUC imbalance vs healthy within conveyor_motor, `z_1x_rel_rms`: 0.9667

## B. bearing_fault → healthy by sensor_mount

| sensor_mount | n_bearing | missed_as_healthy | miss_rate_% | missed_confident(p_true<.02) |
|---|---|---|---|---|
| bearing_housing | 2559.00 | 44.00 | 1.72 | 36.00 |
| motor_base | 1116.00 | 95.00 | 8.51 | 16.00 |

### motor_base

| feature (p10 / median / p90) | missed | caught | healthy ok |
|---|---|---|---|
| e_best_wide_x | 0.643 / 0.950 / 1.178 | 1.590 / 2.650 / 3.288 | 0.588 / 0.840 / 1.076 |
| e_best_wide_w | 0.655 / 0.957 / 1.237 | 1.590 / 2.691 / 3.365 | 0.615 / 0.853 / 1.112 |
| env_fault_max | 1.530 / 1.827 / 2.020 | 2.074 / 3.170 / 4.047 | 1.288 / 1.686 / 1.913 |
| env_kurtosis | -0.055 / 0.319 / 0.942 | -0.529 / 0.265 / 2.079 | -0.055 / 0.272 / 1.234 |
| env_crest | 2.953 / 3.226 / 3.645 | 2.443 / 3.319 / 4.368 | 2.891 / 3.199 / 4.016 |
| env2_kurt | 3.832 / 6.439 / 12.949 | 1.569 / 5.483 / 12.864 | 3.722 / 5.875 / 19.167 |
| kurtosis | -0.829 / -0.565 / -0.369 | -0.600 / -0.174 / 0.571 | -0.932 / -0.607 / -0.384 |
| crest | 2.602 / 2.926 / 3.259 | 2.867 / 3.407 / 4.136 | 2.509 / 2.861 / 3.265 |
| bk_max | -0.027 / 0.128 / 0.365 | -0.147 / 0.412 / 1.764 | -0.002 / 0.143 / 0.616 |
| lr_band_400_1000 | -0.035 / 0.033 / 0.141 | 0.276 / 1.021 / 2.039 | -0.078 / -0.005 / 0.066 |
| lr_kurtosis | -0.199 / 0.027 / 0.259 | -0.377 / 0.083 / 0.728 | -0.227 / 0.010 / 0.223 |
| lr_bk_max | -1.171 / -0.102 / 0.667 | -5.644 / -1.958 / 0.111 | -1.111 / -0.098 / 0.903 |
| band_ring_rel | -2.840 / -1.918 / -1.511 | -1.913 / -1.038 / -0.503 | -3.143 / -2.170 / -1.630 |
| bpfo_pk | 0.175 / 0.612 / 0.989 | 0.315 / 1.128 / 3.280 | 0.225 / 0.616 / 0.969 |
| bpfi_pk | 0.325 / 0.670 / 1.071 | 0.359 / 0.865 / 2.727 | 0.279 / 0.621 / 0.944 |
| bsf_pk | 0.317 / 0.673 / 1.089 | 0.283 / 0.768 / 2.519 | 0.260 / 0.632 / 0.960 |
| ftf_mod_snr | -0.218 / 0.546 / 1.017 | -0.273 / 0.468 / 2.584 | -0.232 / 0.434 / 0.915 |
| bpfi_sb1x | 0.382 / 0.646 / 0.949 | 0.440 / 0.915 / 2.260 | 0.380 / 0.626 / 0.858 |
| bsf_sbftf | 0.269 / 0.650 / 0.933 | 0.422 / 0.822 / 2.307 | 0.376 / 0.637 / 0.872 |
| e_1x_x | -0.130 / 0.530 / 1.107 | -0.307 / 0.556 / 2.992 | -0.467 / 0.295 / 0.865 |
| temperature_c | 39.000 / 47.500 / 62.260 | 39.000 / 49.100 / 59.400 | 36.600 / 44.900 / 53.540 |
| p_healthy | 0.623 / 0.889 / 0.970 | 0.003 / 0.005 / 0.030 | 0.841 / 0.954 / 0.982 |
| n | 95 | 1017 | 1707 |

| strongest envelope line (log-SNR, ±2%) | missed | caught |
|---|---|---|
| bpfi | 31 | 348 |
| bpfo | 27 | 465 |
| bsf | 37 | 204 |

- AUC bearing vs healthy within motor_base, `e_best_wide_x`: 0.9537
- AUC bearing vs healthy within motor_base, `lr_band_400_1000`: 0.9664
- AUC bearing vs healthy within motor_base, `env2_kurt`: 0.4295
- AUC bearing vs healthy within motor_base, `ftf_mod_snr`: 0.5493
- AUC bearing vs healthy within motor_base, `bpfi_sb1x`: 0.7237
- AUC bearing vs healthy within motor_base, `bsf_sbftf`: 0.6760
- AUC bearing vs healthy within motor_base, `temperature_c`: 0.6550

### bearing_housing

| feature (p10 / median / p90) | missed | caught | healthy ok |
|---|---|---|---|
| e_best_wide_x | 0.565 / 0.842 / 1.053 | 2.467 / 3.136 / 3.577 | 0.588 / 0.832 / 1.082 |
| e_best_wide_w | 0.620 / 0.876 / 1.093 | 2.411 / 3.201 / 3.674 | 0.601 / 0.857 / 1.104 |
| env_fault_max | 1.169 / 1.632 / 2.004 | 2.753 / 3.783 / 4.437 | 1.291 / 1.701 / 1.920 |
| env_kurtosis | -0.194 / 0.303 / 3.771 | -0.787 / 0.060 / 2.553 | -0.035 / 0.363 / 5.612 |
| env_crest | 2.849 / 3.249 / 4.739 | 2.222 / 3.407 / 5.012 | 2.900 / 3.285 / 5.490 |
| env2_kurt | 3.421 / 5.818 / 21.381 | 0.775 / 4.312 / 12.561 | 3.804 / 6.635 / 99.976 |
| kurtosis | -1.038 / -0.669 / -0.488 | -0.519 / 0.473 / 2.605 | -1.089 / -0.774 / -0.521 |
| crest | 2.401 / 2.722 / 2.968 | 2.934 / 3.651 / 4.760 | 2.314 / 2.654 / 2.999 |
| bk_max | 0.055 / 0.145 / 1.197 | -0.253 / 0.805 / 3.026 | 0.003 / 0.185 / 2.278 |
| lr_band_400_1000 | -0.069 / -0.003 / 0.099 | 0.842 / 1.912 / 2.800 | -0.077 / -0.008 / 0.065 |
| lr_kurtosis | -0.233 / 0.061 / 0.330 | -0.432 / 0.389 / 2.597 | -0.232 / 0.003 / 0.230 |
| lr_bk_max | -1.804 / -0.959 / 0.901 | -7.568 / -4.235 / -0.842 | -1.993 / -0.878 / 1.103 |
| band_ring_rel | -3.686 / -2.624 / -2.159 | -1.660 / -0.527 / -0.197 | -3.919 / -2.879 / -2.233 |
| bpfo_pk | 0.291 / 0.593 / 0.975 | 0.295 / 1.565 / 3.574 | 0.231 / 0.627 / 0.967 |
| bpfi_pk | 0.240 / 0.545 / 0.834 | 0.320 / 0.939 / 3.153 | 0.259 / 0.622 / 0.946 |
| bsf_pk | 0.332 / 0.647 / 0.984 | 0.288 / 0.802 / 2.948 | 0.242 / 0.618 / 0.954 |
| ftf_mod_snr | -0.197 / 0.497 / 1.125 | -0.317 / 0.403 / 3.144 | -0.217 / 0.438 / 0.958 |
| bpfi_sb1x | 0.317 / 0.652 / 0.835 | 0.460 / 1.117 / 2.690 | 0.367 / 0.630 / 0.862 |
| bsf_sbftf | 0.401 / 0.661 / 0.850 | 0.395 / 0.849 / 2.671 | 0.365 / 0.642 / 0.874 |
| e_1x_x | -0.469 / 0.156 / 1.051 | -0.306 / 0.586 / 3.450 | -0.410 / 0.348 / 0.886 |
| temperature_c | 40.160 / 45.400 / 51.430 | 39.300 / 49.100 / 59.000 | 36.800 / 45.200 / 53.500 |
| p_healthy | 0.883 / 0.973 / 0.986 | 0.003 / 0.005 / 0.010 | 0.892 / 0.972 / 0.987 |
| n | 44 | 2497 | 3971 |

| strongest envelope line (log-SNR, ±2%) | missed | caught |
|---|---|---|
| bpfi | 8 | 883 |
| bpfo | 19 | 1117 |
| bsf | 17 | 497 |

- AUC bearing vs healthy within bearing_housing, `e_best_wide_x`: 0.9859
- AUC bearing vs healthy within bearing_housing, `lr_band_400_1000`: 0.9873
- AUC bearing vs healthy within bearing_housing, `env2_kurt`: 0.3002
- AUC bearing vs healthy within bearing_housing, `ftf_mod_snr`: 0.5168
- AUC bearing vs healthy within bearing_housing, `bpfi_sb1x`: 0.7630
- AUC bearing vs healthy within bearing_housing, `bsf_sbftf`: 0.6860
- AUC bearing vs healthy within bearing_housing, `temperature_c`: 0.6440

Missed bearing faults by bearing_model and mount:

| bearing_model / mount | n_bearing | missed | miss_rate |
|---|---|---|---|
| 22310 / bearing_housing | 463 | 3 | 0.65 |
| 22310 / motor_base | 178 | 14 | 7.87 |
| 6205 / bearing_housing | 405 | 14 | 3.46 |
| 6205 / motor_base | 184 | 15 | 8.15 |
| 6206 / bearing_housing | 444 | 8 | 1.80 |
| 6206 / motor_base | 176 | 15 | 8.52 |
| 6305 / bearing_housing | 418 | 4 | 0.96 |
| 6305 / motor_base | 208 | 20 | 9.62 |
| 6308 / bearing_housing | 423 | 7 | 1.65 |
| 6308 / motor_base | 173 | 15 | 8.67 |
| NU206 / bearing_housing | 406 | 8 | 1.97 |
| NU206 / motor_base | 197 | 16 | 8.12 |

## C. bearing_model coverage

| bearing_model | train_n | test_n | in_bearings_csv | train_% | test_% |
|---|---|---|---|---|---|
| 22310 | 3343 | 1693 | True | 16.71 | 16.93 |
| 6205 | 3307 | 1739 | True | 16.54 | 17.39 |
| 6206 | 3329 | 1644 | True | 16.64 | 16.44 |
| 6305 | 3375 | 1684 | True | 16.88 | 16.84 |
| 6308 | 3360 | 1625 | True | 16.80 | 16.25 |
| NU206 | 3286 | 1615 | True | 16.43 | 16.15 |

- Missing from bearings.csv: none
- In bearings.csv but unused: none
- Rarest model share: train 16.43%, test 16.15% (rare threshold 1%)
- Missing/odd raw values: 0 NaN