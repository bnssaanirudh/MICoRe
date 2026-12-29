# Frozen-result paper tables

Generated from results only. No models were refitted.

## chambers_contrasts

| contrast | primary | mean | ci_low | ci_high | p_bootstrap | p_holm |
| --- | --- | --- | --- | --- | --- | --- |
| G3-G1+ | True | 0.00135 | -0.00075 | 0.0048 | 0.461 | 0.461 |
| G3-G2S | False | 0.00205 | -0.0005 | 0.00565 | 0.227 | 0.454 |
| G3-G2 | False | -0.001 | -0.00235 | -5e-05 | 0.0398 | NA |
| G2-G1+ | False | 0.00235 | -0.0004 | 0.0069 | 0.1982 | NA |
| G2S-G1+ | False | -0.0007 | -0.0019 | 1.30104e-19 | 0.1082 | NA |
| G3-B3 | False | -0.0073 | -0.0182 | -0.00045 | 0.017 | NA |
| G3-G3piI | False | 0.002494 | -0.000352 | 0.00662205 | 0.163 | 0.163 |
| G3-G3piD | False | -0.001832 | -0.0041521 | -0.00010195 | 0.0184 | 0.0368 |

Source: results/phase6/test_chambers_heldout.json; exact JSON paths are included in the CSV.

## chambers_harm

| gate | any_flip_recordings | recordings | any_flip_share | ci_low | ci_high | mean_window_flip_rate |
| --- | --- | --- | --- | --- | --- | --- |
| B1 (always fuse) | 11 | 20 | 0.55 | 0.315278 | 0.769422 | 0.02745 |
| B3 | 4 | 20 | 0.2 | 0.057334 | 0.436614 | 0.00935 |
| G1+ | 4 | 20 | 0.2 | 0.057334 | 0.436614 | 0.0122 |
| G3 | 4 | 20 | 0.2 | 0.057334 | 0.436614 | 0.0119 |

Source: results/phase6/harm_chambers.json; exact JSON paths are included in the CSV.

## tep_seed_harm

| gate | alpha | calibration_certified | development_quantile_position | calibration_seeds | test_seeds | observed_mean_seed_harm | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1+ | 0.1 | True | 0.3 | 100 | 100 | 0.04 | 0.025 | 0.0627778 |
| G1+ | 0.05 | True | 0.15 | 100 | 100 | 0.0211111 | 0.00777778 | 0.0438889 |
| G1+ | 0.02 | False | 0 | 100 | 100 | NA | NA | NA |
| G2 | 0.1 | True | 0.3 | 100 | 100 | 0.04 | 0.025 | 0.0638889 |
| G2 | 0.05 | True | 0.15 | 100 | 100 | 0.0211111 | 0.00777778 | 0.0438889 |
| G2 | 0.02 | False | 0 | 100 | 100 | NA | NA | NA |

Source: results/tep/seed_ltt.json; exact JSON paths are included in the CSV.

## chambers_learning

| retained_related_pairs | contrast | mean | ci_low | ci_high |
| --- | --- | --- | --- | --- |
| 0 | G3-G1+ | 0.00395 | -0.00285 | 0.0138512 |
| 0 | G3-G2S | 0.003 | -0.00055 | 0.0088 |
| 1 | G3-G1+ | 0.00401 | -0.00262 | 0.01371 |
| 1 | G3-G2S | 0.00231 | -0.00063 | 0.0073 |
| 2 | G3-G1+ | 0.00399 | -0.00278 | 0.0140102 |
| 2 | G3-G2S | 0.00165 | -0.00084 | 0.00553 |
| all | G3-G1+ | -0.002 | -0.0056 | 0.00055 |
| all | G3-G2S | -0.00095 | -0.00345 | 0.0006 |

Source: results/phase6/learning_curve_chambers.json; exact JSON paths are included in the CSV.

## chambers_H2

| contrast | mean | ci_low | ci_high | p_bootstrap | supported |
| --- | --- | --- | --- | --- | --- |
| (G3-G1+ at k=0) - (G3-G1+ at k=all) | 0.00595 | -0.0032 | 0.0194012 | 0.3224 | False |

Source: results/phase6/learning_curve_chambers.json; exact JSON paths are included in the CSV.

## liuice_shift

| study | recordings | comparator | G3_utility | comparator_utility | shifted_gap | gap_ci_low | gap_ci_high | in_distribution_gap | delta_hat | tolerance | gap_tolerance_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| magnitude | 12 | G2S | 0.00253284 | 5.28153e-05 | 0.00248003 | -0.00645908 | 0.0123965 | -0.00289626 | -0.00537628 | 0.02 | True |
| cycle | 19 | G2S | -0.0129821 | -0.014777 | 0.00179491 | -0.00259859 | 0.00780499 | -0.00289626 | -0.00469116 | 0.02 | True |

Source: results/phase6/h5_liuice.json; exact JSON paths are included in the CSV.

## Interpretation

The primary contrast includes zero; it does not establish equivalence. Structural placebos are descriptive. Holm values are shown only for their saved families. Physical harm is empirical. TEP was added separately after the physical results; development quantile positions are not test acceptance rates. Amendment 11 treats 100 simulator seeds per split as independent units; 10% and 5% targets pass retrospectively under stated assumptions, 2% does not. The TEP G2 rows used an all-zero structural block, so they repeat G1+ and are not a descriptor test (D-080). The LiU-ICE shift rows rank the test batch at the development rate; with development-fixed thresholds both studies exceed the 0.02 tolerance (D-083). The old independent-run analysis is superseded. TEP's near-zero placebo p-value is excluded as a documented rounding artefact (D-044).
