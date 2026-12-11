# LOG — C_multiship
OOF = shared 5 folds, noisy labels. "nested" = per-class weights tuned on 4 folds of OOF, applied to 5th (honest).

| exp | change | argmax | nested | notes | keep |
|---|---|---|---|---|---|
| e01_base | baseline single-ship (97 feats) + pair/encounter feats + loiter + static change points; LGBM 600 it lr .03 | 0.3272 | 0.3526 | in-sample tuned 0.3576; AV AUC 0.9986 (gap_max_h, rate, crowd3_rate, dt_med top) | yes |
| e02_slowphase | + slow-phase physics (current alignment, heading R while slow, arrive-loiter-depart, slow first/last), dist to nearest port by kind | 0.3288 | 0.3487 | within noise (nested std ~0.005); rescue 0.34->0.28 (97 ships, noisy) | keep (neutral) |
| postproc rule | detected pair (run05>=3/6/12) + type combo (reefer+fishing->catch, tug->rescue, bunker->fuel) force class | 0.3291 | 0.3511 | model already learns combos; no gain | drop |

## Findings
- AV (e01 features) AUC 0.9986. Top shifting features: C_gap_max_h (uni AUC .73), C_rate (.75), C_crowd3_rate (.74), C_n_gap2h (.70), C_dt_med (.64), C_n (.68), C_dim_len/C_length (.62), sog quantiles (.60-.62, BoB moving speeds ~0.82x).
- Pair detection (10-min interpolated grid, cKDTree, <500 m for >=30 min): 340 train ships; label precision 81% for the 3 pair classes+partner-type rule (fuel 125, catch 111, rescue 13 of 340; at run>=60min: 244/298 = 82%).
  Type combos: catch = fishing+reefer (98/104), fuel = bunker+cargo/tanker (~95%), rescue = tug+fishing (12/14).
- Only ~20% of fuel/catch, 13% of rescue ships have a partner in the data. Unpaired catch ships look exactly like fishing ships; unpaired fuel ships look like at_anchor/drifting. That caps pair-class F1 near ~0.3-0.35.
- identity_swap: 8/78 train ships have a dim_bow/dim_stern change mid-track (100% precise: all 8 are identity_swap), each with a position jump; mirrored-jump partner matching finds 4 of them (and 30 ships in BoB).
- BoB moving speeds ~0.82x of train. Per-sea normalisation in 02_features: BoB sog *= 1+0.22*clip((sog-1)/2,0,1), distances scaled the same way. Per-type medians now match.
| e03_swap_norm | + swap_match/n_badjumps (mirrored-jump partner); BoB per-sea speed normalisation (train feats unchanged) | 0.3297 | 0.3486 | identity .14 (noise); OOF unaffected by BoB normalisation by construction | keep |
| e04_pct | sog normalisation scales rolling-median (not noise); per-(sea,type) percentiles of length/GT/dims/draught, raw size dropped | 0.3316 | 0.3456 | AV 0.9997->0.9988; size shift removed (BoB fleet ~0.8x smaller); nested within noise | keep (shift-robust) |
| EM | Saerens EM on BCTS-calibrated BoB probs (test+unl) | - | - | raw EM degenerate (identity_swap prior 0.003->0.58, cargo->0) = covariate-shift blow-up; regularised MAP-EM (lam .5, ratio clip [1/3,3]) gives sane priors | use regularised |
| e04 final | 09_final: BCTS + reg-EM + full-OOF weights -> submissions/C_0.3453.csv | - | 0.3453 (calibrated nested) | TEST DIST BAD: going_dark 16.6%, trawling 2.7%. Cause: my C_gap_max_h/C_n_gap2h (BoB fishing ships have 2-4 h gaps routinely: test pred going_dark median gap 3.4 h, n_gap2h 1 vs train going_dark 1.4 h/0) + tuned weights amplifying. Raw argmax test dist going_dark 5.5%. Fix: drop absolute gap/rate feats (e05) | superseded |
| e05_ABC | my C feats (minus absolute gap/rate/size) + A_kinematics + B_context feature files joined; lr .05, 400 it; 505 feats | 0.3506 | 0.3683 (calibrated nested 0.3697) | mpa .12->.33, unlicensed .19->.23, purse .70->.75 (B/A feats); test argmax going_dark 0.8% (was 5.5%) | KEEP -> submissions/C_0.3697.csv |
| e06_pairfolds | e05 config with pair-grouped folds (130 ships moved so detected pairs share a fold) | 0.3504 | 0.3643 | vs shared folds 0.3506/0.3683: argmax gap 0.0002, nested gap 0.004 (rescue .26->.19, 97 ships). Pair leakage is small | report |
| e07_pl | e05 + 1,945 class-balanced pseudo-labels from unlabelled BoB (BCTS + reg-EM adjusted prob>=0.8, cap 0.3*prior*N per class, weight=prob) | 0.3563 | 0.3709 | research .14->.18, rendezvous .31->.33. CAVEAT: PL came from e05 fold-averaged models that saw val labels -> weak leak; honest per-fold PL run = e08 | pending e08 |
| e08_plfold | HONEST per-fold PL: each fold's own model labels unlabelled BoB (same rule), then retrain; ~2.4k PL/fold; uses B feature file updated 00:24 (515 feats) | 0.3515 | 0.3698 | vs leaky e07 0.3563/0.3709 -> the e07 gain was mostly leakage. Honest PL ~neutral on OOF (+0.001); its value would only show on BoB | keep as option (neutral) |
