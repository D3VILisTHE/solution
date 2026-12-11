# A_kinematics experiment log
OOF = 5 shared folds, macro-F1 vs noisy labels. "nested" = per-class prob weights tuned on the other 4 folds, applied to held-out fold (honest). "insample" = weights tuned on all OOF (optimistic).

## EDA findings (important)
- Motion "templates" are crisp and shared across classes. Template = (slow<0.5kn | loiter 0.5-1.5 | fishing-status ~3.4kn | steady mid-speed ~4.6kn research-type | 8.2kn / purse-seine variable | transit 10-15kn).
- Within the trawl-licensed fishing template, trawling/longlining/research_survey/mpa/unlicensed are kinematically indistinguishable (pairwise AUC ~0.49-0.53 on all 230 features + registry). Research-vessel 4.6kn template is labelled mostly `trawling` (1915) not `research_survey` (330). Longline-licensed 8.2kn template -> purse_seining 1040 / longlining 807.
- Slow group: rendezvous_wait = 0.1kn, nav_status 1, terrestrial reception, near shore; at_anchor/drifting/fuel_transfer = 0.8kn loiter offshore (AUC 0.62-0.77 between them). drift is NOT aligned with current_dir.
- gps_spoofing: only ~23% show any spoof signature (jumps/implied speed/T reception far offshore); rest look like transit. cargo vs tanker transit nearly inseparable (AUC 0.59).
- going_dark: only top ~15% have distinctively long gaps; coverage gaps up to 20h are common in all classes.
- DOMAIN SHIFT (critical): in BoB, fishing template sog 3.4->2.7, research template 4.6->3.7 (and sog noise 0.13->0.27, more turning), transit 12.0->10.1; 8.2kn, purse-seine and slow templates unchanged. Ping density 0.7x with heavier gap tail, rot noise higher, vessels shorter.

## Experiments
| id | change | OOF raw | OOF nested-w | insample-w | decision |
|---|---|---|---|---|---|
| e01_base | 235 kinematic feats + vessel type/length/GT, LGBM lr0.05 leaves31 balanced | 0.3190 | 0.3546 | 0.3598 | baseline |
| e02_alq | + per-template quantile mapping of BoB features to AS units (unsupervised, test+unlabelled), A_template feature | 0.3209 | 0.3510 | 0.3580 | KEEP for test (OOF unchanged by design; test predictions per template now consistent with train label-template mapping: e.g. test research-template -> trawling 1598 vs base model's research_survey 1258) |
| AV | adversarial AUC train vs test: raw 0.9999 (top: gap_gt1h, dt_p90, dt_2nd); thinned train 0.997; per-template quantile-aligned 0.997 but univariate max AUC drops 0.92 -> 0.64 (remaining = label shift + joint structure). | | | | info |
| e03_lr02_l15 | LGBM lr0.02 leaves15 | 0.3010 | 0.3560 | 0.3623 | keep |
| e04_tok | + movement-token TF-IDF(1-2gram) -> SVD24 | 0.2988 | 0.3578 | 0.3648 | keep (+0.002) |
| e05_l7_md100 | leaves7 min_data100 ff0.3 lr0.03 | 0.2784 | 0.3588 | 0.3631 | keep |
| e06_cp | + change-point/phase features (best sog split, before/after nav status, thirds, ns2 onset) | 0.2808 | 0.3602 | 0.3631 | keep |
| e07_cat | CatBoost depth6 lr0.08 on e06 feature set | 0.2648 | 0.3565 | 0.3608 | blend only |
| blend e06+e07 | equal avg | 0.2728 | 0.3608 | 0.3634 | marginal (+0.0006) |
| e08_bctx | e06 + B_context side-table features (licence/zone/port-call/registry/dest/draught; B's kinematic cols excluded) per monitor | 0.2900 | 0.3750 | 0.3820 | KEEP (+0.015) |
| e09_cat_bctx | CatBoost on e08 features | 0.2664 | 0.3724 | - | blend |
| blend e08+e09 1:1 | | 0.2797 | 0.3806 | 0.3841 | KEEP (best) |
| blend e08:2+e09:1 | | 0.2836 | 0.3788 | 0.3850 | drop |
| e10_noise_s3 | e08 + down-weight (x0.3) train rows with OOF p(label)<0.05 (from e08) + 3 LGBM seeds | 0.2889 | 0.3779 | 0.3829 | marginal (+0.003 over e08) |
| blend e10+e09 | | 0.2784 | 0.3799 | 0.3846 | drop |
| blend e10+e08+e09 | | 0.2832 | 0.3808 | 0.3840 | DROP despite +0.0002: its tuned weights dump the ambiguous fishing template into research_survey (18.5% of OOF preds, 23% of test vs 4.4% true) -> fragile under test class-mix shift |
| FINAL | blend e08 LGBM + e09 CatBoost 1:1, per-class weights tuned on OOF | 0.2797 | **0.3806** | 0.3841 | saved oof.parquet / test_probs.parquet / submissions/A_kinematics_0.3806.csv |

Plateau: last ideas (CatBoost, blends, noise weighting, seeds) each < +0.003. Stopping.
Note on weights: OOF-optimal weights deliberately over-predict unlicensed_fishing (~7.7% OOF / 8.8% test vs 2.8% true) because kinematics can't separate it from other fishing-template classes; the share is the same on OOF and test, so it is not a shift artefact. Downstream blend should prefer B's probabilities for mpa/unlicensed.
