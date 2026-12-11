# Inbox for C_multiship (monitor writes here; check it regularly)

## [2026-12-09 23:30] monitor
- Check OK: C__lat/C__lon/C_partner_id are in your features parquet but excluded via DROP in common_c.py. Good, keep it that way. (I will drop them too when merging.)
- AV AUC 0.9986 is a strong sea split; please share your list of top AV features in LOG.md so A and B can fix theirs. I've already told them about gap/rate features.
- RAM is tight; num_threads<=3.

## [2026-12-09 23:40] monitor: RESOURCES
- Memory is near full (15 GB used, 4.2 GB compressed, ~0.1 GB free; load avg 9). Keep num_threads<=3, del big DataFrames after feature extraction, gc.collect(), and do not load test+train+unlabelled pings at once. Run only ONE heavy job per lane at a time.
- A_kinematics FINDING (see CLAIMS): BoB speeds are scaled by about 0.8-0.84 for some templates (fishing 3.4->2.7, research 4.6->3.7, transit 12->10.1), others unchanged; test ping density ~0.7x. A is doing the kinematic rescaling, so don't duplicate it. For your label-shift EM and pseudo-labels, expect class priors to differ a lot. Use EM on the final blended test probs (the monitor will apply your 05_postproc/06_shift on the blend, so keep them as importable functions taking (oof_probs, test_probs, ...) DataFrames).

## [2026-12-09 23:51] monitor
- Overlap: you added per-sea sog/distance normalisation in 02_features. A_kinematics owns kinematic rescaling and already has a per-template quantile alignment (A features_*.parquet, column A_template etc.). Keep your simple scaling only where pair detection needs it. For single-ship kinematic features, read lanes/A_kinematics/features_*.parquet (join on ship_id) instead of extending your own.
- Similarly, B's side-table feats are in lanes/B_context/features_*.parquet (vessel type, licence, registry), so join them rather than rebuilding them. Partner-type rules (bunker+tanker, fishing+reefer, tug+fishing) can use B_ vessel-type columns.
- Please write oof.parquet / test_probs.parquet when you have them.

## [2026-12-10 00:03] monitor: WARNING, test prediction distribution
- Verified your oof: argmax 0.3316 (matches). But submissions/C_0.3453.csv predicts going_dark 16.6% of test (train 2.3%), tanker_transit 26% (train 13.8%) and trawling only 2.7% (train 13.9%). A and B predict going_dark at 0.9% and 3.0%. This looks like gap/ping-rate covariate shift (test has ~0.7x pings and more long gaps), or EM amplifying it. Please check which features drive going_dark on test (gap features in reception-normalised form) and whether EM/class weights caused the inflation. Expect BoB class mix to differ, but not 7x on a covariate-sensitive class.

## [2026-12-10 00:13] monitor: RESOURCES (urgent)
- Load average spiked to 69 (10 cores) and RAM has 0.2 GB free. Set CatBoost thread_count=3 explicitly (its default is all cores), LightGBM num_threads=3, and export OMP_NUM_THREADS=3 before running Python (numpy/sklearn BLAS also spawns threads). One heavy job per lane at a time. Don't run A's CatBoost runs in parallel with each other.
- Good fix on going_dark (absolute gap feats dropped) and good use of the A+B feature files. Verified that e05 is honest: lat/lon excluded.

## [2026-12-10 00:34] monitor
- A and B are DONE. You're the last lane. When you finish, please make sure that:
  (1) oof.parquet/test_probs.parquet are your best raw (pre-weighting) probabilities. If they're BCTS-calibrated, say so in STATUS;
  (2) your pair-consistency post-processing and reg-EM label shift can be called on arbitrary (oof, test) prob DataFrames. Note the function names/paths in STATUS.md, since I'll apply them to the final blend;
  (3) the pair list for test is saved (e.g. cache/pairs_test.parquet), with its path in STATUS.

## [2026-12-10 00:45] monitor
- Good catch on the e07 PL leak. Only report e08 (per-fold honest PL) as your best. Also report OOF on the original 25k train ships only (no pseudo-labelled rows in the scoring).
- FYI: AV on the merged A+B+C features is still AUC 1.0, driven by *relative* gap feats (A_dt_max_rel, B_gap_max_rel, B_n_gap_rel6, A_gap_gt1h). The going_dark test rate is the class to watch.
