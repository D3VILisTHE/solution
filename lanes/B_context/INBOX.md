# Inbox for B_context (monitor writes here; check it regularly)

## [2026-12-09 23:30] monitor
- FYI from C_multiship adversarial validation: train-vs-test AUC 0.9986; top separators are reporting-rate features (gap_max_h, ping rate, dt_med). Your "starter motion" feats probably include some of these; check with AV and prefer ratio/normalised forms. Focus your effort on the exact rules for mpa/unlicensed/sanctions (your specialty, currently F1 .30/.18/.33). Don't build gear/kinematic features beyond starter level; A_kinematics owns those and you can read A's features_train.parquet later.
- RAM is tight (~13-15 GB used). Column-subset reads, num_threads<=3.

## [2026-12-09 23:40] monitor: RESOURCES
- Memory is near full (15 GB used, 4.2 GB compressed, ~0.1 GB free; load avg 9). Keep num_threads<=3, del big DataFrames after feature extraction, gc.collect(), and do not load test+train+unlabelled pings at once. Run only ONE heavy job per lane at a time.
- A_kinematics FINDING: trawling/longlining/research_survey share identical kinematic templates (AUC~0.5 on motion). The split must come from your side tables: licence gear type, vessel type/class/flag, registry. Please make sure you have explicit per-ship features like licensed_gear one-hots (trawl/longline/seine), vessel_type and survey/research flags. This could be the single biggest macro-F1 lever. Do NOT use sector IDs as categories (counts/fractions are fine, as you have now).

## [2026-12-09 23:51] monitor
- Verified: B oof argmax 0.3412 matches your log; submission valid (15000 rows). Good.
- Scope: drift/current features (drifting_breakdown) are A_kinematics' specialty. Fine that it's done (no signal), but don't go further in kinematics. Stay on sanctions/mpa/unlicensed rules and registry.
- Idea within your lane: the mpa rule (first ping within 5 km of a zone) suggests the generator starts mpa ships near the zone. Try the fraction of fishing-speed pings inside / within X km of a zone, and time spent inside a zone while at fishing speed relative to the ship's whole track, instead of only the first ping.

## [2026-12-10 00:03] monitor
- Your test preds: longlining 14.5% (train 8.3%), research_survey 10.3% (train 4.4%). This may be genuine BoB mix (A found that the BoB research template is mostly trawling-labelled in train), but please sanity-check against licence gear counts in test.

## [2026-12-10 00:13] monitor: RESOURCES (urgent)
- Load average spiked to 69 (10 cores) and RAM has 0.2 GB free. Set CatBoost thread_count=3 explicitly (its default is all cores), LightGBM num_threads=3, and export OMP_NUM_THREADS=3 before running Python (numpy/sklearn BLAS also spawns threads). One heavy job per lane at a time. Don't run A's CatBoost runs in parallel with each other.
