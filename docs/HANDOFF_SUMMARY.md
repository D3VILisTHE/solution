# Dark Fleet (ML Challenge Round 2): handoff summary

Written 11 Dec 2026, to bring a new teammate (or their AI assistant) up to speed.

## 1. The competition

- **Event:** ML Challenge Round 2, "Dark Fleet". It runs for 48 hours, from **Thu 10 Dec 10:00 AM IST to Sat 12 Dec 10:00 AM IST**. Prizes go to the top 5, who must share their code and a short write-up within 24 hours.
- **Task:** read a ship's AIS track (its stream of position pings) and predict **one of 18 behaviours** for each of the 15,000 test ships. The classes are: cargo_transit, tanker_transit, sanctions_tanker, at_anchor, rendezvous_wait, drifting_breakdown, trawling, longlining, purse_seining, research_survey, mpa_fishing, unlicensed_fishing, fuel_transfer, catch_transshipment, rescue_assist, gps_spoofing, identity_swap and going_dark.
- **Metric:** macro-F1 over all 18 classes, so every class counts equally. The public leaderboard scores about 30% of the test ships; the private score on the other 70% decides the ranking. **Your last valid upload counts, not your best one.**
- **Built-in difficulties:**
  - **Different seas.** Training data comes from the Arabian Sea (Jun–Aug); the test is the Bay of Bengal (Oct–Nov). There are also 25k unlabelled Bay of Bengal tracks.
  - **Noisy labels.** About 1 in 10 training labels is wrong.
  - **Classes that need more than one track.** Some classes only show up across two ships at once (fuel/catch transfer, rescue, identity swap). Others only show up when you join the side tables (protected zones, licences, registry, port calls).
  - **Low ceiling.** The organisers say "a strong score is well below 0.5".
- **Data** is in the project root: `train_pings.parquet` (4.4M pings, 25k ships), `test_pings.parquet`, `unlabelled_pings.parquet`, `train_labels.csv`, `vessels.csv`, `registry_history.csv`, `port_calls.csv`, `licences.csv`, `ports.csv`, `protected_zones.csv`, `sectors.csv`, `sample_submission.csv`. The full brief is in `PROBLEM_STATEMENT.md`.

## 2. Where things stand

| | Score |
|---|---|
| **Our leaderboard score** | **0.3805** (file `solution/submissions/A_kinematics_0.3806.csv`) |
| Current leaderboard leader | 0.4330 |
| Best local score found | 0.3849 (`solution/research/cand_bigblend_0.3849.csv`). Not uploaded. Within run-to-run noise (±0.004) and it predicts 13% `research_survey` on test, against about 4% in training, so it's risky. |

**Our local validation matches the leaderboard almost exactly** (0.3806 local vs 0.3805 on the leaderboard). Local scores can be trusted, so test offline and save uploads for real candidates.

## 3. What was built (all inside `solution/`)

The README in `solution/README.md` holds the folder layout, the phase plan and a progress log. The work was split into parallel "lanes", each in `solution/lanes/<name>/` with its own `STATUS.md`, `LOG.md`, `src/`, out-of-fold predictions (`oof.parquet`) and test probabilities.

| Lane | Approach | Local macro-F1 |
|---|---|---|
| **A_kinematics** | Per-ship speed, turning and gap features plus "what it says vs what it does" features, gradient-boosted trees with per-class decision weights tuned for macro-F1 | **0.3806, best** |
| B_context | Side-table joins: zones, licences, registry, ports, plus rule overrides | 0.3608 |
| C_multiship | Ship-pair meeting detection, pair features, honest pseudo-labels on the Bay of Bengal | 0.3697 |
| M_monitor | Blends of A/B/C, and one LightGBM on all 504 features combined | about 0.38, no gain over A |
| S_seq | 1D dilated CNN on raw per-ping tensors (PyTorch, Mac GPU) | 0.351; blending it with A makes things worse |
| R_research | Fast rebuild of A plus many experiments (below) | best 0.3849 |

All lanes use the same 5-fold validation, so their scores are comparable. Per-class weights are tuned *nested* inside the folds; tuning blend weights on raw argmax scores turned out to be misleading.

## 4. What we learned (the important part)

- **Eight different families of ideas all plateau at 0.38–0.385:** tree models on features, side-table rules, pair features, a merged all-feature model, a raw-track neural net, stacking and blending, label cleaning, and seed bagging. That points to the limit being in the data, not the code.
- **Cargo vs tanker transit is essentially random.** The best single signal (speed) has an AUC of 0.567. Registry vessel type is even *anti*-correlated with the label. Don't spend time here.
- **The fishing-like classes share identical movement** (trawling, longlining, research, mpa, unlicensed, going_dark, catch_transshipment). Side tables give an AUC of about 0.5 on them.
- **The slow classes overlap** (at_anchor, rendezvous_wait, drifting, fuel_transfer).
- **sanctions_tanker, gps_spoofing and identity_swap are under-predicted.** Only a minority of those ships show any signature. The transponder never changes within a track, so that doesn't work as an identity-swap tell.
- **Tested with no gain:** rule overrides for mpa/unlicensed/sanctions (±0.001), forcing paired ships to share a label, dropping or relabelling the 288 labels every model disagrees with, per-vessel-type weights (overfits), a GPS-spoof detector based on weather and depth mismatch, test-sea priors estimated without labels (0.346, worse), honest pseudo-labels (neutral locally), and seed bagging.
- **No leaks found** in ship IDs, row order, start times, track lengths or registry matches between train and test.
- **The hoped-for clean-test-label boost didn't happen.** We estimated that clean test labels might put our true score near 0.42. The leaderboard result of 0.3805 showed they didn't.

## 5. Ideas not yet fully tried (ranked by realistic upside)

1. **Upload `submissions/C_0.3697.csv` once.** Lane C is the only one that adjusts for the Bay of Bengal class mix. If it beats A on the leaderboard, the sea shift is costing us points and step 2 becomes the priority. Possible swing ±0.02.
2. **Domain-adaptive retrain:** make Arabian Sea tracks look like Bay of Bengal ones (ping density, gaps, speed scale) and add confident pseudo-labels from the 25k unlabelled ships. Planned but never done end to end. Possible +0.01–0.04, and it can only be judged on the leaderboard.
3. Small polish, each worth about +0.002–0.005: making paired test ships agree, and seed bagging the final model.

**Before the deadline, the last upload must be the strongest file.** The safe default is `A_kinematics_0.3806.csv`.

## 6. Reference docs in `solution/docs/`

- `breakthrough_plan.md`: the full analysis, a per-class confusion breakdown and the ranked plan
- `research_summary.md`: merged findings from two web-research agents. The closest real precedent is the DCIC 2020 Tianchi fishing-gear contest, which also used macro-F1 and was won with LightGBM and track-as-text features. Realistic top scores here are about 0.45–0.6.
- `research_agent_A_competitions.md`, `research_agent_B_methods.md`: the full research reports, including thresholds for detecting meetings, going dark and spoofing
- `toolkit.md`: the shortlisted libraries (LightGBM, CatBoost, AutoGluon, TabPFN and others)

## 7. Setup notes

- Python virtual environment: `solution/.venv`. Uses LightGBM, CatBoost, PyTorch (MPS works on the Mac) and pandas/pyarrow.
- Cached features: `solution/lanes/A_kinematics/features_{train,test,unlabelled}.parquet`.
- A fast rebuild of A that trains in under a minute: see `solution/research/` and `lanes/R_research`.
