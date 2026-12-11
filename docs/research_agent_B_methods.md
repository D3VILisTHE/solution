# Research Agent B: Domain science and ML methods for Dark Fleet

Scope: what the published literature and domain sources say about each behaviour family, turned into features for our 18 classes, then the ML-method findings (noisy labels, domain shift, macro-F1). At the end is a realism check on the 0.99 target.

Verification notes:
- "Verified" means I read the thresholds in the source text myself (full text, or a fetched page).
- "Reported" means the figure comes from a summary or a search snippet only.
- Because the challenge is synthetic, the organisers' generator may not use the published thresholds. Treat every threshold below as a starting point and calibrate it on train using per-class feature distributions. Prefer features that are continuous and threshold-free (for example "max contiguous hours with another ship within d metres") over hard rules.

---

## 0. Ranked summary (expected gain for macro-F1)

| Rank | Finding | Classes helped | Why it ranks here |
|---|---|---|---|
| 1 | **Pairwise encounter features** (GFW encounter: <500 m, >=2 h, both <2 kn, >10 km from anchorage), plus the partner's vessel type | fuel_transfer, catch_transshipment, rescue_assist, rendezvous_wait, sanctions_tanker | Three classes are "both ships" by definition. A partner join is the only clean way to separate them, and these classes are probably near zero F1 without it. |
| 2 | **Gap features normalised by local reception** (Welch 2022: gap >=12 h, >50 nm offshore, cell reception >10 pings/day, >=14 positions in the 12 h before the gap) | going_dark (vs coverage gaps), sanctions_tanker | A plain "max gap" feature confuses going_dark with satellite-only coverage. That confusion gets worse in the new region. |
| 3 | **Kinematic consistency** (implied speed vs reported sog, position jumps, distance-vs-time residuals, repeated identical values, geometric shapes) | gps_spoofing, identity_swap | Cheap features, and very discriminative for synthetic injections. |
| 4 | **Within-track static-field change points** (dims, ais_class, firmware, draught, destination, rssi level/receiver mix) combined with a track jump at the same time | identity_swap | The swap is defined as a mid-track discontinuity. Static fields should break exactly at the swap. |
| 5 | **Gear signatures**: speed-band occupancy, turning-angle stats, straightness, loop/circle detection, day/night activity | trawling, longlining, purse_seining, research_survey | These are well established (de Souza 2016; Kroodsma 2018). |
| 6 | **Spatial-rule joins** (point-in-polygon for MPAs; licence validity by sector, date and gear) computed only on fishing-like pings | mpa_fishing, unlicensed_fishing | These classes are defined by rules. Computing the rule as a feature is nearly an oracle, if fishing pings can be identified. |
| 7 | **Registry / ownership risk features** (flag changes, name changes, no IMO, age >=15 y, recent port calls, destination blank or odd) | sanctions_tanker | Matches the OFAC 2020 / Windward indicator lists. Likely shift-robust because they are not kinematic. |
| 8 | **Label-shift correction** (EM/BBSE prior re-estimation on the 25k unlabelled + test BoB ships) and per-class threshold/bias tuning for macro-F1 | all, especially rare classes | Organisers state the class mix changes. Macro-F1 is very sensitive to rare-class decision thresholds. |
| 9 | **Noisy-label handling** (confident learning / cleanlab pruning, or OOF-based relabel, then retrain) | all | 10% noise. Typical gain is modest for GBDT (about +1 to 3 points), but cheap. |
| 10 | **Domain-robust features and covariate-shift handling** (relative/normalised features, weather-conditioned features, adversarial validation, pseudo-labelling on BoB unlabelled data) | all | Protects against a large train-to-test drop. |

---

## 1. Fishing gear: trawling / longlining / purse_seining / research_survey

### de Souza et al. 2016, PLoS ONE, "Improving Fishing Pattern Detection from Satellite AIS Using Data Mining and Machine Learning" (verified, full text)
URL: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0158248

**Trawl**
- 2-state HMM using speed as the only observation.
- Trawling is "slow, steady speeds between 2.5 and 5.5 knots".
- Accuracy is about 84 to 88%.
- Trawl hauls last a few hours (about 3 to 5 h typical; reported).

**Longline**
- Speed alone does not separate fishing from non-fishing for longliners.
- Method: resample the track to fixed intervals, segment it (Lavielle, K=70), and compute the mean cosine of the relative turning angle per segment. |mean cos| > 0.8 means straight, which is labelled non-fishing.
- First-passage-time variance (Var(log FPT) <= 0.1 means non-fishing) and a utilisation-distribution step refine the result by about 1 to 2%.
- Setting happens at slightly below steaming speed. Hauling reverses back along the line.
- Median set duration is 6.5 h. Accuracy is about 83%.

**Purse seine**
- Fishing is daylight only (solar position).
- Speed <= 2.5 kn after a fast encircling run at about 10 kn. A set (net closure through bailing) lasts "one to several hours".
- Points within 10 km of shore were excluded.
- Accuracy is about 97%.

### Kroodsma et al. 2018, Science, "Tracking the global footprint of fisheries" (verified from the paper text)
URL: https://www.science.org/doi/10.1126/science.aao5646
- Two 1D CNNs over AIS sequences: a vessel-class CNN (about 95% accuracy) and a per-position fishing CNN (>90% accuracy).
- Average trip lengths differ by gear: longliners travel far, purse seiners average about 750 km, and trawlers stay shorter and more coastal.
- Strong weekly/holiday effects (Chinese fleet).
- This supports 1D-CNN-on-pings as a viable second model, but GFW trained on very large data. With 25k noisy ships, GBDT on features is the safer primary model.

### GFW descriptions and the GIST paper (reported)
- GFW descriptions (https://globalfishingwatch.org/?p=443): purse seiners "travel quickly in a tight circle". Longliner tracks are "spikey, tracing the same line again and again".
- GIST (AAAI 2025, https://ojs.aaai.org/index.php/AAAI/article/view/35056) turns trajectories into spatio-temporal images to classify trawl, purse seine and longline. I could not read the full text because the page blocked bots.

### Features to build
1. **Speed-band occupancy.** Fraction of pings and hours in [0, 0.5), [0.5, 2), [2, 2.5), [2.5, 5.5), [5.5, 8), [8, 12) and >12 kn. Trawl concentrates in 2.5 to 5.5. Purse seine is bimodal (a <=2.5 kn set right after a burst of about 10 kn). Longline has a broad mid-range for setting and slow hauling.
2. **Turning geometry.**
   - Mean and variance of cos(turn angle) over fixed time windows (for example 1 h and 6 h).
   - Fraction of straight windows (|mean cos| > 0.8).
   - Cumulative heading change per window. Values above 360 deg inside a radius under about 1 km indicate a loop, which is the purse seine circle.
   - Count of closed loops, from a self-intersection or return-to-start test within 1 to 3 h.
   - Radius of gyration per window.
3. **Back-and-forth pattern.** Count heading reversals (|delta cog| > 150 deg) and measure how much the track re-traces itself, for example the fraction of positions within X m of an earlier position at least 2 h before. This targets longline hauling and research-survey lawnmower patterns.
4. **Research survey.** Long straight parallel transects with regular spacing and constant speed are expected. Useful features: the dominant-heading histogram (two opposite peaks) and the spacing between transects.
5. **Diel pattern.**
   - Ratio of slow-speed time by day vs night (`is_night` is given).
   - Purse seine activity should be daytime.
   - Longline setting is often at night or dawn (a domain claim, not verified for this generator).
   - Trawling runs around the clock.
6. **Track-scale features.** Trip extent, max distance from shore and from port, and depth at fishing pings (trawl relates to the shelf and depth_m).

---

## 2. Encounters, transshipment, STS fuel transfer, rescue/tow, rendezvous_wait

### Miller et al. 2018, Frontiers in Marine Science, "Identifying Global Patterns of Transshipment Behavior" (verified)
URL: https://www.frontiersin.org/articles/10.3389/fmars.2018.00240

**Encounter**
- Two vessels within **500 m**, for **>=2 h**, both at **<2 kn**.
- Located **>=10 km from a coastal anchorage**.
- An anchorage is a cell where >=20 unique vessels were stationary for >=12 h.

**Loitering (single carrier)**
- Speed **<2 kn** for **>=8 h**, **>=20 nm offshore**.
- This captures the "rendezvous_wait"-like case where the partner is not visible.

**Track segmentation**
- Tracks are split when implied speed is unrealistic or the gap is >24 h.

### Skylight (Allen AI) standard rendezvous (verified page)
URL: https://support.skylight.global/en_US/standard-rendezvous
- Rule: **<=250 m, >=30 min, both <4 kn, >10 km from coast**. Gear buoys are excluded.

### Towing and assist (reported)
- AIS nav_status **11** means towing astern and **12** means pushing ahead or alongside. Ship types 31, 32 and 52 are tow/tug types. Source is the USCG AIS guide summary via search.
- Tugs average **1 to 4 kn** (Barcelona study, reported).
- TU Delft thesis on tug-assist detection via pair interaction modelling: https://repository.tudelft.nl/record/uuid:5f7aa4dc-19fb-4906-b2cf-ed379faa7827

### Welch 2022 (verified)
- Loitering by reefers is the top driver of AIS disabling by squid jiggers.
- More than half of the jigger disabling events were within reach of a loitering reefer.
- This is a direct domain link between going_dark and catch_transshipment.

### Features to build (pairwise join is mandatory)
1. **Candidate pairs.** Use a spatio-temporal grid join on time-binned positions (for example 10-min bins, cells about 0.01 deg). For each ship, keep the top-k nearest neighbours over time.
2. **Per-ship encounter features** for the best partner:
   - Max contiguous duration within 250 m, 500 m and 1 km.
   - Mean and min separation.
   - Both-slow fraction (<2 kn, <4 kn).
   - Distance from shore and from the nearest port or anchorage at the event.
   - Number of distinct partners.
3. **Partner attributes**, taken from the vessels table and the partner's predicted behaviour:
   - Fishing + reefer pair means catch_transshipment.
   - Tanker + tanker (or tanker + bunker) means fuel_transfer.
   - Tug/SAR + any vessel, especially when one is drifting_breakdown-like or has a 0-speed period before the encounter, means rescue_assist.
3b. **Motion coupling during the encounter.** Tows and assists move together at a non-zero speed (1 to 6 kn) with matched cog and a stable along-track offset. STS transfers are near-stationary or drifting side-by-side (<1 kn, separation < about 100 m). Transshipment is similar, but tends to happen farther offshore and near fishing grounds. Useful features: velocity correlation between the pair, relative bearing stability, and nav_status values 11/12 or 1 ("at anchor") during the event.
4. **Rendezvous_wait vs at_anchor.**
   - rendezvous_wait is loitering at <2 kn for >=8 h offshore, with nav_status "under way" and often drift. A partner may or may not appear.
   - at_anchor is near ports/anchorages, shallow, nav_status 1, with very low positional dispersion.
   - drifting_breakdown has a drift vector aligned with current_dir/current_speed, heading uncorrelated with cog, possibly nav_status 2 ("not under command"), and a long duration.
   - Feature: correlation of the displacement vector with the current vector and the wind.
5. **"Both ships" consistency post-processing.** If ship A is predicted as fuel_transfer with partner B, raise B's probability of the same class. Pair-level label propagation makes predictions within a pair consistent.

---

## 3. Going dark vs coverage gaps

### Welch et al. 2022, Science Advances, "Hot spots of unseen fishing vessels" (verified)
URL: https://www.science.org/doi/10.1126/sciadv.abq2109 (OA: https://escholarship.org/uc/item/3xs2q931)

**Filters**
- Gap **>=12 h**. Shorter gaps are confounded by how many satellites are overhead.
- Gap starts **>50 nm from shore**, to avoid near-shore interference and the terrestrial-to-satellite handover.
- Cell's predicted satellite reception quality **>10 positions/vessel/day**, mapped at 1 deg and interpolated to 0.25 deg.
- The final rule was chosen by F0.5 against exactEarth labels: **>=14 positions in the 12 h before the gap**. Results: F0.5 = 0.739, precision 0.86, FPR 3.7%.

**Drivers** (boosted regression trees, mean AUC 0.83)
- Reefer loitering (49% importance overall).
- Distance to shore, with a peak at about 200 nm, the EEZ boundary.
- Gear: tuna purse seines had the most time obscured (up to 21%), then squid jiggers (7%), then longline and trawl (5%).

### GFW gap docs (reported)
- "Naive gaps" are any gap >6 h. Disabling is the filtered subset.
- Source: https://globalfishingwatch.org/our-apis/documentation/docs/v3/general-api-doc/data-caveats

### Features to build
1. **Gap list per ship.** Duration, start and end distance from shore, depth, and whether the start is >50 nm offshore.
2. **Pre-gap ping density.** Number of positions in the 6 h and 12 h before the gap (>=14 in 12 h means the transmitter was healthy, so a gap is suspicious). Also the receiver mix (T vs S) and mean rssi before the gap.
3. **Reception-normalised gap score.**
   - Build a reception map from all ships, train + unlabelled + test, per region: pings per vessel per hour per (cell, receiver type).
   - Expected pings in the gap = gap duration x local reception rate. Score = -log P(0 pings | Poisson(expected)).
   - This is the most important going_dark feature and is naturally domain-adaptive, because the map is computed on Bay of Bengal data for test.
4. **Gap displacement.** Distance between gap endpoints / duration gives the implied speed. Going dark with a plausible speed (vessel kept moving) differs from a spoof jump, which is impossible. Also record whether the gap endpoints are near another ship (transshipment while dark).
5. **Gap location context.** Near an EEZ-like boundary, sector boundary, MPA, or another ship's loiter location.
6. **rssi trend before the gap.** A gradual fall means drifting out of terrestrial range (coverage). A sudden stop at high rssi means switched off.

---

## 4. GPS / position spoofing

### Sources
- **SeaSpoofFinder** (arXiv 2602.16257, verified HTML: https://arxiv.org/html/2602.16257v1).
  - Stage 1 flags consecutive positions whose jump distance and implied speed exceed maxima. It discards jumps that are purely N-S or E-W (bit errors), zero coordinates, and invalid UTC seconds >59.
  - Stage 2 requires several ships jumping to the same target: previous positions within about 10 km, new positions within about 10 m. That stage covers third-party GNSS spoofing.
  - Spoofed targets are smooth circles or fixed points.
- **Lloyd's List Intelligence, "A guide to spoofing spotting"** (verified): https://www.lloydslistintelligence.com/thought-leadership/blogs/a-guide-to-spoofing-spotting
  - Repeated identical sog/cog/heading for **>2 h** while "moving" is a red flag.
  - Box-shaped or circular geometric tracks.
  - Gaps at the switch between real and fake tracks.
  - Several ships on one berth.
- **Wide-area GNSS spoofing detection with Kalman filter + ST-DBSCAN** (arXiv 2603.11055): https://arxiv.org/abs/2603.11055
- **Reported speed vs coordinate-derived distance check** (Haversine): https://arxiv.org/pdf/2202.01000

### Features to build
1. **Implied-speed outliers.** Haversine distance / dt between consecutive deduplicated pings. Features: max, p99, and count above 30, 50 and 100 kn. Also the residual |implied - reported sog|, with median and p95.
2. **Dead-reckoning residual.** Predict the next position from the previous lat/lon + sog + cog + dt, then compute the error in metres normalised by dt. A spoofed segment has internally smooth kinematics but breaks at the segment edges. A rolling median of the residual separates those edges from GPS noise.
3. **Jump-and-return.** A large jump followed by a return to the original trajectory within N hours, which marks a fake segment that is part of the track.
4. **Physical inconsistency.**
   - Positions on land (dist_shore_km < 0, or depth_m >= 0 where it should be sea).
   - depth_m inconsistent with draught.
   - cog vs track bearing disagreement while sog > 3 kn.
   - heading vs cog disagreement at speed (spoofers rarely simulate heading).
5. **Geometric regularity.** Circle fit residual (perfect circles), constant rot, and the fraction of exactly repeated sog/cog/heading values.
6. **RSSI vs position.** For terrestrial pings, rssi should fall with distance to the nearest coastal receiver. Fit rssi ~ f(dist_shore) on train and use the residual. Spoofed positions far from where the radio actually is give a large residual and a rssi level that does not change with the claimed position. Also flag a receiver type that is impossible for the claimed position (terrestrial reception >100 km offshore).

---

## 5. Identity swap / MMSI manipulation

### Sources
- **"Multiple MMSI on a single vessel" detection** (IEEE Access 2023; reported via DOAJ: https://doaj.org/article/8c11558c12e24005b317029c3c7eacb2). Track similarity threshold 0.7, distance 2.7 nm, time 3 s; 92% accuracy.
- **Rules-first identity anomaly baseline** (BIO Web of Conferences 2026): https://www.bio-conferences.org/articles/bioconf/abs/2026/09/bioconf_srcm2025_08003/bioconf_srcm2025_08003.html. Covers cloned MMSI and spatiotemporal identity collisions.
- **Park et al. 2023, Science Advances**, "Tracking elusive and shifting identities of the global fishing fleet" (https://www.science.org/doi/10.1126/sciadv.abp8200). Covers reflagging and identity changes in registries. This connects to `registry_history`.

No paper I found uses static-field change points specifically, so the method below is domain reasoning. In a synthetic swap it is very likely the strongest signal.

### Features to build
1. **Change-point features on static and semi-static fields.**
   - Number of distinct values over time of dim_bow, dim_stern, ais_class, firmware and draught, plus the number of switches.
   - Whether the values form two contiguous blocks (one switch point) rather than flicker. Flicker suggests noise, a clean switch suggests a swap.
2. **Kinematic jump at the switch time.** Large implied speed, or a gap, at the same time as the static change.
3. **Behaviour-regime change.** Speed and activity profile before vs after (for example, a fishing pattern then a cargo transit).
4. **Partner-ID matching.** Swaps label both IDs, so look for another ship whose static fields switch at the same timestamp, in reverse. Also look for two tracks whose positions cross or meet at that time; swaps usually happen during a meeting.
5. **Vessel-table mismatch.** Do the AIS-reported dims (dim_bow + dim_stern) match the vessels-table length before and after the change point? The post-swap half will not match.

---

## 6. Sanctions / dark-fleet tanker (sanctions_tanker)

### Sources
- **OFAC/State/USCG Sanctions Advisory for the Maritime Industry, 14 May 2020** (PDF): https://ofac.treasury.gov/system/files/126/05142020_global_advisory_v1.pdf. Lists these deceptive practices:
  - Disabling or manipulating AIS.
  - Physically altering vessel identification.
  - Falsifying cargo and vessel documents.
  - Ship-to-ship transfers, especially at night or in high-risk areas.
  - False flags and flag hopping.
  - Complex ownership.
- **Windward shadow fleet** (https://windward.ai/glossary/what-is-the-shadow-fleet/ and https://windward.ai/maritime-intelligence-operations-center/insights-shadow-fleet/; reported):
  - Tankers >20k dwt.
  - About 70% are aged >=15 y.
  - False-flag tankers average 22 y.
  - Indicators: STS operations, ownership and identity changes, first-time port visits, and AIS gaps coinciding with STS in open sea.
- **Lloyd's List spoofing guide**: mimicked port calls; tankers spoof positions near terminals while loading elsewhere.

### Features to build
1. **Registry:**
   - Count of flag changes and name changes overall and in the last 12 to 24 months.
   - Whether the current flag is a flag of convenience or unknown.
   - has_imo = 0.
   - Age (2025 minus year_built). Age >=15 y is a strong prior and >=20 y is stronger.
   - Owner size (the number of vessels per owner; single-ship shell owners are a risk).
2. **Port calls (90 d prior):**
   - Number of calls.
   - Calls at ports that are "sanctioned-like" in this synthetic world. Do not hand-label; learn the port's target-encoded sanctions rate on train with out-of-fold encoding.
   - Long time with no port call.
3. **Behaviour:**
   - Tanker with STS-like encounters.
   - Gaps near encounters.
   - Loitering offshore.
   - Draught change at sea (draught up or down without a port call) is a strong STS cargo signal.
   - Destination field blank, changing, or not matching the heading direction.
4. Most of these are **non-kinematic and probably transfer across regions** better than kinematic features. Expect sanctions_tanker vs tanker_transit to be one of the harder pairs and to rely heavily on them.

---

## 7. MPA fishing and unlicensed fishing (rule-defined classes)

There is no specific literature beyond GFW practice: GFW overlays fishing-effort rasters with MPA polygons and licence and authorisation lists. The research angle is that a **rule computed as a feature** almost always beats learning the rule implicitly.

1. **Fishing-ping mask.** Build it from gear heuristics (Section 1), or from a first-stage model predicting "fishing-like" per ping or window.
2. **mpa_fishing.** Hours and fraction of fishing-like pings inside any protected-zone polygon (shapely/geopandas point-in-polygon). Also the same for all pings, and the entry count.
3. **unlicensed_fishing.** For each fishing-like ping, test whether a licence exists for that (ship, sector box, date, gear). Features: fraction and hours of fishing pings with no valid licence; whether there is no licence at all; expired licence; wrong gear (licence gear vs the predicted gear); wrong sector.
4. These classes probably overlap with the base gear classes. A vessel that trawls inside an MPA is labelled mpa_fishing, not trawling. A hierarchical decision (gear first, then the rule check) may be more robust than a flat 18-way GBDT.

---

## 8. ML methods

### 8.1 GBDT on features vs deep sequence models
- **Grinsztajn et al. 2022**, "Why do tree-based models still outperform deep learning on tabular data?": https://arxiv.org/abs/2207.08815. GBDTs remain state of the art on medium-sized tabular data (~10k to 50k rows), which is our regime after per-ship aggregation.
- **Kroodsma 2018 / GFW** use 1D CNNs successfully, but trained on tens of thousands of curated vessels and billions of points.
- **Gear-classification CNN literature**: Kim & Lee 2020 (https://mdpi.com/2076-3417/10/11/4010); trajectory-feature ML in Pattern Analysis and Applications 2024 (https://link.springer.com/article/10.1007/s10044-024-01263-2).
- **Recommendation:**
  - Use LightGBM/CatBoost on rich per-ship features as the primary model.
  - Optionally add a small 1D-CNN/GRU over resampled (for example 10-min) ping sequences. Blend it in, or feed its OOF probabilities to the GBDT, mainly for gear classes.
  - Deep models are more prone to memorising noisy labels and region-specific patterns.

### 8.2 Noisy labels (~10%)
- **Confident Learning / cleanlab** (Northcutt et al., JAIR 2021): https://arxiv.org/abs/1911.00068.
  - Estimates the noise transition matrix from out-of-fold predicted probabilities, then prunes or reweights likely-mislabelled samples.
  - It is model-agnostic, so it works with GBDT OOF probabilities.
  - Practical recipe: 5-fold OOF probs, then `cleanlab.filter.find_label_issues`, then drop the flagged rows (or down-weight them to about 0.2), then retrain.
  - Do not prune the rare classes too aggressively. Cap removals per class.
- **Robust losses for neural models**:
  - Generalized Cross-Entropy (Zhang & Sabuncu 2018): https://arxiv.org/abs/1805.07836.
  - Symmetric CE (Wang et al. 2019): https://arxiv.org/abs/1908.06112.
  - Co-teaching (Han et al. 2018): https://arxiv.org/abs/1804.06872.
- **Important caveat.** If the *test* labels are also noisy at the same ~10% rate, no method can exceed about 0.9 accuracy against them. Cleaning train labels improves the model, but cannot fix noise in the evaluation labels.

### 8.3 Label shift (class mix changes in Bay of Bengal)
- **BBSE** (Lipton et al. 2018): https://arxiv.org/abs/1802.03916. Estimate the test class priors from the confusion matrix and the mean of the test predictions.
- **EM prior adjustment** (Saerens et al. 2002) plus bias-corrected calibration (Alexandari et al. 2020): https://arxiv.org/abs/1901.06852. This is the strongest simple choice in practice.
- **Recipe:**
  1. Calibrate the OOF probabilities (temperature or vector scaling).
  2. Run EM on the 25k unlabelled + 15k test BoB ships to get the new priors.
  3. Reweight the probabilities by p_test(y)/p_train(y).
  4. Then tune per-class thresholds.
- **Caveat.** Label-shift methods assume p(x|y) is unchanged. Here there is *also* covariate shift (weather, reporting, fleet), so treat the estimated priors as approximate and shrink them toward the train priors.

### 8.4 Macro-F1 optimisation
- **Lipton, Elkan & Narayanaswamy 2014**, "Optimal thresholding of classifiers to maximize F1": https://arxiv.org/abs/1402.1892. The F1-optimal threshold is half the achievable optimal F1. Calibrated argmax is not F1-optimal.
- **Recipe for multi-class macro-F1:** learn per-class additive log-prob offsets (coordinate ascent) on OOF predictions to maximise OOF macro-F1. Fit the offsets on OOF predictions from a *shift-simulating* validation (see 8.5), not random CV, or they will overfit to the train class mix.

### 8.5 Domain shift (Arabian Sea Jun–Aug to Bay of Bengal Oct–Nov)
- **Feature design matters most.**
  - Use relative and normalised features: speed relative to the vessel's own median, gap relative to the local reception map, rssi relative to the regional rssi~distance fit, and wind-conditioned drift.
  - Avoid absolute lat/lon, absolute rssi, and raw counts that depend on reporting rate. Resample to a fixed rate where possible.
  - Monsoon weather differs (SW monsoon Jun–Aug vs post-monsoon/NE Oct–Nov). Drifting_breakdown and at_anchor features should condition on wind and current.
- **Adversarial validation.** Train a classifier to separate train ships from BoB (unlabelled + test) ships, then drop or transform the most shift-prone features. Importance-weight train samples by p(BoB|x)/p(AS|x) for validation and/or training (covariate-shift reweighting).
- **Unsupervised DA for neural models:**
  - DANN (Ganin et al. 2016): https://arxiv.org/abs/1505.07818.
  - Deep CORAL: https://arxiv.org/abs/1607.01719.
  - For GBDT, the practical equivalents are per-domain feature standardisation, reweighting, and self-training.
- **Self-training / pseudo-labelling on the 25k BoB unlabelled ships.** Add high-confidence pseudo-labels (per class, top-k%, class-balanced) and retrain. This is the most commonly effective DA trick in tabular competitions. Keep it class-balanced, or majority classes will dominate.
- **Evidence from AIS literature** that region shift hurts: the leakage-aware evaluation of AIS trajectory prediction (arXiv 2609.25827) reports degradation from region splits, and the MDPI JMSE 14(5):507 work proposes SSL pretraining plus domain generalisation for vessel behaviour. No paper reports cross-region gear-classification numbers comparable to our setup.
- **Validation design.** Hold out a geographic or temporal slice of train, for example by longitude band or by month (August as pseudo-test). Use it to tune thresholds and decide on features. Random CV will be over-optimistic.

---

## 9. Realism check: is ~0.99 macro-F1 achievable?

No, almost certainly not. Reasons:

1. **Organiser guidance.** They say "a strong score is well below 0.5". That calibrates the leaderboard: top solutions are probably around 0.3 to 0.5.
2. **Label noise ceiling.** About 10% of train labels are wrong. If the test labels were generated by the same process (unknown), the expected ceiling against noisy labels is about 0.9 accuracy. Macro-F1 would be lower still, because noise hits rare classes hardest: a few flipped labels in a class with about 100 examples move its F1 a lot.
3. **Domain shift.** Different fleet, weather, reporting and class mix. Published AIS classifiers degrade noticeably across regions, and the thresholds that separate classes in one region drift in another.
4. **Inherent ambiguity in the published state of the art.**
   - Even with clean expert labels, single-gear fishing detection reaches about 83 to 97% (de Souza 2016).
   - Intentional-disabling detection reached F0.5 = 0.74 (Welch 2022).
   - Several of our classes, such as rendezvous_wait vs at_anchor vs drifting_breakdown, and sanctions_tanker vs tanker_transit, are designed to be confusable.
5. **Macro-F1 over 18 classes** gives each rare class 1/18 of the score. Weak rare classes drag the macro average down sharply.

**A realistic goal:** beat the organiser's "strong" band, aiming for roughly 0.45 to 0.6 if the rule-defined and pair classes are handled well. The biggest gains will come from the pairwise encounter join, reception-normalised gaps, spoof/swap consistency features, rule-feature joins (MPA/licence), label-shift prior correction and per-class threshold tuning. Model architecture choice will matter much less. Any CV score near 0.99 most likely means leakage: ship-level leaks, IDs shared between pair partners across folds, or test-like features.

---

## Source list
- Miller et al. 2018, Frontiers Mar Sci (transshipment/encounters): https://www.frontiersin.org/articles/10.3389/fmars.2018.00240
- Welch et al. 2022, Science Advances (AIS disabling): https://www.science.org/doi/10.1126/sciadv.abq2109 ; https://escholarship.org/uc/item/3xs2q931
- GFW API data caveats (gaps): https://globalfishingwatch.org/our-apis/documentation/docs/v3/general-api-doc/data-caveats
- de Souza et al. 2016, PLoS ONE (gear-specific fishing detection): https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0158248
- Kroodsma et al. 2018, Science: https://www.science.org/doi/10.1126/science.aao5646
- GIST, AAAI 2025: https://ojs.aaai.org/index.php/AAAI/article/view/35056
- Kim & Lee 2020, Applied Sciences (CNN gear classification): https://mdpi.com/2076-3417/10/11/4010
- Fishing gear classification, Pattern Anal Appl 2024: https://link.springer.com/article/10.1007/s10044-024-01263-2
- Skylight standard rendezvous: https://support.skylight.global/en_US/standard-rendezvous
- TU Delft, towing ops from AIS: https://repository.tudelft.nl/record/uuid:5f7aa4dc-19fb-4906-b2cf-ed379faa7827
- SeaSpoofFinder: https://arxiv.org/html/2602.16257v1
- GNSS spoofing via Kalman + ST-DBSCAN: https://arxiv.org/abs/2603.11055
- Lloyd's List spoofing guide: https://www.lloydslistintelligence.com/thought-leadership/blogs/a-guide-to-spoofing-spotting
- Iphar, Napoli, Ray 2015 (AIS integrity): https://isprs-annals.copernicus.org/articles/II-3-W5/291/2015/isprsannals-II-3-W5-291-2015.pdf
- Multiple MMSI detection, IEEE Access 2023: https://doaj.org/article/8c11558c12e24005b317029c3c7eacb2
- Park et al. 2023, Science Advances (shifting identities): https://www.science.org/doi/10.1126/sciadv.abp8200
- OFAC maritime advisory 2020: https://ofac.treasury.gov/system/files/126/05142020_global_advisory_v1.pdf
- Windward shadow fleet: https://windward.ai/glossary/what-is-the-shadow-fleet/
- Grinsztajn et al. 2022: https://arxiv.org/abs/2207.08815
- Northcutt et al. Confident Learning: https://arxiv.org/abs/1911.00068
- GCE loss: https://arxiv.org/abs/1805.07836 ; SCE: https://arxiv.org/abs/1908.06112 ; Co-teaching: https://arxiv.org/abs/1804.06872
- BBSE: https://arxiv.org/abs/1802.03916 ; Alexandari et al. (EM + BCTS): https://arxiv.org/abs/1901.06852
- F1-optimal thresholding: https://arxiv.org/abs/1402.1892
- DANN: https://arxiv.org/abs/1505.07818 ; Deep CORAL: https://arxiv.org/abs/1607.01719
