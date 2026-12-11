# Research Agent A: what winners of comparable competitions actually did

Scope: competition write-ups, winning repositories and practitioner rulebooks for AIS or trajectory classification, train/test domain shift, rare classes under macro-F1, and noisy labels. This is web research only. No code was run and no data was touched.

Verification legend: **[V]** means I read the claim on the cited page during this session. **[M]** means it comes from memory or a secondary source and was not re-verified here.

---

## 0. Does this exact challenge (or a Round 1) exist online?

**No.** Several searches ("Dark Fleet" hackathon, synthetic AIS, Arabian Sea / Bay of Bengal, macro-F1, the label names `identity_swap`, `going_dark` and `rendezvous_wait`) found no public page, leaderboard or write-up for this challenge. The GitHub repos named "DARK-FLEET" are unrelated:
- https://github.com/Vedant2004X/DARK-FLEET is an Isolation-Forest anomaly dashboard.
- https://github.com/M40aha/DARK-FLEET is a Red Sea AIS-gap reappearance regression. One finding there is relevant: XGBoost did not beat simple baselines on a sealed out-of-time test, which is a warning about domain shift.

Nothing from a Round 1 can be reused. **[V]**

---

## 1. The closest real precedent: DCIC 2020 "智慧海洋建设" (Tianchi), classifying fishing gear from trajectories

**Task.** Classify each vessel's gear (trawl / purse seine / gillnet) from position, speed and heading pings, scored by **macro-F1**. It used noisy real-world Beidou data with signal loss and bad coordinates. The final round added AIS and changed the data. About 3,275 teams entered. This maps directly onto our `trawling` / `purse_seining` / `longlining` / `research_survey` sub-problem.

### 1a. 1st place in the online rounds: "Pursuing the Past Youth" (final-round score 0.904; one teammate's single model 0.906 / 0.902)
- Repos: https://github.com/ycd2016/DCIC2020-IOC (fusion) and https://github.com/juzstu/TianChi_HaiYang (single model `hy.py`). **[V]**
- Technique (read from `hy.py`):
  - Train and test are **concatenated before all unsupervised feature fitting** (TF-IDF, SVD, Word2Vec, per-ID stats). Labels come from train only, and there is no pseudo-labelling.
  - **Each ship's track is treated as a document.** Every ping becomes a token (a **7-character geohash** of lat/lon, plus a token of the lat/lon gradient). The features are **TF-IDF + CountVectorizer → TruncatedSVD(30)** and **Word2Vec(30-d, skip-gram) averaged per ship**. A 10% random-subsample TF-IDF is also used.
  - Numeric per-ship aggregates: min/max/mean/median/nunique and deciles of lat, lon, speed and direction. The same stats are recomputed on "moving-only" rows. An `anchor_ratio` is computed (displacement < 0.01°, speed < 0.1, gap ≤ 10 min), along with the top-3 most frequent positions and their counts.
  - Model: LightGBM multiclass (lr 0.05, 63 leaves, feature/bagging fraction 0.8), 5-fold, with a **custom macro-F1 early-stopping metric**. Output is plain argmax with no thresholding.
- **Why it applies to us:** the "track as a bag of tokens" idea transfers well, but **only with location-free tokens**. Our test sea is a different ocean, so geohash tokens of absolute position will not transfer. Tokenise instead on (speed-bin, turn-rate-bin, heading-change-bin, depth-bin, dist-shore-bin, nav_status, is_night). The bag of such "motion words" captures gear signatures (trawl about 2–4 kn with frequent turns, longline set/haul speed regimes, purse-seine circle-then-stop). Classes helped: trawling, longlining, purse_seining, research_survey (lawnmower patterns), drifting_breakdown, at_anchor.
- **Est. impact:** +0.02–0.05 macro-F1 over plain aggregates, concentrated in the fishing-gear classes. This is an inference from the 0.89 → 0.90+ gains these teams reported for embedding/vector features. The page gives no ablation numbers.

### 1b. Rank 7 (A board) / Rank 12 (B board): team 抗毒救灾
- Repo: https://github.com/wudejian789/2020DCIC_A_Rank7_B_Rank12 **[V]**
- Features: position statistics, speed and turn statistics, **curvature-radius sequences, convex-hull area**, and start/end-time features. LightGBM single model scored **0.8941**. A TextCNN over word2vec-embedded discretised (lon, lat, speed, dir, time) states scored **0.8554**. The two were blended with LightGBM weighted higher (a 0.88 LightGBM + 0.82 NN blend gave 0.89+).
- Their explicit warning: **"这题很容易线上线下不一致"** (CV and leaderboard easily disagree). Their advice is to prune features, avoid many near-duplicate features, and not make features too fine-grained.
- **Applies to us:** convex-hull area / radius of gyration and curvature are cheap per-ship features that separate transit, loitering, survey grids and circling. A GBDT+NN blend gave about +0.01. Expect a similar small but real gain.

### 1c. Rank 64/3275 (lessons on shift between rounds)
- Repo: https://github.com/Konilgkms/2020_DCIC_TianChi **[V]**
- **Overly fine-grained absolute coordinates hurt.** Difference/relative features helped in the final round. A preliminary speed filter (keep 0 < v ≤ 10) broke in the final round because the test distribution changed. Pseudo-labelling, minority resampling and missing-value filling each "added some score" (no numbers given).
- **Applies to us:** this is the most important transferable lesson. **Drop or neutralise every absolute lat/lon feature.** Train is the Arabian Sea and test is the Bay of Bengal, so any feature that memorises geography (positions, geohash, sector IDs, specific port IDs) will be pure overfitting. Use relative quantities instead: dist_shore, depth, distance to nearest port, "inside an MPA polygon", "inside a sector the ship has a licence for", and displacement/turning stats.

### 1d. Community recap of the top-team features
- https://www.cnblogs.com/zhazhaacmer/p/14674676.html **[V]** gathers features from seven top teams:
  - quantile binning of speed and step distance;
  - grid-cell visit counts and **unique-boat-per-cell counts**;
  - 16-way direction-bin counts;
  - separate aggregates for speed==0 vs >0 and for **day vs night**;
  - Word2Vec on speed tokens and on speed+direction tokens;
  - **NMF topic vectors on TF-IDF of tokens**.
- The day/night split matters for us. `is_night` is given, and night-time going-dark / transshipment / trawling patterns are plausible generator features.

---

## 2. Domain-shift precedent: PLAsTiCC (Kaggle 2018). Train set biased, test set different, rare classes, LightGBM won

- Winner (Kyle Boone, "avocado"): https://github.com/kboone/avocado. Paper: https://ar5iv.arxiv.org/html/1907.04690 **[V]**
- Results paper on the top entries: https://ar5iv.labs.arxiv.org/html/2012.12392 **[V]**
- What won:
  1. **Augment the training set so it looks like the test distribution.** Boone resimulated every training light curve at new redshifts, with test-like cadence and noise, dropping points and degrading S/N. 2nd place simply **dropped 30% of observations**. The organisers' conclusion: *"data augmentation of sparse non-representative training data are key to accurate performance on the full test set."*
  2. **LightGBM on hand-engineered per-object features.** "Common among most solutions was the use of the LightGBM." Boone used strong regularisation (min_child_weight 2000, colsample 0.05, max_depth 7) and **class weights 1/N_class so every class counts equally**, which matches a flat (macro) metric.
  3. **Ensembling for diversity.** Pseudo-labelling was used only by the 8th-place team and was **not** a common factor among the top 3.
  4. The "unknown/other" class was handled by leaderboard probing. That is not available or allowed for us.
- **Transfer to Dark Fleet (high value):** our shift is a different sea, season (monsoon Jun–Aug vs post-monsoon Oct–Nov), fleet and reporting regime. The PLAsTiCC recipe translates to **degradation augmentation of train tracks to mimic the test reporting regime**:
  - randomly drop pings (especially terrestrial ones) to match test pings/day and the satellite share;
  - inject coverage gaps with the test gap-length distribution;
  - jitter positions to the test GPS-noise level;
  - thin out firmware/receiver mixes;
  - **compute features on these degraded copies and train on them**, keeping all copies of one ship in the same fold.
  - Calibrate the degradation by comparing train vs unlabelled-test marginals (pings per ship, median dt, S/T ratio, rssi, missingness per column).
  - Classes most affected: going_dark (gap features shift directly with reporting density), gps_spoofing, identity_swap, drifting_breakdown, at_anchor.
- **Est. impact:** large, and the biggest single lever under shift. In PLAsTiCC it separated the winners from the field. I estimate +0.03–0.10 macro-F1 versus training on raw train features, assuming the test reporting regime differs noticeably. Adversarial validation (Section 5) will show whether it does.

---

## 3. Domain-knowledge rulebook from Global Fishing Watch (practitioner definitions behind the synthetic generator's classes)

These are the published operational definitions. Synthetic generators for "dark fleet" behaviours are very likely parameterised along these lines, so explicit features matching them should be strong.

Source: GFW API data caveats, https://globalfishingwatch.org/our-apis/documentation/docs/v3/general-api-doc/data-caveats **[V]**

| GFW definition | Exact thresholds | Our classes |
|---|---|---|
| **Encounter** | two vessels' interpolated positions (10-min grid) **within 500 m for ≥ 2 h**, speed < 2 kn, ≥ 10 km from an anchorage (Miller et al. 2018) | fuel_transfer, catch_transshipment, rescue_assist (both partners), rendezvous_wait |
| **Loitering** | avg speed **< 2 kn**, avg distance **≥ 20 nm from shore** | rendezvous_wait (waiting alone), drifting_breakdown, at_anchor (vs near shore) |
| **AIS-off / intentional disabling** | gap **≥ 12 h**, starts **≥ 50 nm from shore**, in an area with **> 10 satellite positions/day** reception, vessel had **≥ 14 satellite positions in the 12 h before**. Gaps < 12 h are considered unreliable. | going_dark (vs coverage gaps) |
| **Port visit** | entry within 3 km of an anchorage; stop when speed < 0.2 kn (ends > 0.5 kn); port gap > 4 h; exit > 4 km | at_anchor, port-call context |

Implementation implications:
- **Pair features are essential for the 3 "both ships" classes.** Resample every ship to a 10-min grid, then spatially join (KD-tree / H3 cell + time bucket) to find partner ships within 500 m to 1 km. For each ship compute:
  - max continuous co-location duration;
  - partner's vessel type (tanker↔tanker → fuel_transfer, fishing↔reefer/carrier → catch_transshipment, tug/any → rescue_assist with towing speed about 2–5 kn and a shared heading);
  - relative speed and relative heading;
  - partner's own going-dark / loitering stats;
  - number of distinct partners.
  Then **propagate predictions across the pair**: both ships carry the same label, so enforce or average the pair's class probability. This is a graph post-processing step.
- **identity_swap:** both IDs are labelled. Look for two IDs whose tracks are each discontinuous at the same time, where ID-A's post-swap segment continues ID-B's pre-swap trajectory. Useful signals include a jump in static fields within one ID (dim_bow/dim_stern, ais_class, draught, destination, firmware changing mid-track) and registry_history name/flag changes. This is again a pair-matching feature. **[M — inference; no competition precedent found]**
- **going_dark vs innocent gaps:** the GFW criteria tell us what separates deliberate disabling from coverage holes. Useful features: gap length ≥ 12 h, offshore start, high ping density before the gap (especially satellite pings), and the surrounding receiver coverage (estimate per-cell pings/day from *all* ships, including unlabelled test, so the feature is test-regime-aware). Normalise gap features by the local coverage density, because coverage differs between the seas.
- **gps_spoofing:** SkyTruth/GFW case studies show spoofed tracks as **implied-speed jumps between consecutive pings, positions over land, perfect circles of constant speed** (rings about 200 m wide with reported speeds clustered around 21/31 kn), and tracks inconsistent with satellite receiver footprints.
  - Sources: https://globalfishingwatch.org/?p=10834 and https://arxiv.org/html/2602.16257v1 **[V]**
  - Features: max/quantiles of implied speed (haversine/dt), fraction of pings with implied speed > 30 kn, the disagreement between reported sog/cog and implied speed/bearing, points with negative depth or `dist_shore_km` ≤ 0 (on land), circularity (radius-of-gyration vs path length), and **S-receiver pings whose position is far from the T-receiver positions of the same time window**.
- **mpa_fishing / unlicensed_fishing:** these are rule-defined labels (inside polygon AND fishing-like; no valid licence for sector, date and gear). The winning move is to **compute the rule features exactly**: fraction of fishing-speed pings inside a protected polygon, and for fishing-speed pings, whether the ship had a licence valid for that sector, date and gear. Let the model combine them with the predicted gear class. These classes should then be near-deterministic given a good fishing-segment detector. Expected per-class F1 is the highest available.
- **Gear signatures** (de Souza et al. 2016, PLOS ONE, https://pmc.ncbi.nlm.nih.gov/articles/PMC4930218 **[V]**): trawling detected with an HMM on speed; longlining via animal-movement-inspired segmentation (set/haul phases); purse seine via speed+operation-time filters. Accuracy was 83% (trawler, longliner) and 97% (purse seine). Use speed-histogram bins (0–1, 1–2, 2–3, 3–5, 5–8, 8–12, >12 kn), time-in-state fractions and a run-length/regime-switching summary as features.

---

## 4. Macro-F1 with rare classes and label shift: decision-rule tricks

1. **Class-balanced training (1/N_c weights).** PLAsTiCC's winner did this to match a flat metric (avocado paper above **[V]**). Applies to all rare classes. Impact is moderate: +0.01–0.03. It is mostly redundant once (3) is done, but it helps the trees spend splits on rare classes.
2. **Prior-shift correction with EM (Saerens et al. 2002, Neural Computation 14(1)).** Iteratively re-estimate test class priors from the model's test posteriors, then reweight the posteriors by π_test/π_train. **[V]** (https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf)
   - **Alexandari et al. ICML 2020** showed that **EM after Bias-Corrected Temperature Scaling (BCTS) is "hard to beat"** and outperforms BBSE/RLLS when calibrated. Code: https://github.com/kundajelab/labelshiftexperiments. Paper: https://arxiv.org/abs/1901.06852 **[V]**
   - Applies because the organisers state the class mix changes. Run EM on the **unlabelled 25k Bay of Bengal set plus the 15k test** for a stable prior estimate.
   - Caveats: EM assumes pure label shift (p(x|y) fixed), which is violated here. Calibrate first, cap prior ratios (for example 0.2×–5×) and damp the update (geometric mean of old and new priors).
   - Impact: +0.01–0.05 when priors truly move. It can hurt if covariate shift dominates. Check on the pseudo-shifted validation described in Section 5.
3. **Per-class multiplicative weights on probabilities, tuned to maximise macro-F1 on OOF.** Fit with Nelder–Mead or coordinate ascent, then argmax. A Zindi top-25 write-up credits this step as the main post-processing gain (https://zindi.world/competitions/dataorg-financial-health-prediction-challenge/discussions/31190 **[V]**, no isolated number). A 2026 TDE classification blog calls OOF threshold tuning "probably the most impactful modelling decision" (https://chrisboettner.github.io/blog/posts/2026-02-08-mallorn_blog_post.html **[V]**).
   - Theory: Lipton, Elkan & Narayanaswamy 2014 showed the F1-optimal threshold for calibrated probabilities is **half the achievable F1**, i.e. well below 0.5. **Argmax under-predicts rare classes for F1.** (https://arxiv.org/pdf/1402.1892 **[V]**)
   - Caveat for us: OOF is from the *train* domain. Tune the weights on OOF, then apply them **after** EM prior correction (i.e. tune the "F1 bias" separately from the "prior bias"), and shrink them toward 1 to avoid overfitting 18 parameters to a noisy OOF.
   - Impact: typically +0.02–0.06 macro-F1 with many rare classes. In my experience this is the most reliable cheap gain for macro-F1. **[M]**
4. **Pair-consistency / graph post-processing** for fuel_transfer, catch_transshipment, rescue_assist and identity_swap: if one partner is predicted X with high confidence, lift the other. No competition source for this; it follows from the label definition. Impact: potentially large on those 4 classes.

---

## 5. Validation under domain shift: adversarial validation

- Practice: train a classifier for train vs (unlabelled + test) Bay of Bengal ships on your per-ship features. AUC ≈ 0.5 means no detectable shift. Rank features by adversarial importance and drop or normalise the ones that drift without carrying label signal. Use the adversarial propensity to build a **"test-like" validation subset of train** (top-k most test-like ships), or to importance-weight training.
  - Sources: https://www.kdnuggets.com/2020/02/adversarial-validation-overview.html **[V]**; AdKDD 2020, https://arxiv.org/pdf/2004.03045 **[V]**
- IEEE-CIS Fraud 1st place: adversarial AUC ≈ 1 was read as "new entities in test". The fix was **entity-level aggregate features instead of raw IDs**, which is the same move as "no absolute geography" here. Sources: https://eda-ai-lab.tistory.com/448 (secondary summary **[V]**) and https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution **[M]**
- **For us:** expect very high AUC from lat/lon, sector, port IDs, weather columns (monsoon vs post-monsoon wind/wave), firmware and receiver mix. Remedies:
  - **Weather:** use within-ship *relative* weather (e.g. speed residual vs wave height) or drop it.
  - **Firmware / reporting:** encode only as reliability covariates, normalised per sea.
  - **Geography:** relative features only.
- Impact: indirect but critical. It decides which feature set to trust and gives a validation set that correlates with the hidden test. DCIC teams cite CV/LB mismatch as the main failure mode.

---

## 6. Noisy labels (~10%) with GBDT: what actually helps

- **Evidence that GBDTs are fairly robust to symmetric noise and that cleaning gives inconsistent gains:** Eisenbürger et al. 2024, "Training GBDTs on Tabular Data Containing Label Noise", https://arxiv.org/html/2409.08647v2 **[V]**
  - Early stopping is "an important tool". Removing or relabelling flagged instances gave negligible-to-negative changes on Adult/Covertype (Covertype: 76.94 → 73.75 with AUM relabelling) and a gain on Breast Cancer.
  - Their recommendation: estimate the noise rate, then **treat fewer instances than estimated**.
- **Confident Learning / cleanlab** (Northcutt et al., JAIR 2021, https://arxiv.org/abs/1911.00068 **[V]**; code https://github.com/cleanlab/cleanlab): flag samples whose out-of-fold probability of the given label falls below the per-class threshold, using the confident joint. It is model-agnostic and works with LightGBM OOF probabilities. Published gains are mostly on images and text.
- Practical recipe ranked for us:
  1. Strong regularisation + early stopping on a validation metric (Boone's min_child_weight 2000 is a good template for noise robustness). Already near-free.
  2. **OOF-based down-weighting** (not deletion): weight = f(OOF p(given label)). Set weight about 0.1–0.3 for the bottom ~5–8% (below the 10% estimate, per the Eisenbürger advice). Retrain once.
  3. **Relabel only high-agreement cases:** where ≥ 2 diverse models' OOF agree on another class with p > 0.8 and that class is rule-verifiable (mpa_fishing / unlicensed_fishing via the polygon and licence rule, or pair classes via a found partner). **Deterministic rule classes are the best place to fix noisy labels**, because the rule is ground truth for the generator.
  4. Co-teaching is for NNs. Skip it in a 48 h GBDT-centred build.
- **Est. impact:** +0.005–0.02 macro-F1. The bigger benefit is a less noisy OOF for tuning the per-class weights in Section 4.3. Cleaning is **not** a primary lever.
- Noisy labels hurt **rare-class OOF estimates** most. Use repeated K-fold (e.g. 3×5) for stable class-weight tuning.

---

## 7. Pseudo-labelling on the 25k unlabelled Bay of Bengal ships

- Evidence is mixed. In PLAsTiCC only the 8th-place entry used it **[V]**. DCIC rank 64 says it helped "a bit" **[V]**. The semi-supervised literature warns about confirmation bias when the unlabelled domain differs.
- Uses that are reliably positive for us:
  1. **Unsupervised fitting on train + unlabelled + test** (TF-IDF/Word2Vec vocabularies, coverage-density maps, quantile bins, per-cell reception estimates). The DCIC 1st place did exactly this **[V]**. It is safe, has no label leakage and is allowed.
  2. **EM prior estimation** on the unlabelled set (Section 4.2).
  3. **Conservative self-training:** add only very high-confidence target ships (top ~10–20% per class by margin, class-balanced caps) with weight about 0.5, for 1–2 rounds. Check that the adversarial-subset validation improves. Gains depend on the shift: +0–0.03, sometimes negative. Treat this as optional, late-stage work.

---

## 8. Ensembling

- DCIC: LightGBM ≫ NN alone, but the blend added about +0.01 **[V]**. PLAsTiCC: "no strong preference for any one architecture", and ensembles gave diversity **[V]**.
- Recommendation: LightGBM + CatBoost (or XGBoost) on the same features, multi-seed, plus optionally a small 1D-CNN/GRU on resampled per-ship sequences of *relative* features. Average **calibrated** probabilities, then apply EM prior correction, then per-class F1 weights, then pair consistency. Impact: +0.01–0.02.

---

## 9. Ranked list of techniques by expected gain (for this challenge)

| Rank | Technique | Classes most helped | Est. Δ macro-F1 | Evidence |
|---|---|---|---|---|
| 1 | **Rule-exact features** for polygons/licences (mpa_fishing, unlicensed_fishing) and GFW-style encounter / loitering / AIS-off features | mpa_fishing, unlicensed_fishing, going_dark, rendezvous_wait, at_anchor | +0.05–0.15 (several classes go from guess to near-solved) | GFW definitions [V]. These classes are defined by rules. |
| 2 | **Pair/multi-ship co-location features + pair-consistent post-processing** | fuel_transfer, catch_transshipment, rescue_assist, identity_swap | +0.04–0.10 | GFW encounter algorithm [V]. Label definition. |
| 3 | **No absolute geography; relative or test-normalised features; adversarial validation to drop drifting features** | all, especially under the sea change | Avoids −0.05 to −0.15 collapse | DCIC rank-64 & rank-7 notes [V], IEEE-CIS [V-secondary] |
| 4 | **Test-like degradation augmentation of train tracks** (ping thinning, gaps, noise) | going_dark, gps_spoofing, drifting_breakdown, gear classes | +0.03–0.10 if the reporting regime differs | PLAsTiCC winners [V] |
| 5 | **Per-class probability weights tuned for macro-F1 on OOF** (shrunk) | all rare classes | +0.02–0.06 | Lipton 2014 [V], Zindi/MALLORN write-ups [V], common Kaggle practice [M] |
| 6 | **EM prior re-estimation (BCTS-calibrated) on unlabelled + test** | classes whose share changes Arabian Sea → Bay of Bengal (fishing mix, tanker/sanctions) | +0.01–0.05 (risk if heavy covariate shift) | Saerens 2002 [V], Alexandari 2020 [V] |
| 7 | **Bag-of-motion-tokens** (TF-IDF/W2V/NMF on location-free tokens), convex hull, curvature, day/night split stats | trawling, longlining, purse_seining, research_survey, drifting_breakdown | +0.02–0.05 | DCIC top-1 / top-7 [V] |
| 8 | GBDT + NN/second-GBDT ensemble | all | +0.01–0.02 | DCIC, PLAsTiCC [V] |
| 9 | Noisy-label handling (OOF down-weighting, rule-verified relabels) | all, mostly by stabilising thresholds | +0.005–0.02 | Eisenbürger 2024 [V], cleanlab [V] |
| 10 | Conservative pseudo-labelling on 25k unlabelled | shifted classes | 0 to +0.03 (can be negative) | PLAsTiCC 8th only, DCIC rank-64 [V] |

---

## 10. Realism check: is ~0.99 macro-F1 achievable? What ceiling does the evidence suggest?

**No. 0.99 is not realistic.** Three independent arguments:

**(a) Label-noise ceiling, if the test labels carry the same ~10% noise as train.** Assume uniform noise (a wrong label is spread evenly over the other 17 classes). Then even a *perfect* classifier that always outputs the true class scores, per class with prevalence p:

F1_k = 2·0.9p / (p + 0.9p + 0.1(1−p)/17)

| true prevalence p | perfect-model F1 vs noisy labels |
|---|---|
| 20% | 0.94 |
| 5.6% (balanced, 1/18) | 0.90 |
| 2% | 0.82 |
| 1% | 0.73 |
| 0.5% | 0.59 |

Rare classes are crushed because noise from big classes floods them with false "true" labels. With a realistic imbalanced 18-class mix, **the macro-F1 ceiling for a perfect model is about 0.75–0.85**. If the noise is concentrated between similar classes (e.g. trawling↔longlining), the ceiling shifts but stays well below 0.99. This is my own derivation, under the stated assumption that test labels are noisy too. If the test labels are clean, this cap does not apply.

**(b) Domain shift.** The DCIC 2020 winners on a much easier 3-class gear task with *real* in-domain data plateaued at **0.90–0.906 macro-F1**. The final-round top scores were 0.902–0.904, and the round shift cost the rank-7 team about 0.014 (0.900 → 0.886) **[V]**. In PLAsTiCC, train/test shift dominated the outcome **[V]**. Our task has 18 classes, an ocean/season/fleet shift, and several classes that are intrinsically ambiguous from AIS alone. The GFW sources stress that AIS gaps and encounters are "indicators for review", not proof (going_dark vs coverage gap, rendezvous_wait vs drifting_breakdown vs at_anchor, sanctions_tanker vs tanker_transit). That points to a large drop from the in-domain CV.

**(c) The organisers' own calibration.** "A strong score is well below 0.5" is the only direct information about the hidden test. It is consistent with (a)+(b): noisy test labels, label shift and ambiguous classes.

**Expected numbers:** in-domain OOF on train (vs noisy train labels) plausibly 0.6–0.75. Hidden test, Bay of Bengal: **a strong submission about 0.35–0.50, a very strong one about 0.45–0.55.** Treat any OOF above about 0.85 as a leakage warning, for example ship-pair leakage across folds (both ships of a fuel_transfer or identity_swap pair must sit in the same fold) or absolute-geography memorisation.

---

## 11. Repos worth reading (in priority order)

1. https://github.com/juzstu/TianChi_HaiYang — DCIC 2020 1st (online rounds). `hy.py`: track-as-document TF-IDF/W2V + LightGBM with a macro-F1 metric.
2. https://github.com/wudejian789/2020DCIC_A_Rank7_B_Rank12 — curvature, convex hull, TextCNN-on-W2V + LightGBM blend, CV/LB-mismatch advice.
3. https://github.com/ycd2016/DCIC2020-IOC — 0.904 fusion of three teammates' models (has `pptx.pdf` slides).
4. https://github.com/kboone/avocado — PLAsTiCC winner: test-like augmentation, LightGBM with class-balanced weights, fold grouping of augmented copies.
5. https://github.com/kundajelab/labelshiftexperiments — EM + BCTS label-shift adaptation reference implementation.
6. https://github.com/cleanlab/cleanlab — `find_label_issues` on LightGBM OOF probabilities.
7. GFW technical docs, https://globalfishingwatch.github.io/GFW_technical_documentation/Encounters.html — encounter and loitering algorithm details for the pair features.

Not useful (checked): xView3 winners (https://github.com/BloodAxe/xView3-The-First-Place-Solution). It is SAR-image object detection and not transferable to AIS-only tabular classification.
