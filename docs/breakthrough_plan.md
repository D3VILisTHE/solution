# Plan for reaching 0.41+ on the leaderboard (2026-12-11)

Goal: a public leaderboard score of at least 0.41. The current leader has 0.433.
Deadline: Saturday 12 Dec, 10:00 AM IST.

## What the research found (scripts are in `solution/research/`)

### 1. Our local scores probably understate our leaderboard score
- Local scores are measured against the training labels, and about 10% of those are wrong.
- The problem statement says only the training labels are noisy. If the test labels are clean, every local score reads too low.
- `cleanf1.py` and `cleantune.py` undo the effect of 10% uniform label noise mathematically:

| Model | Local score (noisy labels) | Estimated score on clean labels |
|---|---|---|
| A+B+C blend, argmax | 0.360 | **0.410** |
| A+B+C blend, nested per-class weights | 0.373 | **0.419** |
| Lane A, nested weights | 0.381 | ~0.42–0.43 (by the same ratio) |

- **Implication:** with clean test labels, we may already be close to 0.41–0.43 before any domain-shift loss. The first leaderboard upload settles this.
- Tuning the per-class weights for the clean-label objective did not help (0.4168 vs 0.4189). Keep the normal tuning.

### 2. Where the points are lost (blend, per-class F1)

| Class pair | Ships confused | Cause |
|---|---|---|
| cargo ↔ tanker transit | 1,509 / 1,837 | Registry `vessel_type` is *anti*-correlated: cargo_transit is 58% tanker-type, tanker_transit 56% cargo-type. Destination, draught, length, firmware and flag carry no signal. Looks like a property of the generator. |
| trawling / longlining / research / mpa / unlicensed / going_dark / catch | thousands | Identical movement patterns; side tables give an AUC of about 0.5 (lanes A and B confirmed this independently). Research-type vessels are labelled `trawling` 1,827 times and `research_survey` only 323 times. |
| at_anchor ↔ rendezvous_wait / drifting / fuel_transfer | ~1,600 | Slow-group movement patterns overlap. |
| sanctions / gps_spoofing / identity_swap | under-predicted | Only a minority of these ships show any signature. |

Three independent lanes plateaued at 0.36–0.38 using the same signal. More feature engineering on these classes is unlikely to add more than about 0.01.

### 3. Ideas tested and rejected
- Choosing weights on the test sea from the model's own probabilities, without labels: **0.346 vs 0.373**. Worse.
- Rule overrides for mpa, unlicensed and sanctions (lane B): ±0.001. The model already captures the rules.
- Forcing pair types to agree (lane C): no gain.
- Honest pseudo-labels (lane C e08): neutral on the local score. They can only show value on the Bay of Bengal.

## Ranked plan

| # | Step | Expected gain | Cost | Validated by |
|---|---|---|---|---|
| 0 | **Upload A now** (`submissions/A_kinematics_0.3806.csv`). Then C if the daily limit allows. | Calibration | 0 | Leaderboard |
| 1 | Final blend: A + B + C + merged all-feature LGBM (0.354 argmax, best single), weights tuned on the nested objective | +0.005–0.01 | 30 min | Local nested score |
| 2 | **Domain-adaptive retrain:** degrade Arabian Sea tracks to Bay of Bengal ping density and gaps, rescale speeds, and add honest pseudo-labels from 25k Bay of Bengal ships. Never done end-to-end (A planned it, C ran PL alone) | +0.01–0.04 on leaderboard (0 locally) | 3–4 h | Leaderboard only |
| 3 | **Re-estimate the class mix for the test sea:** regularised EM priors on test + unlabelled → rescale per-class weights | ±0.02, risky | 1 h | Leaderboard (A vs C tells the direction) |
| 4 | Make paired ships agree in test (fuel / catch / rescue / swap) via `pairs_bob` | +0.002–0.005 | 1 h | Local |
| 5 | Seed-bag the final models (5 seeds) | +0.002–0.005 | 1 h CPU | Local |

### Decision rule after the first leaderboard score (A)
- **A scores ≥ 0.41 on the leaderboard:** clean test labels plus a small shift. Do steps 1, 4 and 5; keep risk low. Expect 0.42–0.44.
- **A scores 0.36–0.41:** the shift is costing us. Steps 2 and 3 are the priority; compare against C's leaderboard score.
- **A scores below 0.36:** a heavy shift. Step 2 is everything; consider training mostly on pseudo-labelled Bay of Bengal ships.

Remember: **the last upload counts**, not the best. The final upload must be the strongest file.

## Result of step 1 (final blend), 2026-12-11
- Searched blend weights for A, B, C and the merged LGBM on the nested score. **Lane A alone came out best (0.3818)**. Every mix with B, C or the merged model scored 0.379–0.381, so blending gives nothing.
- That run re-tuned A's per-class weights on the full OOF. On test it pushed `research_survey` to 2,538 ships (17%) and cut `purse_seining` to 650. This is the fragile behaviour lane A warned about, so the file was rejected and moved to `research/`.
- **The file to upload stays `submissions/A_kinematics_0.3806.csv`.**
- Leak scan (ship-ID characters, row order, start times, track length): no signal, all at chance level (~0.05).

## Leaderboard result and revised plan (2026-12-11)
- **A scored 0.3805 on the public leaderboard, against 0.3806 locally.** Local scoring predicts the leaderboard almost exactly.
- So the clean-test-label hope did not hold. Either the test labels are noisy too, or the gain is cancelled by the sea shift. Either way, local scores are now a trusted guide.
- The gap to the leader is +0.053.
- **Cargo vs tanker transit looks like a coin flip in the generator.** Best single-feature AUC is 0.567 (speed). Port calls, registry history, draught, dims, destination and firmware all sit at 0.49–0.52. Speed is constant per ship. No more effort here.
- Reading of the leader's 0.433: the public split is 4,500 ships, with about 25 per rare class, so part of the lead may be public-split noise. Even so, we need real gains of +0.03–0.05.

### Revised priorities
1. **Sequence model on raw pings** (1D CNN or GRU over the resampled track). This is a different model family that no lane has tried. It can pick up phase and shape patterns (set/soak/haul, survey lines, spoof jumps, swap change points) that per-ship summary statistics miss. Blend it with A. Needs `torch` (not installed; would need a pip install). Expected +0.01–0.04, cost 3–5 h.
2. Per-class hunts where signal exists but is under-used: the slow group (at_anchor / rendezvous / drifting / fuel, AUC 0.62–0.77), identity_swap (dim change is 100% precise but recall is 10%), gps_spoofing, sanctions.
3. Pair-consistency post-processing on test, plus seed-bagging (+0.002–0.005 each).
4. Lower priority now: the Bay of Bengal domain retrain, since the shift seems to cost little.

## Result: sequence model (lane S_seq), 2026-12-11
- A 1D dilated CNN on raw per-ping tensors (34 features per ping, 256 steps, vessel type and length, label smoothing 0.1).
- **On its own:** 0.334 argmax / **0.351 nested**.
- **Blended with A:** every mix is worse than A alone (0.3818). A 0.8 / CNN 0.2 gives 0.378.
- **LightGBM stacker:** on A + CNN, 0.371 nested; on A + B + C + CNN, 0.369. Both worse.
- **Conclusion:** the raw tracks hold no signal beyond what lane A's summary features already capture. Four model families now agree on a ceiling of about 0.38 with this data.

## Round 3 research (lanes/R_research), 2026-12-11
A fast runner (`exp.py`) rebuilds A's LightGBM on the A+B features in under a minute: **0.3816 nested** (baseline). Run-to-run noise is about ±0.004.

| Experiment | Nested | Verdict |
|---|---|---|
| Drop 288 labels that all models disagree with | 0.3773 | worse |
| Relabel those 288 | 0.3805 | no gain |
| + lane C pair and swap features | 0.3774 | worse |
| Decision weights tuned per vessel type | 0.3735 (global 0.3821) | overfits |
| Weather/depth vs reported-position consistency (spoof detector) | AUC 0.62–0.66 alone; model 0.3781 | no gain |
| Firmware / class / msg-type change (swap detector) | constant per ship | no signal |
| 5-seed bag | 0.3807 | noise |
| leaves 15, 3 seeds | 0.3801 | noise |
| **Blend A + 5-seed + leaves-15 (1:2:1)** | **0.3849** | +0.003, within noise; saved as `research/cand_bigblend_0.3849.csv` |

**Best local estimate: 0.385.** Nothing tested moves the score by more than noise. Combined with the earlier rounds, all evidence points to a ceiling around 0.38–0.39 in this data under Arabian Sea validation. The only untested upside is the Bay of Bengal class mix, which needs a leaderboard upload to measure.
