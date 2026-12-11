# Research summary: what both agents agree on

Full reports: `research_agent_A_competitions.md` (competitions), `research_agent_B_methods.md` (papers).

## Realistic score
- ~0.99 is not reachable. With ~10% label noise in the test set, a perfect model tops out around 0.75–0.85 macro-F1.
- The two agents put a strong score at 0.35–0.50 (agent A) and 0.45–0.60 (agent B), and a very strong one at about 0.55.
- **Leakage alarm:** an out-of-fold score above ~0.85 means something is leaking. Likely causes: a pair split across folds, or the model memorizing absolute lat/lon.

## Ranked plan (expected macro-F1 gain)
| # | Technique | Classes | Gain |
|---|---|---|---|
| 1 | Rule-exact features: protected-zone polygons, licence check, encounters, loitering, AIS-off gaps | mpa, unlicensed, rendezvous, going_dark | +0.05–0.15 |
| 2 | Pair finding: within 250–500 m, both <2–4 kn, ≥30 min–2 h; use partner type; make both ships in a pair agree on the label | fuel, catch, rescue, identity_swap | +0.04–0.10 |
| 3 | No absolute geography (lat/lon/sector/port IDs) + adversarial validation to drop shifting features | all | avoids losing 0.05–0.15 |
| 4 | Degrade train tracks to look like the Bay of Bengal (fewer pings, gaps, noise, satellite/terrestrial mix) | all | +0.03–0.10 |
| 5 | Per-class weights/thresholds tuned on out-of-fold predictions | rare classes | +0.02–0.06 |
| 6 | Calibrate, then re-estimate the test class mix with EM on unlabelled + test ships | all | +0.01–0.05 |
| 7 | Gear features: speed bands, turn angles, straightness, loops, day/night, movement-token bag-of-words | trawl/longline/seine/survey | +0.02–0.05 |
| 8 | Spoofing features: implied vs reported speed, jumps, positions on land, circle fit, repeated identical values | gps_spoofing | in 1/7 |
| 9 | Identity-swap features: one change point in dims/class/firmware plus a jump, matched to the opposite partner | identity_swap | in 2 |
| 10 | Sanctions features: flag/owner changes, no IMO, age, draught change at sea with no port call | sanctions_tanker | in 1 |
| 11 | Ensemble of LightGBM + CatBoost (+ small neural net) | all | +0.01–0.02 |
| 12 | Noisy labels: down-weight, don't delete (GBDT is fairly robust) | all | +0.005–0.02 |
| 13 | Pseudo-labelling, only conservatively | all | 0 to +0.03 |

Caveat: the data is synthetic. Calibrate every published threshold on the training data before trusting it.

## Validation
Group pairs into the same fold. Check against a held-out area or time period, not only a random split.
