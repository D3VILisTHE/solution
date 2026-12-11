# Team brief: read fully before working

## Challenge
- Raw data: `/Users/medhanshbansal/comps/dark-fleet-round2/`. Read `PROBLEM_STATEMENT.md` and `starter_notebook.ipynb` there first.
- Task: per-ship classification of 18 behaviours.
- Metric: macro-F1.
- Train: Arabian Sea, Jun–Aug, 25k ships. About 10% of labels are wrong.
- Test: Bay of Bengal, Oct–Nov, 15k ships, so the sea, fleet and class mix are all different.
- Also available: 25k unlabelled Bay of Bengal ships.
- Research already done, so don't redo it; extend it:
  - `solution/docs/research_summary.md`
  - `research_agent_A_competitions.md`
  - `research_agent_B_methods.md`
  - `toolkit.md`

## Goal
Get the HIGHEST possible honest score. Don't settle; keep iterating while gains continue. You may search the web for any technique.

## Rules (breaking one = disqualification)
- Use only the provided data. No external AIS or labelled data.
- Pretrained models and open-source libraries are fine.
- Do NOT use Global Fishing Watch or Atlantes pretrained AIS models.
- No hand-labelling of test ships.
- Results must be reproducible: fix seeds and keep scripts.

## Environment
- Python: `/Users/medhanshbansal/comps/dark-fleet-round2/solution/.venv/bin/python`. It is Python 3.9 and has pandas, pyarrow, numpy, scipy, sklearn, lightgbm, catboost, xgboost, shapely, cleanlab and matplotlib.
- Extra packages: install with `.venv/bin/pip install X`, then note it in `shared/CLAIMS.md`.
- The machine has 16 GB RAM and 10 cores, shared by 3 agents running at the same time:
  - Use **n_jobs/num_threads ≤ 3**.
  - Read only the parquet columns you need.
  - Cache ship-level features to parquet.
  - Never hold all three ping files fully in memory at once.
- Shared helpers: `solution/shared/common.py` has LABELS order, `load_folds`, `macro_f1`, `save_probs` and `save_submission`. Import it with `sys.path.insert(0, '<solution>/shared')`. Don't edit anything in `shared/` except appending to `CLAIMS.md`.

## Validation protocol (mandatory, so scores are comparable and blendable)
- Use the 5 folds in `shared/folds.csv` for all out-of-fold (OOF) scores.
- Report OOF macro-F1 against the given (noisy) labels.
- Do NOT use absolute geography as features: raw lat/lon, sector/port/zone IDs as categories, or geohash. Train and test are different seas. Relative quantities are fine (distance to nearest port/zone, inside-zone flags).
- Run adversarial validation (a train-vs-test classifier) on your feature set and drop or fix features that separate the seas strongly.
- Leakage alarm: an OOF macro-F1 above ~0.85 is suspicious. Investigate it before trusting it.

## Required outputs in your lane folder `solution/lanes/<LANE>/`
- `src/`: your scripts, re-runnable end to end.
- `features_train.parquet`, `features_test.parquet` and, if you use them, `features_unlabelled.parquet`. Index = ship_id, one row per ship. Prefix column names with your lane letter (e.g. `A_sog_mean`) so the monitor can merge lanes.
- `oof.parquet`: 25,000 × 18 OOF probabilities. `test_probs.parquet`: 15,000 × 18. Save both with `save_probs`, columns = LABELS.
- A submission for your best model: `solution/submissions/<LANE>_<oofscore>.csv`, written with `save_submission`.
- `LOG.md`: every experiment, with the change, OOF macro-F1, per-class F1 for the classes that changed, and a keep/drop decision.
- `STATUS.md`: keep it current with `state: WORKING|DONE`, `best_oof_macro_f1`, a one-line summary of the best model, and the file paths.

## Teamwork
- Each lane builds its **own complete pipeline**: all 18 classes, full submission. Each lane's unique value is its specialty (see the lane ownership list in `CLAIMS.md`).
- Each lane may compute simple baseline features itself (starter-notebook level). Do not build another lane's specialty features.
- Before starting any new idea, append it to `shared/CLAIMS.md`.
- Read your `INBOX.md` between experiments and follow the monitor's instructions.
- Don't write in other lanes' folders.
- When gains plateau (several ideas give < +0.003), set `state: DONE` and finish with a summary.
