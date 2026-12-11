# Dark Fleet: Round 2 solution

Raw data stays in the parent folder (`../`). Everything we produce lives here.

```
solution/
├── README.md              ← this file: the plan + progress log
├── docs/                  ← notes, findings, final write-up (top 5 must submit one)
├── notebooks/             ← EDA / exploration only (throwaway)
├── src/
│   ├── config.py          ← paths, label list, constants
│   ├── io.py              ← loading + cleaning (dedupe, missing values)
│   ├── features/
│   │   ├── kinematic.py   ← speed / turning / gap features per ship
│   │   ├── context.py     ← side-table joins: registry, licences, zones, ports
│   │   ├── pairs.py       ← multi-ship features: who met whom
│   │   └── anomaly.py     ← spoofing / going dark / identity swap signals
│   ├── models/            ← training, validation, pseudo-labelling
│   └── rules.py           ← rule-based overrides (MPA, licence checks)
├── artifacts/             ← cached features + trained models (git-ignored)
└── submissions/           ← every CSV we upload, named with its date and val score
```

## Plan (phases)

| # | Phase | Output |
|---|---|---|
| 0 | Setup + reproduce baseline | env, baseline submission |
| 1 | EDA: compare Arabian Sea and Bay of Bengal, look at each class | `docs/eda_findings.md` |
| 2 | Single-ship features: kinematic + "what it says vs what it does" | `features/kinematic.py`, `anomaly.py` |
| 3 | Side-table features: zones, licences, registry, ports | `features/context.py`, `rules.py` |
| 4 | Multi-ship features: rendezvous detection | `features/pairs.py` |
| 5 | Validation that handles the change of sea + label noise | adversarial validation, noise-robust training |
| 6 | Use the unlabelled Bay of Bengal ships: normalize, pseudo-label | domain-adapted model |
| 7 | Ensemble, tune class thresholds for macro-F1, submit | final CSV + write-up |

## Progress log
- 2026-12-09: Read the problem, created the folder layout.
- 2026-12-10 ~00:55: Ran 4 agents (lanes A/B/C + monitor). A DONE 0.3806, B DONE 0.3608, C PAUSED at 0.3697 (e08 honest pseudo-labels done), monitor PAUSED before final blend (prelim blends ~0.38; merged A+B+C LGBM was running). Resume: final blend in lanes/M_monitor.
- 2026-12-11: Public leaderboard for A = 0.3805 (local 0.3806, so local scoring is trustworthy). Leader 0.433. Blend of A/B/C/merged adds nothing (A alone best). Cargo vs tanker transit is effectively random in the data. Plan: docs/breakthrough_plan.md. NEW lane S_seq (lanes/S_seq): 1D dilated CNN on raw per-ping tensors (prep.py -> train/test/unl.npz, train.py -> oof_cnn/test_cnn.parquet), torch on MPS. Resume: check lanes/S_seq/train_cnn.log, then blend oof_cnn with lanes/A_kinematics/oof.parquet using the nested per-class weights (lanes/M_monitor/src/blend.py functions).
- 2026-12-11: S_seq CNN 0.351 nested, adds nothing to A (blend/stack all < 0.3818). Leaderboard upload still A_kinematics_0.3806.csv (LB 0.3805).
- 2026-12-11: R_research round: best local 0.3849 (blend, within noise). Label cleaning, C feats, per-type weights, spoof/swap detectors: no gain. See docs/breakthrough_plan.md.
