# Toolkit shortlist (research only, nothing installed yet)

| Tool | Job | Why | Rule status |
|---|---|---|---|
| LightGBM | Main model | Starter uses it; DCIC 2020 winners used it; ahead of TabPFN v2 on multiclass in one TabArena-Lite comparison | OK (open source) |
| CatBoost | 2nd model for the ensemble | Top-ranked tuned GBDT on multiclass TabArena-Lite; handles categorical data (flag, type) natively | OK |
| AutoGluon (`best_quality`) | Automatic stacking of many models, late in the round | Beat 99% of entrants in 2 Kaggle comps after ~4 h on raw data; stacking for free | OK |
| TabPFN-2.5 | Optional extra ensemble member | Tabular foundation model, up to 50k rows; pretrained on synthetic tables, not AIS | OK (pretrained model), check licence |
| aeon MiniRocket / MultiRocket | Sequence features from raw speed/turn series | Near state of the art in time-series classification; supports unequal lengths | OK |
| tsfresh | Automatic per-ship statistical features + relevance filter | Hundreds of tested features with little coding | OK (slow; use a minimal set) |
| MovingPandas | Stop/loiter detection | Built-in detector, geodesic distances | OK |
| scipy cKDTree / sklearn BallTree | Finding pairs (ships close at the same time) | Fast neighbour search over ~9M pings | OK |
| shapely / geopandas | Point-in-polygon for protected zones | Exact rule for mpa_fishing | OK |
| cleanlab | Flag likely-wrong training labels | Found 83% of label errors in the XGBoost demo; use for down-weighting, not deleting | OK |
| abstention (Kundaje) | BCTS calibration + EM test-class-mix estimation | "Hard to beat" for label shift (Alexandari 2020) | OK |
| ADAPT | Covariate-shift reweighting (KMM etc.) | Domain adaptation toolbox, sklearn-style | OK, optional |
| GFW vessel-classification / allenai Atlantes | Pretrained AIS models | Trained on REAL AIS. "Pretrained models are fine" but "no external AIS data" | GREY ZONE: avoid unless organizers confirm |
