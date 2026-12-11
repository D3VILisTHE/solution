# A_kinematics status
state: DONE
best_oof_macro_f1: 0.3806 (5 shared folds, per-class weights tuned in nested fashion; raw argmax 0.2797)
summary: LightGBM + CatBoost (1:1) on ~260 kinematic features + 24 movement-token SVD + B_context side-table features; BoB test/unlabelled features quantile-aligned per motion template to Arabian-Sea units.
outputs: lanes/A_kinematics/oof.parquet, test_probs.parquet, class_weights.npy, features_{train,test,unlabelled}.parquet (A_ prefix, test/unlabelled aligned), submissions/A_kinematics_0.3806.csv
pipeline: src/features.py (train,test,unlabelled) -> src/scale.py -> features.py test/unlabelled with scale -> src/align.py feat_train _alq -> src/tokens.py -> src/join_b.py -> src/train.py e08_bctx/e09_cat_bctx (see LOG.md args) -> src/blend.py e08_bctx:1 e09_cat_bctx:1 --final
