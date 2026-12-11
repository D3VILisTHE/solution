state: WORKING
best_oof_macro_f1: 0.3697 (BCTS-calibrated, nested per-class weights; argmax 0.3506)
model: e05_ABC LGBM on C (pair/encounter/swap/loiter/slow-phase, per-sea normalised) + A + B features; reg-EM prior shift on BoB
files: lanes/C_multiship/{oof.parquet,test_probs.parquet,unl_probs.parquet,features_*.parquet}, submissions/C_0.3697.csv, src/
