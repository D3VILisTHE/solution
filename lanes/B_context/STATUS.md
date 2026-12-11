state: DONE
best_oof_macro_f1: 0.3608 (nested class-weight tuned; argmax 0.3482; in-sample tuned 0.3692). Single-model best nested: e04 0.3630 (noisy)
best: b456 = mean of e04 LGBM + e05 regularised LGBM + e06 CatBoost on 131-146 B_ feats (side tables, zones/licences/ports, shift-robust starter motion) + per-class weights (runs/b456/class_w.csv)
files: lanes/B_context/{oof.parquet,test_probs.parquet,features_{train,test,unlabelled}.parquet}, submissions/B_0.3608.csv, src/
merge info: B+A features in one LGBM = 0.3676 nested (runs/e07_BplusA)
