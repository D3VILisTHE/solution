"""Export lane features with A_ prefix: train = raw AS features; test/unlabelled = template-aligned (quantile-mapped) BoB features."""
import pandas as pd
C = '/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/A_kinematics/cache'
O = '/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/A_kinematics'
for split, f in (('train', 'feat_train_alq'), ('test', 'feat_test_alq'), ('unlabelled', 'feat_unlabelled_alq')):
    X = pd.read_parquet(f'{C}/{f}.parquet').drop(columns=['tokens'], errors='ignore')
    X.columns = [c if c.startswith('A_') else 'A_' + c for c in X.columns]
    X.index.name = 'ship_id'
    X.astype('float32').to_parquet(f'{O}/features_{split}.parquet')
    print(split, X.shape)
