"""Movement-token bag (speed-bin x turn-bin per ping, uni+bigrams) -> TF-IDF -> TruncatedSVD(24).
Tokens for BoB ships come from template-rescaled features (feat_*_sc) so speed bins align."""
import pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
C = '/Users/medhanshbansal/comps/dark-fleet-round2/solution/lanes/A_kinematics/cache'
tr = pd.read_parquet(f'{C}/feat_train.parquet', columns=['tokens']).tokens
te = pd.read_parquet(f'{C}/feat_test_sc.parquet', columns=['tokens']).tokens
un = pd.read_parquet(f'{C}/feat_unlabelled_sc.parquet', columns=['tokens']).tokens
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=20, sublinear_tf=True, token_pattern=r'\S+')
vec.fit(pd.concat([tr, un]).fillna(''))
svd = TruncatedSVD(24, random_state=0).fit(vec.transform(pd.concat([tr, un]).fillna('')))
for name, s in (('train', tr), ('test', te), ('unlabelled', un)):
    Z = svd.transform(vec.transform(s.fillna('')))
    pd.DataFrame(Z, index=s.index, columns=[f'tok_svd{i}' for i in range(Z.shape[1])]).to_parquet(f'{C}/tok_{name}.parquet')
print(len(vec.vocabulary_))
