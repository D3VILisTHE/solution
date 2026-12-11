"""Shared protocol for all agents. DO NOT EDIT (monitor-owned)."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]          # raw data folder
SOL = ROOT / 'solution'
LABELS = ['cargo_transit','tanker_transit','sanctions_tanker','at_anchor','rendezvous_wait',
          'drifting_breakdown','trawling','longlining','purse_seining','research_survey',
          'mpa_fishing','unlicensed_fishing','fuel_transfer','catch_transshipment',
          'rescue_assist','gps_spoofing','identity_swap','going_dark']
L2I = {l: i for i, l in enumerate(LABELS)}

def load_labels():
    return pd.read_csv(ROOT / 'train_labels.csv')

def load_folds():
    """ship_id -> fold (0..4). Fixed for everyone."""
    return pd.read_csv(SOL / 'shared' / 'folds.csv')

def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average='macro', zero_division=0)

def save_probs(df, path):
    """df: index=ship_id, columns=LABELS (probabilities). Saved as parquet."""
    assert list(df.columns) == LABELS, 'columns must be LABELS in order'
    df.astype('float32').to_parquet(path)

def save_submission(test_ids, pred_labels, path):
    sub = pd.DataFrame({'id': test_ids, 'label': pred_labels})
    assert len(sub) == 15000 and sub.label.isin(LABELS).all()
    sub.to_csv(path, index=False)
