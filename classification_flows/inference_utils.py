"""
inference_utils.py
──────────────────
Helpers of the ML client (mlclient_inference_from_raw_csv.py): preprocessing of
raw flow CSVs with the saved training artifacts, model loading, inference and
output formatting. Also used by self-training (../self_training_flows).

The ML client runs without the development files. It needs, in one folder:
    mlclient_inference_from_raw_csv.py, inference_utils.py,
    model_dnn.py, model_lstm.py           (network architectures)
plus the trained weights (fl_model_weights.pth) and the preprocessing folder
of the training run (*.pkl, class_mapping.txt, scaler_info.txt).
"""

import os
import pickle
import importlib.util

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


IDENTIFIER_COLUMNS = ['SrcAddr', 'DstAddr', 'Seq', 'Sport', 'Dport', 'Proto']

# Scaler options produced by preprocessing/preprocessing_use_case.py
# (must match SCALER_TYPES / GLOBAL_SCALER_FILENAME there).
SCALER_TYPES = ('global', 'log_global', 'per_class', 'quantile')
GLOBAL_SCALER_FILENAME = {
    'global':     'scaler_global.pkl',
    'log_global': 'scaler_log_global.pkl',
    'quantile':   'scaler_quantile.pkl',
}


def load_pickle(path: str, with_metadata: bool = False):
    """Load a sklearn object saved with save_pickle() from utils.py.
    Returns (object, features_list), or (object, features_list, metadata)
    if with_metadata=True, where metadata holds any extra keys
    (e.g. 'scaler_type', 'log_transform'); empty dict for older pickles."""
    with open(path, 'rb') as f:
        data = pickle.load(f)
    if with_metadata:
        metadata = {k: v for k, v in data.items() if k not in ('object', 'features')}
        return data['object'], data['features'], metadata
    return data['object'], data['features']


def signed_log1p(x):
    """sign(x) * log(1 + |x|). Must match preprocessing/utils.signed_log1p."""
    return np.sign(x) * np.log1p(np.abs(x))


def detect_scaler_type(preproc_root: str) -> str:
    """
    Determine which scaler option was used in preprocessing.

    Order of checks:
      1. scaler_info.txt  (written by the current preprocessing code)
      2. scaler_<type>.pkl for one of the global options
      3. preprocessing_<class>/scaler.pkl → 'per_class'
         (folders produced before the scaler options existed)
    """
    info_path = os.path.join(preproc_root, 'scaler_info.txt')
    if os.path.exists(info_path):
        with open(info_path) as f:
            for line in f:
                key, _, value = line.partition('=')
                if key.strip() == 'scaler_type' and value.strip() in SCALER_TYPES:
                    return value.strip()

    found = [st for st, fname in GLOBAL_SCALER_FILENAME.items()
             if os.path.exists(os.path.join(preproc_root, fname))]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise ValueError(f'Several global scaler files found in {preproc_root} '
                         f'({found}) and no scaler_info.txt to choose between them.')

    if any(os.path.exists(os.path.join(preproc_root, d, 'scaler.pkl'))
           for d in os.listdir(preproc_root) if d.startswith('preprocessing_')):
        return 'per_class'

    raise FileNotFoundError(f'No scaler artifacts found in {preproc_root}.')


def load_class_mapping(preproc_root: str) -> dict:
    """Read class_mapping.txt → {int_label: class_name}."""
    path = os.path.join(preproc_root, 'class_mapping.txt')
    mapping = {}
    if not os.path.exists(path):
        print(f"[WARN] class_mapping.txt not found at {preproc_root}")
        return mapping
    with open(path, 'r') as f:
        for line in f:
            if ':' in line:
                label, name = line.strip().split(':', 1)
                mapping[int(label.strip())] = name.strip()
    return mapping


def detect_model_type(state_dict) -> str:
    """'dnn' or 'lstm', from the layer names stored in the weights."""
    prefixes = {name.split('.')[0] for name in state_dict}
    if 'lstm' in prefixes:
        return 'lstm'
    if 'fc1' in prefixes:
        return 'dnn'
    raise ValueError(f'Unknown model architecture (layers: {sorted(prefixes)}); '
                     f'expected the DNN (model_dnn.py) or LSTM (model_lstm.py).')


def load_trained_model(model_path, input_size, num_classes, device):
    """
    Load a trained DNN or LSTM model from a .pth weights file.
    The model type is detected from the weights; the architecture comes from
    model_dnn.py / model_lstm.py, which are shipped with the ML client.

    Returns (model, model_type).
    """
    state = torch.load(model_path, map_location=device)
    model_type = detect_model_type(state)

    # model_<type>.py is loaded from the folder of this file, so the ML client
    # works from any working directory
    arch_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'model_{model_type}.py')
    if not os.path.exists(arch_path):
        raise FileNotFoundError(
            f'{os.path.basename(arch_path)} not found: ship model_dnn.py and '
            f'model_lstm.py in the same folder as inference_utils.py')
    spec = importlib.util.spec_from_file_location(f'model_{model_type}', arch_path)
    arch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch)

    model = arch.load_model(input_size, num_classes)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, model_type


def softmax_probs(model, feats, model_type, device, seq_len=None, batch_size=1024):
    """
    Batched forward pass returning the full softmax matrix and valid_start.

    DNN : one prediction per row             → probs (N, C),             valid_start = 0
    LSTM: sliding windows of seq_len rows    → probs (N - seq_len + 1, C), valid_start = seq_len - 1
          (window i covers rows i … i+seq_len-1; its prediction belongs to the last row)
    """
    model.eval()
    X = torch.tensor(np.asarray(feats, dtype=np.float32))

    if model_type == 'lstm':
        if seq_len is None:
            raise ValueError('seq_len is required for LSTM inference')
        if len(X) < seq_len:
            raise ValueError(f'LSTM inference needs at least seq_len={seq_len} rows, '
                             f'got {len(X)}')
        # (N - seq_len + 1, seq_len, F) view, built lazily per batch
        windows = X.unfold(0, seq_len, 1).permute(0, 2, 1)
        valid_start = seq_len - 1
    elif model_type == 'dnn':
        windows = X
        valid_start = 0
    else:
        raise ValueError("model_type must be 'dnn' or 'lstm'")

    probs = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = windows[start:start + batch_size].contiguous().to(device)
            probs.append(F.softmax(model(batch), dim=1).cpu().numpy())
    return np.vstack(probs), valid_start


def build_output_df(original_df, pred_label, pred_prob, class_mapping, valid_start):
    """Attach predictions to the original dataframe. Rows before valid_start are left empty."""
    pred_names = [class_mapping.get(int(lbl), f"class_{lbl}") for lbl in pred_label]

    output_df = original_df.copy()
    output_df['Predicted label']       = np.nan
    output_df['Prediction confidence'] = np.nan
    output_df['Predicted class name']  = ''

    output_df.loc[output_df.index[valid_start:], 'Predicted label']       = pred_label
    output_df.loc[output_df.index[valid_start:], 'Prediction confidence'] = np.round(pred_prob.astype(float), 6)
    output_df.loc[output_df.index[valid_start:], 'Predicted class name']  = pred_names
    return output_df, pred_names


# ══════════════════════════════════════════════════════════════════════════════
#  Raw CSV → model features, for every scaler option
#  (same transforms as in training; used by the ML client and by self-training)
# ══════════════════════════════════════════════════════════════════════════════

MISSING = '___MISSING___'   # must match preprocessing_use_case.py
LABEL_COLUMNS = ['Class Label', 'Attack Label']


def raw_to_model_features(df_raw: pd.DataFrame, preproc_root: str,
                          features_to_drop=None):
    """
    Apply the transforms learned in preprocessing_use_case.py to a raw
    (un-preprocessed) flow dataframe of unknown class.

    Steps (identical to training):
      1. drop identifier columns, StartTime, features_to_drop and any label column
      2. global numerical imputation
      3. scaling, according to the scaler option detected in preproc_root
      4. global categorical imputation + global OHE

    Returns
    -------
    scaler_type : str
    views       : dict
        global / log_global / quantile → {None: features_df}
        per_class                      → {class_id: features_df scaled with
                                           that class's scaler}
        Each features_df has the training column order:
        numerical features, then OHE columns.
    """
    if features_to_drop is None:
        features_to_drop = []

    drop_cols = (set(features_to_drop) | set(IDENTIFIER_COLUMNS)
                 | {'StartTime'} | set(LABEL_COLUMNS))
    proc_df = df_raw.drop(columns=[c for c in drop_cols if c in df_raw.columns])

    # ── artifacts ────────────────────────────────────────────────────────────
    num_imputer, num_features = load_pickle(
        os.path.join(preproc_root, 'global_num_imputer.pkl'))
    cat_imputer = cat_features = None
    cat_imputer_path = os.path.join(preproc_root, 'global_cat_imputer.pkl')
    if os.path.exists(cat_imputer_path):
        cat_imputer, cat_features = load_pickle(cat_imputer_path)
    encoder = None
    encoder_path = os.path.join(preproc_root, 'global_onehot_encoder.pkl')
    if os.path.exists(encoder_path):
        encoder, _ = load_pickle(encoder_path)

    missing_num = [c for c in num_features if c not in proc_df.columns]
    if missing_num:
        raise ValueError(f'Input data is missing numerical features used in '
                         f'training: {missing_num}')

    # ── numerical imputation (global) ────────────────────────────────────────
    imputed_num = pd.DataFrame(num_imputer.transform(proc_df[num_features]),
                               columns=num_features, index=proc_df.index)

    # ── categorical imputation + OHE (global) ────────────────────────────────
    cat_proc = proc_df.copy()
    if cat_imputer is not None and cat_features:
        cat_cols = [c for c in cat_features if c in cat_proc.columns]
        if cat_cols:
            cat_proc[cat_cols] = cat_imputer.transform(cat_proc[cat_cols])
    if encoder is not None:
        used = list(encoder.feature_names_in_)
        for col in used:
            if col not in cat_proc.columns:
                cat_proc[col] = MISSING
        encoded_cat = pd.DataFrame(
            encoder.transform(cat_proc[used].fillna(MISSING).astype(str)),
            columns=encoder.get_feature_names_out(used), index=proc_df.index)
    else:
        encoded_cat = pd.DataFrame(index=proc_df.index)

    def build(scaled_values):
        scaled = pd.DataFrame(scaled_values, columns=num_features,
                              index=proc_df.index)
        feats = pd.concat([scaled, encoded_cat], axis=1)
        return feats.apply(pd.to_numeric, errors='coerce').fillna(0.0)

    # ── scaling ──────────────────────────────────────────────────────────────
    scaler_type = detect_scaler_type(preproc_root)
    views = {}
    if scaler_type == 'per_class':
        class_mapping = load_class_mapping(preproc_root)
        for cls_id in sorted(class_mapping):
            path = os.path.join(preproc_root,
                                f'preprocessing_{class_mapping[cls_id]}',
                                'scaler.pkl')
            if not os.path.exists(path):
                print(f'  [WARN] Per-class scaler not found: {path} — skipping')
                continue
            scaler, _ = load_pickle(path)
            views[cls_id] = build(scaler.transform(imputed_num))
        if not views:
            raise FileNotFoundError('No per-class scalers found in '
                                    f'{preproc_root}.')
    else:
        path = os.path.join(preproc_root, GLOBAL_SCALER_FILENAME[scaler_type])
        scaler, _, meta = load_pickle(path, with_metadata=True)
        values = imputed_num
        if meta.get('log_transform', scaler_type == 'log_global'):
            values = signed_log1p(values)
        views[None] = build(scaler.transform(values))

    return scaler_type, views