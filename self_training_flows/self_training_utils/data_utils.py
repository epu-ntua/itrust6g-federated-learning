"""
data_utils.py  (v5 — FedTriNet-based, DNN only)
───────────────────────────────────────────────
All data-related operations for the self-training pipeline:

  - Loading labelled CSVs; loading + preprocessing raw unlabelled CSVs
  - Building local and spliced models for FedTriNet three-player inference
  - Pseudo-labelling (single model, or softmax averaged over three networks)
  - Assembling fine-tuning DataFrames for each client type:
      * unlabelled clients  : pseudo-labels + hard top-up across all classes
      * labelled-only clients: hard-labelled rows across all classes
  - Evaluating a model on the global test set

Three-network inference (Che et al., IEEE Big Data 2021):
  - Global model      : the FL model as delivered
  - Local model       : the FL model fine-tuned for a few epochs on
                        the client's own labelled data (approximates the
                        client-specific model that FedTriNet assumes to
                        exist persistently on each client)
  - Spliced model     : shallow layers from global + deep layers from local
                        — combines global generalisation with local
                        class-specific characteristics

Pseudo-label = argmax of the mean of the softmax vectors.
Confidence   = max of the mean softmax vector.

Unlabelled batches arrive as RAW flow CSVs (no label). Their traffic class is
unknown, so they are preprocessed with the GLOBAL transforms learned in the
development phase only: global imputers + OHE and a global scaler option
('global', 'log_global' or 'quantile'). A model trained with per-class scalers
is not supported (there is no scaler that applies to a point of unknown class).
"""

import os
import sys

import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
from torch.utils.data import TensorDataset, DataLoader

# inference_utils lives in classification_flows (stage 1); run_self_training_FedTriNet.py
# puts that folder on sys.path (CLASSIFICATION_FLOWS_DIR) before importing this package
from inference_utils import raw_to_model_features, detect_scaler_type

GLOBAL_SCALER_TYPES = ('global', 'log_global', 'quantile')


# ── CSV helpers ───────────────────────────────────────────────────────────────

def load_train_csv(path):
    """Load a labelled training CSV, dropping StartTime if present."""
    df = pd.read_csv(path)
    if 'StartTime' in df.columns:
        df = df.drop(columns=['StartTime'])
    return df


def check_global_scaler(preproc_root):
    """Return the scaler option of preproc_root; raise if it is not global."""
    scaler_type = detect_scaler_type(preproc_root)
    if scaler_type not in GLOBAL_SCALER_TYPES:
        raise ValueError(
            f"Self-training needs a model trained with a global scaler "
            f"{GLOBAL_SCALER_TYPES}, but {preproc_root} uses '{scaler_type}'. "
            f"Re-run preprocessing_use_case.py with scaler_type='global', "
            f"'log_global' or 'quantile' and retrain the FL model.")
    return scaler_type


def load_and_preprocess_unlabelled_csv(path, preproc_root, features_to_drop,
                                       feature_columns):
    """
    Load a RAW unlabelled flow CSV and apply the development-phase global
    transforms (imputers, OHE, global scaler).

    Parameters
    ----------
    path             : raw CSV (Argus flow records, no label column)
    preproc_root     : preprocessing output folder of the training run
    features_to_drop : columns dropped in training (e.g. ['dVid', 'sVid'])
    feature_columns  : model input columns in training order, i.e. the
                       columns of a training_client CSV without the label

    Returns
    -------
    df_features : DataFrame  (N, len(feature_columns)), ready for the model
    """
    check_global_scaler(preproc_root)
    scaler_type, views = raw_to_model_features(pd.read_csv(path), preproc_root,
                                               features_to_drop)
    df = views[None]
    missing = [c for c in feature_columns if c not in df.columns]
    extra   = [c for c in df.columns if c not in feature_columns]
    if missing or extra:
        raise ValueError(
            f'Preprocessed unlabelled features do not match the training '
            f'columns (missing: {missing}, unexpected: {extra}). Check that '
            f'preproc_root and features_to_drop match the training run.')
    return df[feature_columns].reset_index(drop=True)


# ── Inference ─────────────────────────────────────────────────────────────────

def _softmax_matrix(model, df_features, batch_size=256):
    """Return the full softmax matrix (N, C) for a dataframe."""
    device = next(model.parameters()).device
    model.eval()

    X       = df_features.values.astype(np.float32)
    dataset = TensorDataset(torch.tensor(X))
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    probs = []
    with torch.no_grad():
        for (batch,) in loader:
            logits = model(batch.to(device))
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(probs)


def pseudo_label(models, df_unlabelled, batch_size=256):
    """
    Average the softmax outputs of `models` and return pseudo-labels.

    models = [global]                    → single-model self-training
    models = [global, local, spliced]    → FedTriNet (Eq. 3):
             p = (p_global + p_local + p_spliced) / 3

    Returns
    -------
    pred_classes : np.ndarray (N,)   argmax(p)
    confidences  : np.ndarray (N,)   max(p)
    """
    p = np.mean([_softmax_matrix(m, df_unlabelled, batch_size) for m in models],
                axis=0)
    return p.argmax(axis=1), p.max(axis=1)


# ── FedTriNet: local model and spliced model ──────────────────────────────────

def build_local_model(base_model, train_df, labels_col_name,
                      lr=0.001, epochs=3, batch_size=64):
    """
    Fine-tune a deep copy of the base FL model on the client's own labelled
    data — approximates FedTriNet's persistent client-local model.

    Only trains for a few epochs — the goal is to capture local class-specific
    characteristics, not to overfit the client's data.
    """
    local = copy.deepcopy(base_model)
    device = next(local.parameters()).device
    local.train()

    y = train_df[labels_col_name].values.astype(np.int64)
    X = train_df.drop(columns=[labels_col_name]).values.astype(np.float32)

    dataset = TensorDataset(torch.tensor(X), torch.tensor(y))
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(local.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = local(xb)
            loss   = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    local.eval()
    return local


def splice_models(global_model, local_model, n_shallow_layers=1):
    """
    Build a spliced model: shallow layers from global, deep layers from local.

    FedTriNet §III.C: "shallow layers of the global network that have better
    generalization ability and deep layers of the local network for capturing
    class-specific characteristics".

    n_shallow_layers is the number of leading trainable layers to take from
    the global model — the rest come from the local model.

    For the DNN (fc1 → output): n_shallow_layers=1 means fc1 from global,
    output from local.
    """
    spliced = copy.deepcopy(local_model)   # start with local weights
    global_state = global_model.state_dict()
    spliced_state = spliced.state_dict()

    # Group parameters by their layer prefix (e.g. 'fc1.weight' and 'fc1.bias' → 'fc1')
    layer_names = []
    seen = set()
    for name in global_state.keys():
        prefix = name.split('.')[0]
        if prefix not in seen:
            layer_names.append(prefix)
            seen.add(prefix)

    shallow_layers = layer_names[:n_shallow_layers]

    # Copy shallow-layer parameters from global into spliced
    for name in global_state:
        prefix = name.split('.')[0]
        if prefix in shallow_layers:
            spliced_state[name] = global_state[name].clone()

    spliced.load_state_dict(spliced_state)
    spliced.eval()
    return spliced


# ── Hard-label sampling ───────────────────────────────────────────────────────

def sample_hard_labels(train_df, class_id, n, rng, labels_col_name):
    """Randomly sample up to n rows of class_id from train_df."""
    pool = train_df[train_df[labels_col_name] == class_id]
    n    = min(n, len(pool))
    if n == 0:
        return pool.iloc[0:0]
    return pool.sample(n=n, random_state=int(rng.integers(1e6)))


# ── Batch assembly ────────────────────────────────────────────────────────────

def assemble_unlabelled_client_batch(client_id,
                                     df_unlabelled,
                                     pred_classes,
                                     confidences,
                                     train_df,
                                     target_count,
                                     all_classes,
                                     labels_col_name,
                                     confidence_threshold,
                                     random_seed):
    """
    Build the fine-tuning DataFrame for a client that received an unlabelled batch.

    For each class in all_classes:
      - pseudo-labelled rows from the unlabelled batch (if above threshold)
      - hard-labelled top-up rows from train_df to reach target_count
    """
    rng = np.random.default_rng(random_seed + client_id)

    accepted_mask = confidences >= confidence_threshold
    accepted_df   = df_unlabelled[accepted_mask].copy()
    accepted_df[labels_col_name] = pred_classes[accepted_mask]

    pseudo_counts = Counter(pred_classes[accepted_mask].tolist())
    actual_counts = {}
    parts = []

    for cls in all_classes:
        pseudo_this_cls = accepted_df[accepted_df[labels_col_name] == cls]
        n_pseudo        = len(pseudo_this_cls)
        n_needed        = max(target_count - n_pseudo, 0)

        hard_topup = sample_hard_labels(
            train_df, cls, n_needed, rng, labels_col_name)

        parts.append(pseudo_this_cls)
        parts.append(hard_topup)
        actual_counts[cls] = n_pseudo + len(hard_topup)

    ft_df = pd.concat(parts, ignore_index=True) \
              .sample(frac=1.0, random_state=random_seed + client_id) \
              .reset_index(drop=True)
    return ft_df, pseudo_counts, actual_counts


def assemble_labelled_only_client_batch(client_id, target_count, train_df,
                                        all_classes, labels_col_name,
                                        random_seed):
    """Build the fine-tuning DataFrame for a client with only labelled data."""
    rng = np.random.default_rng(random_seed + client_id)
    parts = []
    actual_counts = {}

    for cls in all_classes:
        hard = sample_hard_labels(
            train_df, cls, target_count, rng, labels_col_name)
        parts.append(hard)
        actual_counts[cls] = len(hard)

    ft_df = pd.concat(parts, ignore_index=True) \
              .sample(frac=1.0, random_state=random_seed + client_id) \
              .reset_index(drop=True)
    return ft_df, actual_counts


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_model(model, test_csv_path, labels_col_name, batch_size=256):
    """
    Evaluate a model on the global test set.

    Returns
    -------
    loss : float
    acc  : float   accuracy
    f1   : float   weighted F1
    """
    from sklearn.metrics import f1_score, accuracy_score

    df = pd.read_csv(test_csv_path)
    if 'StartTime' in df.columns:
        df = df.drop(columns=['StartTime'])

    y = df[labels_col_name].values.astype(np.int64)
    X = df.drop(columns=[labels_col_name]).values.astype(np.float32)

    device = next(model.parameters()).device
    model.eval()

    dataset = TensorDataset(torch.tensor(X), torch.tensor(y))
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_preds  = []
    all_targets = []

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss   = criterion(logits, yb)
            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(yb.cpu().numpy())

    all_preds   = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    loss = total_loss / len(all_targets)
    acc  = accuracy_score(all_targets, all_preds)
    f1   = f1_score(all_targets, all_preds, average='weighted', zero_division=0)
    return loss, acc, f1