"""
inference_from_raw_csv.py
─────────────────────────
Run anomaly-detection inference on a raw (unpreprocessed) network flow CSV
using the trained federated VAE model.

Works for both benign and attack traffic — the file does not need to know
which type it is receiving.  Each row is scored independently via VAE
reconstruction loss and classified as benign or non-benign against a
pre-computed threshold.

Inputs
──────
  input_path     : raw CSV (any traffic type, unpreprocessed)
  model_path     : path to fl_model_weights.pth
  preproc_dir    : directory produced by preprocess.py
                   (contains num_imputer.pkl, scaler.pkl, cat_imputer.pkl,
                    encoder.pkl, feature_schema.json)
  threshold_path : path to a threshold .pkl saved by threshold.py
  output_dir     : directory where the enriched output CSV is saved

Output CSV columns
──────────────────
  <all original raw columns>
  + Threshold | Reconstruction Loss | Predicted Label | Predicted Name
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


IDENTIFIER_COLUMNS = ['Unnamed: 0', 'StartTime', 'SrcAddr', 'DstAddr',
                      'Seq', 'Proto', 'Sport', 'Dport']


# ─────────────────────────────────────────────────────────────────────────────
#  Utils
# ─────────────────────────────────────────────────────────────────────────────

def _load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def _preprocess(df, preproc_dir):
    """
    Apply the saved transformers (imputer → scaler → OHE) in the same order
    used during training, then reorder columns to match the model's expected
    input as recorded in feature_schema.json.
    """
    schema_path = os.path.join(preproc_dir, 'feature_schema.json')
    with open(schema_path) as f:
        schema = json.load(f)

    numerical_features   = schema['numerical_features']
    categorical_features = schema['categorical_features']
    feature_columns      = schema['feature_columns']

    # ── Column presence check ─────────────────────────────────────────────────
    expected = set(numerical_features + categorical_features)
    missing  = expected - set(df.columns)
    if missing:
        raise ValueError(
            f"Input CSV is missing features that were present during training: "
            f"{sorted(missing)}\n"
            f"Ensure the CSV was captured with the same feature set."
        )

    # ── Handle infinities ─────────────────────────────────────────────────────
    df[numerical_features] = df[numerical_features].replace([np.inf, -np.inf], np.nan)

    # ── Numerical imputation ──────────────────────────────────────────────────
    num_imp_data = _load_pkl(os.path.join(preproc_dir, 'num_imputer.pkl'))
    df[numerical_features] = num_imp_data['imputer'].transform(df[numerical_features])

    # ── Scaling — clip to [0,1] as done for test/inference data ──────────────
    scaler_data = _load_pkl(os.path.join(preproc_dir, 'scaler.pkl'))
    df[numerical_features] = scaler_data['scaler'].transform(df[numerical_features]).clip(0, 1)

    # ── Categorical imputation + OHE ──────────────────────────────────────────
    if categorical_features:
        cat_imp_data = _load_pkl(os.path.join(preproc_dir, 'cat_imputer.pkl'))
        df[categorical_features] = cat_imp_data['imputer'].transform(df[categorical_features])

        enc_data = _load_pkl(os.path.join(preproc_dir, 'encoder.pkl'))
        encoder  = enc_data['encoder']
        ohe_arr  = encoder.transform(df[categorical_features])
        ohe_df   = pd.DataFrame(
            ohe_arr,
            columns=encoder.get_feature_names_out(categorical_features),
            index=df.index
        )
        df = df.drop(columns=categorical_features).join(ohe_df)

    # ── Align column order to model expectation ───────────────────────────────
    return df[feature_columns]


def _load_model(model_path, input_size, device):
    """
    Load the VAE from saved weights.  The latent_dim is inferred directly
    """
    from model_vae import VariationalAutoencoder
    state_dict = torch.load(model_path, map_location=device)
    latent_dim = state_dict['fc_mu.weight'].shape[0]
    model = VariationalAutoencoder(input_size, latent_dim).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f'[INFO] VAE architecture — input_dim: {input_size}, latent_dim: {latent_dim}')
    return model


def _per_row_loss(model, feature_tensor, device, batch_size=256):
    """
    Compute the VAE loss (reconstruction + KL) for each row individually.
    """
    all_losses = []
    with torch.no_grad():
        for start in range(0, len(feature_tensor), batch_size):
            batch = feature_tensor[start:start + batch_size].to(device)
            recon, mu, logvar = model(batch)

            recon_loss = F.mse_loss(recon, batch, reduction='none').mean(dim=1)
            kl_loss    = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=1)

            all_losses.append((recon_loss + kl_loss).cpu().numpy())

    return np.concatenate(all_losses)


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def inference_from_raw_csv(input_path,
                           model_path,
                           preproc_dir,
                           threshold_path,
                           output_dir,
                           features_to_drop=None):
    """
    Run anomaly-detection inference on a raw (unpreprocessed) CSV.

    Parameters
    ----------
    input_path      : Path to raw CSV (benign or attack, unpreprocessed).
    model_path      : Path to fl_model_weights.pth.
    preproc_dir     : Directory produced by preprocess.py (contains .pkl
                      transformer files and feature_schema.json).
    threshold_path  : Path to threshold .pkl saved by threshold.py.
    output_dir      : Directory where the enriched output CSV is saved.
    features_to_drop: Columns dropped during training (e.g. ['dVid', 'sVid']).

    Returns
    -------
    pd.DataFrame : original raw columns + Threshold | Reconstruction Loss |
                   Predicted Label | Predicted Name
    """

    if features_to_drop is None:
        features_to_drop = []

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[INFO] Device: {device}')

    # ── 1. Load raw CSV ───────────────────────────────────────────────────────
    print(f'[INFO] Loading: {input_path}')
    original_df = pd.read_csv(input_path, low_memory=False)
    print(f'[INFO] Raw shape: {original_df.shape}')

    # ── 2. Drop identifiers + extra columns ───────────────────────────────────
    drop_cols = set(features_to_drop) | set(IDENTIFIER_COLUMNS)
    proc_df   = original_df.drop(
        columns=[c for c in drop_cols if c in original_df.columns]
    ).copy()

    # ── 3. Preprocess ─────────────────────────────────────────────────────────
    proc_df = _preprocess(proc_df, preproc_dir)
    print(f'[INFO] Shape after preprocessing: {proc_df.shape}')

    # ── 4. Load model ─────────────────────────────────────────────────────────
    with open(os.path.join(preproc_dir, 'feature_schema.json')) as f:
        input_size = json.load(f)['input_dim']
    model = _load_model(model_path, input_size, device)

    # ── 5. Per-row reconstruction loss ────────────────────────────────────────
    feature_tensor = torch.tensor(proc_df.values, dtype=torch.float32)
    row_losses     = _per_row_loss(model, feature_tensor, device)
    print(f'[INFO] Loss — min: {row_losses.min():.4f}  '
          f'max: {row_losses.max():.4f}  mean: {row_losses.mean():.4f}')

    # ── 6. Load threshold ─────────────────────────────────────────────────────
    threshold = float(_load_pkl(threshold_path)['threshold'])
    print(f'[INFO] Threshold: {threshold:.4f}')

    # ── 7. Predict ────────────────────────────────────────────────────────────
    predicted_labels = (row_losses > threshold).astype(int)
    predicted_names  = np.where(predicted_labels == 0, 'benign', 'non-benign')

    # ── 8. Build output DataFrame ─────────────────────────────────────────────
    output_df = original_df.copy()
    output_df['Threshold']           = threshold
    output_df['Reconstruction Loss'] = row_losses
    output_df['Predicted Label']     = predicted_labels
    output_df['Predicted Name']      = predicted_names

    # ── 9. Save ───────────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    base_name   = os.path.splitext(os.path.basename(input_path))[0]
    model_tag   = os.path.basename(os.path.dirname(model_path))
    output_path = os.path.join(output_dir, f'{base_name}_{model_tag}.csv')
    output_df.to_csv(output_path, index=False)
    print(f'[INFO] Saved to: {output_path}')

    # ── 10. Summary ───────────────────────────────────────────────────────────
    n_total  = len(predicted_labels)
    n_benign = int((predicted_labels == 0).sum())
    n_attack = int((predicted_labels == 1).sum())
    print(f'\n[SUMMARY] {n_total} rows total')
    print(f'  benign     : {n_benign:5d}  ({100 * n_benign / n_total:.1f}%)')
    print(f'  non-benign : {n_attack:5d}  ({100 * n_attack / n_total:.1f}%)')

    return output_df


# if __name__ == '__main__':
#
#     base_path = ...
#
#     # raw csv path
#     input_path = ...
#
#     model_path = ...
#
#     # dir produced by preprocessing.py
#     preproc_dir = ...
#
#     threshold_path = ...
#
#     output_dir = ...
#
#     # columns dropped during training — must match preprocessing.py
#     features_to_drop = ['dVid', 'sVid']
#
#     inference_from_raw_csv(
#         input_path       = input_path,
#         model_path       = model_path,
#         preproc_dir      = preproc_dir,
#         threshold_path   = threshold_path,
#         output_dir       = output_dir,
#         features_to_drop = features_to_drop,
#     )