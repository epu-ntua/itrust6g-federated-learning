import os
import numpy as np
import pandas as pd
import torch

# ====================================== Utils block ========================================
from inference_utils import (load_class_mapping, load_trained_model,
                             build_output_df, raw_to_model_features,
                             softmax_probs)

SEQ_LEN = 10 # Sliding-window length of the LSTM — must match training (flower_client.py / flower_server.py use 10)

# ================================= Main inference function block ============================

def inference_from_raw_csv(input_path,
                           model_path,
                           preproc_root,
                           output_dir,
                           seq_len=SEQ_LEN):
    """
    Inference on a raw (un-preprocessed) CSV of unknown traffic class.

    Everything about the model and its features is read from the training
    outputs, so only paths need to be given:
      - classes / number of classes : preproc_root/class_mapping.txt
      - model features & transforms : preproc_root artifacts (imputers, OHE,
                                      scaler option detected automatically)
      - model type (dnn / lstm)     : detected from the weights in model_path

    • global / log_global / quantile  →  single pass
        Numerical features are scaled with the one global scaler
        (signed log1p applied first for log_global), the model is run once,
        and the prediction is the argmax of the softmax; the confidence is
        the corresponding softmax probability.

    • per_class  →  max-self-confidence
        For each per-class scaler, the entire dataset is preprocessed and run
        through the model. From each class-scaler pass, only that class's own
        softmax probability is extracted — the "self-confidence" of the model
        that the point belongs to the class whose scaler was used.
        The final prediction for each row is the class with the highest
        self-confidence. By construction, the winning scaler and the predicted
        class are always the same — there is no routing dependency.

    DNN : one prediction per row.
    LSTM: sliding windows of seq_len rows; the first seq_len − 1 rows are left
          unclassified (see README, Remark 1/2).

    Output: the original dataframe with three new columns:
        - Prediction confidence  (float, softmax probability for the winning class)
        - Predicted label        (int, class id)
        - Predicted class name   (str, human-readable class name)

    Parameters
    ----------
    input_path   : Path to raw CSV file.
    model_path   : Path to fl_model_weights.pth.
    preproc_root : Root directory of the preprocessing output (global_*.pkl,
                   class_mapping.txt, scaler_info.txt and the scaler artifacts).
    output_dir   : Directory where the output CSV will be saved.
    seq_len      : LSTM window length, must match training (default 10).
    """

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[INFO] Device: {device}')

    # ── 1. Load raw CSV ──────────────────────────────────────────────────────
    print(f'[INFO] Loading raw CSV: {input_path}')
    original_df = pd.read_csv(input_path)
    print(f'[INFO] Raw shape: {original_df.shape}')

    # ── 2. Classes (from training) ───────────────────────────────────────────
    class_mapping = load_class_mapping(preproc_root)
    if not class_mapping:
        raise FileNotFoundError(f'class_mapping.txt not found in {preproc_root}')
    num_classes = len(class_mapping)
    print(f'[INFO] Class mapping: {class_mapping}')

    # ── 3. Preprocessing — same transforms as training ───────────────────────
    #    (identifier columns / StartTime dropped, global imputers + OHE, and the
    #     scaler option used in training; per_class → one view per class scaler)
    scaler_type, views = raw_to_model_features(original_df, preproc_root)
    print(f'[INFO] Scaler option used in training: {scaler_type}')
    n_features = next(iter(views.values())).shape[1]
    print(f'[INFO] Total model features:        {n_features}')

    # ── 4. Load model (once — reused for all passes) ─────────────────────────
    try:
        model, model_type = load_trained_model(model_path, n_features,
                                               num_classes, device)
    except RuntimeError as e:
        raise RuntimeError(
            f'The model in model_path does not match preproc_root ({n_features} '
            f'input features, {num_classes} classes). '
            f'Use the model trained on this preprocessing folder.\n{e}') from None
    print(f'[INFO] Loaded {model_type.upper()} model from: {model_path}')

    if scaler_type == 'per_class':
        final_labels, final_probs, valid_start = _per_class_inference(
            model, model_type, device, seq_len, class_mapping, num_classes, views)
    else:
        final_labels, final_probs, valid_start = _global_inference(
            model, model_type, device, seq_len, views[None])

    print(f'\n[RESULTS] Final class distribution:')
    for cls_id in sorted(np.unique(final_labels)):
        mask     = final_labels == cls_id
        count    = int(mask.sum())
        cls_name = class_mapping.get(int(cls_id), f'class_{cls_id}')
        print(f'  {cls_name:30s}: {count:5d}  '
              f'({100 * count / len(final_labels):.1f}%)  '
              f'avg confidence: {final_probs[mask].mean():.4f}')

    # ── 5. Build output dataframe ────────────────────────────────────────────
    output_df, pred_names = build_output_df(
        original_df, final_labels, final_probs, class_mapping, valid_start)

    # ── 6. Save ───────────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    base_name   = os.path.splitext(os.path.basename(input_path))[0]
    model_tag   = os.path.basename(os.path.dirname(model_path))
    output_path = os.path.join(output_dir,
                               f'{base_name}_{model_tag}_{scaler_type}.csv')
    output_df.to_csv(output_path, index=False)
    print(f'\n[INFO] Predictions saved to: {output_path}')
    print(f'[INFO] Output shape: {output_df.shape}')
    if valid_start:
        print(f'[INFO] First {valid_start} rows left unclassified (LSTM window)')

    # ── 7. Summary ────────────────────────────────────────────────────────────
    print(f'\n[SUMMARY] Final predicted class distribution:')
    counts = pd.Series(pred_names).value_counts()
    for cls, cnt in counts.items():
        print(f'  {cls:30s}: {cnt:5d}  ({100 * cnt / len(pred_names):.1f}%)')

    return output_df


# ══════════════════════════════════════════════════════════════════════════════
#  Global scalers (global / log_global / quantile) — single pass
# ══════════════════════════════════════════════════════════════════════════════

def _global_inference(model, model_type, device, seq_len, features):
    print(f'\n[INFERENCE] Single pass with the global scaler ...')
    probs, valid_start = softmax_probs(model, features, model_type, device, seq_len)
    return probs.argmax(axis=1).astype(int), probs.max(axis=1), valid_start


# ══════════════════════════════════════════════════════════════════════════════
#  Per-class scalers — one pass per class, max self-confidence
# ══════════════════════════════════════════════════════════════════════════════

def _per_class_inference(model, model_type, device, seq_len, class_mapping,
                         num_classes, views):
    # For each class C with class id i:
    #   - views[i] = data scaled with class C's scaler
    #   - Run model → full softmax matrix (N', num_classes)
    #   - Extract column i → "self-confidence" for class C
    # Then for each row, the predicted class is the one with the highest
    # self-confidence. For LSTM, N' = N − seq_len + 1 (one value per window).
    print(f'\n[INFERENCE] Running {len(views)} class-scaler passes ...')

    self_confidence = None
    valid_start     = 0

    for cls_id in sorted(views):
        probs, valid_start = softmax_probs(model, views[cls_id], model_type,
                                           device, seq_len)
        if self_confidence is None:
            self_confidence = np.full((len(probs), num_classes), -1.0)
        self_confidence[:, cls_id] = probs[:, cls_id]
        print(f'  {class_mapping[cls_id]:30s}: done  '
              f'(mean self-confidence: {self_confidence[:, cls_id].mean():.4f})')

    # By construction: predicted class = winning scaler (always the same)
    return (self_confidence.argmax(axis=1).astype(int),
            self_confidence.max(axis=1),
            valid_start)


# if __name__ == '__main__':
#
#     # ── CONFIG ───────────────────────────────────────────────────────────────
#     # Only paths are needed: classes, features, scaler option and model type are
#     # read from the training outputs (preproc_root and the model weights).
#     base_path   = ...
#
#     # Path to the raw (unpreprocessed) CSV to run inference on
#     input_path = os.path.join(base_path, ...)
#
#     # Path to the trained model weights
#     model_path  = os.path.join(base_path, ...)
#
#     # Root preprocessing directory of the training run of that model
#     # (global_*.pkl, class_mapping.txt, scaler_info.txt and scaler artifacts)
#     preproc_root = os.path.join(base_path, ...)
#
#     # Directory where the output CSV will be saved
#     output_dir  = os.path.join(base_path, ...)
#
#     # ── END CONFIG ───────────────────────────────────────────────────────────
#
#     inference_from_raw_csv(
#         input_path   = input_path,
#         model_path   = model_path,
#         preproc_root = preproc_root,
#         output_dir   = output_dir,
#     )