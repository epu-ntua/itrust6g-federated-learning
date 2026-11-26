import os
import sys
import shutil
import random
import torch
from datetime import datetime
from collections import Counter

import numpy as np

# ── Stage 1 (classification_flows) ────────────────────────────────────────────
# Self-training reuses the development-phase code of the classification_flows
# sub-component (preprocessing transforms, DNN, Flower server, training/testing
# helpers). Default: the sibling folder ../classification_flows.
CLASSIFICATION_FLOWS_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'classification_flows'))
if not os.path.isdir(CLASSIFICATION_FLOWS_DIR):
    raise FileNotFoundError(f'classification_flows not found at {CLASSIFICATION_FLOWS_DIR}')
sys.path.insert(0, CLASSIFICATION_FLOWS_DIR)

from inference_utils import load_class_mapping
from self_training_utils import (load_model, load_weights,
                                 load_train_csv,
                                 check_global_scaler,
                                 load_and_preprocess_unlabelled_csv,
                                 pseudo_label,
                                 build_local_model,
                                 splice_models,
                                 assemble_unlabelled_client_batch,
                                 assemble_labelled_only_client_batch,
                                 evaluate_model,
                                 run_finetune_fl)

# ── Reporting ─────────────────────────────────────────────────────────────────

def write_info_file(path, config_dict):
    lines = ['Self-Training — Training Info',
             '=' * 50,
             f'Generated : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
             '']
    for section, entries in config_dict.items():
        lines.append(f'[{section}]')
        for k, v in entries.items():
            lines.append(f'  {k} = {v}')
        lines.append('')
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'[self-training] Info file written → {path}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    n_unlabelled    = len(UNLABELLED_CLIENTS)
    n_labelled_only = len(LABELLED_ONLY_CLIENTS)
    n_total         = n_unlabelled + n_labelled_only

    if n_unlabelled == 0:
        raise ValueError('UNLABELLED_CLIENTS is empty — add at least one entry.')

    # Self-training relies on a global scaler only (class of incoming points unknown)
    scaler_type = check_global_scaler(PREPROC_ROOT)

    # Model input columns, in training order (taken from a training CSV),
    # and classes (class_mapping.txt) — both read from the stage-1 output
    first_train = (UNLABELLED_CLIENTS + LABELLED_ONLY_CLIENTS)[0]['train_csv']
    feature_columns = [c for c in load_train_csv(first_train).columns
                       if c != LABELS_COL_NAME]
    input_size    = len(feature_columns)
    class_mapping = load_class_mapping(PREPROC_ROOT)
    if not class_mapping:
        raise FileNotFoundError(f'class_mapping.txt not found in {PREPROC_ROOT}')
    num_classes   = len(class_mapping)
    all_classes   = sorted(class_mapping)

    print('\n' + '═' * 60)
    print(f'  Self-Training  '
          f'({n_total} clients | {n_unlabelled} with unlabelled data | '
          f'{num_classes} classes | scaler: {scaler_type})')
    print('═' * 60)
    print(f'  Classes: {class_mapping}  |  input features: {input_size}')

    # ── 1. Load model ────────────────────────────────────────────────────
    print(f'\n[1/7] Loading FL model (DNN) from {MODEL_WEIGHTS_PATH} …')
    try:
        model = load_weights(load_model(input_size, num_classes), MODEL_WEIGHTS_PATH)
    except RuntimeError as e:
        raise RuntimeError(
            f'The model in MODEL_WEIGHTS_PATH does not match PREPROC_ROOT '
            f'({input_size} input features, {num_classes} classes). Use the model '
            f'trained on this preprocessing folder.\n{e}') from None

    # ── 2. Evaluate original model ───────────────────────────────────────
    print(f'\n[2/7] Evaluating original FL model on test set …')
    orig_loss, orig_acc, orig_f1 = evaluate_model(model, TEST_DATA_PATH, LABELS_COL_NAME)
    print(f'      Original → loss {orig_loss:.4f} | acc {orig_acc:.4f} | F1 {orig_f1:.4f}')

    # ── 3. Preprocess raw unlabelled batches + pseudo-labelling ──────────
    #    For each unlabelled client:
    #      - Preprocess the RAW batch with the development-phase global
    #        transforms (imputers, OHE, global scaler)
    #      - FedTriNet: build a local model (fine-tune a copy of the FL model
    #        on the client's own labelled data) and a spliced model (shallow
    #        layers from global, deep from local); average the softmax
    #        outputs of global + local + spliced
    #      - Pseudo-label = argmax of the mean; confidence = max of the mean
    mode = ('FedTriNet 3-model averaging: global + local(finetuned) + spliced'
            if USE_TRINET else 'single model (global FL model)')
    print(f'\n[3/7] Pseudo-labelling {n_unlabelled} unlabelled batch(es) …')
    print(f'      {mode}')
    inferences = []   # list of (entry, df_unlabelled, pred_classes, confidences)
    for entry in UNLABELLED_CLIENTS:
        cid  = entry['client_id']
        df_u = load_and_preprocess_unlabelled_csv(
            entry['unlabelled_csv'], PREPROC_ROOT, FEATURES_TO_DROP,
            feature_columns)

        if USE_TRINET:
            train_df_lbl = load_train_csv(entry['train_csv'])
            # Local model — quick fine-tune of the global model
            local_model = build_local_model(
                base_model      = model,
                train_df        = train_df_lbl,
                labels_col_name = LABELS_COL_NAME,
                lr              = LOCAL_FINETUNE_LR,
                epochs          = LOCAL_FINETUNE_EPOCHS,
                batch_size      = LOCAL_FINETUNE_BATCH_SIZE,
            )
            # Spliced model — shallow from global, deep from local
            spliced_model = splice_models(
                global_model     = model,
                local_model      = local_model,
                n_shallow_layers = N_SHALLOW_LAYERS,
            )
            models = [model, local_model, spliced_model]
        else:
            models = [model]

        preds, confs = pseudo_label(models, df_u)

        above = (confs >= CONFIDENCE_THRESHOLD).sum()
        print(f'  client{cid}: {above}/{len(df_u)} points above threshold '
              f'({CONFIDENCE_THRESHOLD*100:.0f}%)')
        inferences.append((entry, df_u, preds, confs))

    # ── 4. Compute global target_count ───────────────────────────────────
    print(f'\n[4/7] Computing global target_count …')
    global_max = 0
    for entry, df_u, preds, confs in inferences:
        counts = Counter(preds[confs >= CONFIDENCE_THRESHOLD].tolist())
        if counts:
            global_max = max(global_max, max(counts.values()))
    if global_max == 0:
        raise RuntimeError(
            'No client produced any pseudo-labels above the confidence threshold.'
        )
    target_count = global_max
    print(f'      target_count per class = {target_count}')

    # ── 5. Assemble fine-tuning batches ──────────────────────────────────
    print(f'\n[5/7] Assembling fine-tuning batches …')
    ft_dfs      = {}   # client_id → DataFrame
    pseudo_info = {}   # client_id → Counter   (unlabelled clients only)
    actual_info = {}   # client_id → dict

    for entry, df_u, preds, confs in sorted(inferences,
                                            key=lambda x: x[0]['client_id']):
        cid      = entry['client_id']
        train_df = load_train_csv(entry['train_csv'])
        ft_df, pseudo_counts, actual = assemble_unlabelled_client_batch(
            cid, df_u, preds, confs, train_df, target_count,
            all_classes, LABELS_COL_NAME, CONFIDENCE_THRESHOLD, RANDOM_SEED
        )
        ft_dfs[cid]      = ft_df
        pseudo_info[cid] = pseudo_counts
        actual_info[cid] = actual
        print(f'  client{cid}: {len(ft_df)} rows assembled.')

    for entry in sorted(LABELLED_ONLY_CLIENTS, key=lambda x: x['client_id']):
        cid      = entry['client_id']
        train_df = load_train_csv(entry['train_csv'])
        ft_df, actual = assemble_labelled_only_client_batch(
            cid, target_count, train_df,
            all_classes, LABELS_COL_NAME, RANDOM_SEED
        )
        ft_dfs[cid]      = ft_df
        actual_info[cid] = actual
        print(f'  client{cid}: {len(ft_df)} rows assembled (labelled-only).')

    # Fine-tuning CSVs are written to a staging folder, renamed at the end
    staging_dir = os.path.join(RUN_DIRECTORY, '_finetuned_staging')
    if os.path.exists(staging_dir):
        shutil.rmtree(staging_dir)
    os.makedirs(staging_dir, exist_ok=True)
    ft_csvs = []
    for cid in sorted(ft_dfs):
        path = os.path.join(staging_dir, f'finetune_client{cid}.csv')
        ft_dfs[cid].to_csv(path, index=False)
        ft_csvs.append(path)

    # ── 6. Federated fine-tuning ─────────────────────────────────────────
    print(f'\n[6/7] Federated fine-tuning (lr={FINETUNE_LR}, bs={FINETUNE_BATCH_SIZE}, '
          f'epochs={FINETUNE_EPOCHS}, rounds={FINETUNE_ROUNDS}, FedAvg) …')
    ft_weights_path = run_finetune_fl(
        all_client_csvs      = ft_csvs,
        ft_run_dir           = staging_dir,
        lr                   = FINETUNE_LR,
        batch_size           = FINETUNE_BATCH_SIZE,
        model_weights_path   = MODEL_WEIGHTS_PATH,
        test_data_path       = TEST_DATA_PATH,
        labels_col_name      = LABELS_COL_NAME,
        input_size           = input_size,
        num_classes          = num_classes,
        finetune_epochs      = FINETUNE_EPOCHS,
        finetune_rounds      = FINETUNE_ROUNDS,
        server_startup_delay = SERVER_STARTUP_DELAY,
        python_executable    = PYTHON,
        project_dir          = CLASSIFICATION_FLOWS_DIR,
    )
    ft_model = load_weights(load_model(input_size, num_classes), ft_weights_path)
    ft_loss, ft_acc, ft_f1 = evaluate_model(ft_model, TEST_DATA_PATH, LABELS_COL_NAME)

    # ── 7. Evaluate, finalise & report ───────────────────────────────────
    print(f'\n[7/7] Finalising results …')
    delta          = ft_f1 - orig_f1
    is_improved    = delta > MIN_DELTA
    final_dir_name = 'finetuned_improved' if is_improved else 'finetuned_no_improvement'
    final_dir      = os.path.join(RUN_DIRECTORY, final_dir_name)

    if os.path.exists(final_dir):
        shutil.rmtree(final_dir)
    os.rename(staging_dir, final_dir)

    # Fine-tuned weights, renamed after the outcome
    orig_stem          = os.path.splitext(os.path.basename(MODEL_WEIGHTS_PATH))[0]
    saved_weights_name = (f'{orig_stem}_improved.pth' if is_improved
                          else f'{orig_stem}_finetuned_no_improvement.pth')
    saved_weights_path = os.path.join(final_dir, saved_weights_name)
    os.replace(os.path.join(final_dir, os.path.basename(ft_weights_path)),
               saved_weights_path)

    sign = '+' if delta >= 0 else ''
    print(f'\n{"─"*50}')
    print(f'  Original F1   : {orig_f1:.4f}')
    print(f'  Fine-tuned F1 : {ft_f1:.4f}  (Δ {sign}{delta:.4f})')
    if is_improved:
        print(f'  ✓ Fine-tuning IMPROVED performance — use the fine-tuned model.')
    else:
        print(f'  ✗ No meaningful improvement (Δ ≤ {MIN_DELTA}) — keep the original model.')
    print(f'  Weights saved → {saved_weights_path}')

    # Balancing entries per client
    balancing_entries = {'target_count_per_class': target_count}
    for cid in sorted(ft_dfs.keys()):
        if cid in pseudo_info:
            for cls in all_classes:
                pseudo_n = pseudo_info[cid].get(cls, 0)
                hard_n   = actual_info[cid].get(cls, 0) - pseudo_n
                balancing_entries[f'client{cid}_class_{cls}_pseudo'] = pseudo_n
                balancing_entries[f'client{cid}_class_{cls}_hard']   = max(hard_n, 0)
                balancing_entries[f'client{cid}_class_{cls}_total']  = actual_info[cid].get(cls, 0)
        else:
            for cls, cnt in actual_info[cid].items():
                balancing_entries[f'client{cid}_class_{cls}_total'] = cnt
        balancing_entries[f'client{cid}_total_rows'] = len(ft_dfs[cid])

    # Path entries
    path_entries = {
        'original_model'   : MODEL_WEIGHTS_PATH,
        'finetuned_model'  : saved_weights_path,
        'test_csv'         : TEST_DATA_PATH,
    }
    for entry in UNLABELLED_CLIENTS:
        cid = entry['client_id']
        path_entries[f'client{cid}_unlabelled_csv'] = entry['unlabelled_csv']
        path_entries[f'client{cid}_train_csv']       = entry['train_csv']
        path_entries[f'client{cid}_finetune_csv']    = os.path.join(
            final_dir, f'finetune_client{cid}.csv')
    for entry in LABELLED_ONLY_CLIENTS:
        cid = entry['client_id']
        path_entries[f'client{cid}_train_csv']    = entry['train_csv']
        path_entries[f'client{cid}_finetune_csv'] = os.path.join(
            final_dir, f'finetune_client{cid}.csv')

    pseudo_entries = {}
    for cid, counts in pseudo_info.items():
        for cls, cnt in sorted(counts.items()):
            pseudo_entries[f'client{cid}_class_{cls}_pseudo_count'] = cnt

    write_info_file(os.path.join(final_dir, 'training_info.txt'), {
        'Outcome': {
            'result'                 : 'IMPROVED' if is_improved else 'NO IMPROVEMENT',
            'total_clients'          : n_total,
            'unlabelled_clients'     : str(sorted(pseudo_info.keys())),
            'labelled_only_clients'  : str(sorted(
                e['client_id'] for e in LABELLED_ONLY_CLIENTS)),
        },
        'Fine-tuning': {
            'lr'         : FINETUNE_LR,
            'batch_size' : FINETUNE_BATCH_SIZE,
            'aggregation': 'FedAvg (fixed)',
            'epochs'     : FINETUNE_EPOCHS,
            'fl_rounds'  : FINETUNE_ROUNDS,
            'min_delta'  : MIN_DELTA,
            'fl_port'    : 8181,
        },
        'Paths'               : path_entries,
        'Preprocessing': {
            'preproc_root'    : PREPROC_ROOT,
            'scaler_type'     : scaler_type,
            'features_to_drop': str(FEATURES_TO_DROP),
        },
        'Model': {
            'model_type'  : 'dnn',
            'input_size'  : input_size,
            'num_classes' : num_classes,
        },
        'Self-Training Config': {
            'pseudo_labelling'    : mode,
            'confidence_threshold': CONFIDENCE_THRESHOLD,
            'random_seed'         : RANDOM_SEED,
            'classes'             : str(class_mapping),
            'target_count_policy' : 'global max across all unlabelled clients',
        },
        'Pseudo-Labels'       : pseudo_entries,
        'Balancing'           : balancing_entries,
        'Results': {
            'original_loss'  : f'{orig_loss:.6f}',
            'original_acc'   : f'{orig_acc:.6f}',
            'original_f1'    : f'{orig_f1:.6f}',
            'finetuned_loss' : f'{ft_loss:.6f}',
            'finetuned_acc'  : f'{ft_acc:.6f}',
            'finetuned_f1'   : f'{ft_f1:.6f}',
            'delta_f1'       : f'{sign}{delta:.6f}',
        },
    })

    print('═' * 60)
    print('  Self-Training — done.')
    print('═' * 60 + '\n')

# ==================================== CONFIGURATION ====================================

# ------------------------------------- DATA related ------------------------------------
DATA_DIRECTORY = ...

# Preprocessing output folder of the development phase (classification_flows/preprocessing/preprocessing_use_case.py):
# imputers, encoder, scaler, class_mapping.txt, scaler_info.txt.
# The raw unlabelled batches are preprocessed with these artifacts.
# Must have been produced with a GLOBAL scaler option: 'global', 'log_global' or 'quantile'.
PREPROC_ROOT = os.path.join(DATA_DIRECTORY, ...)

# Columns dropped during training — must match features_to_drop in train_test_sets()
FEATURES_TO_DROP = ['dVid', 'sVid']

# Clients that receive an unlabelled batch: RAW flow CSV (no label column).
UNLABELLED_CLIENTS = [
    {
        'client_id'      : 1,
        'unlabelled_csv' : os.path.join(PREPROC_ROOT, 'unlabelled_raw_mixed_2.csv'),
        'train_csv'      : os.path.join(PREPROC_ROOT, 'training_client1.csv'),
    },
]

# Clients that only contribute hard-labelled points from their local training dataset (no unlabelled data).
LABELLED_ONLY_CLIENTS = [
    {
        'client_id': 2,
        'train_csv': os.path.join(PREPROC_ROOT, 'training_client2.csv'),
    },
    {
        'client_id': 3,
        'train_csv': os.path.join(PREPROC_ROOT, 'training_client3.csv'),
    },
]

TEST_DATA_PATH  = os.path.join(PREPROC_ROOT, 'test.csv')
LABELS_COL_NAME = 'Class Label'

# ------------------------------------ MODEL related -----------------------------------
RUN_DIRECTORY = os.path.join(PREPROC_ROOT, ...) #also the output directory

# Pre-trained model path and input-output dimension.
# Self-training supports the DNN only (model_dnn.py).
# Input size and number of classes are read from PREPROC_ROOT (training CSVs, class_mapping.txt).
MODEL_WEIGHTS_PATH = os.path.join(RUN_DIRECTORY, 'fl_model_weights.pth')

# Self-training confidence threshold.
# Only points classified above this confidence are used for self-training
CONFIDENCE_THRESHOLD = 0.80

# Fine-tuning hyper-parameters (one federated fine-tuning run, FedAvg)
FINETUNE_LR         = 0.0001
FINETUNE_BATCH_SIZE = 16
FINETUNE_EPOCHS     = 5
FINETUNE_ROUNDS     = 5

# Minimum F1 gain over the original model to count as a real improvement.
MIN_DELTA = 1e-3

# ────────────────────────── FedTriNet configuration ──────────────────────────
# Enable three-model pseudo-labelling (Che et al., IEEE Big Data 2021).
# When False, falls back to FL-model pseudo-labelling.
USE_TRINET = True

# Local model — quick fine-tune of the global model on the client's own
# labelled training data. Not a full training run — just enough to capture
# local class-specific characteristics.
LOCAL_FINETUNE_LR         = 0.001
LOCAL_FINETUNE_EPOCHS     = 3
LOCAL_FINETUNE_BATCH_SIZE = 64

# Spliced model — number of leading trainable layers taken from the global
# model; the rest come from the local model.
# For the DNN (fc1 → output): 1 means fc1 global, output local
N_SHALLOW_LAYERS = 1

# -------------------------------------- CONSTANTS --------------------------------------
SERVER_STARTUP_DELAY = 4
RANDOM_SEED          = 42
PYTHON               = sys.executable
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


if __name__ == '__main__':
    main()