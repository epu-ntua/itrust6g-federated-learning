# multi-source data; each directory is a single class.
# Imputation and OHE encoding are fitted globally across all classes.
# Scaling of numerical features is selectable via `scaler_type`:
#   'global'     — one MinMaxScaler fitted on all classes' training data
#   'log_global' — signed log1p (sign(x)*log(1+|x|)), then one global MinMaxScaler
#   'per_class'  — one MinMaxScaler per class (previous default behaviour)
#   'quantile'   — one global QuantileTransformer (uniform output, in [0, 1])
# Optional duplicate removal is selectable via `drop_duplicates`:
#   None       — keep all rows (previous behaviour)
#   'raw'      — drop rows identical across ALL raw CSV columns
#   'features' — drop rows identical across the model's feature columns
#                (identifiers, StartTime and features_to_drop are ignored)
# Duplicates are removed per class, after sorting by StartTime and before the
# 90/10 time split; the earliest occurrence is kept.
# Class selection, applied before preprocessing starts:
#   classes_to_ignore — class names to leave out entirely, e.g. ['netscan']
#   merge_dos         — True: all remaining DoS classes (dos_classes) become
#                       one class 'dos'. Each capture CSV is still processed on
#                       its own (sorting, duplicates, 90/10 split, client chunks);
#                       merging only changes its label.

import os
import gc
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from utils import save_pickle, signed_log1p, resolve_classes, MERGED_DOS_NAME

# Supported scaling options. 'per-class' is accepted as an alias of 'per_class'.
SCALER_TYPES = ('global', 'log_global', 'per_class', 'quantile')

# File name of the single scaler saved for the global options
# (per_class keeps saving preprocessing_<class>/scaler.pkl as before).
GLOBAL_SCALER_FILENAME = {
    'global':     'scaler_global.pkl',
    'log_global': 'scaler_log_global.pkl',
    'quantile':   'scaler_quantile.pkl',
}

# Columns dropped before any transform is applied.
IDENTIFIER_COLUMNS = ['SrcAddr', 'DstAddr', 'Seq', 'Sport', 'Dport', 'Proto']

# Supported duplicate-removal options (None = keep everything).
DEDUP_OPTIONS = (None, 'raw', 'features')

# Label columns that may exist in the raw CSVs; never part of the feature set.
LABEL_COLUMNS = ['Class Label', 'Attack Label']

# Single source of truth for the OHE missing-value placeholder.
# Must match inference_utils.preprocess_raw_global exactly.
MISSING = '___MISSING___'


# ── Helpers ───────────────────────────────────────────────────────────────────

def normalise_dedup_option(drop_duplicates):
    """Validate the duplicate-removal option. None / False / 'none' → None."""
    if drop_duplicates in (None, False) or str(drop_duplicates).strip().lower() == 'none':
        return None
    opt = str(drop_duplicates).strip().lower()
    if opt not in DEDUP_OPTIONS:
        raise ValueError(f"Unknown drop_duplicates '{drop_duplicates}'. "
                         f"Choose one of: None, 'raw', 'features'")
    return opt


def read_sorted_csv(csv_path, class_name, features_to_drop, drop_duplicates=None,
                    verbose=False):
    """
    Read a raw class CSV, sort by StartTime and optionally drop duplicates.
    Used by both fit_transforms and load_class_data so that the transforms are
    fitted on exactly the rows that end up in the training files.

    Returns (df_sorted_deduped, n_removed).
    """
    df_full = pd.read_csv(csv_path)
    if 'StartTime' not in df_full.columns:
        raise ValueError(f"{class_name}: Missing 'StartTime' column")

    # With dedup on, use a stable sort so 'keep first' = earliest in file order
    # for tied StartTimes; without dedup keep the original sort (same output as before).
    sort_kind = 'stable' if drop_duplicates is not None else 'quicksort'
    df_full = df_full.sort_values('StartTime', kind=sort_kind).reset_index(drop=True)

    n_before = len(df_full)
    if drop_duplicates == 'raw':
        df_full = df_full.drop_duplicates(keep='first')
    elif drop_duplicates == 'features':
        ignore = (set(features_to_drop) | set(IDENTIFIER_COLUMNS)
                  | {'StartTime'} | set(LABEL_COLUMNS))
        subset = [c for c in df_full.columns if c not in ignore]
        df_full = df_full.drop_duplicates(subset=subset, keep='first')
    df_full = df_full.reset_index(drop=True)
    n_removed = n_before - len(df_full)

    if verbose and drop_duplicates is not None:
        pct = 100 * n_removed / n_before if n_before else 0.0
        print(f'  {class_name}: dropped {n_removed} duplicate rows '
              f'({pct:.1f}%, mode={drop_duplicates}) → {len(df_full)} rows')
    return df_full, n_removed


def load_class_data(csv_path, class_name, features_to_drop, drop_duplicates=None):
    """
    Load a raw CSV file, sort by StartTime, optionally drop duplicates,
    extract identifiers, drop identifier and user-specified columns, and attach
    a string class label (replaced with a numeric id after transforms).
    """
    df_full, _ = read_sorted_csv(csv_path, class_name, features_to_drop,
                                 drop_duplicates)

    identifiers = df_full[[c for c in IDENTIFIER_COLUMNS
                            if c in df_full.columns]].copy()

    drop_cols = set(features_to_drop) | set(IDENTIFIER_COLUMNS) | {'StartTime'}
    df = df_full.drop(columns=[c for c in drop_cols if c in df_full.columns])

    df['Class Label'] = class_name
    return df, identifiers, df_full['StartTime']


def time_based_split(df, start_times, train_ratio=0.9):
    split_idx = int(len(df) * train_ratio)
    return (df.iloc[:split_idx].copy(),
            df.iloc[split_idx:].copy(),
            start_times.iloc[:split_idx],
            start_times.iloc[split_idx:])


def split_into_clients(train_df, num_clients):
    chunk_size = len(train_df) // num_clients
    chunks = []
    for i in range(num_clients):
        start = i * chunk_size
        end   = (i + 1) * chunk_size if i < num_clients - 1 else len(train_df)
        chunks.append(train_df.iloc[start:end].copy())
    return chunks


def write_client_info_file(client_id, class_ranges, save_directory):
    path = os.path.join(save_directory, f'client{client_id}_info.txt')
    with open(path, 'w') as f:
        for class_name, (start, end) in class_ranges.items():
            f.write(f'{class_name}: StartTime from {start} to {end}\n')


# ── Transform fitting ─────────────────────────────────────────────────────────

def normalise_scaler_type(scaler_type):
    """Validate the scaler option and map aliases (e.g. 'per-class') to canonical names."""
    st = str(scaler_type).strip().lower().replace('-', '_')
    if st not in SCALER_TYPES:
        raise ValueError(f"Unknown scaler_type '{scaler_type}'. "
                         f"Choose one of: {', '.join(SCALER_TYPES)}")
    return st


def build_scaler(scaler_type, n_rows):
    """Return an unfitted scaler object for the given option."""
    if scaler_type == 'quantile':
        return QuantileTransformer(output_distribution='uniform',
                                   n_quantiles=min(1000, n_rows),
                                   random_state=0)
    # 'global', 'log_global' and 'per_class' all use MinMax scaling
    return MinMaxScaler()


def fit_transforms(sources, features_to_drop, save_directory,
                   scaler_type='per_class', drop_duplicates=None):
    """
    sources : list of (csv_path, source_name, class_name) from resolve_classes()

    Read the training portion (first 90%) of every source CSV and fit:
      - Global numerical imputer   (used everywhere)
      - Scaler(s) according to `scaler_type`
      - Global categorical imputer (used everywhere)
      - Global OHE encoder         (used everywhere)

    Fitting order:
        1. Global numerical imputer   — fitted on all numerical columns
        2. Scaler(s)                  — fitted on imputed numerical data:
             global     → one MinMaxScaler on all classes
             log_global → signed log1p, then one MinMaxScaler on all classes
             per_class  → one MinMaxScaler per class (a merged class uses the
                          training rows of all its source CSVs)
             quantile   → one QuantileTransformer (uniform) on all classes
        3. Global categorical imputer — fitted on all categorical columns
        4. Global OHE encoder         — fitted on imputed categorical data

    Saved artifacts:
        global_num_imputer.pkl               — numerical imputer (global)
        scaler_global.pkl                    — if scaler_type == 'global'
        scaler_log_global.pkl                — if scaler_type == 'log_global'
                                               (MinMaxScaler fitted on log data;
                                                pickle has 'log_transform': True)
        scaler_quantile.pkl                  — if scaler_type == 'quantile'
        preprocessing_<class>/scaler.pkl     — if scaler_type == 'per_class'
        global_cat_imputer.pkl               — categorical imputer (global)
        global_onehot_encoder.pkl            — OHE encoder (global)
        scaler_info.txt                      — which scaler option was used
    Every scaler pickle also carries 'scaler_type' and 'log_transform' keys.

    If `drop_duplicates` is set, duplicates are removed per class before the
    90/10 split (see read_sorted_csv) and a summary is written to
    duplicates_info.txt.

    Returns
        class_scalers : dict class_name → fitted scaler. For the global options
                        every class maps to the same scaler object.
        log_transform : bool, True if signed log1p must be applied before scaling.
    """
    scaler_type     = normalise_scaler_type(scaler_type)
    drop_duplicates = normalise_dedup_option(drop_duplicates)
    log_transform   = scaler_type == 'log_global'
    drop_cols = set(features_to_drop) | set(IDENTIFIER_COLUMNS) | {'StartTime'}

    # ── Read training data per source CSV, grouped by class ───────────────────
    print('[preprocessing] Reading CSVs to fit transforms ...')
    class_frames = {}   # class_name → DataFrame (training portion, features only)
    dup_counts   = {}   # source_name → (rows before, rows removed)
    for csv_path, source_name, class_name in sources:
        df, n_removed = read_sorted_csv(csv_path, source_name, features_to_drop,
                                        drop_duplicates, verbose=True)
        dup_counts[source_name] = (len(df) + n_removed, n_removed)
        split_idx = int(len(df) * 0.9)
        df = df.iloc[:split_idx].drop(
            columns=[c for c in drop_cols if c in df.columns])
        df = df.drop(columns=[c for c in LABEL_COLUMNS if c in df.columns])
        if class_name in class_frames:
            class_frames[class_name] = pd.concat([class_frames[class_name], df],
                                                 ignore_index=True)
        else:
            class_frames[class_name] = df
        label = (source_name if source_name == class_name
                 else f'{source_name} (→ {class_name})')
        print(f'  {label}: {len(df)} training rows')

    all_data = pd.concat(class_frames.values(), ignore_index=True)
    print(f'  Total rows for fitting: {len(all_data)}')

    if drop_duplicates is not None:
        with open(os.path.join(save_directory, 'duplicates_info.txt'), 'w') as f:
            f.write(f'drop_duplicates = {drop_duplicates}\n')
            f.write('(removed per class before the 90/10 split, earliest kept)\n\n')
            for source_name, (n_before, n_removed) in dup_counts.items():
                pct = 100 * n_removed / n_before if n_before else 0.0
                f.write(f'{source_name}: {n_before} rows → {n_before - n_removed} '
                        f'(removed {n_removed}, {pct:.1f}%)\n')

    # ── Identify feature groups ───────────────────────────────────────────────
    numerical_features = all_data.select_dtypes(
        include=['int64', 'float64']).columns.tolist()
    categorical_features = all_data.select_dtypes(
        include=['object']).columns.tolist()

    print(f'  Numerical features ({len(numerical_features)}): {numerical_features}')
    print(f'  Categorical features ({len(categorical_features)}): {categorical_features}')

    # ── 1. Global numerical imputer ───────────────────────────────────────────
    num_imputer = SimpleImputer(strategy='mean')
    num_imputer.fit(all_data[numerical_features])
    save_pickle(num_imputer, save_directory,
                'global_num_imputer.pkl', numerical_features)

    # ── 2. Scaler(s) ──────────────────────────────────────────────────────────
    print(f'[preprocessing] Scaler option: {scaler_type}')
    scaler_meta = {'scaler_type': scaler_type, 'log_transform': log_transform}

    def imputed_numeric(frame):
        values = num_imputer.transform(frame[numerical_features])
        if log_transform:
            values = signed_log1p(values)
        return pd.DataFrame(values, columns=numerical_features)

    class_scalers = {}
    if scaler_type == 'per_class':
        for class_name, class_df in class_frames.items():
            class_scaler = build_scaler(scaler_type, len(class_df))
            class_scaler.fit(imputed_numeric(class_df))
            class_dir = os.path.join(save_directory,
                                      f'preprocessing_{class_name}')
            save_pickle(class_scaler, class_dir, 'scaler.pkl',
                        numerical_features, metadata=scaler_meta)
            class_scalers[class_name] = class_scaler
            print(f'  Saved per-class scaler: preprocessing_{class_name}/scaler.pkl')
    else:
        scaler = build_scaler(scaler_type, len(all_data))
        imputed_all = imputed_numeric(all_data)
        scaler.fit(imputed_all)
        del imputed_all
        save_pickle(scaler, save_directory,
                    GLOBAL_SCALER_FILENAME[scaler_type], numerical_features,
                    metadata=scaler_meta)
        class_scalers = {class_name: scaler for class_name in class_frames}

    with open(os.path.join(save_directory, 'scaler_info.txt'), 'w') as f:
        f.write(f'scaler_type   = {scaler_type}\n')
        f.write(f'log_transform = {log_transform}\n')
        if scaler_type == 'per_class':
            f.write('artifacts     = preprocessing_<class>/scaler.pkl\n')
        else:
            f.write(f'artifacts     = {GLOBAL_SCALER_FILENAME[scaler_type]}\n')

    # ── 3. Global categorical imputer ─────────────────────────────────────────
    if categorical_features:
        cat_imputer = SimpleImputer(strategy='most_frequent')
        cat_imputer.fit(all_data[categorical_features])
        save_pickle(cat_imputer, save_directory,
                    'global_cat_imputer.pkl', categorical_features)
    else:
        cat_imputer = None

    # ── 4. Global OHE encoder ─────────────────────────────────────────────────
    # Fitted on imputed categorical data — cast to str only here
    if categorical_features:
        imputed_cat = pd.DataFrame(
            cat_imputer.transform(all_data[categorical_features]),
            columns=categorical_features
        ).astype(str)
        global_encoder = OneHotEncoder(sparse_output=False,
                                       handle_unknown='ignore', drop=None)
        global_encoder.fit(imputed_cat)
        save_pickle(global_encoder, save_directory,
                    'global_onehot_encoder.pkl', categorical_features)
    else:
        global_encoder = None

    del all_data, class_frames
    gc.collect()

    return (num_imputer, class_scalers, log_transform, cat_imputer,
            global_encoder, numerical_features, categorical_features)


# ── Transform application ─────────────────────────────────────────────────────

def apply_transforms(df, num_imputer, scaler, cat_imputer, global_encoder,
                     numerical_features, categorical_features,
                     log_transform=False):
    """
    Apply transforms to a dataframe in the correct order:
        1. Numerical impute   — fills NaN with global column mean
        2. Scale              — optional signed log1p, then the chosen scaler
        3. Categorical impute — fills NaN with global most-frequent value
        4. OHE encode         — replaces categorical columns with binary dummies

    The `scaler` parameter is the fitted scaler for the current class
    (the same global scaler for every class unless scaler_type == 'per_class').
    Set `log_transform=True` for the 'log_global' option.
    """
    df = df.copy()

    # ── 1. Numerical impute ───────────────────────────────────────────────────
    num_cols = [c for c in numerical_features if c in df.columns]
    if num_cols:
        df[num_cols] = num_imputer.transform(df[num_cols])

    # ── 2. Scale ──────────────────────────────────────────────────────────────
    if num_cols:
        values = df[num_cols]
        if log_transform:
            values = pd.DataFrame(signed_log1p(values.to_numpy(dtype=float)),
                                  columns=num_cols, index=df.index)
        df[num_cols] = scaler.transform(values)

    # ── 3. Categorical impute ─────────────────────────────────────────────────
    if cat_imputer is not None and categorical_features:
        cat_cols = [c for c in categorical_features if c in df.columns]
        if cat_cols:
            df[cat_cols] = cat_imputer.transform(df[cat_cols])

    # ── 4. OHE encode ─────────────────────────────────────────────────────────
    if global_encoder is not None and categorical_features:
        feature_names_used = list(global_encoder.feature_names_in_)
        for col in feature_names_used:
            if col not in df.columns:
                df[col] = MISSING
        X_enc = global_encoder.transform(
            df[feature_names_used].fillna(MISSING).astype(str)
        )
        enc_df = pd.DataFrame(
            X_enc,
            columns=global_encoder.get_feature_names_out(feature_names_used),
            index=df.index
        )
        df = df.drop(
            columns=[c for c in feature_names_used if c in df.columns]
        ).join(enc_df)

    return df


# ── Main function ─────────────────────────────────────────────────────────────

def train_test_sets(class_paths_with_names, save_directory, features_to_drop,
                    num_clients=2, scaler_type='per_class', drop_duplicates=None,
                    classes_to_ignore=None, merge_dos=False, dos_classes=None):
    """
    scaler_type       : 'global' | 'log_global' | 'per_class' | 'quantile'
                        (see module header). Default 'per_class' = previous behaviour.
    drop_duplicates   : None | 'raw' | 'features' (see module header).
                        Default None = previous behaviour (keep all rows).
    classes_to_ignore : list of class names to leave out, e.g. ['netscan'].
                        Default None = keep all classes.
    merge_dos         : True → all remaining DoS classes become one class 'dos'.
                        Default False = previous behaviour.
    dos_classes       : names of the DoS classes; default
                        ['dos-rudy', 'dos-slowloris', 'dos-slowread'].
    """
    os.makedirs(save_directory, exist_ok=True)
    scaler_type     = normalise_scaler_type(scaler_type)
    drop_duplicates = normalise_dedup_option(drop_duplicates)

    # ── Step 0: Select / merge classes ────────────────────────────────────────
    sources, classes = resolve_classes(class_paths_with_names, classes_to_ignore,
                                       merge_dos, dos_classes)
    class_ids = {name: idx for idx, name in enumerate(classes)}
    used      = {source_name for _, source_name, _ in sources}
    ignored   = [(p, n) for p, n in class_paths_with_names if n not in used]
    print(f'[preprocessing] Classes ({len(classes)}): {classes}')
    if ignored:
        print(f'[preprocessing] Ignored: {[n for _, n in ignored]}')
    if merge_dos:
        print(f'[preprocessing] Merged into \'{MERGED_DOS_NAME}\': '
              f'{[s for _, s, c in sources if c == MERGED_DOS_NAME]}')

    # remove a stale summary from an earlier run with a different setting
    dup_info_path = os.path.join(save_directory, 'duplicates_info.txt')
    if os.path.exists(dup_info_path):
        os.remove(dup_info_path)

    # ── Step 1: Fit transforms ────────────────────────────────────────────────
    (num_imputer, class_scalers, log_transform, cat_imputer,
     global_encoder, numerical_features, categorical_features) = fit_transforms(
        sources, features_to_drop, save_directory, scaler_type, drop_duplicates
    )

    # ── Step 2: Process each class (using the selected scaler) ────────────────
    client_data_ranges = {i: {} for i in range(1, num_clients + 1)}
    class_mapping      = {}

    test_csv_path      = os.path.join(save_directory, 'test.csv')
    test_with_ids_path = os.path.join(save_directory, 'test_with_identifiers.csv')
    for path in [test_csv_path, test_with_ids_path]:
        if os.path.exists(path):
            os.remove(path)

    for csv_path, source_name, class_name in sources:
        class_id = class_ids[class_name]
        label    = (class_name if source_name == class_name
                    else f'{class_name} ← {source_name}')
        print(f'\n[preprocessing] Processing class: {label}  (id={class_id})')
        class_mapping[class_name] = class_id

        df, identifiers, start_times = load_class_data(
            csv_path, class_name, features_to_drop, drop_duplicates)

        train_df, test_df, train_times, test_times = time_based_split(
            df, start_times)
        test_ids = identifiers.iloc[len(train_df):].reset_index(drop=True)

        # Scaler for this class (per-class scaler, or the shared global one)
        class_scaler = class_scalers[class_name]

        train_df = apply_transforms(
            train_df, num_imputer, class_scaler, cat_imputer, global_encoder,
            numerical_features, categorical_features, log_transform
        )
        test_df = apply_transforms(
            test_df, num_imputer, class_scaler, cat_imputer, global_encoder,
            numerical_features, categorical_features, log_transform
        )

        # Assign numeric class id after transforms
        train_df['Class Label'] = class_id
        test_df['Class Label']  = class_id

        # ── Split train into clients and append ───────────────────────────────
        train_chunks      = split_into_clients(train_df, num_clients)
        train_time_chunks = split_into_clients(
            train_times.reset_index(drop=True).to_frame(), num_clients)

        for client_id, (chunk, time_chunk) in enumerate(
                zip(train_chunks, train_time_chunks), start=1):
            client_file = os.path.join(save_directory,
                                       f'training_client{client_id}.csv')
            chunk.to_csv(client_file, mode='a',
                         header=not os.path.exists(client_file), index=False)
            if not chunk.empty:
                client_data_ranges[client_id][label] = (
                    time_chunk.iloc[0, 0],
                    time_chunk.iloc[-1, 0],
                )

        # ── Append test files ─────────────────────────────────────────────────
        test_df.to_csv(test_csv_path, mode='a',
                       header=not os.path.exists(test_csv_path), index=False)
        test_with_ids = pd.concat(
            [test_ids, test_df.reset_index(drop=True)], axis=1)
        test_with_ids.to_csv(test_with_ids_path, mode='a',
                              header=not os.path.exists(test_with_ids_path),
                              index=False)

        del df, identifiers, train_df, test_df, test_ids, test_with_ids
        gc.collect()

    # ── Step 3: Write metadata ────────────────────────────────────────────────
    for client_id, ranges in client_data_ranges.items():
        write_client_info_file(client_id, ranges, save_directory)

    with open(os.path.join(save_directory, 'class_mapping.txt'), 'w') as f:
        for name, idx in class_mapping.items():
            f.write(f'{idx}: {name}\n')

    with open(os.path.join(save_directory, 'class_info.txt'), 'w') as f:
        f.write(f'classes_to_ignore = {list(classes_to_ignore or [])}\n')
        f.write(f'merge_dos         = {bool(merge_dos)}\n')
        f.write(f'num_classes       = {len(classes)}\n\n')
        f.write('Classes (id: name ← source CSVs):\n')
        for name in classes:
            srcs = [os.path.basename(p) for p, _, c in sources if c == name]
            f.write(f'  {class_ids[name]}: {name} ← {", ".join(srcs)}\n')
        if ignored:
            f.write('\nIgnored:\n')
            for p, n in ignored:
                f.write(f'  {n} ← {os.path.basename(p)}\n')

    print(f'\n[preprocessing] Done (scaler_type={scaler_type}, '
          f'drop_duplicates={drop_duplicates}). Artifacts saved:')
    expected = ['global_num_imputer.pkl', 'scaler_info.txt', 'class_mapping.txt',
                'class_info.txt']
    if drop_duplicates is not None:
        expected.append('duplicates_info.txt')
    if categorical_features:
        expected += ['global_cat_imputer.pkl', 'global_onehot_encoder.pkl']
    if scaler_type == 'per_class':
        expected += [os.path.join(f'preprocessing_{class_name}', 'scaler.pkl')
                     for class_name in classes]
    else:
        expected.append(GLOBAL_SCALER_FILENAME[scaler_type])
    for fname in expected:
        fpath = os.path.join(save_directory, fname)
        print(f'  {"✓" if os.path.exists(fpath) else "✗ MISSING"} {fname}')

    return True


# if __name__ == '__main__':
#
#     base_path      = ...
#
#     class_paths_with_names = [
#         (os.path.join(base_path, 'capture-benign.csv'),           'benign'),
#         (os.path.join(base_path, 'capture-bruteforce-argus.csv'), 'brute-force'),
#         (os.path.join(base_path, 'capture-rudy-argus.csv'),       'dos-rudy'),
#         (os.path.join(base_path, 'capture-slowloris-argus.csv'),  'dos-slowloris'),
#         (os.path.join(base_path, 'capture-slowread-argus.csv'),   'dos-slowread'),
#         (os.path.join(base_path, 'capture-netscan-argus.csv'),    'netscan'),
#         (os.path.join(base_path, 'capture-sqli-argus.csv'),       'sqli'),
#     ]
#     features_to_drop = ['dVid', 'sVid',]# 'DstTCPBase', 'SrcTCPBase', 'dMeanPktSz', 'sMeanPktSz',]
#
#     # Scaling option: 'global' | 'log_global' | 'per_class' | 'quantile'
#     scaler_type = 'quantile'
#
#     num_clients = 3
#
#     save_directory = os.path.join(base_path, ...)
#     os.makedirs(save_directory, exist_ok=True)
#
#     # Duplicate removal: None | 'raw' | 'features'
#     # 'raw': drops rows that are identical across every column in the CSV.
#     # 'features': drops rows that are identical across the columns the model uses.
#     #      Identifier columns, StartTime and the columns in features_to_drop are ignored when comparing.
#     drop_duplicates = 'features'
#
#     # Class selection (applied before preprocessing starts)
#     # classes_to_ignore: names as written in class_paths_with_names, e.g. ['netscan']; [] keeps all classes
#     # merge_dos: True merges the remaining DoS classes (dos-rudy, dos-slowloris, dos-slowread) into one class 'dos'
#     classes_to_ignore = []
#     merge_dos         = False
#
#     train_test_sets(class_paths_with_names,
#                     save_directory,
#                     features_to_drop,
#                     num_clients=num_clients,
#                     scaler_type=scaler_type,
#                     drop_duplicates=drop_duplicates,
#                     classes_to_ignore=classes_to_ignore,
#                     merge_dos=merge_dos)