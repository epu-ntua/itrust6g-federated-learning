import os
import pickle
import numpy as np
import pandas as pd
#from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler

def save_pickle(obj, directory, filename, features, metadata=None):
    """
    Helper for saving sklearn objects with metadata.

    The pickle always holds {'object': obj, 'features': features}.
    Optional `metadata` (dict) is merged in as extra keys, e.g.
    {'scaler_type': 'log_global', 'log_transform': True}. Loaders that only
    read 'object' and 'features' are unaffected.
    """
    os.makedirs(directory, exist_ok=True)
    payload = {'object': obj, 'features': features}
    if metadata:
        payload.update(metadata)
    with open(os.path.join(directory, filename), 'wb') as f:
        pickle.dump(payload, f)
    print(f'Saved {filename} at {directory}')


def signed_log1p(x):
    """sign(x) * log(1 + |x|) — log compression that is safe for negative values."""
    return np.sign(x) * np.log1p(np.abs(x))


# Default DoS classes (names as used in class_paths_with_names) and merged name
DOS_CLASSES     = ['dos-rudy', 'dos-slowloris', 'dos-slowread']
MERGED_DOS_NAME = 'dos'


def resolve_classes(class_paths_with_names, classes_to_ignore=None,
                    merge_dos=False, dos_classes=None,
                    merged_dos_name=MERGED_DOS_NAME):
    """
    Decide which source CSVs are used and under which class name.

    Parameters
    ----------
    class_paths_with_names : list of (csv_path, class_name), one entry per capture
    classes_to_ignore      : class names to leave out entirely (case-insensitive)
    merge_dos              : if True, every remaining class in `dos_classes`
                             gets the single class name `merged_dos_name`
    dos_classes            : names of the DoS classes (default DOS_CLASSES)

    Returns
    -------
    sources : list of (csv_path, source_name, class_name), in the original order
              (ignored captures removed); class_name is the final label name
    classes : list of final class names, in order of first appearance
              (this order defines the numeric class ids 0, 1, 2, ...)
    """
    dos_classes = DOS_CLASSES if dos_classes is None else dos_classes
    names       = [name for _, name in class_paths_with_names]
    lower       = {name.lower(): name for name in names}

    ignore = set()
    for name in (classes_to_ignore or []):
        if name.lower() not in lower:
            raise ValueError(f"classes_to_ignore: unknown class '{name}'. "
                             f"Available classes: {names}")
        ignore.add(lower[name.lower()])

    if merge_dos:
        unknown = [d for d in dos_classes if d.lower() not in lower]
        if unknown:
            raise ValueError(f'dos_classes not found in class_paths_with_names: '
                             f'{unknown}. Available classes: {names}')
    dos_set = {lower[d.lower()] for d in dos_classes} if merge_dos else set()

    sources, classes = [], []
    for csv_path, name in class_paths_with_names:
        if name in ignore:
            continue
        class_name = merged_dos_name if name in dos_set else name
        sources.append((csv_path, name, class_name))
        if class_name not in classes:
            classes.append(class_name)

    if len(classes) < 2:
        raise ValueError(f'At least two classes are needed after ignoring/merging '
                         f'(got {classes}).')
    return sources, classes

# --- Numerical features ---
def scale_features(train_df, test_df, save_directory):
    """Apply StandardScaler to numerical features."""

    numerical_features = train_df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    #numerical_features = train_df.select_dtypes(include=[np.number]).columns.tolist()

    # this is used for the Argus (flows) dataset
    for col in ['StartTime', 'Attack Label', 'Class Label', 'Sport', 'Dport']:
        if col in numerical_features:
            numerical_features.remove(col)

    if not numerical_features:
        return train_df, test_df

    scaler = MinMaxScaler()
    train_df[numerical_features] = scaler.fit_transform(train_df[numerical_features])
    test_df[numerical_features] = scaler.transform(test_df[numerical_features])
    save_pickle(scaler, save_directory, 'scaler.pkl', numerical_features)
    return train_df, test_df


# --- Categorical features ---
def one_hot_encode_features(train_df, test_df, save_directory, encoder=None):
    """
        For Argus flows dataset.
        One-hot encode categorical features, preserving Class Label.
        If a global encoder is provided, reuse it (ensuring column order consistency).
    """

    label_col = 'Class Label'
    categorical_features = train_df.select_dtypes(include=['object']).columns.tolist()
    categorical_features = [f for f in categorical_features if f not in [label_col, 'Attack Label', 'StartTime']]

    if not categorical_features and encoder is None:
        return train_df, test_df

    if encoder is not None:
        # Use the same feature names & order the encoder was fitted on
        feature_names_used = list(encoder.feature_names_in_)

        # Ensure all expected columns exist in both train and test
        for col in feature_names_used:
            if col not in train_df.columns:
                train_df[col] = "___MISSING___"
            if col not in test_df.columns:
                test_df[col] = "___MISSING___"

        # Apply transformation using consistent column order
        X_train = encoder.transform(train_df[feature_names_used].fillna("___MISSING___").astype(str))
        X_test = encoder.transform(test_df[feature_names_used].fillna("___MISSING___").astype(str))
    else:
        encoder = OneHotEncoder(sparse_output=False, drop=None, handle_unknown='ignore')
        encoder.fit(train_df[categorical_features].fillna("___MISSING___").astype(str))
        X_train = encoder.transform(train_df[categorical_features].fillna("___MISSING___").astype(str))
        X_test = encoder.transform(test_df[categorical_features].fillna("___MISSING___").astype(str))
        save_pickle(encoder, save_directory, 'encoder.pkl', categorical_features)

    train_encoded = pd.DataFrame(
        X_train,
        columns=encoder.get_feature_names_out(encoder.feature_names_in_),
        index=train_df.index
    )
    test_encoded = pd.DataFrame(
        X_test,
        columns=encoder.get_feature_names_out(encoder.feature_names_in_),
        index=test_df.index
    )

    # Drop original categorical columns and join encoded
    train_df = train_df.drop(columns=[c for c in encoder.feature_names_in_ if c in train_df.columns]).join(
        train_encoded)
    test_df = test_df.drop(columns=[c for c in encoder.feature_names_in_ if c in test_df.columns]).join(test_encoded)

    return train_df, test_df