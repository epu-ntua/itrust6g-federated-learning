import json
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


IDENTIFIER_COLUMNS = ['Unnamed: 0', 'StartTime', 'SrcAddr', 'DstAddr', 'Seq', 'Proto', 'Sport', 'Dport']


def load_benign(benign_csv_path, features_to_drop):
    """
    Load the benign CSV, drop identifier and unwanted columns, and assign Anomaly Label = 0.
    """
    df = pd.read_csv(benign_csv_path, low_memory=False)
    all_to_drop = set(features_to_drop) | set(IDENTIFIER_COLUMNS)
    df = df.drop(columns=[c for c in all_to_drop if c in df.columns])
    df['Anomaly Label'] = 0
    return df



def train_test_sets(benign_csv_path,
                    save_directory,
                    features_to_drop,
                    num_clients,
                    test_benign_size=0.2,
                    val_size=0.1,
                    random_state=42):
    """
    Build train/validation/test splits from the benign CSV and save
    per-client training and validation CSVs.

    All transformers are fit on benign training data only, consistent with
    the VAE learning the distribution of normal traffic.  Attack data is not
    processed here — it is handled separately at inference/testing time using
    the saved transformer artefacts.

    Args:
        benign_csv_path  : path to the benign traffic CSV
        save_directory   : directory where all outputs are saved
        features_to_drop : additional columns to drop (beyond identifiers)
        num_clients      : number of federated clients; benign training
                           data is split equally across this many files
        test_benign_size : fraction of the full benign dataset held out
                           as a global test set (never seen by clients)
        val_size         : fraction of each client's benign slice used
                           for local VAE validation
        random_state     : random seed for reproducibility

    Outputs saved to save_directory:
        client_{1..N}_train.csv  — per-client benign training data (features only)
        client_{1..N}_val.csv    — per-client benign validation data (features only)
        test_benign.csv          — global held-out benign test data
        num_imputer.pkl          — fitted numerical imputer
        scaler.pkl               — fitted MinMax scaler
        cat_imputer.pkl          — fitted categorical imputer (if applicable)
        encoder.pkl              — fitted OneHotEncoder (if applicable)
        feature_schema.json      — ordered feature list and input_dim post-OHE;
                                   used by run_federated_exp.py and the inference pipeline
    """

    os.makedirs(save_directory, exist_ok=True)

    # ── 1. Load and split benign data ─────────────────────────────────────────
    print('Loading benign data ...')
    benign_df = load_benign(benign_csv_path, features_to_drop)
    benign_df = benign_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # First carve out the global test set — this data is never distributed to
    # clients and is only used for federation-level evaluation.
    train_benign_df, test_benign_df = train_test_split(
        benign_df,
        test_size=test_benign_size,
        random_state=random_state
    )
    train_benign_df = train_benign_df.reset_index(drop=True)
    test_benign_df  = test_benign_df.reset_index(drop=True)

    print(f'  Total benign        : {benign_df.shape[0]}')
    print(f'  Train benign (pool) : {train_benign_df.shape[0]}')
    print(f'  Test benign (global): {test_benign_df.shape[0]}')

    # ── 2. Identify feature types from training benign data ───────────────────
    label_cols = {'Anomaly Label'}

    categorical_features = [
        c for c in train_benign_df.select_dtypes(include=['object', 'category']).columns
        if c not in label_cols
    ]
    numerical_features = [
        c for c in train_benign_df.select_dtypes(include=['int64', 'float64']).columns
        if c not in label_cols
    ]

    # ── 3. Handle infinities ──────────────────────────────────────────────────
    for df in [train_benign_df, test_benign_df]:
        df[numerical_features] = df[numerical_features].replace([np.inf, -np.inf], np.nan)

    # ── 4. Numerical imputation — fit on training benign only ─────────────────
    num_imputer = SimpleImputer(strategy='mean')
    train_benign_df[numerical_features] = num_imputer.fit_transform(train_benign_df[numerical_features])
    test_benign_df[numerical_features]  = num_imputer.transform(test_benign_df[numerical_features])

    with open(os.path.join(save_directory, 'num_imputer.pkl'), 'wb') as f:
        pickle.dump({'imputer': num_imputer, 'features': numerical_features}, f)

    # ── 5. Scaling — fit on training benign only ──────────────────────────────
    # MinMaxScaler guarantees [0, 1] on its own fit data, so no clip is needed
    # for train_benign_df.  test_benign_df is clipped to [0, 1] defensively.
    scaler = MinMaxScaler()
    train_benign_df[numerical_features] = scaler.fit_transform(train_benign_df[numerical_features])
    test_benign_df[numerical_features]  = scaler.transform(test_benign_df[numerical_features]).clip(0, 1)

    with open(os.path.join(save_directory, 'scaler.pkl'), 'wb') as f:
        pickle.dump({'scaler': scaler, 'features': numerical_features}, f)

    # ── 6. Categorical encoding — fit on training benign only ─────────────────
    if categorical_features:
        cat_imputer = SimpleImputer(strategy='most_frequent')
        train_benign_df[categorical_features] = cat_imputer.fit_transform(train_benign_df[categorical_features])
        test_benign_df[categorical_features]  = cat_imputer.transform(test_benign_df[categorical_features])

        with open(os.path.join(save_directory, 'cat_imputer.pkl'), 'wb') as f:
            pickle.dump({'imputer': cat_imputer, 'features': categorical_features}, f)

        encoder = OneHotEncoder(sparse_output=False, drop=None, handle_unknown='ignore')

        def apply_ohe(df, fit=False):
            if fit:
                encoded = pd.DataFrame(
                    encoder.fit_transform(df[categorical_features]),
                    columns=encoder.get_feature_names_out(categorical_features),
                    index=df.index
                )
            else:
                encoded = pd.DataFrame(
                    encoder.transform(df[categorical_features]),
                    columns=encoder.get_feature_names_out(categorical_features),
                    index=df.index
                )
            return df.drop(columns=categorical_features).join(encoded)

        train_benign_df = apply_ohe(train_benign_df, fit=True)
        test_benign_df  = apply_ohe(test_benign_df)

        with open(os.path.join(save_directory, 'encoder.pkl'), 'wb') as f:
            pickle.dump({'encoder': encoder, 'features': categorical_features}, f)

    # ── 7. Save feature schema ────────────────────────────────────────────────
    # The ordered list of model input features (post-OHE) is saved so the
    # inference pipeline can reconstruct the exact column order expected by the
    # trained VAE model without having to re-run preprocessing.
    feature_columns = [
        c for c in train_benign_df.columns
        if c not in label_cols
    ]
    schema = {
        'feature_columns':      feature_columns,       # ordered input to the VAE
        'numerical_features':   numerical_features,    # needed by inference for imputer/scaler
        'categorical_features': categorical_features,  # needed by inference for cat_imputer/encoder
        'input_dim':            len(feature_columns),
    }
    schema_path = os.path.join(save_directory, 'feature_schema.json')
    with open(schema_path, 'w') as f:
        json.dump(schema, f, indent=2)
    print(f'Saved feature_schema.json  (input_dim={schema["input_dim"]})')

    # ── 8. Sanity checks ──────────────────────────────────────────────────────
    assert not train_benign_df.drop(columns=['Anomaly Label']).isnull().values.any(), \
        'NaNs found in train benign after preprocessing'
    assert not test_benign_df.drop(columns=['Anomaly Label']).isnull().values.any(), \
        'NaNs found in test benign after preprocessing'

    print('NaN checks passed.')

    # ── 9. Save global test set ───────────────────────────────────────────────
    # Move 'Anomaly Label' to the final column position for readability.
    test_benign_df = (
        test_benign_df
        .drop(columns=['Anomaly Label'])
        .assign(**{'Anomaly Label': test_benign_df['Anomaly Label'].values})
    )
    test_benign_df.to_csv(os.path.join(save_directory, 'test_benign.csv'), index=False)
    print(f'Saved test_benign.csv  ({test_benign_df.shape[0]} rows)')

    # ── 10. Split training benign equally across N clients ────────────────────
    # Each client receives its own train/validation split of its benign slice.
    # Clients train the local VAE on *_train.csv and monitor reconstruction
    # loss on *_val.csv — both contain features only (no Anomaly Label).
    train_features_df = train_benign_df.drop(columns=['Anomaly Label'])
    client_slices = np.array_split(train_features_df, num_clients)

    for i, client_slice in enumerate(client_slices, start=1):
        client_slice = client_slice.reset_index(drop=True)

        client_train, client_val = train_test_split(
            client_slice,
            test_size=val_size,
            random_state=random_state
        )

        train_path = os.path.join(save_directory, f'client_{i}_train.csv')
        val_path   = os.path.join(save_directory, f'client_{i}_val.csv')

        client_train.to_csv(train_path, index=False)
        client_val.to_csv(val_path,   index=False)

        print(
            f'Saved client_{i}_train.csv ({len(client_train)} rows)  '
            f'client_{i}_val.csv ({len(client_val)} rows)'
        )

    print('\nPreprocessing complete.')
    return True


# if __name__ == '__main__':
#
#     base_path      = ...
#     save_directory = ...
#
#     benign_csv_path  = ...
#     features_to_drop = ['dVid', 'sVid']  # any extra columns to drop beyond identifiers
#     num_clients      = 3
#
#     train_test_sets(
#         benign_csv_path=benign_csv_path,
#         save_directory=save_directory,
#         features_to_drop=features_to_drop,
#         num_clients=num_clients,
#         test_benign_size=0.2,
#         val_size=0.1,
#         random_state=42
#     )