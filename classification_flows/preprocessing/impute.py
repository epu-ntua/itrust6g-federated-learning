from sklearn.impute import SimpleImputer
from utils import save_pickle


def handle_missing_values(train_df, test_df, save_directory):

    """
    For Argus flows dataset.
    Impute missing values for numerical and categorical features.
    """

    categorical_features = train_df.select_dtypes(include=['object']).columns.tolist()
    # print(f'handle_missing_values - categorical features: {categorical_features}')
    numerical_features = train_df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    # print(f'handle_missing_values - numerical features: {numerical_features}')

    for col in ['Attack Label', 'StartTime', 'Class Label', 'Sport', 'Dport']:
        if col in numerical_features:
            numerical_features.remove(col)
        if col in categorical_features:
            categorical_features.remove(col)

    if numerical_features:
        num_imputer = SimpleImputer(strategy='mean')
        train_df[numerical_features] = num_imputer.fit_transform(train_df[numerical_features])
        test_df[numerical_features] = num_imputer.transform(test_df[numerical_features])
        save_pickle(num_imputer, save_directory, 'num_imputer.pkl', numerical_features)

    if categorical_features:
        cat_imputer = SimpleImputer(strategy='most_frequent')
        train_df[categorical_features] = cat_imputer.fit_transform(train_df[categorical_features])
        test_df[categorical_features] = cat_imputer.transform(test_df[categorical_features])
        save_pickle(cat_imputer, save_directory, 'cat_imputer.pkl', categorical_features)

    if train_df.isna().any().any():
        train_df = train_df.fillna(train_df.mode().iloc[0])

    if test_df.isna().any().any():
        test_df = test_df.fillna(test_df.mode().iloc[0])

    assert not train_df.isna().any().any()
    assert not test_df.isna().any().any()

    return train_df, test_df

