from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


def load_raw_data() -> pd.DataFrame:
    """
    Load the heart.csv dataset from the `data/` folder (assumed to be at repo root).
    Returns a raw pandas DataFrame.
    """
    repo_root = Path(__file__).parents[1]  # points to `heart-disease-detection/heart-disease-detection/`
    data_path = repo_root / "data" / "heart.csv"
    df = pd.read_csv(data_path)
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing numeric columns (median) if needed.
    Returns a DataFrame with no nulls in numeric columns.
    """
    if df.isnull().sum().sum() > 0:
        num_cols = df.select_dtypes(include="number").columns
        imputer = SimpleImputer(strategy="median")
        df[num_cols] = imputer.fit_transform(df[num_cols])
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
               ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Given a DataFrame with a "target" column, split into X_train, y_train, X_test, y_test.
    Stratifies on `target` to preserve class balance.
    """
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def get_train_test_split(test_size: float = 0.2, random_state: int = 42
                         ) -> Tuple[pd.DataFrame, Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]]:
    """
    Convenience function that loads the data, preprocesses it, and returns train/test split.
    """
    df = load_raw_data()
    df = preprocess_data(df)
    return df, split_data(df, test_size=test_size, random_state=random_state)


# Train-test split
DF, (X_train, X_test, Y_train, Y_test) = get_train_test_split()
