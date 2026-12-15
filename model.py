"""Dataset preparation and Logistic Regression training for the app."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ModelBundle:
    """Fitted model and evaluation results used by the Streamlit interface."""

    pipeline: Pipeline
    feature_columns: list[str]
    target_column: str
    classes: np.ndarray
    accuracy: float
    report: dict[str, Any]
    confusion: np.ndarray
    dropped_empty_features: list[str]


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load a CSV and validate that it contains data and a usable target."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place diabetes.csv in the project folder."
        )

    data = pd.read_csv(path)
    if data.empty:
        raise ValueError("The dataset is empty.")
    if len(data.columns) < 2:
        raise ValueError("The dataset must contain at least one feature and one target.")
    return data


def find_target_column(data: pd.DataFrame) -> str:
    """Prefer the conventional Outcome column; otherwise infer a unique binary target."""
    outcome_columns = [
        column for column in data.columns if str(column).strip().lower() == "outcome"
    ]
    if len(outcome_columns) == 1:
        return outcome_columns[0]
    if len(outcome_columns) > 1:
        raise ValueError("The dataset contains more than one Outcome column.")

    binary_columns = [
        column for column in data.columns
        if data[column].dropna().nunique() == 2
    ]
    if len(binary_columns) != 1:
        raise ValueError(
            "Could not identify one target column. Add a binary target column named Outcome."
        )
    return binary_columns[0]


def train_model(data: pd.DataFrame) -> ModelBundle:
    """Prepare features, split 70/30, train Logistic Regression, and evaluate it."""
    target_column = find_target_column(data)
    usable_data = data.loc[data[target_column].notna()].copy()
    if usable_data.empty:
        raise ValueError("The target column has no non-missing values.")

    target = usable_data[target_column]
    classes = np.sort(target.unique())
    if len(classes) != 2:
        raise ValueError(
            f"Expected a binary target, but '{target_column}' has {len(classes)} classes."
        )
    if target.value_counts().min() < 2:
        raise ValueError("Each target class needs at least two records for training.")

    features = usable_data.drop(columns=[target_column])
    dropped_empty = features.columns[features.isna().all()].tolist()
    features = features.drop(columns=dropped_empty)
    if features.shape[1] == 0:
        raise ValueError("No usable input features remain after removing empty columns.")

    numeric_columns = features.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]

    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_features = features[categorical_columns].copy()
        for column in categorical_columns:
            categorical_features[column] = categorical_features[column].map(
                lambda value: np.nan if pd.isna(value) else str(value)
            )
        features[categorical_columns] = categorical_features
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=0.30,
            random_state=42,
            stratify=target,
        )
        pipeline.fit(X_train, y_train)
    except ValueError as exc:
        raise ValueError(
            "The dataset could not be split and trained with a stratified 70/30 split. "
            f"Check that both classes have enough records. Details: {exc}"
        ) from exc

    predictions = pipeline.predict(X_test)
    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        target_names=[str(value) for value in classes],
        output_dict=True,
        zero_division=0,
    )

    return ModelBundle(
        pipeline=pipeline,
        feature_columns=features.columns.tolist(),
        target_column=target_column,
        classes=classes,
        accuracy=float(accuracy_score(y_test, predictions)),
        report=report,
        confusion=confusion_matrix(y_test, predictions, labels=classes),
        dropped_empty_features=dropped_empty,
    )
