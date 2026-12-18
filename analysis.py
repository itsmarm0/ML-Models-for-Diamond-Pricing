"""Reproducible diamond price-tier classification (no target leakage)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Diamond dataset" / "diamonds.csv"
SEED = 42
NUMERIC = ["carat", "depth", "table", "x", "y", "z"]
CATEGORICAL = ["cut", "color", "clarity"]
FEATURES = NUMERIC + CATEGORICAL
TIERS = ["Low", "Mid", "High", "Very High"]


def load_data(path=DATA_PATH):
    raw = pd.read_csv(path)
    data = raw[FEATURES + ["price"]].dropna()
    data = data.loc[(data[["x", "y", "z", "carat", "price"]] > 0).all(axis=1)]
    return data.drop_duplicates().reset_index(drop=True)


def price_tiers(prices, boundaries):
    return pd.cut(prices, bins=[-np.inf, *boundaries, np.inf], labels=TIERS)


def split_data(data):
    # Keep identical feature vectors together to avoid near-identical rows
    # with different prices being shared across training and test sets.
    groups = pd.util.hash_pandas_object(data[FEATURES], index=False)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(data, groups=groups))
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    boundaries = train["price"].quantile([0.25, 0.50, 0.75]).to_numpy()
    if len(np.unique(boundaries)) != 3:
        raise ValueError("Training prices do not have distinct quartile boundaries.")
    return (
        train[FEATURES], test[FEATURES],
        price_tiers(train["price"], boundaries),
        price_tiers(test["price"], boundaries),
        boundaries,
    )


def make_preprocessor():
    # Fit encoding and scaling inside each pipeline on training rows only.
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def make_models():
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "K-nearest neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision tree": DecisionTreeClassifier(max_depth=12, random_state=SEED),
        "Random forest": RandomForestClassifier(
            n_estimators=100, max_depth=16, random_state=SEED, n_jobs=2
        ),
        "Linear SVM": LinearSVC(dual=False, max_iter=5000, random_state=SEED),
        "Neural network (MLP)": MLPClassifier(
            hidden_layer_sizes=(64,), early_stopping=True, max_iter=150, random_state=SEED
        ),
    }


def evaluate_models(x_train, x_test, y_train, y_test):
    rows, predictions = [], {}
    # Numeric labels also support MLP early-stopping validation across versions.
    encoded_y = pd.Categorical(y_train, categories=TIERS).codes
    for name, estimator in make_models().items():
        pipeline = Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])
        pipeline.fit(x_train, encoded_y)
        pred = np.asarray(TIERS)[pipeline.predict(x_test).astype(int)]
        predictions[name] = pred
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "macro_f1": f1_score(y_test, pred, labels=TIERS, average="macro", zero_division=0),
        })
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False), predictions


def main():
    data = load_data()
    x_train, x_test, y_train, y_test, boundaries = split_data(data)
    assert "price" not in x_train.columns and "price_category" not in x_train.columns
    print(f"Cleaned rows: {len(data):,}; train: {len(x_train):,}; test: {len(x_test):,}")
    print("Training price quartiles:", boundaries.tolist())
    results, _ = evaluate_models(x_train, x_test, y_train, y_test)
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()

