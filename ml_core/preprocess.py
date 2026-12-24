"""Preprocessing building blocks.

All transformers are fitted on training data only (they live inside the
pipeline), and are defined at module level so a saved model can be loaded
again with joblib.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, TargetEncoder

from . import RANDOM_STATE
from .data import column_role, parse_dates

MISSING_TOKEN = "__missing__"


def to_str_frame(X):
    """Make categorical input uniform: strings, with missing values as a token."""
    df = pd.DataFrame(X).astype("object")
    df = df.where(df.notna(), MISSING_TOKEN)
    return df.astype(str).to_numpy(dtype=object)


class DateFeatures(BaseEstimator, TransformerMixin):
    """Turn date columns into numbers: year, month, day, weekday, hour, trend."""

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.columns_ = [str(c) for c in df.columns]
        self.use_hour_ = {}
        self.fill_ = {}
        for c in df.columns:
            d = parse_dates(df[c])
            parts = self._parts(d, include_hour=True)
            self.use_hour_[str(c)] = bool(parts["hour"].fillna(0).ne(0).any())
            self.fill_[str(c)] = parts.median(numeric_only=True).fillna(0).to_dict()
        self.n_features_in_ = df.shape[1]
        return self

    @staticmethod
    def _parts(d: pd.Series, include_hour: bool) -> pd.DataFrame:
        out = pd.DataFrame({
            "year": d.dt.year,
            "month": d.dt.month,
            "day": d.dt.day,
            "weekday": d.dt.dayofweek,
            "days_since_1970": (d - pd.Timestamp("1970-01-01")).dt.days,
        })
        if include_hour:
            out["hour"] = d.dt.hour
        return out.astype("float64")

    def transform(self, X):
        df = pd.DataFrame(X)
        blocks = []
        for c in df.columns:
            key = str(c)
            d = parse_dates(df[c])
            parts = self._parts(d, include_hour=self.use_hour_.get(key, False))
            parts = parts.fillna(self.fill_.get(key, {})).fillna(0)
            blocks.append(parts.to_numpy())
        return np.hstack(blocks) if blocks else np.empty((len(df), 0))

    def get_feature_names_out(self, input_features=None):
        names = []
        for c in self.columns_:
            parts = ["year", "month", "day", "weekday", "days_since_1970"]
            if self.use_hour_.get(c):
                parts.append("hour")
            names += [f"{c}_{p}" for p in parts]
        return np.array(names, dtype=object)


class TextFeatures(BaseEstimator, TransformerMixin):
    """TF-IDF for one free-text column, with a safe fallback for tiny data."""

    def __init__(self, max_features: int = 100):
        self.max_features = max_features

    def _flat(self, X):
        s = pd.DataFrame(X).iloc[:, 0]
        return s.where(s.notna(), "").astype(str).tolist()

    def fit(self, X, y=None):
        texts = self._flat(X)
        self.column_ = str(pd.DataFrame(X).columns[0])
        self.vectorizer_ = None
        for min_df in (2, 1):
            try:
                vec = TfidfVectorizer(max_features=self.max_features, min_df=min_df)
                vec.fit(texts)
                self.vectorizer_ = vec
                break
            except ValueError:  # empty vocabulary
                continue
        self.n_features_in_ = 1
        return self

    def transform(self, X):
        texts = self._flat(X)
        if self.vectorizer_ is None:
            return np.zeros((len(texts), 1))
        return self.vectorizer_.transform(texts).toarray()

    def get_feature_names_out(self, input_features=None):
        if self.vectorizer_ is None:
            return np.array([f"{self.column_}_empty"], dtype=object)
        return np.array([f"{self.column_}_word_{w}" for w in self.vectorizer_.get_feature_names_out()], dtype=object)


def infer_feature_roles(X: pd.DataFrame) -> dict[str, list[str]]:
    roles: dict[str, list[str]] = {"numeric": [], "category": [], "high_card": [], "text": [], "date": []}
    for c in X.columns:
        r = column_role(X[c])
        if r in roles:
            roles[r].append(c)
    return roles


def build_preprocessor(roles: dict[str, list[str]], task: str, n_classes: int = 0) -> ColumnTransformer:
    transformers = []
    if roles["numeric"]:
        transformers.append(("num", SimpleImputer(strategy="median", add_indicator=True), roles["numeric"]))
    if roles["category"]:
        transformers.append((
            "cat",
            Pipeline([
                ("to_str", FunctionTransformer(to_str_frame, feature_names_out="one-to-one")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            roles["category"],
        ))
    if roles["high_card"]:
        if task == "regression":
            target_type = "continuous"
        else:
            target_type = "binary" if n_classes == 2 else "multiclass"
        transformers.append((
            "many",
            Pipeline([
                ("to_str", FunctionTransformer(to_str_frame, feature_names_out="one-to-one")),
                ("target_enc", TargetEncoder(target_type=target_type, random_state=RANDOM_STATE)),
            ]),
            roles["high_card"],
        ))
    if roles["date"]:
        transformers.append(("date", DateFeatures(), roles["date"]))
    for i, c in enumerate(roles["text"]):
        transformers.append((f"text{i}", TextFeatures(), [c]))
    if not transformers:
        raise ValueError("No usable input columns are left after removing columns.")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


def pretty_feature_name(name: str) -> str:
    """'cat__color_red' -> 'color_red'."""
    return name.split("__", 1)[1] if "__" in name else name
