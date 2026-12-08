"""Train-only fitting; numeric float32 and categorical int64 model inputs."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler


class TabularPreprocessor:
    def __init__(self, continuous, categorical, integers=(), log_features=()):
        self.continuous = list(continuous)
        self.categorical = list(categorical)
        self.integers = list(integers)
        self.log_features = list(log_features)
        features = self.continuous + self.categorical
        if len(set(features)) != len(features):
            raise ValueError("Feature lists must be disjoint and unique")
        if not set(self.log_features + self.integers).issubset(self.continuous):
            raise ValueError("Log and integer features must be numeric")

    def _numeric(self, data):
        frame = data[self.continuous].apply(pd.to_numeric, errors="raise").astype(float)
        if np.isinf(frame.to_numpy()).any():
            raise ValueError("Numeric features contain infinite values")
        if (frame[self.log_features] < 0).any().any():
            raise ValueError("log1p features must be nonnegative")
        return frame

    def fit(self, data):
        numeric = self._numeric(data)
        self.medians = numeric.median()
        if self.medians.isna().any():
            raise ValueError(f"All-missing training features: {self.medians[self.medians.isna()].index.tolist()}")
        self.scaler = StandardScaler()
        if self.continuous:
            filled = numeric.fillna(self.medians)
            filled[self.log_features] = np.log1p(filled[self.log_features])
            self.scaler.fit(filled)
        self.category_values, self.category_maps, self.category_modes = {}, {}, {}
        for col in self.categorical:
            values = data[col].dropna()
            if values.empty:
                raise ValueError(f"All-missing training categorical feature: {col}")
            self.category_modes[col] = values.mode().iloc[0]
            self.category_values[col] = list(pd.unique(values))
            self.category_maps[col] = {v: i + 1 for i, v in enumerate(self.category_values[col])}
        self.num_categories = [len(self.category_values[col]) + 1 for col in self.categorical]
        return self

    def transform(self, data):
        numeric = self._numeric(data).fillna(self.medians)
        numeric[self.log_features] = np.log1p(numeric[self.log_features])
        x_num = (self.scaler.transform(numeric).astype(np.float32) if self.continuous
                 else np.empty((len(data), 0), dtype=np.float32))
        categorical = []
        for col in self.categorical:
            values = data[col].astype(object).where(data[col].notna(), self.category_modes[col])
            categorical.append(values.map(self.category_maps[col]).fillna(0).to_numpy(dtype=np.int64))
        x_cat = (np.column_stack(categorical) if categorical
                 else np.empty((len(data), 0), dtype=np.int64))
        return {"x_num": x_num, "x_cat": x_cat}

    def inverse_transform(self, x_num, x_cat):
        """Restore feature units; unknown code 0 becomes missing.

        Imputation cannot restore original missingness; model indicators separately
        if reproducing missingness is an experiment requirement.
        """
        x_num, x_cat = np.asarray(x_num), np.asarray(x_cat)
        if x_num.ndim != 2 or x_cat.ndim != 2 or len(x_num) != len(x_cat):
            raise ValueError("Expected two arrays with matching row counts")
        if x_num.shape[1] != len(self.continuous) or x_cat.shape[1] != len(self.categorical):
            raise ValueError("Feature dimensions differ from fitted schema")
        if not np.isfinite(x_num).all() or not np.isfinite(x_cat).all():
            raise ValueError("Generated values must be finite")
        numeric = (self.scaler.inverse_transform(x_num) if self.continuous
                   else np.empty((len(x_num), 0)))
        result = pd.DataFrame(numeric, columns=self.continuous)
        result[self.log_features] = np.expm1(result[self.log_features]).clip(lower=0)
        for col in self.integers:
            result[col] = result[col].clip(lower=0).round().astype("Int64")
        for i, col in enumerate(self.categorical):
            codes = x_cat[:, i]
            if ((codes != np.floor(codes)) | (codes < 0) | (codes >= self.num_categories[i])).any():
                raise ValueError(f"Invalid category codes for {col}")
            result[col] = pd.Series(codes).map(dict(enumerate(self.category_values[col], start=1)))
        return result


@dataclass
class PreparedData:
    train: dict
    validation: dict
    test: dict
    split_indices: dict
    preprocessor: TabularPreprocessor
    metadata: dict


def preprocess_data(data, config):
    """Split first, fit train only, then transform each partition.

    Fractions refer to the full table. Group splitting approximates row fractions
    by assigning whole parent_asin groups. Default random splitting holds out rows.
    """
    test_size, val_size = config.get("test_size", 0.2), config.get("validation_size", 0.1)
    if not (0 < test_size < 1 and 0 < val_size < 1 and test_size + val_size < 1):
        raise ValueError("Split fractions must be positive and sum to less than 1")
    positions, seed = np.arange(len(data)), config.get("seed", 42)
    strategy = config.get("split_strategy", "random")
    if strategy == "random":
        remaining, test = train_test_split(positions, test_size=test_size, random_state=seed)
        train, validation = train_test_split(remaining, test_size=val_size / (1 - test_size), random_state=seed)
    elif strategy == "group":
        groups = data[config.get("group_column", "parent_asin")]
        if groups.isna().any():
            raise ValueError("Group keys cannot be missing")
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        remaining, test = next(splitter.split(positions, groups=groups))
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
        a, b = next(splitter.split(remaining, groups=groups.iloc[remaining]))
        train, validation = remaining[a], remaining[b]
    elif strategy == "product_stratified":
        column = config.get("group_column", "parent_asin")
        if data[column].isna().any():
            raise ValueError("Product keys cannot be missing")
        rng = np.random.default_rng(seed)
        parts = {name: [] for name in ("train", "validation", "test")}
        for group in data.groupby(column, sort=True).indices.values():
            ix = rng.permutation(group)
            n = len(ix)
            if n == 1:
                tr, va, te = ix, [], []
            elif n == 2:
                tr, va, te = ix[:1], [], ix[1:]
            else:
                nt = min(max(1, round(test_size * n)), n - 2)
                nv = min(max(1, round(val_size * n)), n - nt - 1)
                tr, va, te = ix[:n-nv-nt], ix[n-nv-nt:n-nt], ix[n-nt:]
            for name, values in (("train", tr), ("validation", va), ("test", te)):
                parts[name].extend(values)
        train, validation, test = (np.array(sorted(parts[name]), dtype=np.int64)
                                   for name in ("train", "validation", "test"))
        if not len(validation) or not len(test):
            raise ValueError("Product sample needs enough repeated reviews for validation and test")
    else:
        raise ValueError("split_strategy must be random, group, or product_stratified")
    processor = TabularPreprocessor(
        config["continuous_features"], config["categorical_features"],
        config.get("integer_features", []), config.get("log_features", []),
    ).fit(data.iloc[train])
    indices = {"train": train, "validation": validation, "test": test}
    arrays = {name: processor.transform(data.iloc[idx]) for name, idx in indices.items()}
    metadata = {
        "continuous_features": processor.continuous, "categorical_features": processor.categorical,
        "integer_features": processor.integers, "log_features": processor.log_features,
        "num_continuous_features": len(processor.continuous), "num_categories": processor.num_categories,
        "classification_target": config.get("classification_target", "rating"),
        "split_strategy": strategy, "seed": seed,
        "split_sizes": {name: len(idx) for name, idx in indices.items()},
        "unknown_category_code": 0,
        "imputation": "training median for numeric; training mode for categorical",
    }
    return PreparedData(**arrays, split_indices=indices, preprocessor=processor, metadata=metadata)
