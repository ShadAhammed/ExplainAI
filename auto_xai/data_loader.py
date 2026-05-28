"""Load CSV/Excel data, preprocess features, and split train/test."""

from __future__ import annotations

import dataclasses
import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class DataSplit:
    """Container for prepared train/test matrices."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: list[str]
    preprocessor: ColumnTransformer | None
    label_encoder: LabelEncoder | None
    dropped_id_columns: list[str] = dataclasses.field(default_factory=list)


class DataLoader:
    """Ingest tabular CSV/Excel data and produce an 80/20 stratified split."""

    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".csv", ".xlsx", ".xls"})

    # Columns whose cardinality ratio exceeds this threshold are treated as IDs
    # (only applies to non-numeric columns).
    ID_CARDINALITY_THRESHOLD: float = 0.90

    # Column name patterns that are always treated as identifiers (case-insensitive).
    _ID_NAME_PATTERNS: tuple[str, ...] = (
        "_id", "id_", "uuid", "guid", "case_", "_key", "record_id",
        "row_id", "index", "patient_id", "user_id", "session_id",
    )

    def __init__(
        self,
        dataframe: pd.DataFrame,
        target_column: str,
        index_columns: list[str] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        dataframe:
            Raw input data (will be copied internally).
        target_column:
            Name of the column to predict.
        index_columns:
            Columns to treat as row identifiers and exclude from features.
            When provided, these take precedence over auto-detection.
            When ``None``, auto-detection runs automatically.
        """
        self._df = dataframe.copy()
        self._target_column = target_column
        self._index_columns: list[str] | None = index_columns

    @staticmethod
    def from_uploaded_file(raw_bytes: bytes, filename: str) -> pd.DataFrame:
        """
        Parse uploaded file bytes into a DataFrame.

        Supports ``.csv``, ``.xlsx``, and ``.xls`` (detected from filename).
        """
        ext = DataLoader._extension(filename)
        if ext not in DataLoader.SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(DataLoader.SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Unsupported file type '{ext}'. Supported formats: {supported}"
            )

        buffer = io.BytesIO(raw_bytes)
        if ext == ".csv":
            return pd.read_csv(buffer)
        if ext == ".xlsx":
            return pd.read_excel(buffer, engine="openpyxl")
        return pd.read_excel(buffer)

    @staticmethod
    def from_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
        """Parse uploaded CSV bytes into a DataFrame (backward compatible)."""
        return pd.read_csv(io.BytesIO(raw_bytes))

    @staticmethod
    def _extension(filename: str) -> str:
        """Return lowercase file extension including the leading dot."""
        if "." not in filename:
            return ""
        return filename[filename.rfind(".") :].lower()

    def validate(self) -> None:
        """Raise ``ValueError`` when configuration is invalid."""
        if self._target_column not in self._df.columns:
            raise ValueError(f"Target column '{self._target_column}' not found in dataset.")
        if self._df[self._target_column].isna().all():
            raise ValueError("Target column contains only missing values.")

    @classmethod
    def detect_id_columns(cls, df: pd.DataFrame, target_col: str) -> list[str]:
        """
        Return column names that are almost certainly row-identifiers and
        should be excluded from modelling.

        A column is classified as an ID if it is non-numeric AND either:
        * its name matches a known identifier pattern (``_id``, ``uuid``, etc.), OR
        * more than 90 % of its values are unique (high cardinality).
        """
        candidates: list[str] = []
        n_rows = len(df)
        for col in df.columns:
            if col == target_col:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                continue  # numeric high-cardinality columns may still be features
            col_lower = col.lower()
            name_match = any(pat in col_lower for pat in cls._ID_NAME_PATTERNS)
            if name_match:
                candidates.append(col)
                continue
            if n_rows > 0:
                ratio = df[col].nunique() / n_rows
                if ratio >= cls.ID_CARDINALITY_THRESHOLD:
                    candidates.append(col)
        return candidates

    def split(self) -> DataSplit:
        """
        Encode target, impute/scale features, and return train/test split.

        Numeric columns are median-imputed and standardized.
        Categorical columns (excluding auto-detected ID columns) are one-hot encoded.
        """
        self.validate()

        df = self._df.dropna(subset=[self._target_column]).copy()

        # Resolve which columns to drop as identifiers.
        # Explicit user selection takes priority; fall back to auto-detection.
        if self._index_columns is not None:
            # Keep only columns that actually exist in the dataframe
            id_cols = [c for c in self._index_columns if c in df.columns]
        else:
            id_cols = self.detect_id_columns(df, self._target_column)

        if id_cols:
            df = df.drop(columns=id_cols)

        y_raw = df[self._target_column]
        X = df.drop(columns=[self._target_column])

        label_encoder: LabelEncoder | None = None
        if y_raw.dtype == "object" or str(y_raw.dtype).startswith("category"):
            label_encoder = LabelEncoder()
            y = pd.Series(label_encoder.fit_transform(y_raw.astype(str)), name="target")
        else:
            y = y_raw.astype(int)

        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = [c for c in X.columns if c not in numeric_cols]

        transformers: list[tuple[str, Any, list[str]]] = []
        if numeric_cols:
            transformers.append(
                (
                    "num",
                    SimpleImputer(strategy="median"),
                    numeric_cols,
                )
            )
        if categorical_cols:
            transformers.append(
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    categorical_cols,
                )
            )

        preprocessor: ColumnTransformer | None = None
        if transformers:
            preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
            X_processed = preprocessor.fit_transform(X)
            feature_names = self._build_feature_names(preprocessor, numeric_cols, categorical_cols)
            X_frame = pd.DataFrame(X_processed, columns=feature_names, index=X.index)
        else:
            X_frame = X.copy()
            feature_names = list(X_frame.columns)

        scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X_frame),
            columns=feature_names,
            index=X_frame.index,
        )

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled,
                y,
                test_size=self.TEST_SIZE,
                random_state=self.RANDOM_STATE,
                stratify=y,
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled,
                y,
                test_size=self.TEST_SIZE,
                random_state=self.RANDOM_STATE,
            )

        return DataSplit(
            X_train=X_train.reset_index(drop=True),
            X_test=X_test.reset_index(drop=True),
            y_train=y_train.reset_index(drop=True),
            y_test=y_test.reset_index(drop=True),
            feature_names=feature_names,
            preprocessor=preprocessor,
            label_encoder=label_encoder,
            dropped_id_columns=id_cols,
        )

    @staticmethod
    def _build_feature_names(
        preprocessor: ColumnTransformer,
        numeric_cols: list[str],
        categorical_cols: list[str],
    ) -> list[str]:
        """
        Build human-readable feature names.

        Numeric columns keep their original names.
        OHE categorical columns are named  ``<original_col>=<value>``
        (e.g. ``gender=male``) instead of the sklearn-internal ``cat_0_male``.
        """
        names: list[str] = list(numeric_cols)
        if not categorical_cols:
            return names

        cat_transformer = preprocessor.named_transformers_.get("cat")
        if cat_transformer is None:
            return names

        if hasattr(cat_transformer, "get_feature_names_out"):
            raw = cat_transformer.get_feature_names_out(categorical_cols).tolist()
            # sklearn format: "x0_value", "x1_value", …  where x0 = first cat col.
            # Replace the positional prefix with the actual column name.
            clean: list[str] = []
            for feat in raw:
                parts = feat.split("_", 1)
                if len(parts) == 2 and parts[0].startswith("x"):
                    try:
                        col_idx = int(parts[0][1:])
                        col_name = categorical_cols[col_idx]
                        clean.append(f"{col_name}={parts[1]}")
                    except (ValueError, IndexError):
                        clean.append(feat)
                else:
                    clean.append(feat)
            names.extend(clean)
        else:
            names.extend(categorical_cols)
        return names
