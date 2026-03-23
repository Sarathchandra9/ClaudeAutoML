"""Feature Engineering Agent — encodes categoricals, scales numerics, selects features."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder

from automl.core.agent import BaseAgent
from automl.core.config import PipelineConfig
from automl.core.message import Context
from automl.models.dataset import DatasetProfile
from automl.models.task import TaskType
from automl.utils.logging import log_info, log_success


class FeatureEngineeringAgent(BaseAgent):
    """Transforms features: encoding, scaling, and selection."""

    name = "FeatureEngineeringAgent"

    @property
    def requires(self) -> list[str]:
        return ["train_df", "test_df", "dataset_profile", "task_type"]

    @property
    def produces(self) -> list[str]:
        return ["X_train", "X_test", "y_train", "y_test", "feature_names", "preprocessor", "label_encoder"]

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _execute(self, context: Context) -> Context:
        train_df: pd.DataFrame = context.get("train_df")
        test_df: pd.DataFrame = context.get("test_df")
        profile: DatasetProfile = context.get("dataset_profile")
        task_type: TaskType = context.get("task_type")
        target = self.config.target_column

        # Separate features and target
        feature_cols = [c for c in train_df.columns if c != target]
        X_train_raw = train_df[feature_cols]
        X_test_raw = test_df[feature_cols]
        y_train = train_df[target].copy()
        y_test = test_df[target].copy()

        # Encode target for classification if non-numeric
        label_encoder = None
        if task_type == TaskType.CLASSIFICATION and not pd.api.types.is_numeric_dtype(y_train):
            label_encoder = LabelEncoder()
            y_train = pd.Series(label_encoder.fit_transform(y_train), name=target)
            y_test = pd.Series(label_encoder.transform(y_test), name=target)
            log_info(f"Encoded target classes: {list(label_encoder.classes_)}")

        # Identify column types in the feature set
        numeric_features = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X_train_raw[c])]
        categorical_features = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(X_train_raw[c])]

        # Filter categoricals by cardinality — skip very high cardinality columns
        low_card_cats = []
        high_card_cats = []
        for col in categorical_features:
            if X_train_raw[col].nunique() <= 15:
                low_card_cats.append(col)
            else:
                high_card_cats.append(col)

        if high_card_cats:
            log_info(f"Dropping {len(high_card_cats)} high-cardinality categorical columns: {high_card_cats}")

        # Build sklearn ColumnTransformer
        transformers = []
        if numeric_features:
            transformers.append(("num", StandardScaler(), numeric_features))
        if low_card_cats:
            transformers.append((
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=15),
                low_card_cats,
            ))

        if not transformers:
            raise ValueError("No usable features found after preprocessing")

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

        # Fit on train, transform both
        X_train = preprocessor.fit_transform(X_train_raw)
        X_test = preprocessor.transform(X_test_raw)

        # Get feature names
        feature_names = self._get_feature_names(preprocessor, numeric_features, low_card_cats)

        log_success(f"Engineered {X_train.shape[1]} features from {len(feature_cols)} original columns")

        # Convert to numpy arrays
        y_train = np.array(y_train)
        y_test = np.array(y_test)

        context.set("X_train", X_train)
        context.set("X_test", X_test)
        context.set("y_train", y_train)
        context.set("y_test", y_test)
        context.set("feature_names", feature_names)
        context.set("preprocessor", preprocessor)
        context.set("label_encoder", label_encoder)
        return context

    def _get_feature_names(
        self, preprocessor: ColumnTransformer, numeric_features: list[str], categorical_features: list[str]
    ) -> list[str]:
        """Extract feature names from the fitted ColumnTransformer."""
        names = []
        for name, trans, cols in preprocessor.transformers_:
            if name == "num":
                names.extend(cols)
            elif name == "cat" and hasattr(trans, "get_feature_names_out"):
                names.extend(trans.get_feature_names_out(cols).tolist())
        return names
