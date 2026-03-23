"""Training Agent — trains models with hyperparameter tuning."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.model_selection import RandomizedSearchCV

from automl.core.agent import BaseAgent
from automl.core.config import PipelineConfig
from automl.core.message import Context
from automl.models.results import ModelResult
from automl.utils.logging import log_info, log_success, log_warning, create_progress


class TrainingAgent(BaseAgent):
    """Trains candidate models using RandomizedSearchCV with hyperparameter tuning."""

    name = "TrainingAgent"

    @property
    def requires(self) -> list[str]:
        return ["candidate_models", "X_train", "y_train", "scoring_metric"]

    @property
    def produces(self) -> list[str]:
        return ["trained_models"]

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _execute(self, context: Context) -> Context:
        candidates: List[Tuple[str, type, Dict[str, Any]]] = context.get("candidate_models")
        X_train = context.get("X_train")
        y_train = context.get("y_train")
        scoring = context.get("scoring_metric")

        trained_models: List[ModelResult] = []

        with create_progress() as progress:
            task = progress.add_task("Training models...", total=len(candidates))

            for name, model_class, param_grid in candidates:
                progress.update(task, description=f"Training {name}...")

                try:
                    result = self._train_model(
                        name, model_class, param_grid, X_train, y_train, scoring
                    )
                    trained_models.append(result)
                    log_success(f"{name}: CV score = {result.cv_score:.4f} ({result.training_time_seconds:.1f}s)")
                except Exception as e:
                    log_warning(f"{name} failed: {e}")

                progress.advance(task)

        if not trained_models:
            raise RuntimeError("All models failed to train")

        log_success(f"Successfully trained {len(trained_models)}/{len(candidates)} models")

        context.set("trained_models", trained_models)
        return context

    def _train_model(
        self,
        name: str,
        model_class: type,
        param_grid: Dict[str, Any],
        X_train: np.ndarray,
        y_train: np.ndarray,
        scoring: str,
    ) -> ModelResult:
        """Train a single model with randomized hyperparameter search."""
        start_time = time.time()

        # Calculate actual number of iterations (can't exceed parameter space)
        n_combinations = 1
        for values in param_grid.values():
            n_combinations *= len(values)
        n_iter = min(self.config.tuning_trials, n_combinations)

        model = model_class(random_state=self.config.random_state)

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=scoring,
            cv=self.config.cv_folds,
            random_state=self.config.random_state,
            n_jobs=-1,
            error_score="raise",
        )

        search.fit(X_train, y_train)

        training_time = time.time() - start_time

        return ModelResult(
            model_name=name,
            best_params=search.best_params_,
            cv_score=abs(search.best_score_),  # abs() for neg metrics like neg_RMSE
            training_time_seconds=round(training_time, 2),
            model=search.best_estimator_,
        )
