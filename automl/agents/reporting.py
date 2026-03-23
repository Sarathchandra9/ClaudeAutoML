"""Reporting Agent — generates console output and markdown reports."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from automl.core.agent import BaseAgent
from automl.core.config import PipelineConfig
from automl.core.message import Context
from automl.models.results import EvaluationResult, ModelResult
from automl.models.task import TaskType
from automl.utils.logging import (
    console,
    log_info,
    log_success,
    print_panel,
    print_table,
)


class ReportingAgent(BaseAgent):
    """Generates human-readable reports: console output and markdown file."""

    name = "ReportingAgent"

    @property
    def requires(self) -> list[str]:
        return ["evaluation_results", "task_type", "dataset_profile"]

    @property
    def produces(self) -> list[str]:
        return ["report_path"]

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _execute(self, context: Context) -> Context:
        evaluation: EvaluationResult = context.get("evaluation_results")
        task_type: TaskType = context.get("task_type")

        if self.config.verbose:
            self._print_console_report(evaluation, task_type)

        # Save markdown report
        report_path = self._save_markdown_report(evaluation, task_type, context)
        context.set("report_path", report_path)
        log_success(f"Report saved to: {report_path}")

        return context

    def _print_console_report(self, evaluation: EvaluationResult, task_type: TaskType) -> None:
        """Print a rich console report with model comparison."""
        # Leaderboard table
        if task_type == TaskType.CLASSIFICATION:
            columns = ["Rank", "Model", "F1", "Accuracy", "Precision", "Recall", "CV Score", "Time (s)"]
        else:
            columns = ["Rank", "Model", "R2", "RMSE", "MAE", "CV Score", "Time (s)"]

        # Sort by primary metric
        sorted_results = sorted(
            evaluation.results,
            key=lambda r: r.test_metrics.get(evaluation.primary_metric, 0),
            reverse=True,
        )

        rows = []
        for i, result in enumerate(sorted_results, 1):
            if task_type == TaskType.CLASSIFICATION:
                row = [
                    str(i),
                    result.model_name,
                    f"{result.test_metrics.get('f1', 0):.4f}",
                    f"{result.test_metrics.get('accuracy', 0):.4f}",
                    f"{result.test_metrics.get('precision', 0):.4f}",
                    f"{result.test_metrics.get('recall', 0):.4f}",
                    f"{result.cv_score:.4f}",
                    f"{result.training_time_seconds:.1f}",
                ]
            else:
                row = [
                    str(i),
                    result.model_name,
                    f"{result.test_metrics.get('r2', 0):.4f}",
                    f"{result.test_metrics.get('rmse', 0):.4f}",
                    f"{result.test_metrics.get('mae', 0):.4f}",
                    f"{result.cv_score:.4f}",
                    f"{result.training_time_seconds:.1f}",
                ]
            rows.append(row)

        print_table("Model Leaderboard", columns, rows)

        # Best model panel
        best = evaluation.best_model_result
        best_info = (
            f"Model: {best.model_name}\n"
            f"Primary Metric ({evaluation.primary_metric}): "
            f"{best.test_metrics.get(evaluation.primary_metric, 0):.4f}\n"
            f"Best Parameters: {best.best_params}"
        )
        print_panel("Best Model", best_info)

        # Feature importances for best model
        if best.feature_importances:
            sorted_fi = sorted(best.feature_importances.items(), key=lambda x: x[1], reverse=True)
            top_features = sorted_fi[:10]
            fi_rows = [[name, f"{imp:.4f}"] for name, imp in top_features]
            print_table("Top 10 Feature Importances", ["Feature", "Importance"], fi_rows)

    def _save_markdown_report(
        self, evaluation: EvaluationResult, task_type: TaskType, context: Context
    ) -> str:
        """Save a markdown report to the output directory."""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = str(output_dir / "report.md")

        profile = context.get("dataset_profile")

        lines = [
            "# ClaudeAutoML Report",
            "",
            "## Dataset Summary",
            f"- **Rows**: {profile.n_rows}",
            f"- **Columns**: {profile.n_cols}",
            f"- **Target**: {profile.target_column}",
            f"- **Task Type**: {task_type.value}",
            "",
        ]

        if profile.class_distribution:
            lines.append("### Class Distribution")
            for cls, count in profile.class_distribution.items():
                lines.append(f"- {cls}: {count}")
            lines.append("")

        # Leaderboard
        lines.append("## Model Leaderboard")
        lines.append("")
        if task_type == TaskType.CLASSIFICATION:
            lines.append("| Rank | Model | F1 | Accuracy | Precision | Recall | CV Score |")
            lines.append("|------|-------|----|----------|-----------|--------|----------|")
        else:
            lines.append("| Rank | Model | R2 | RMSE | MAE | CV Score |")
            lines.append("|------|-------|----|------|-----|----------|")

        sorted_results = sorted(
            evaluation.results,
            key=lambda r: r.test_metrics.get(evaluation.primary_metric, 0),
            reverse=True,
        )

        for i, result in enumerate(sorted_results, 1):
            if task_type == TaskType.CLASSIFICATION:
                lines.append(
                    f"| {i} | {result.model_name} "
                    f"| {result.test_metrics.get('f1', 0):.4f} "
                    f"| {result.test_metrics.get('accuracy', 0):.4f} "
                    f"| {result.test_metrics.get('precision', 0):.4f} "
                    f"| {result.test_metrics.get('recall', 0):.4f} "
                    f"| {result.cv_score:.4f} |"
                )
            else:
                lines.append(
                    f"| {i} | {result.model_name} "
                    f"| {result.test_metrics.get('r2', 0):.4f} "
                    f"| {result.test_metrics.get('rmse', 0):.4f} "
                    f"| {result.test_metrics.get('mae', 0):.4f} "
                    f"| {result.cv_score:.4f} |"
                )

        lines.append("")

        # Best model
        best = evaluation.best_model_result
        lines.extend([
            "## Best Model",
            f"- **Model**: {best.model_name}",
            f"- **{evaluation.primary_metric}**: {best.test_metrics.get(evaluation.primary_metric, 0):.4f}",
            f"- **Parameters**: `{best.best_params}`",
            "",
        ])

        # Feature importances
        if best.feature_importances:
            lines.append("## Top Feature Importances")
            lines.append("")
            lines.append("| Feature | Importance |")
            lines.append("|---------|------------|")
            sorted_fi = sorted(best.feature_importances.items(), key=lambda x: x[1], reverse=True)
            for name, imp in sorted_fi[:15]:
                lines.append(f"| {name} | {imp:.4f} |")
            lines.append("")

        lines.append("---")
        lines.append("*Generated by ClaudeAutoML*")

        with open(report_path, "w") as f:
            f.write("\n".join(lines))

        return report_path
