"""CLI entry point for ClaudeAutoML."""

from __future__ import annotations

import click

from automl.pipeline import AutoMLPipeline


@click.command()
@click.argument("data_path", type=click.Path(exists=True))
@click.option("--target", "-t", required=True, help="Target column name")
@click.option(
    "--task",
    type=click.Choice(["classification", "regression"]),
    default=None,
    help="Task type (auto-detected if omitted)",
)
@click.option("--output", "-o", default="./automl_output", help="Output directory")
@click.option("--max-models", default=5, type=int, help="Maximum number of models to train")
@click.option("--cv-folds", default=5, type=int, help="Number of cross-validation folds")
@click.option("--tuning-trials", default=20, type=int, help="Hyperparameter search iterations")
@click.option("--test-size", default=0.2, type=float, help="Test set fraction")
@click.option("--seed", default=42, type=int, help="Random seed")
@click.option("--quiet", is_flag=True, default=False, help="Suppress verbose output")
def main(
    data_path: str,
    target: str,
    task: str | None,
    output: str,
    max_models: int,
    cv_folds: int,
    tuning_trials: int,
    test_size: float,
    seed: int,
    quiet: bool,
) -> None:
    """ClaudeAutoML — Agentic Automated Machine Learning.

    Run the full AutoML pipeline on DATA_PATH with the specified target column.

    Example:
        claudeautoml data.csv --target price --task regression
    """
    pipeline = AutoMLPipeline(
        target=target,
        task_type=task,
        output_dir=output,
        max_models=max_models,
        cv_folds=cv_folds,
        tuning_trials=tuning_trials,
        test_size=test_size,
        random_state=seed,
        verbose=not quiet,
    )

    pipeline.fit(data_path)

    # Print final summary
    if not quiet:
        click.echo(f"\nBest model: {pipeline.best_model_name}")
        click.echo(f"Report: {pipeline.report_path}")


if __name__ == "__main__":
    main()
