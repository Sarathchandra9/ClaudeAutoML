# ClaudeAutoML

An **agentic AutoML solution** that uses specialized autonomous agents to automate the entire machine learning pipeline — from data ingestion to model evaluation and reporting.

## Architecture

ClaudeAutoML uses an agent-based architecture where each stage of the ML pipeline is handled by a specialized agent:

```
DataIngestion → EDA → Preprocessing → FeatureEngineering → ModelSelection → Training → Evaluation → Reporting
```

| Agent | Responsibility |
|-------|---------------|
| **DataIngestionAgent** | Loads CSV/Excel/Parquet, validates structure, removes duplicates |
| **EDAAgent** | Profiles columns, auto-detects task type (classification/regression) |
| **PreprocessingAgent** | Imputes missing values, drops high-missing columns, train/test split |
| **FeatureEngineeringAgent** | One-hot encodes categoricals, scales numerics, handles high-cardinality |
| **ModelSelectionAgent** | Picks candidate models based on task type and dataset characteristics |
| **TrainingAgent** | Trains models with RandomizedSearchCV hyperparameter tuning |
| **EvaluationAgent** | Evaluates on test set, computes metrics, ranks models |
| **ReportingAgent** | Generates Rich console output and Markdown report |

Agents communicate through a shared **Context** object — a simple, debuggable pattern that avoids external framework dependencies.

## Quick Start

### Installation

```bash
pip install -e .
```

### Python API

```python
from automl import AutoMLPipeline

# Classification
pipeline = AutoMLPipeline(target="Survived")
pipeline.fit("titanic.csv")

print(pipeline.leaderboard)
print(f"Best model: {pipeline.best_model_name}")

# Make predictions
predictions = pipeline.predict(new_data)
```

### CLI

```bash
# Auto-detect task type
claudeautoml data.csv --target price

# Specify task type
claudeautoml data.csv --target Survived --task classification

# Custom settings
claudeautoml data.csv --target price --max-models 3 --cv-folds 3 --output ./results
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `target` | (required) | Target column name |
| `task_type` | auto-detect | `"classification"` or `"regression"` |
| `test_size` | 0.2 | Test set fraction |
| `max_models` | 5 | Maximum models to train |
| `tuning_trials` | 20 | Hyperparameter search iterations |
| `cv_folds` | 5 | Cross-validation folds |
| `metric` | auto | Scoring metric (auto-selects F1 or RMSE) |
| `output_dir` | `./automl_output` | Report output directory |

## Models

**Classification**: LogisticRegression, RandomForest, GradientBoosting, XGBoost*, LightGBM*

**Regression**: Ridge, RandomForest, GradientBoosting, XGBoost*, LightGBM*

*Optional — gracefully skipped if not installed.

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Project Structure

```
automl/
├── core/           # Framework: BaseAgent, Context, Config, Orchestrator
├── agents/         # 8 specialized pipeline agents
├── models/         # Pydantic data models (DatasetProfile, ModelResult, etc.)
├── utils/          # Logging (Rich) and I/O helpers
├── pipeline.py     # AutoMLPipeline — public Python API
└── cli.py          # Click CLI entry point
```

## License

MIT
