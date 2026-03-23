"""Basic regression example using ClaudeAutoML."""

import os
import sys

# Add parent dir to path for running without install
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automl import AutoMLPipeline

# Path to sample dataset
data_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tests", "fixtures", "housing_sample.csv",
)

# Create and run the pipeline
pipeline = AutoMLPipeline(
    target="price",
    task_type="regression",
    max_models=3,
    tuning_trials=10,
    cv_folds=3,
    output_dir="./automl_output/housing",
)

pipeline.fit(data_path)

# View results
print("\n=== Leaderboard ===")
print(pipeline.leaderboard)

print(f"\nBest model: {pipeline.best_model_name}")
print(f"Report saved to: {pipeline.report_path}")

# Feature importances
fi = pipeline.get_feature_importances()
if fi:
    print("\nTop features:")
    for name, imp in sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  {name}: {imp:.4f}")
