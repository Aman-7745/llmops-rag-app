import dagshub
import mlflow
from utils.mlflow_utils import get_metrics_from_runs
import numpy as np
from pathlib import Path
import json

ROOT_DIR = Path(__file__).parent.parent
THRESH_PATH = ROOT_DIR / "thresholds.json"

def save_thresholds(json_path, stds, noise_thresholds = None):
    thresholds = {}
    if json_path.exists() and json_path.stat().st_size > 0:
        with open(json_path, "r") as file:
            thresholds = json.load(file)

    # Preserve the noise thresholds and replace the historical thresholds.
    thresholds["noise_thresholds"] = thresholds.get("noise_thresholds", noise_thresholds)
    thresholds["historical_thresholds"] = stds

    with open(json_path, "w") as file:
        json.dump(thresholds, file, indent=4)
        


def calculate_historical_threshold(metrics: list[dict[str, float]]):
    if len(metrics) < 2:
        raise ValueError(
            "At least two historical-threshold runs are required to calculate standard deviation. "
            "No runs were found with phase='historical_threshold'."
        )

    all_metrics = []

    metric_names = list(metrics[0].keys())
    for metric in metrics:
        if list(metric.keys()) != metric_names:
            raise ValueError("All historical runs must contain the same metric names in the same order.")
        metric_values = list(metric.values())
        all_metrics.append(metric_values)
    
    
    matrix = np.array(all_metrics)
    stds = np.std(matrix, axis=0, ddof=1).tolist()
    
    return {key: val for key, val in zip(metric_names, stds)}

# initialize dagshub and mlflow
dagshub.init(repo_owner='Aman-7745', repo_name='llmops-rag-app', mlflow=True)

    

# set the tracking server
mlflow.set_tracking_uri("https://dagshub.com/Aman-7745/llmops-rag-app.mlflow")

experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id

# get the metrics across noise thresh runs
all_metrics = get_metrics_from_runs(tag_name="noise_threshold",
                      experiment_id=experiment_id)

stds = calculate_historical_threshold(all_metrics)

print(stds)
save_thresholds(THRESH_PATH, stds)
