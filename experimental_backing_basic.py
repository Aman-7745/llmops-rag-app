import mlflow
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

mlflow.set_tracking_uri("http://localhost:5000")


# set the experiment

mlflow.set_experiment("rag_app")

# start a run

with mlflow.start_run(run_name = "test_run") as run:
    # params
    mlflow.log_param("chunk_size", 300)
    mlflow.log_param("chunk_overlap", 300)
    mlflow.log_param("output_dims",1024)

    # metrics
    mlflow.log_metric("recall", 0.89)
    mlflow.log_metric("precision", 0.89)

    # artificat
    mlflow.log_artifact(local_path = (ROOT_DIR/"src"/"app"/"rag_workflow.py"), artifact_path = "code")

    # dataset
    mlflow.log_artifact(local_path = (ROOT_DIR/"data"/"evaluation"/"goldens"/"golden_dataset_final.json"))




