from mlflow.tracking import MlflowClient

def select_best_model():
    client = MlflowClient()

    experiment = client.get_experiment_by_name("my_fraud_models")
    runs = client.search_runs(experiment.experiment_id)

    best_run = max(runs, key=lambda x: x.data.metrics.get("auc_pr", 0))

    print("Best Run ID:", best_run.info.run_id)
    print("Best AUC-PR:", best_run.data.metrics["auc_pr"])

    # get latest model version
    versions = client.get_latest_versions("my_fraud_detector")
    latest_version = versions[-1].version

    client.transition_model_version_stage(
        name="my_fraud_detector",
        version=latest_version,
        stage="Staging"
    )

    print("Model moved to Staging!")

select_best_model()