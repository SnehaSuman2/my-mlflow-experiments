import mlflow
import mlflow.sklearn
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

# create synthetic dataset
X, y = make_classification(n_samples=1000, n_features=5, random_state=42)

# set experiment
mlflow.set_experiment("my_fraud_models")

models = [
    ("Logistic_0.1", LogisticRegression(C=0.1)),
    ("Logistic_10", LogisticRegression(C=10.0)),
    ("RandomForest_50", RandomForestClassifier(n_estimators=50)),
    ("RandomForest_200", RandomForestClassifier(n_estimators=200))  # ✅ BONUS
]

for name, model in models:
    with mlflow.start_run(run_name=name):

        model.fit(X, y)
        preds = model.predict_proba(X)[:, 1]

        auc_roc = roc_auc_score(y, preds)
        auc_pr = average_precision_score(y, preds)

        # log parameters
        mlflow.log_params(model.get_params())

        # log metrics
        mlflow.log_metrics({
            "auc_roc": auc_roc,
            "auc_pr": auc_pr
        })
        mlflow.set_tag("model_name", name)

        # log model
        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name="my_fraud_detector"
        )

print("All experiments completed!")