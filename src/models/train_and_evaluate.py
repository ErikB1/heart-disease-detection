# src/models/train_and_evaluate.py

import json
from pathlib import Path
from pprint import pprint

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_preparation import X_train, X_test, Y_train, Y_test


def get_model_configs():
    """
    Return a dict mapping model names to: (Pipeline, param_grid) tuples.
    """
    return {
        "LogisticRegression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42))
            ]),
            {
                "clf__C": [0.01, 0.1, 1, 10],
                "clf__penalty": ["l2"],
                "clf__solver": ["liblinear", "lbfgs"],
            },
        ),
        "RandomForest": (
            Pipeline([
                ("clf", RandomForestClassifier(random_state=42))
            ]),
            {
                "clf__n_estimators": [50, 100, 200],
                "clf__max_depth": [None, 5, 10],
                "clf__min_samples_split": [2, 5, 10],
            },
        ),
        "SVM": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(probability=True, random_state=42))
            ]),
            {
                "clf__kernel": ["rbf", "linear"],
                "clf__C": [0.1, 1, 10],
                "clf__gamma": ["scale", "auto"],
            },
        ),
        "KNeighbors": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier())
            ]),
            {
                "clf__n_neighbors": [3, 5, 7],
                "clf__weights": ["uniform", "distance"],
            },
        ),
        "DecisionTree": (
            Pipeline([
                ("clf", DecisionTreeClassifier(random_state=42))
            ]),
            {
                "clf__max_depth": [None, 5, 10],
                "clf__min_samples_split": [2, 5, 10],
            },
        ),
    }


def evaluate_model_with_tuning(
        name: str,
        pipeline: Pipeline,
        param_grid: dict,
        X_tr: pd.DataFrame,
        y_tr: pd.Series,
        X_te: pd.DataFrame,
        y_te: pd.Series,
        cv_folds: int = 5
) -> dict:
    """
    1. Run GridSearchCV on the training set with StratifiedKFold.
    2. After best model is found, evaluate on test set.
    3. Return a dict containing:
       - best_params, CV metrics (mean ± std), test metrics, 
         confusion matrix, classification report, trained pipeline.
    """
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    # 1) GridSearchCV
    gs = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=skf,
        scoring=["accuracy", "f1", "roc_auc"],
        refit="roc_auc",  # choose ROC-AUC to pick the best
        return_train_score=False,
        n_jobs=-1,
        verbose=2
    )
    gs.fit(X_tr, y_tr)

    # 2) Capture CV results
    cv_results = gs.cv_results_
    best_idx = gs.best_index_
    best_params = gs.best_params_

    # Extract CV mean and std for each metric at best_idx
    cv_acc_mean = cv_results["mean_test_accuracy"][best_idx]
    cv_acc_std = cv_results["std_test_accuracy"][best_idx]
    cv_f1_mean = cv_results["mean_test_f1"][best_idx]
    cv_f1_std = cv_results["std_test_f1"][best_idx]
    cv_roc_mean = cv_results["mean_test_roc_auc"][best_idx]
    cv_roc_std = cv_results["std_test_roc_auc"][best_idx]

    # 3) Evaluate on Test Set using the refit model
    best_pipe = gs.best_estimator_
    y_pred = best_pipe.predict(X_te)
    y_proba = (best_pipe.predict_proba(X_te)[:, 1]
               if hasattr(best_pipe, "predict_proba") else None)

    test_acc = accuracy_score(y_te, y_pred)
    test_f1 = f1_score(y_te, y_pred)
    test_precision = precision_score(y_te, y_pred)
    test_recall = recall_score(y_te, y_pred)
    test_roc_auc = roc_auc_score(y_te, y_proba) if y_proba is not None else np.nan

    test_cm = confusion_matrix(y_te, y_pred)
    report = classification_report(y_te, y_pred, output_dict=True)

    result = {
        "model": name,
        "best_params": best_params,
        "cv_accuracy_mean": cv_acc_mean,
        "cv_accuracy_std": cv_acc_std,
        "cv_f1_mean": cv_f1_mean,
        "cv_f1_std": cv_f1_std,
        "cv_roc_auc_mean": cv_roc_mean,
        "cv_roc_auc_std": cv_roc_std,
        "test_accuracy": test_acc,
        "test_f1": test_f1,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_roc_auc": test_roc_auc,
        "confusion_matrix": test_cm.tolist(),  # convert to list for easier JSON
        "classification_report": report,  # nested dict
        "pipeline": best_pipe
    }

    # Print a succinct summary to console
    print(f"\n----- {name} -----")
    print("Best Params:", best_params)
    print(f"CV accuracy: {cv_acc_mean:.3f} ± {cv_acc_std:.3f}")
    print(f"CV F1:       {cv_f1_mean:.3f} ± {cv_f1_std:.3f}")
    print(f"CV ROC-AUC:  {cv_roc_mean:.3f} ± {cv_roc_std:.3f}")
    print(f"Test accuracy:  {test_acc:.3f}")
    print(f"Test F1:        {test_f1:.3f}")
    print(f"Test Precision: {test_precision:.3f}")
    print(f"Test Recall:    {test_recall:.3f}")
    print(f"Test ROC-AUC:   {test_roc_auc:.3f}")
    print("Confusion Matrix:\n", test_cm)
    print("Classification Report (test):")
    pprint(report)

    return result


def save_pipeline(pipe, name: str, out_dir: Path) -> None:
    """
    Save a fitted pipeline (joblib) under out_dir/<name>_pipeline.joblib
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    file_path = out_dir / f"{name}_pipeline.joblib"
    joblib.dump(pipe, file_path)
    print(f"Saved model pipeline to {file_path}")


def save_summary(results: list, out_path: Path) -> None:
    """
    Convert list-of-dicts into a DataFrame and save as CSV; also save a JSON for nested info.
    """
    # Flatten summary rows (exclude the actual pipeline object)
    rows_for_csv = []
    for res in results:
        row = {
            "model": res["model"],
            "best_params": json.dumps(res["best_params"]),
            "cv_accuracy_mean": res["cv_accuracy_mean"],
            "cv_accuracy_std": res["cv_accuracy_std"],
            "cv_f1_mean": res["cv_f1_mean"],
            "cv_f1_std": res["cv_f1_std"],
            "cv_roc_auc_mean": res["cv_roc_auc_mean"],
            "cv_roc_auc_std": res["cv_roc_auc_std"],
            "test_accuracy": res["test_accuracy"],
            "test_f1": res["test_f1"],
            "test_precision": res["test_precision"],
            "test_recall": res["test_recall"],
            "test_roc_auc": res["test_roc_auc"],
        }
        rows_for_csv.append(row)

    df_summary = pd.DataFrame(rows_for_csv)
    df_summary.to_csv(out_path.with_suffix(".csv"), index=False)
    print(f"Saved summary CSV to {out_path.with_suffix('.csv')}")
    # Save the full JSON (including confusion matrices, classification reports, etc.)
    with open(out_path.with_suffix(".json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved full summary JSON to {out_path.with_suffix('.json')}")


def main(save_dir: str = None):
    # Load model configs
    model_configs = get_model_configs()

    results = []
    for name, (pipeline, param_grid) in model_configs.items():
        print(f"\n********** Training {name} **********")
        res = evaluate_model_with_tuning(
            name, pipeline, param_grid, X_train, Y_train, X_test, Y_test, cv_folds=5
        )
        results.append(res)

    # Optionally save pipelines
    if save_dir is None:
        save_dir = Path(__file__).parents[1] / "models_saved"
    else:
        save_dir = Path(save_dir)
    for res in results:
        save_pipeline(res["pipeline"], res["model"], save_dir)
        res.pop("pipeline")

    # Save summary table and JSON
    summary_path = Path(__file__).parents[1] / "results_summary"
    summary_path.mkdir(parents=True, exist_ok=True)
    save_summary(results, summary_path / "heart_disease_model_summary")


if __name__ == "__main__":
    # Example: python -m src.models.train_and_evaluate --save_dir=../my_models
    import argparse

    parser = argparse.ArgumentParser(
        description="Train and evaluate classic ML models on heart disease data."
    )
    parser.add_argument(
        "--save_dir",
        dest="save_dir",
        default=None,
        help="Directory to save trained pipelines (joblib). Defaults to src/models_saved.",
    )
    args = parser.parse_args()
    main(save_dir=args.save_dir)
