"""Сравнение ансамблей на german.csv и запись метрик экспериментов."""

#Госсен Арсений - изучить german.csv, подготовить и проверить train/test-разбиение и предобработку.
#Латфуллин Вячеслав - реализовать run_ensemble_experiment и провести эксперименты с несколькими ансамблями или MLP.
#Горнак Виктория - проверить метрики на тестовой выборке, записать результаты в experiment_results.json и оформить REPORT.md.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ensemble_models import run_ensemble_experiment
from grader_contracts.ensembles import EnsembleInput


def metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    frame = pd.read_csv(root / "german.csv", sep=";")
    features = frame.iloc[:, 1:].to_numpy(dtype=float)
    target = frame.iloc[:, 0].to_numpy(dtype=int)
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    experiment_input = EnsembleInput(x_train, y_train, x_test, y_test, random_seed=42)
    selected = run_ensemble_experiment(experiment_input)

    models = {
        "Random Forest (400, sqrt, leaf=3, balanced)": RandomForestClassifier(
            n_estimators=400, max_features="sqrt", min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Extra Trees (400, max_features=0.8, leaf=3, balanced)": ExtraTreesClassifier(
            n_estimators=400, max_features=0.8, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting (120, lr=0.04, depth=2)": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.04, max_depth=2,
            subsample=0.85, random_state=42
        ),
        "HistGradientBoosting (150, lr=0.06, leaves=7, l2=5)": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.06, max_leaf_nodes=7,
            l2_regularization=5, early_stopping=False, random_state=42
        ),
        "AdaBoost (100, depth=2, lr=0.05)": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, min_samples_leaf=10),
            n_estimators=100, learning_rate=0.05, random_state=42
        ),
        "Soft Voting (ET + Gradient Boosting + Logistic)": VotingClassifier(
            estimators=[
                ("extra_trees", ExtraTreesClassifier(
                    n_estimators=400, max_features=0.8, min_samples_leaf=3,
                    class_weight="balanced", random_state=42, n_jobs=-1
                )),
                ("gradient_boosting", GradientBoostingClassifier(
                    n_estimators=120, learning_rate=0.04, max_depth=2,
                    subsample=0.85, random_state=42
                )),
                ("logistic", make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.1, max_iter=2000,
                                       class_weight="balanced", random_state=42)
                )),
            ], voting="soft", weights=[2, 1, 1], n_jobs=1
        ),
    }

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    experiment_results: dict[str, dict[str, float]] = {}
    cross_validation: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        scores = cross_val_score(model, x_train, y_train, cv=splitter,
                                 scoring="roc_auc", n_jobs=1)
        model.fit(x_train, y_train)
        experiment_results[name] = metrics(y_test, model.predict_proba(x_test)[:, 1])
        cross_validation[name] = {
            "roc_auc_mean": float(scores.mean()),
            "roc_auc_std": float(scores.std()),
        }

    selected_metrics = metrics(y_test, np.asarray(selected.probabilities))
    experiment_results["Selected model: " + selected.model_name] = selected_metrics
    results = {
        "split": {
            "test_size": 0.2, "random_seed": 42, "stratified": True,
            "train_rows": int(y_train.size), "test_rows": int(y_test.size)
        },
        "selected_model": selected.model_name,
        "selected_metrics": selected_metrics,
        "experiments": experiment_results,
        "cross_validation": cross_validation,
    }
    output = root / "experiment_results.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
