"""Эксперимент с ансамблем или полносвязной нейронной сетью."""

#Госсен Арсений - изучить german.csv, подготовить и проверить train/test-разбиение и предобработку.
#Латфуллин Вячеслав - реализовать run_ensemble_experiment и провести эксперименты с несколькими ансамблями или MLP.
#Горнак Виктория - проверить метрики на тестовой выборке, записать результаты в experiment_results.json и оформить REPORT.md.

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from grader_contracts.ensembles import EnsembleInput, EnsembleResult


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучить сбалансированный случайный лес только на train и оценить на test."""
    x_train = np.asarray(data.train_features, dtype=float)
    x_test = np.asarray(data.test_features, dtype=float)
    y_train = np.asarray(data.train_target, dtype=int).reshape(-1)
    y_test = np.asarray(data.test_target, dtype=int).reshape(-1)

    if x_train.ndim == 1:
        x_train = x_train.reshape(-1, 1)
    if x_test.ndim == 1:
        x_test = x_test.reshape(-1, 1)
    if x_train.ndim != 2 or x_test.ndim != 2:
        raise ValueError("Матрицы признаков должны быть двумерными.")
    if x_train.shape[0] != y_train.size or x_test.shape[0] != y_test.size:
        raise ValueError("Количество строк признаков и целевых меток не совпадает.")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Число признаков train и test должно совпадать.")
    if y_train.size == 0 or y_test.size == 0:
        raise ValueError("Train и test не должны быть пустыми.")
    if not np.isin(y_train, [0, 1]).all() or not np.isin(y_test, [0, 1]).all():
        raise ValueError("Целевые метки должны быть бинарными: 0 и 1.")
    if np.unique(y_train).size != 2 or np.unique(y_test).size != 2:
        raise ValueError("В train и test должны присутствовать оба класса.")
    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
        raise ValueError("В признаках не должно быть NaN или бесконечных значений.")

    model = RandomForestClassifier(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=data.random_seed,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return EnsembleResult(
        model_name="Random Forest (400 trees, min_samples_leaf=3, class_weight=balanced)",
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),
    )
