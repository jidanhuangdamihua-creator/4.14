"""No-TL experiment runner.

No-TL trains only on target-domain data and does not use any source-domain
samples or transferred weights.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_preprocessing import (
    build_tabular_sequence,
    normalize_features,
    temporal_split_by_ratio_or_dates,
    to_cnn_tensor,
)
from src.models.no_tl_model import build_no_tl_cnn_model
from src.evaluation.metrics import compute_metrics_with_protocol
from src.utils.runtime_control import keras_verbose


def run_no_tl_experiment(
    target_df: pd.DataFrame,
    horizon: int = 1,
    window_size: int = 10,
    learning_rate: float = 0.001,
    target_epochs: int = 3,
    batch_size: int = 16,
    metric_protocol: dict | None = None,
):
    """Run No-TL baseline on target data only.

    Returns:
        dict with keys: method, rmse, accuracy, prediction_shape.
    """
    target_min_df = target_df.copy()

    tgt_train, tgt_val, tgt_test = temporal_split_by_ratio_or_dates(target_min_df)
    tgt_train, tgt_val, tgt_test, tgt_scaler, tgt_feature_columns = normalize_features(tgt_train, tgt_val, tgt_test)

    x_train, y_train = build_tabular_sequence(tgt_train, horizon=horizon, window_size=window_size)
    x_val, y_val = build_tabular_sequence(tgt_val, horizon=horizon, window_size=window_size)
    x_test, y_test = build_tabular_sequence(tgt_test, horizon=horizon, window_size=window_size)

    if len(y_train) == 0 or len(y_test) == 0:
        raise ValueError("No-TL target windows are empty; adjust window_size/horizon.")

    x_train = to_cnn_tensor(x_train)
    x_val = to_cnn_tensor(x_val)
    x_test = to_cnn_tensor(x_test)

    input_shape = x_train.shape[1:]
    model = build_no_tl_cnn_model(input_shape=input_shape, learning_rate=learning_rate)
    fit_kwargs = {"epochs": target_epochs, "batch_size": batch_size, "verbose": keras_verbose()}
    if len(y_val) > 0:
        fit_kwargs["validation_data"] = (x_val, y_val)

    model.fit(x_train, y_train, **fit_kwargs)

    y_pred = model.predict(x_test, verbose=0)
    metric_result = compute_metrics_with_protocol(
        y_true=y_test,
        y_pred=y_pred,
        metric_protocol=metric_protocol,
        sales_scaler=tgt_scaler,
        feature_columns=tgt_feature_columns,
    )

    return {
        "method": "No-TL",
        "rmse": float(metric_result["rmse"]),
        "accuracy": float(metric_result["accuracy"]),
        "metric_space_current": str(metric_result["metric_space_current"]),
        "metric_space_paper": str(metric_result["metric_space_paper"]),
        "paper_metric_aligned": bool(metric_result["paper_metric_aligned"]),
        "inverse_transform_applied": bool(metric_result["inverse_transform_applied"]),
        "metric_notes": str(metric_result["metric_notes"]),
        "prediction_shape": tuple(y_pred.shape),
    }
