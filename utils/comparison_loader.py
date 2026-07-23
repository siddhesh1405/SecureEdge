import os
import pandas as pd
from utils.config import MODELS


def _get_col(row, candidates, default="-"):
    """
    Returns the first matching column from a list of possible
    column names. This makes the loader compatible with
    different metric CSV formats.
    """
    for name in candidates:
        if name in row.index:
            return row[name]
    return default


def load_all_metrics():

    rows = []

    for model_name, config in MODELS.items():

        file = f"metrics/{config['prefix']}_metrics.csv"

        if os.path.exists(file):

            df = pd.read_csv(file)
            row = df.iloc[0]

            accuracy = _get_col(
                row,
                ["Accuracy", "accuracy"]
            )

            precision = _get_col(
                row,
                ["Precision", "precision"]
            )

            recall = _get_col(
                row,
                ["Recall", "recall"]
            )

            f1 = _get_col(
                row,
                [
                    "F1 Score",
                    "F1-Score",
                    "F1_Score",
                    "F1",
                    "f1_score",
                    "f1"
                ]
            )

            train_time = _get_col(
                row,
                [
                    "Training_Time",
                    "Training Time",
                    "Training Time(s)",
                    "Training Time (s)",
                    "training_time",
                    "Train Time(s)"
                ]
            )

            pred_time = _get_col(
                row,
                [
                    "Prediction_Latency",
                    "Prediction_Time",
                    "Prediction Time",
                    "Prediction Time(s)",
                    "Pred Time(s)",
                    "pred_time",
                    "Pred Time (s)"
                ]
            )

            # Convert prediction time from seconds to milliseconds
            try:
                pred_time_ms = float(pred_time) * 1000
            except (TypeError, ValueError):
                pred_time_ms = pred_time

            rows.append({
                "Model": model_name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "Training Time (s)": train_time,
                "Prediction Time (ms)": pred_time_ms
            })

        else:

            rows.append({
                "Model": model_name,
                "Accuracy": "Waiting...",
                "Precision": "-",
                "Recall": "-",
                "F1 Score": "-",
                "Training Time (s)": "-",
                "Prediction Time (ms)": "-"
            })

    return pd.DataFrame(rows)