import os
from utils.config import MODELS


def get_chart_paths(model_name):

    prefix = MODELS[model_name]["prefix"]

    charts = {
        "confusion_matrix":
            f"charts/{prefix}_confusion_matrix.png",

        "feature_importance":
            f"charts/{prefix}_feature_importance.png",

        "learning_curve":
            f"charts/{prefix}_learning_curve.png"
    }

    available = {}

    for key, path in charts.items():

        if os.path.exists(path):
            available[key] = path

    return available