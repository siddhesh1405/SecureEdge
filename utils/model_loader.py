import os
import joblib
from utils.config import MODELS

_loaded = {}


def get_available_models():

    available = []

    for model_name, config in MODELS.items():

        model_path = f"models/{config['prefix']}_model.pkl"

        if os.path.exists(model_path):
            available.append(model_name)

    return available


def load_model(model_name):

    if model_name in _loaded:
        return _loaded[model_name]

    prefix = MODELS[model_name]["prefix"]

    model = joblib.load(
        f"models/{prefix}_model.pkl"
    )

    _loaded[model_name] = model

    return model