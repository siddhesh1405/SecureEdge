import os
import pandas as pd
from utils.config import MODELS


def load_metrics(model_name):

    prefix = MODELS[model_name]["prefix"]

    file = f"metrics/{prefix}_metrics.csv"

    if not os.path.exists(file):
        return None

    df = pd.read_csv(file)

    return df.iloc[0]