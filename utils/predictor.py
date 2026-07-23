import joblib
import pandas as pd
from utils.config import MODELS

# --------------------------------------------------
# Build artifact file paths for every model defined
# in config.py, instead of hardcoding a single model.
# --------------------------------------------------
ARTIFACTS = {
    model_name: {
        "model": f"models/{cfg['prefix']}_model.pkl",
        "scaler": f"preprocessors/scaler_{cfg['prefix']}.pkl",
        "encoder": f"preprocessors/encoder_{cfg['prefix']}.pkl",
        "label_encoder": f"preprocessors/label_encoder_{cfg['prefix']}.pkl",
        "feature_columns": f"preprocessors/feature_columns_{cfg['prefix']}.pkl",
        "categorical_columns": f"preprocessors/categorical_columns_{cfg['prefix']}.pkl",
    }
    for model_name, cfg in MODELS.items()
}

_loaded = {}


def load_artifacts(model_name="Decision Tree"):

    if model_name in _loaded:
        return _loaded[model_name]

    files = ARTIFACTS[model_name]

    artifacts = {
        "model": joblib.load(files["model"]),
        "scaler": joblib.load(files["scaler"]),
        "encoder": joblib.load(files["encoder"]),
        "label_encoder": joblib.load(files["label_encoder"]),
        "feature_columns": joblib.load(files["feature_columns"]),
        "categorical_columns": joblib.load(files["categorical_columns"])
    }

    _loaded[model_name] = artifacts

    return artifacts


def predict_dataframe(df, model_name="Decision Tree"):

    art = load_artifacts(model_name)

    model = art["model"]
    scaler = art["scaler"]
    encoders = art["encoder"]
    label_encoder = art["label_encoder"]

    feature_columns = art["feature_columns"]
    categorical_columns = art["categorical_columns"]

    df = df.copy()

    # Ensure correct feature order
    df = df[feature_columns]

    # Encode categorical columns
    for col in categorical_columns:

        print(f"\nModel: {model_name}")
        print(f"Column: {col}")
    
        print("Encoders type:", type(encoders))
        print("Encoder object:", type(encoders[col]))

        le = encoders[col]

        df[col] = df[col].astype(str)

        df[col] = df[col].apply(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1
        )

    # Scale features
    X = scaler.transform(df)

    # Predict
    pred = model.predict(X)

    # Convert back to attack names
    labels = label_encoder.inverse_transform(pred)

    return labels


def validate_dataset(df, model_name="Decision Tree"):

    art = load_artifacts(model_name)

    expected = set(art["feature_columns"])

    uploaded = set(df.columns)

    missing = expected - uploaded

    extra = uploaded - expected

    return missing, extra