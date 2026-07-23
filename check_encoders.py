import joblib

models = ["dt", "rf", "lr", "svm"]

for model in models:
    print(f"\n========== {model.upper()} ==========")

    obj = joblib.load(f"preprocessors/encoder_{model}.pkl")

    print("Loaded type:", type(obj))

    if isinstance(obj, dict):
        print("Dictionary keys:", list(obj.keys())[:10])

        for key, value in obj.items():
            print(f"  {key} -> {type(value)}")
    else:
        print("Not a dictionary!")
        print(obj)
