from pathlib import Path

import joblib

from finguard.data.preprocessing import labelled
from finguard.evaluation.threshold import best_f1_threshold


def build_model(kind: str, params: dict, seed: int):
    if kind == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **params))
    if kind == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(random_state=seed, **params)
    if kind == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(random_state=seed, **params)
    raise ValueError(f"Unknown model kind: {kind}")


def train(nodes, kind: str, columns: list[str], params: dict, seed: int) -> dict:
    x_train, y_train = labelled(nodes, "train", columns)
    x_val, y_val = labelled(nodes, "val", columns)
    model = build_model(kind, params, seed)
    if kind == "xgboost":
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    else:
        model.fit(x_train, y_train)
        if kind == "random_forest":
            # Sum tree probabilities in a fixed order when selecting or reusing the threshold.
            model.set_params(n_jobs=1)

    scores = model.predict_proba(x_val)[:, 1]
    threshold = best_f1_threshold(y_val, scores)
    return {"model": model, "columns": columns, "threshold": threshold}


def save_model(artifact: dict, path: Path) -> None:
    model = artifact["model"]
    if hasattr(model, "get_booster"):
        # A pickled booster saved on Linux failed to load on Windows. UBJSON is portable.
        artifact = {**artifact, "model": model.get_booster().save_raw("ubj")}
    joblib.dump(artifact, path)


def load_model(path: Path) -> dict:
    artifact = joblib.load(path)
    if isinstance(artifact["model"], bytearray):
        from xgboost import XGBClassifier

        model = XGBClassifier()
        model.load_model(artifact["model"])
        artifact["model"] = model
    return artifact
