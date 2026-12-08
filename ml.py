"""Quick tabular ML: RandomForest + XGBoost on a CSV, auto-detecting classification vs regression."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor


def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)


def is_classification(y: pd.Series) -> bool:
    return y.dtype == "object" or str(y.dtype) == "category" or y.nunique() <= 20


def prepare(df: pd.DataFrame, target: str):
    df = df.dropna(subset=[target])
    X = pd.get_dummies(df.drop(columns=[target]), dummy_na=True).fillna(0)
    X.columns = [str(c).replace("[", "_").replace("]", "_").replace("<", "_") for c in X.columns]
    y = df[target]
    return X, y


def train_models(df: pd.DataFrame, target: str, test_size: float = 0.2, seed: int = 42) -> dict:
    X, y = prepare(df, target)
    clf = is_classification(y)
    if clf:
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y if clf and y.value_counts().min() > 1 else None
    )
    models = (
        {"RandomForest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
         "XGBoost": XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss")}
        if clf else
        {"RandomForest": RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1),
         "XGBoost": XGBRegressor(n_estimators=200, random_state=seed)}
    )

    metrics, importances = {}, {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        if clf:
            metrics[name] = {"accuracy": accuracy_score(y_te, pred), "f1_weighted": f1_score(y_te, pred, average="weighted")}
        else:
            metrics[name] = {"r2": r2_score(y_te, pred), "mae": mean_absolute_error(y_te, pred)}
        importances[name] = pd.Series(model.feature_importances_, index=X.columns)

    return {
        "task": "classification" if clf else "regression",
        "metrics": pd.DataFrame(metrics).T,
        "importances": pd.DataFrame(importances).sort_values("RandomForest", ascending=False),
        "n_train": len(X_tr),
        "n_test": len(X_te),
    }


if __name__ == "__main__":
    import sys

    res = train_models(load_csv(sys.argv[1]), sys.argv[2])
    print(res["task"], "\n", res["metrics"])
