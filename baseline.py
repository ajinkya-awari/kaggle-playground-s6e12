"""5-fold LightGBM or XGBoost baseline for a Kaggle tabular competition."""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold


def run(data: Path, out: Path, folds: int = 5, library: str = "lightgbm") -> float:
    train = pd.read_csv(data / "train.csv")
    test = pd.read_csv(data / "test.csv")
    sub = pd.read_csv(data / "sample_submission.csv")
    id_col, target = sub.columns[0], sub.columns[1]

    y_raw = train[target]
    if y_raw.nunique() == 2:
        task = "binary"
    elif y_raw.nunique() <= 20:
        task = "multiclass"
    else:
        task = "regression"

    drop = [c for c in (id_col, target) if c in train.columns]
    X = train.drop(columns=drop)
    X_test = test[X.columns].copy()
    for col in X.select_dtypes(exclude=["number", "bool"]).columns:
        cats = pd.CategoricalDtype(pd.concat([X[col], X_test[col]]).dropna().unique())
        X[col], X_test[col] = X[col].astype(cats), X_test[col].astype(cats)

    if task == "regression":
        y, classes = y_raw.to_numpy(), None
        splitter = KFold(folds, shuffle=True, random_state=42)
        model_cls = lgb.LGBMRegressor if library == "lightgbm" else xgb.XGBRegressor
    else:
        classes, y = np.unique(y_raw, return_inverse=True)
        splitter = StratifiedKFold(folds, shuffle=True, random_state=42)
        model_cls = lgb.LGBMClassifier if library == "lightgbm" else xgb.XGBClassifier

    width = len(classes) if task == "multiclass" else 1
    oof = np.zeros((len(X), width))
    pred = np.zeros((len(X_test), width))
    for tr, va in splitter.split(X, y):
        common = {"n_estimators": 2000, "learning_rate": 0.03, "random_state": 42}
        if library == "lightgbm":
            model = model_cls(**common, verbose=-1)
            model.fit(X.iloc[tr], y[tr], eval_X=X.iloc[va], eval_y=y[va],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        else:
            model = model_cls(**common, enable_categorical=True, early_stopping_rounds=100)
            model.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], verbose=False)
        for frame, store, idx in ((X.iloc[va], oof, va), (X_test, pred, slice(None))):
            p = model.predict(frame) if task == "regression" else model.predict_proba(frame)
            p = p[:, 1] if task == "binary" else p
            p = p.reshape(len(frame), width)
            store[idx] += p if store is oof else p / folds

    if task == "binary":
        score, name = roc_auc_score(y, oof[:, 0]), "ROC AUC"
        # Numeric 0/1 targets get probabilities; text targets get labels.
        sub[target] = pred[:, 0] if pd.api.types.is_numeric_dtype(y_raw) else classes[(pred[:, 0] > 0.5).astype(int)]
    elif task == "multiclass":
        score, name = accuracy_score(y, oof.argmax(1)), "accuracy"
        sub[target] = classes[pred.argmax(1)]
    else:
        score, name = root_mean_squared_error(y, oof[:, 0]), "RMSE"
        sub[target] = pred[:, 0]
    sub.to_csv(out, index=False)
    print(f"{task}: out-of-fold {name} = {score:.5f}; wrote {out}")
    return score


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("submission.csv"))
    ap.add_argument("--model", choices=["lightgbm", "xgboost"], default="lightgbm")
    args = ap.parse_args()
    run(args.data, args.out, library=args.model)
