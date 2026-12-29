"""Compare logistic regression and Gaussian naive Bayes on data.csv."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0  # fixed in advance, for reproducibility
HERE = Path(__file__).resolve().parent


def compare(data, seed):
    X = data.drop(columns="diagnosis").to_numpy()
    y = data["diagnosis"].to_numpy()
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    models = {
        # The scaler is fitted on the training rows only.
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "naive_bayes": GaussianNB(),
    }
    acc = {k: float(m.fit(X[train], y[train]).score(X[test], y[test])) for k, m in models.items()}
    return acc, test


def main():
    acc, test = compare(pd.read_csv(HERE / "data.csv"), SEED)
    lr, nb = acc["logistic_regression"], acc["naive_bayes"]
    better = "equal" if lr == nb else max(acc, key=acc.get)
    result = {**acc, "better": better, "test_rows": sorted(int(i) for i in test)}
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(acc, better, len(test))


if __name__ == "__main__":
    main()
