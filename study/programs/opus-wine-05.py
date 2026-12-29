"""Compare logistic regression and naive Bayes at predicting a wine's grower."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42  # fixed before looking at any result
HERE = Path(__file__).resolve().parent


def count_correct(X, y, train, test):
    """Fit both models on the training rows; return correct test predictions."""
    models = {
        # The scaler is fitted on the training rows only.
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000)
        ),
        "naive_bayes": GaussianNB(),
    }
    return {
        name: int((m.fit(X[train], y[train]).predict(X[test]) == y[test]).sum())
        for name, m in models.items()
    }


def main():
    data = pd.read_csv(HERE / "data.csv")
    X = data.drop(columns="grower").to_numpy(dtype=float)
    y = data["grower"].to_numpy(dtype=object)
    train, test = train_test_split(
        np.arange(len(data)), test_size=0.25, random_state=SEED
    )
    correct = count_correct(X, y, train, test)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    better = "equal" if lr == nb else max(correct, key=correct.get)
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(correct, "of", len(test), "->", better)


if __name__ == "__main__":
    main()
