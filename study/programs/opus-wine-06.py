"""Compare logistic regression and naive Bayes on a random held-out quarter of data.csv."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
HERE = Path(__file__).resolve().parent


def compare(X, y, seed):
    """Return test rows and the number of correct test predictions per model."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    models = {
        # The scaler is fitted on the training rows only.
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "naive_bayes": GaussianNB(),
    }
    correct = {
        name: int((m.fit(X[train], y[train]).predict(X[test]) == y[test]).sum())
        for name, m in models.items()
    }
    return test, correct


def main():
    df = pd.read_csv(HERE / "data.csv")
    X = df.drop(columns="grower").to_numpy(float)
    y = df["grower"].to_numpy(str)
    test, correct = compare(X, y, SEED)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes",
        "test_rows": sorted(int(i) for i in test),
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(correct, "of", len(test), result["better"])


if __name__ == "__main__":
    main()
