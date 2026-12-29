"""Compare logistic regression and Gaussian naive Bayes on a random held-out quarter."""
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


def count_correct(X, y, seed):
    """Return the test rows and each model's number of correct test predictions."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    models = {
        # The scaler is fitted on the training rows only.
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "naive_bayes": GaussianNB(),
    }
    correct = {name: int((m.fit(X[train], y[train]).predict(X[test]) == y[test]).sum())
               for name, m in models.items()}
    return test, correct


def main():
    data = pd.read_csv(HERE / "data.csv")
    X = data.drop(columns="diagnosis").to_numpy()
    y = data["diagnosis"].to_numpy()

    test, correct = count_correct(X, y, SEED)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes",
        "test_rows": sorted(int(i) for i in test),
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(f"test rows {len(test)}, correct: {correct}, better: {result['better']}")


if __name__ == "__main__":
    main()
