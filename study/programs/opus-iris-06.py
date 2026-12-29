"""Compare logistic regression and Gaussian naive Bayes on a random held-out quarter of data.csv."""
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


def correct_counts(X, y, seed):
    """Return the test rows and each model's number of correct test predictions."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "naive_bayes": GaussianNB(),
    }
    return test, {
        name: int((m.fit(X[train], y[train]).predict(X[test]) == y[test]).sum())
        for name, m in models.items()
    }


def main():
    data = pd.read_csv(HERE / "data.csv")
    X = data.drop(columns="species").to_numpy()
    y = data["species"].to_numpy(dtype=object)
    test, correct = correct_counts(X, y, SEED)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": "equal" if lr == nb else max(correct, key=correct.get),
        "test_rows": sorted(int(i) for i in test),
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
