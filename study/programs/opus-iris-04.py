"""Compare logistic regression and Gaussian naive Bayes on one random hold-out split."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42  # fixed in advance so that the split is reproducible
HERE = Path(__file__).resolve().parent


def evaluate(X, y, seed):
    """Return the correct test predictions of each model, and the test rows."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "naive_bayes": GaussianNB(),
    }
    correct = {
        name: int((m.fit(X[train], y[train]).predict(X[test]) == y[test]).sum())
        for name, m in models.items()
    }
    return correct, sorted(test.tolist())


def main():
    data = pd.read_csv(HERE / "data.csv")
    X = data.drop(columns="species").to_numpy()
    y = data["species"].to_numpy(dtype=object)
    correct, test_rows = evaluate(X, y, SEED)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    result = {
        "logistic_regression": lr / len(test_rows),
        "naive_bayes": nb / len(test_rows),
        "better": "equal" if lr == nb else max(correct, key=correct.get),
        "test_rows": test_rows,
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
