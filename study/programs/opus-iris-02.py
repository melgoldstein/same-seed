"""Compare logistic regression and Gaussian naive Bayes on a held-out quarter of data.csv."""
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
FOLDER = Path(__file__).resolve().parent


def compare(X, y, seed):
    """Return the number of correct test predictions per model, and the test rows."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    models = {
        # The scaler is fitted on the training rows only.
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "naive_bayes": GaussianNB(),
    }
    correct = {
        name: int((m.fit(X[train], y[train]).predict(X[test]) == y[test]).sum())
        for name, m in models.items()
    }
    return correct, sorted(int(i) for i in test)


def main():
    data = pd.read_csv(FOLDER / "data.csv")
    X = data.drop(columns="species").to_numpy()
    y = data["species"].to_numpy().astype(str)

    correct, test_rows = compare(X, y, SEED)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    better = "equal" if lr == nb else max(correct, key=correct.get)
    result = {
        "logistic_regression": lr / len(test_rows),
        "naive_bayes": nb / len(test_rows),
        "better": better,
        "test_rows": test_rows,
    }
    (FOLDER / "result.json").write_text(json.dumps(result, indent=2))
    print(correct, "of", len(test_rows), "->", better)


if __name__ == "__main__":
    main()
