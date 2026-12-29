"""Compare logistic regression and naive Bayes on one random held-out quarter of data.csv."""
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
HERE = Path(__file__).resolve().parent


def compare(X, y, seed):
    """Return the number of correct test predictions per model, and the test rows."""
    train, test = train_test_split(range(len(X)), test_size=0.25, random_state=seed)
    models = {
        # The scaler is fitted on the training rows only.
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000)
        ),
        "naive_bayes": GaussianNB(),
    }
    correct = {}
    for name, model in models.items():
        model.fit(X.iloc[train], y.iloc[train])
        correct[name] = int((model.predict(X.iloc[test]) == y.iloc[test]).sum())
    return correct, sorted(test)


def main():
    data = pd.read_csv(HERE / "data.csv")
    X, y = data.drop(columns="grower"), data["grower"]
    correct, test = compare(X, y, SEED)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": "equal" if lr == nb
        else "logistic_regression" if lr > nb else "naive_bayes",
        "test_rows": test,
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(correct, "of", len(test), "->", result["better"])


if __name__ == "__main__":
    main()
