"""Compare logistic regression and Gaussian naive Bayes on one random hold-out split."""
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0  # fixed in advance, only for reproducibility
HERE = Path(__file__).resolve().parent


def correct_counts(X, y, seed):
    """Return the number of correct test predictions per model and the test rows."""
    train, test = train_test_split(range(len(X)), test_size=0.25, random_state=seed)
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "naive_bayes": GaussianNB(),
    }
    correct = {
        name: int((m.fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
                   == y.iloc[test]).sum())
        for name, m in models.items()
    }
    return correct, sorted(test)


def main():
    data = pd.read_csv(HERE / "data.csv")
    X, y = data.drop(columns="species"), data["species"]
    correct, test = correct_counts(X, y, SEED)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    better = ("equal" if lr == nb
              else "logistic_regression" if lr > nb else "naive_bayes")
    result = {name: c / len(test) for name, c in correct.items()}
    result.update(better=better, test_rows=test)
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(correct, len(test), better)


if __name__ == "__main__":
    main()
