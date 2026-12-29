"""Compare logistic regression and Gaussian naive Bayes on one random 25% hold-out."""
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


def evaluate(X, y, seed):
    """Return (number correct per model, test row numbers) for one random split."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    models = {
        # The scaler is inside the pipeline, so it is fitted on training rows only.
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "naive_bayes": GaussianNB(),
    }
    correct = {name: int((m.fit(X[train], y[train]).predict(X[test]) == y[test]).sum())
               for name, m in models.items()}
    return correct, test


def load(folder):
    df = pd.read_csv(folder / "data.csv")
    return df.drop(columns="diagnosis").to_numpy(), df["diagnosis"].to_numpy(dtype=object)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    correct, test = evaluate(*load(folder), SEED)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": "equal" if lr == nb else max(correct, key=correct.get),
        "test_rows": sorted(int(i) for i in test),
    }
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    print(correct, "of", len(test), "->", result["better"])
