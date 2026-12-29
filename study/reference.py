"""Which model is really better on each table? One plain program, the average over 1,000 random splits.

python reference.py            all six tables, writes reference.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tasks import TABLES

HERE = Path(__file__).parent
SPLITS = 1000


def model(classifier):
    """Numbers: fill the gaps with the median, then scale. Words: fill the gaps with the most common, then one-hot."""
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    words = make_pipeline(
        SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    )
    columns = make_column_transformer(
        (numbers, make_column_selector(dtype_include="number")), (words, make_column_selector(dtype_exclude="number"))
    )
    return make_pipeline(columns, classifier)


def differences(name: str, splits: int = SPLITS) -> np.ndarray:
    """Accuracy of naive Bayes minus accuracy of logistic regression, one number for each split."""
    data = pd.read_csv(HERE / "data" / f"{name}.csv")
    x, y = data.iloc[:, :-1], data.iloc[:, -1]
    seeds = np.random.SeedSequence([2026, 12, 29, *name.encode()]).generate_state(splits)
    out = []
    for seed in seeds:
        train_x, test_x, train_y, test_y = train_test_split(x, y, test_size=0.25, random_state=int(seed))
        right = [
            np.mean(model(classifier).fit(train_x, train_y).predict(test_x) == test_y)
            for classifier in (GaussianNB(), LogisticRegression(max_iter=5000))
        ]
        out.append(right[0] - right[1])
    return np.array(out)


def main() -> None:
    path = HERE / "reference.json"
    found = json.loads(path.read_text()) if path.exists() else {}
    for name in sys.argv[1:] or TABLES:
        d = differences(name)
        found[name] = {
            "naive_bayes_minus_logistic_regression": round(float(d.mean()), 5),
            "standard_error": round(float(d.std(ddof=1) / len(d) ** 0.5), 5),
            "naive_bayes_better": float(np.mean(d > 1e-9)),
            "equal": float(np.mean(abs(d) <= 1e-9)),
            "splits": len(d),
        }
        print(name, found[name], flush=True)
        path.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
