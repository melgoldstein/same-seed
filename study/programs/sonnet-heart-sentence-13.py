"""Compare logistic regression and naive Bayes on data.csv (target: disease)."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 645627749  # drawn once from the operating system (os.urandom)

data = pd.read_csv("data.csv")  # default index: first row after the header is 0
X = data.drop(columns="disease")
y = data["disease"]
train_X, test_X, train_y, test_y = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# Number codes that stand for categories are one-hot encoded.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]


def build(model):
    # Missing values are filled from the training rows only.
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         categorical),
    ])
    return make_pipeline(prepare, model)


models = {
    "logistic_regression": build(LogisticRegression(max_iter=1000)),
    "naive_bayes": build(GaussianNB()),
}
correct = {name: m.fit(train_X, train_y).predict(test_X) == test_y.to_numpy()
           for name, m in models.items()}
accuracy = {name: float(c.mean()) for name, c in correct.items()}

lr, nb = correct["logistic_regression"].sum(), correct["naive_bayes"].sum()
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in test_X.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(accuracy, "better:", better)
print("correct:", int(lr), int(nb), "of", len(test_y))
a, b = correct["logistic_regression"], correct["naive_bayes"]
print("only LR right:", int((a & ~b).sum()), "only NB right:", int((b & ~a).sum()))
