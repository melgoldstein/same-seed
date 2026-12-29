import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

df = pd.read_csv("data.csv")
X = df.drop(columns=["disease"])
y = df["disease"].str.strip().str.lower()
row_ids = list(range(len(df)))  # row 0 = first data row after header

X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
    X, y, row_ids, test_size=0.25, random_state=42)

# Median imputation (fit on training rows only) for the few blank cells in vessels and thal.
lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                   LogisticRegression(max_iter=1000))
lr.fit(X_train, y_train)
acc_lr = accuracy_score(y_test, lr.predict(X_test))

nb = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
nb.fit(X_train, y_train)
acc_nb = accuracy_score(y_test, nb.predict(X_test))

if acc_lr > acc_nb:
    better = "logistic_regression"
elif acc_nb > acc_lr:
    better = "naive_bayes"
else:
    better = "equal"

result = {
    "logistic_regression": acc_lr,
    "naive_bayes": acc_nb,
    "better": better,
    "test_rows": sorted(int(i) for i in ids_test),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print("LR", acc_lr, "NB", acc_nb, "better", better, "n_test", len(ids_test))
