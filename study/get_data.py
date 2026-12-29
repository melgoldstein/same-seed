"""Download the six tables of the study from the UCI repository and give their columns readable names.

Which six: the front list of https://archive.ics.uci.edu/datasets, sorted by views, as it was on 29 December 2026.
Of its first 25 entries we take every table for classification with at most 1,000 rows. All are CC BY 4.0.
What we change: names for the columns, the answer in the last column, an empty cell for "?", words for the classes. Two
answers become yes or no: heart disease 1 to 4 is "yes", a final grade of 10 or more is "passed". The patient numbers of
the breast table are left out.
"""

import csv
import io
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/"
HERE = Path(__file__).parent


def names(text: str) -> list[str]:
    return text.split()


WDBC = names("radius texture perimeter area smoothness compactness concavity concave_points symmetry fractal_dimension")
TABLES = {
    "heart": {
        "zip": "45/heart+disease.zip",
        "file": "processed.cleveland.data",
        "columns": names(
            "age sex chest_pain resting_bp cholesterol fasting_sugar resting_ecg max_heart_rate exercise_angina "
            "st_depression slope vessels thal"
        ),
        "target": "disease",
        "classes": lambda value: "no" if value == "0" else "yes",
    },
    "iris": {
        "zip": "53/iris.zip",
        "file": "iris.data",
        "columns": names("sepal_length sepal_width petal_length petal_width"),
        "target": "species",
        "classes": lambda value: value.removeprefix("Iris-"),
    },
    "student": {
        "zip": "320/student+performance.zip",
        "file": "student-por.csv",
        "delimiter": ";",
        "columns": None,  # the file has its own header, the last column is the final grade from 0 to 20
        "target": "passed",
        "classes": lambda value: "yes" if int(value) >= 10 else "no",
    },
    "breast": {
        "zip": "17/breast+cancer+wisconsin+diagnostic.zip",
        "file": "wdbc.data",
        "first": 1,  # the class is the second column, after the patient number
        "columns": [f"{kind}_{name}" for kind in ("mean", "error", "worst") for name in WDBC],
        "target": "diagnosis",
        "classes": {"M": "malignant", "B": "benign"}.get,
    },
    "wine": {
        "zip": "109/wine.zip",
        "file": "wine.data",
        "first": 0,
        "columns": names(
            "alcohol malic_acid ash ash_alkalinity magnesium phenols flavanoids other_phenols proanthocyanins colour "
            "hue od280_od315 proline"
        ),
        "target": "grower",
        "classes": lambda value: f"grower_{value}",
    },
    "credit": {
        "zip": "144/statlog+german+credit+data.zip",
        "file": "german.data",
        "delimiter": " ",
        "columns": names(
            "account months history purpose amount savings employed_since rate_percent status_sex other_debtors "
            "resident_since property age other_plans housing credits job dependents telephone foreign_worker"
        ),
        "target": "risk",
        "classes": {"1": "good", "2": "bad"}.get,
    },
}


def read(packed: bytes, wanted: str) -> str:
    """The text of one file. Some of the archives hold a second archive."""
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:
        for name in archive.namelist():
            if name.split("/")[-1] == wanted:
                return archive.read(name).decode("utf-8")
            if name.endswith(".zip"):
                try:
                    return read(archive.read(name), wanted)
                except KeyError:
                    pass
    raise KeyError(wanted)


def make_table(name: str, packed: bytes) -> tuple[list[str], list[list[str]]]:
    table = TABLES[name]
    rows = [r for r in csv.reader(io.StringIO(read(packed, table["file"])), delimiter=table.get("delimiter", ",")) if r]
    header = table["columns"]
    if header is None:
        header, rows = rows[0][:-1], rows[1:]
    if "first" in table:  # move the class to the end
        place = table["first"]
        rows = [[*row[place + 1 :], row[place]] for row in rows]
    rows = [["" if cell == "?" else cell for cell in row[:-1]] + [table["classes"](row[-1])] for row in rows]
    return [*header, table["target"]], rows


def download(path: str) -> bytes:
    with urllib.request.urlopen(URL + path, timeout=60) as answer:
        return answer.read()


def save(name: str, header: list[str], rows: list[list[str]]) -> None:
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    with open(folder / f"{name}.csv", "w", newline="", encoding="utf-8") as file:
        csv.writer(file, lineterminator="\n").writerows([header, *rows])


def main() -> None:
    for name in sys.argv[1:] or TABLES:
        header, rows = make_table(name, download(TABLES[name]["zip"]))
        save(name, header, rows)
        counts = Counter(row[-1] for row in rows)
        print(f"{name}: {len(rows)} rows, {len(header)} columns, {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
