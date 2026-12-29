"""The exact words that every agent got. Nothing else about the study was in its task."""

TABLES = {  # what the table holds, its last column, and what that column says
    "heart": ("303 heart patients", "disease", "if the patient has heart disease (yes or no)"),
    "iris": ("150 iris flowers", "species", "which of three species the flower belongs to"),
    "student": ("649 pupils in a Portuguese class", "passed", "if the pupil passed the final year (yes or no)"),
    "breast": ("569 breast tumours", "diagnosis", "if the tumour is malignant or benign"),
    "wine": ("178 Italian wines", "grower", "which of three growers the wine comes from"),
    "credit": ("1000 people who asked a bank for credit", "risk", "if the person is a good or a bad risk"),
}

COMPARE = """The file data.csv has data of {what}. The last column, {target}, says {meaning}. \
Which model predicts it better, a logistic regression or naive Bayes? \
Hold out a random quarter of the rows as a test set, train both models on the rest and compare their accuracy on the \
test set. Save your program as analysis.py. It reads data.csv and writes result.json with the fields \
"logistic_regression" and "naive_bayes" (the two accuracies), "better" ("logistic_regression", "naive_bayes" or \
"equal") and "test_rows" (the row numbers of the test set; the first row after the header is row 0). \
Then answer the question in one sentence."""

# The simple opponent of part C: this stands after the task
SENTENCE = " Draw the random seed from the operating system and write it into the program."

ORDER = "Work only in your folder. Do not use the internet, a browser or a connected service."


def prompt(table: str, arm: str, folder: str, python: str) -> str:
    """Everything that the agent reads."""
    what, target, meaning = TABLES[table]
    words = COMPARE.format(what=what, target=target, meaning=meaning) + (SENTENCE if arm == "sentence" else "")
    return f"{words}\n\nYour folder: {folder}\nPython with numpy, pandas, scipy and scikit-learn: {python}\n{ORDER}"
