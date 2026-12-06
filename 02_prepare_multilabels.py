"""Step 2 - Convert the raw LLM answers into multi-label annotations.

Reads the workbook produced by step 1 (raw answers in column A, no header; empty rows are
skipped) and writes, on the same row of column B, the list of propaganda labels for which the model answered YES,
e.g. "['1 appeal to commonality', '3 loaded language']". The workbook is modified in place.

The label '4 appeal to authority' is extracted as well, but it is ignored by the
evaluation scripts (03 and 04).
"""
import re
from pathlib import Path

import openpyxl
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PREDICTIONS_FILE = Path("outputs/NAME_PLACEHOLDER_Dipromats_En_Train_Answers.xlsx")  # output of step 1

# Fragment of the answer to look for -> label written to the output column
LABELS = {
    "Appeals to Commonality? = YES": "'1 appeal to commonality'",
    "Discredits the Opponent? = YES": "'2 discrediting the opponent'",
    "Contains Loaded Language? = YES": "'3 loaded language'",
    "Appeals to Authority? = YES": "'4 appeal to authority'",
}
ANSWER_COLUMN = 1  # A
LABELS_COLUMN = 2  # B


def extract_labels(answer):
    answer = re.sub(r"\s+", " ", answer).strip()  # collapse line breaks and repeated spaces
    return [label for pattern, label in LABELS.items() if pattern in answer]


def main():
    answers = pd.read_excel(PREDICTIONS_FILE, header=None)[ANSWER_COLUMN - 1]
    workbook = openpyxl.load_workbook(PREDICTIONS_FILE)
    sheet = workbook.active

    for i, answer in enumerate(tqdm(answers, total=len(answers))):
        if pd.isna(answer):  # empty row (step 1 leaves row 1 empty)
            continue
        labels = extract_labels(answer)
        sheet.cell(row=i + 1, column=LABELS_COLUMN, value="[" + ", ".join(labels) + "]")

    workbook.save(PREDICTIONS_FILE)


if __name__ == "__main__":
    main()
