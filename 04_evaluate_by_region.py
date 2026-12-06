"""Step 4 - Evaluate the predictions of one LLM on the tweets of a single region.

Same evaluation as 03_evaluate_overall.py, restricted to the tweets whose 'country' column
equals REGION, plus recall (true positive rate) and false positive rate for Task 1.
"""
import warnings
from pathlib import Path

import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (classification_report, confusion_matrix, hamming_loss,
                             multilabel_confusion_matrix, recall_score)

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_FILE = Path("data/dipromats2024_en_train_llm_preds.xlsx")
GOLD_COLUMN = "label_task2"
REGION = "European Union"  # USA | China | Russia | European Union
# One of: task2_mistral_preds | task2_gptoss_preds | task2_qwen3_preds
#         | task2_deepseek_preds | task2_gemini_preds
PREDICTIONS_COLUMN = "task2_deepseek_preds" # Change according to name of LLM to be evaluated

CATEGORIES = ["1 appeal to commonality", "2 discrediting the opponent", "3 loaded language"]
CLASS_NAMES = CATEGORIES + ["0 No propaganda"]


def to_indicator_vector(label):
    """Label string -> [0/1, 0/1, 0/1], one entry per category in CATEGORIES."""
    return [int(category in str(label)) for category in CATEGORIES]


def add_no_propaganda_class(vectors):
    """Append a 'no propaganda' indicator (1 when no category is present)."""
    return [vector + [int(sum(vector) == 0)] for vector in vectors]


def main():
    test = pd.read_excel(DATASET_FILE)
    print(test.shape)
    region_data = test[test["country"] == REGION].reset_index(drop=True)

    # Only the first n rows (those that have a prediction) are evaluated
    all_predictions = region_data[PREDICTIONS_COLUMN]
    n_evaluated = all_predictions[all_predictions.str.strip() != ""].count()
    print(f"Number of tweets analyzed: {n_evaluated}")
    evaluated = region_data.iloc[:n_evaluated]
    gold = evaluated[GOLD_COLUMN]
    preds = evaluated[PREDICTIONS_COLUMN]

    # ---- Exact match of the full label set ----------------------------------
    is_exact = gold.astype(str) == preds.astype(str)
    has_propaganda = gold.astype(str) != "[]"
    n_exact = int(is_exact.sum())
    n_propaganda = int(has_propaganda.sum())
    n_propaganda_exact = int((is_exact & has_propaganda).sum())

    print(f"Perfect matches: {n_exact}/{n_evaluated}")
    print(f"Perfect match rate: {n_exact / n_evaluated * 100:.2f}%")
    print(f"Tweets with propaganda analyzed: {n_propaganda}")
    print(f"Perfect matches among propaganda tweets: {n_propaganda_exact}/{n_propaganda}")

    # ---- Binary indicator representation ------------------------------------
    y_true = [to_indicator_vector(label) for label in gold]
    y_pred = [to_indicator_vector(label) for label in preds]
    task1_true = [int(any(vector)) for vector in y_true]
    task1_pred = [int(any(vector)) for vector in y_pred]

    print("Hamming loss: " + str(hamming_loss(y_true, y_pred)))
    print("\n")

    # ---- Task 1: propaganda vs. no propaganda --------------------------------
    print(f"CLASSIFICATION RESULTS (Task 1) ({REGION}):")
    print(classification_report(task1_true, task1_pred, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(task1_true, task1_pred))
    print("\n")

    tn, fp, fn, tp = confusion_matrix(task1_true, task1_pred, labels=[0, 1]).ravel()
    print("Recall (True Positive Rate): " + str(round(recall_score(task1_true, task1_pred), 4)))
    print("False Positive Rate: " + str(round(fp / (fp + tn), 4)))
    print("\n")

    # ---- Task 2: propaganda categories (plus an explicit 'no propaganda' class)
    print(f"CLASSIFICATION RESULTS (Task 2) ({REGION}):")
    y_true_with_no = add_no_propaganda_class(y_true)
    y_pred_with_no = add_no_propaganda_class(y_pred)
    print(classification_report(y_true_with_no, y_pred_with_no, digits=4,
                                target_names=CLASS_NAMES))
    print(f"Confusion matrices ({REGION}):")
    print(multilabel_confusion_matrix(y_true_with_no, y_pred_with_no))


if __name__ == "__main__":
    main()
