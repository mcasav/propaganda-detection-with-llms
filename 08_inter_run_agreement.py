"""Step 8 - Inter-run consistency of the LLM classifications.

For each model, the same prompt was run N_RUNS times on the same tweets (steps 5/6).
This script extracts the YES/NO decision of every run for each of the four propaganda
labels and measures how consistently the runs agree with each other
(unanimity, pairwise agreement, Fleiss' kappa and Krippendorff's alpha).

Input
    One Excel file per model, named '*_Answers.xlsx', in --input-dir, with the columns
        id, prediction_1, ..., prediction_5
    (the legacy headers 'predicción_1', ... are also accepted). Each prediction cell
    must contain the four decisions in text, e.g.
        Appeals to Commonality? = YES
        Discredits the Opponent? = NO
        Contains Loaded Language? = YES
        Appeals to Authority? = NO
    Files of the three-label prompt ('*_Answers_no_class_4.xlsx') are not matched.

Output
    An Excel workbook with the sheets Agreement_Summary, Extracted_Decisions,
    Tweet_Label_Detail and Extraction_Issues.

Usage
    python 08_inter_run_agreement.py --input-dir ./data --output agreement_results.xlsx
"""
import argparse
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd

N_RUNS = 5
RUN_COLUMNS = [f"prediction_{i}" for i in range(1, N_RUNS + 1)]
LEGACY_RUN_COLUMNS = {f"predicción_{i}": f"prediction_{i}" for i in range(1, N_RUNS + 1)}

ISSUE_COLUMNS = ["Model", "Excel_row", "Tweet_ID", "Prediction_column",
                 "Label", "Issue", "Cell_excerpt"]

# The "Applies" alternative accommodates a known typo found in some model outputs.
LABEL_PATTERNS = {
    "Appeals to Commonality": r"(?:Appeals?|Applies?)\s+to\s+Commonality\s*\??|Appeal\s+to\s+Commonality",
    "Discredits the Opponent": r"Discredits?\s+the\s+Opponent\s*\??|Discrediting\s+the\s+Opponent",
    "Contains Loaded Language": r"Contains\s+Loaded\s+Language\s*\??|Loaded\s+Language",
    "Appeals to Authority": r"Appeals?\s+to\s+Authority\s*\??|Appeal\s+to\s+Authority",
}

# Optional Markdown bold markers, ':' / '=' / '-' separators and brackets between the
# label and the decision do not affect matching.
SEPARATOR_REGEX = (r"\s*(?:\*\*)?\s*(?:[:=]\s*)?(?:\*\*)?\s*(?:[-*]\s*)?(?:\*\*)?\s*"
                   r"(?:\[|\()?")
END_REGEX = r"(?:\]|\))?(?:\*\*)?"
DECISION_REGEXES = {
    label: re.compile(r"(?:" + regex + r")" + SEPARATOR_REGEX + r"(YES|NO)" + END_REGEX,
                      re.IGNORECASE)
    for label, regex in LABEL_PATTERNS.items()
}

CATEGORY_INDEX = {"YES": 0, "NO": 1}


# ---------------------------------------------------------------------------
# Decision extraction
# ---------------------------------------------------------------------------
def extract_decision(text, label):
    """Return (YES/NO, None) or (None, reason). Conflicting repeated decisions are ambiguous."""
    if pd.isna(text):
        return None, "empty_cell"

    decisions = {m.group(1).upper() for m in DECISION_REGEXES[label].finditer(str(text))}
    if len(decisions) == 1:
        return decisions.pop(), None
    if len(decisions) > 1:
        return None, "conflicting_repeated_decisions"
    return None, "label_or_decision_not_found"


def valid_ratings(row):
    return [value for value in row if value in CATEGORY_INDEX]


# ---------------------------------------------------------------------------
# Agreement metrics (each `matrix` is a list of rows, one row of N_RUNS decisions per tweet)
# ---------------------------------------------------------------------------
def fleiss_kappa(matrix):
    """Fleiss' kappa for two nominal categories, allowing incomplete rows."""
    counts, sizes = [], []
    for row in matrix:
        valid = valid_ratings(row)
        if len(valid) >= 2:
            counts.append([valid.count("YES"), valid.count("NO")])
            sizes.append(len(valid))
    if not counts:
        return np.nan

    counts = np.asarray(counts, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    p_item = (np.sum(counts ** 2, axis=1) - sizes) / (sizes * (sizes - 1))
    p_observed = np.mean(p_item)

    total_ratings = np.sum(counts)
    p_yes = np.sum(counts[:, 0]) / total_ratings
    p_no = np.sum(counts[:, 1]) / total_ratings
    p_expected = p_yes ** 2 + p_no ** 2

    if np.isclose(1 - p_expected, 0):
        return np.nan
    return float((p_observed - p_expected) / (1 - p_expected))


def krippendorff_alpha_nominal(matrix):
    """Krippendorff's alpha for nominal data, with missing ratings allowed."""
    coincidence = np.zeros((2, 2), dtype=float)

    for row in matrix:
        ratings = [CATEGORY_INDEX[v] for v in valid_ratings(row)]
        n = len(ratings)
        if n < 2:
            continue
        counts = np.bincount(ratings, minlength=2).astype(float)
        # Ordered pair coincidences, including the diagonal (same-category pairs)
        for c in range(2):
            for d in range(2):
                pairs = counts[c] * (counts[c] - 1) if c == d else counts[c] * counts[d]
                coincidence[c, d] += pairs / (n - 1)

    n_total = coincidence.sum()
    if n_total <= 1:
        return np.nan

    marginals = coincidence.sum(axis=0)
    observed_disagreement = (coincidence.sum() - np.trace(coincidence)) / n_total
    expected_disagreement = (n_total ** 2 - np.sum(marginals ** 2)) / (n_total * (n_total - 1))

    if np.isclose(expected_disagreement, 0):
        return np.nan
    return float(1 - observed_disagreement / expected_disagreement)


def agreement_stats(matrix):
    """Observed agreement and chance-corrected agreement for one set of decisions."""
    unanimous = []
    pair_scores = []
    n_valid_items = 0
    n_complete_items = 0

    for row in matrix:
        valid = valid_ratings(row)
        if len(valid) >= 2:
            n_valid_items += 1
            unanimous.append(len(set(valid)) == 1)
            pair_scores.extend(1.0 if a == b else 0.0
                               for a, b in itertools.combinations(valid, 2))
        if len(valid) == len(row):
            n_complete_items += 1

    return {
        "N_tweets": len(matrix),
        "N_tweets_with_2plus_valid_ratings": n_valid_items,
        "N_tweets_with_all_5_valid_ratings": n_complete_items,
        "Unanimous_tweets": int(sum(unanimous)),
        "Exact_unanimity_pct": 100 * np.mean(unanimous) if unanimous else np.nan,
        "Pairwise_agreement_pct": 100 * np.mean(pair_scores) if pair_scores else np.nan,
        "Fleiss_kappa": fleiss_kappa(matrix),
        "Krippendorff_alpha_nominal": krippendorff_alpha_nominal(matrix),
    }


# ---------------------------------------------------------------------------
# Per-model processing
# ---------------------------------------------------------------------------
def read_answers(path):
    df = pd.read_excel(path, sheet_name=0).rename(columns=LEGACY_RUN_COLUMNS)
    missing = [c for c in ["id"] + RUN_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns: {missing}")
    if df["id"].duplicated().any():
        duplicates = df.loc[df["id"].duplicated(), "id"].tolist()
        raise ValueError(f"{path.name}: duplicate tweet IDs: {duplicates[:10]}")
    return df


def extract_all_decisions(df, model):
    """Decision (YES/NO/None) of every run for every label, plus extraction issues."""
    detail = df[["id"]].copy()
    detail.insert(0, "Model", model)
    issues = []

    for label in LABEL_PATTERNS:
        for column in RUN_COLUMNS:
            decisions = []
            for row_index, cell in df[column].items():
                decision, error = extract_decision(cell, label)
                decisions.append(decision)
                if error:
                    issues.append({
                        "Model": model,
                        "Excel_row": row_index + 2,  # row 1 is the header
                        "Tweet_ID": df.at[row_index, "id"],
                        "Prediction_column": column,
                        "Label": label,
                        "Issue": error,
                        "Cell_excerpt": "" if pd.isna(cell) else str(cell)[:500],
                    })
            detail[f"{label}__{column}"] = decisions
    return detail, pd.DataFrame(issues, columns=ISSUE_COLUMNS)


def tweet_label_rows(detail, model, label):
    """One record per tweet for one label: the N_RUNS decisions and their majority."""
    judge_columns = [f"{label}__{c}" for c in RUN_COLUMNS]
    records = []
    for tweet_id, decisions in zip(detail["id"], detail[judge_columns].values.tolist()):
        valid = valid_ratings(decisions)
        record = {"Model": model, "Tweet_ID": tweet_id, "Label": label}
        record.update(zip(RUN_COLUMNS, decisions))
        record["N_valid_judges"] = len(valid)
        record["Unanimous"] = len(valid) == N_RUNS and len(set(valid)) == 1
        record["Majority_decision"] = max(("YES", "NO"), key=valid.count) if valid else None
        record["Majority_tie"] = len(valid) > 0 and valid.count("YES") == valid.count("NO")
        records.append(record)
    return records


def process_file(path):
    df = read_answers(path)
    model = path.stem.replace("_Answers", "")
    detail, issues = extract_all_decisions(df, model)

    summaries = []
    long_rows = []
    for label in LABEL_PATTERNS:
        judge_columns = [f"{label}__{c}" for c in RUN_COLUMNS]
        summaries.append({"Model": model, "Label": label,
                          **agreement_stats(detail[judge_columns].values.tolist())})
        long_rows.extend(tweet_label_rows(detail, model, label))

    # Overall summary: every (tweet, label) pair is one item rated by the N_RUNS runs
    all_decisions = []
    for label in LABEL_PATTERNS:
        all_decisions.extend(
            detail[[f"{label}__{c}" for c in RUN_COLUMNS]].values.tolist())
    summaries.append({"Model": model, "Label": "OVERALL (all 4 labels)",
                      **agreement_stats(all_decisions)})

    return pd.DataFrame(summaries), detail, pd.DataFrame(long_rows), issues


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare the runs of each LLM and calculate inter-run agreement.")
    parser.add_argument("--input-dir", default=".",
                        help="Directory with one *_Answers.xlsx file per model "
                             "(default: current directory).")
    parser.add_argument("--output", default="agreement_results.xlsx",
                        help="Output Excel workbook (default: agreement_results.xlsx).")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_path = Path(args.output)

    files = sorted(p for p in input_dir.glob("*_Answers.xlsx")
                   if p.resolve() != output_path.resolve())
    if not files:
        raise FileNotFoundError(f"No *_Answers.xlsx files found in {input_dir.resolve()}")

    summaries, details, long_tables, issue_tables = [], [], [], []
    for path in files:
        print(f"Processing: {path.name}")
        summary, detail, long_table, issues = process_file(path)
        summaries.append(summary)
        details.append(detail)
        long_tables.append(long_table)
        issue_tables.append(issues)

    summary_df = pd.concat(summaries, ignore_index=True)
    detail_df = pd.concat(details, ignore_index=True)
    long_df = pd.concat(long_tables, ignore_index=True)
    issues_df = pd.concat(issue_tables, ignore_index=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Agreement_Summary", index=False)
        detail_df.to_excel(writer, sheet_name="Extracted_Decisions", index=False)
        long_df.to_excel(writer, sheet_name="Tweet_Label_Detail", index=False)
        issues_df.to_excel(writer, sheet_name="Extraction_Issues", index=False)

    print("\nAgreement summary:")
    print(summary_df.to_string(index=False))
    print(f"\nSaved results to: {output_path.resolve()}")
    if issues_df.empty:
        print("All decisions were extracted without reported issues.")
    else:
        print(f"WARNING: {len(issues_df)} extraction issue(s). "
              "Review the Extraction_Issues sheet before interpreting agreement.")


if __name__ == "__main__":
    main()
