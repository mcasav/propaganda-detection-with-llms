"""Step 9 - Effect of including the fourth category (Appeal to Authority) in the prompt.

For each model and for the three labels shared by both prompts, compares the four-label
prompt with the three-label prompt (files '*_no_class_4'), using the 5 runs of each
condition WITHOUT pairing runs across conditions.

The unit of analysis is the TWEET (the same 100 tweets in both conditions). No bootstrap
is needed: all intervals are analytical (Student's t on per-tweet differences).

Analyses
    1. YES prevalence: per-tweet difference (3 labels - 4 labels), averaged over tweets,
       with 95% CI and an equivalence test (TOST).
    2. Agreement within vs. between conditions (noise baseline):
         - within:  pairwise agreement between runs of the SAME condition
                    (10 pairs with 4 labels, 10 pairs with 3 labels)
         - between: pairwise agreement between conditions (25 cross pairs)
       Delta = between - mean(within). If changing the prompt adds no variability beyond
       the run-to-run noise, Delta is ~0. Reports the 95% CI and a non-inferiority test
       (H0: Delta <= -margin).
    3. Krippendorff's alpha: each condition separately vs. the 10 runs together.
    4. Majority vote per condition: % of tweets with the same decision and Cohen's kappa.

Input files (per model) in --input-dir, with columns id, prediction_1, ..., prediction_5
(the legacy headers 'predicción_1', ... are also accepted):
    MRev_<model>_..._Answers.xlsx                 -> four-label prompt
    MRev_<model>_..._Answers_no_class_4.xlsx      -> three-label prompt

Usage
    python 09_prompt_equivalence_analysis.py --input-dir ./data --output prompt_equivalence.xlsx
    python 09_prompt_equivalence_analysis.py --input-dir ./data --margin 5
"""
import argparse
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

N_RUNS = 5
RUN_COLUMNS = [f"prediction_{i}" for i in range(1, N_RUNS + 1)]
LEGACY_RUN_COLUMNS = {f"predicción_{i}": f"prediction_{i}" for i in range(1, N_RUNS + 1)}

FOUR_LABEL, THREE_LABEL = "4-label", "3-label"  # prompt conditions

ISSUE_COLUMNS = ["Model", "Condition", "File", "Excel_row", "Tweet_ID",
                 "Run", "Label", "Issue", "Cell_excerpt"]

# The three labels present in both prompts. The "Applies" alternative accommodates a
# known typo found in some model outputs.
LABELS = {
    "Appeal to Commonality": [
        r"(?:Appeals?|Applies?)\s+to\s+Commonality\s*\??",
        r"Appeal\s+to\s+Commonality",
    ],
    "Discrediting the Opponent": [
        r"Discredits?\s+the\s+Opponent\s*\??",
        r"Discrediting\s+the\s+Opponent",
    ],
    "Loaded Language": [
        r"Contains\s+Loaded\s+Language\s*\??",
        r"Loaded\s+Language",
    ],
}

# Optional Markdown bold markers, ':' / '=' / '-' separators and brackets between the
# label and the decision do not affect matching.
SEPARATOR_REGEX = (r"\s*(?:\*\*)?\s*(?:[:=]\s*)?(?:\*\*)?\s*(?:[-*]\s*)?(?:\*\*)?\s*"
                   r"(?:\[|\()?")
END_REGEX = r"(?:\]|\))?(?:\*\*)?"

# Per label: strict pattern and a looser fallback (up to 15 non-alphanumeric characters
# between the label and the decision).
DECISION_REGEXES = {}
for _label, _patterns in LABELS.items():
    _label_regex = "|".join(f"(?:{p})" for p in _patterns)
    DECISION_REGEXES[_label] = (
        re.compile(r"(?:" + _label_regex + r")" + SEPARATOR_REGEX + r"(YES|NO)\b" + END_REGEX,
                   re.IGNORECASE),
        re.compile(r"(?:" + _label_regex + r")[^A-Za-z0-9]{0,15}(YES|NO)\b", re.IGNORECASE),
    )


# ---------------------------------------------------------------------------
# Loading and decision extraction
# ---------------------------------------------------------------------------
def extract_label(text, label):
    """Return (1 for YES / 0 for NO / None, reason for the failure if any)."""
    if pd.isna(text):
        return None, "empty_cell"

    text = str(text)
    strict, fallback = DECISION_REGEXES[label]
    matches = [m.group(1).upper() for m in strict.finditer(text)]
    if not matches:
        matches = [m.group(1).upper() for m in fallback.finditer(text)]

    decisions = set(matches)
    if len(decisions) == 1:
        return (1 if decisions.pop() == "YES" else 0), None
    if len(decisions) > 1:
        return None, "conflicting_repeated_decisions"
    return None, "label_or_decision_not_found"


def model_name(path):
    name = path.stem
    name = name.replace("_Answers_no_class_4", "").replace("_Answers", "")
    name = re.sub(r"\(\d+\)$", "", name).strip()
    if name.startswith("MRev_"):
        name = name[len("MRev_"):]
    return name


def read_condition(path, condition):
    """Read one Excel file -> (model, ids, {label: n_tweets x N_RUNS matrix}, issues)."""
    df = pd.read_excel(path, sheet_name=0).rename(columns=LEGACY_RUN_COLUMNS)
    missing = [c for c in ["id"] + RUN_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    if df["id"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate tweet IDs")

    model = model_name(path)
    matrices, issues = {}, []
    for label in LABELS:
        matrix = np.full((len(df), len(RUN_COLUMNS)), np.nan)
        for j, run in enumerate(RUN_COLUMNS):
            for i, cell in enumerate(df[run].tolist()):
                value, issue = extract_label(cell, label)
                if value is not None:
                    matrix[i, j] = value
                if issue:
                    issues.append({
                        "Model": model, "Condition": condition,
                        "File": path.name, "Excel_row": i + 2,  # row 1 is the header
                        "Tweet_ID": df.at[i, "id"], "Run": run,
                        "Label": label, "Issue": issue,
                        "Cell_excerpt": "" if pd.isna(cell) else str(cell)[:400],
                    })
        matrices[label] = matrix
    return model, df["id"].tolist(), matrices, pd.DataFrame(issues, columns=ISSUE_COLUMNS)


def load_all_conditions(folder):
    """Read every file in `folder` -> ({model: {condition: (ids, matrices)}}, issues)."""
    files = sorted(folder.glob("*_Answers*.xlsx"))
    three_label_files = [p for p in files if "_no_class_4" in p.stem]
    four_label_files = [p for p in files if "_no_class_4" not in p.stem]
    if not four_label_files or not three_label_files:
        raise SystemExit(f"No file pairs found in {folder.resolve()}")

    data = {}
    issue_frames = []
    for condition, paths in ((FOUR_LABEL, four_label_files), (THREE_LABEL, three_label_files)):
        for path in paths:
            model, ids, matrices, issues = read_condition(path, condition)
            if model in data and condition in data[model]:
                raise SystemExit(f"Duplicate file for {model} ({condition}): {path.name}")
            data.setdefault(model, {})[condition] = (ids, matrices)
            issue_frames.append(issues)

    incomplete = [m for m, v in data.items() if set(v) != {FOUR_LABEL, THREE_LABEL}]
    if incomplete:
        raise SystemExit(f"Models without a complete pair of files: {incomplete}")
    return data, pd.concat(issue_frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Per-tweet metrics (matrices have one row per tweet and one column per run)
# ---------------------------------------------------------------------------
def prevalence(matrix):
    """Proportion of YES among the valid runs of each tweet."""
    n_valid = (~np.isnan(matrix)).sum(axis=1)
    n_yes = np.nansum(matrix, axis=1)
    return np.where(n_valid > 0, n_yes / np.maximum(n_valid, 1), np.nan)


def pair_agreement(x, other=None):
    """Pairwise agreement, per tweet.

    other is None -> all distinct pairs of runs within x (i < j).
    other given   -> all cross pairs x[:, i] vs other[:, j].
    """
    if other is None:
        pairs = [(x[:, i], x[:, j])
                 for i, j in itertools.combinations(range(x.shape[1]), 2)]
    else:
        pairs = [(x[:, i], other[:, j])
                 for i, j in itertools.product(range(x.shape[1]), range(other.shape[1]))]

    agree = np.zeros(x.shape[0])
    count = np.zeros(x.shape[0])
    for a, b in pairs:
        both_valid = ~np.isnan(a) & ~np.isnan(b)
        agree += np.where(both_valid, a == b, 0)
        count += both_valid
    return np.where(count > 0, agree / np.maximum(count, 1), np.nan)


def majority(matrix):
    """Majority decision per tweet (NaN on a tie or when there is no valid run)."""
    n_valid = (~np.isnan(matrix)).sum(axis=1)
    n_yes = np.nansum(matrix, axis=1)
    out = np.full(matrix.shape[0], np.nan)
    out[n_yes * 2 > n_valid] = 1
    out[n_yes * 2 < n_valid] = 0
    return out


def cohen_kappa(a, b):
    both_valid = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[both_valid], b[both_valid]
    if len(a) == 0:
        return np.nan
    p_observed = np.mean(a == b)
    p_expected = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    if np.isclose(1 - p_expected, 0):
        return np.nan
    return float((p_observed - p_expected) / (1 - p_expected))


def krippendorff_alpha(matrix):
    """Krippendorff's alpha for binary nominal data (missing ratings allowed)."""
    coincidence = np.zeros((2, 2))
    for row in matrix:
        ratings = row[~np.isnan(row)]
        n = len(ratings)
        if n < 2:
            continue
        n_yes = ratings.sum()
        n_no = n - n_yes
        coincidence[1, 1] += n_yes * (n_yes - 1) / (n - 1)
        coincidence[0, 0] += n_no * (n_no - 1) / (n - 1)
        coincidence[0, 1] += n_no * n_yes / (n - 1)
        coincidence[1, 0] += n_no * n_yes / (n - 1)

    total = coincidence.sum()
    if total <= 1:
        return np.nan
    marginals = coincidence.sum(axis=0)
    observed_disagreement = (total - np.trace(coincidence)) / total
    expected_disagreement = (total ** 2 - np.sum(marginals ** 2)) / (total * (total - 1))
    if np.isclose(expected_disagreement, 0):
        return np.nan
    return float(1 - observed_disagreement / expected_disagreement)


# ---------------------------------------------------------------------------
# Statistics on per-tweet differences (analytical, no resampling)
# ---------------------------------------------------------------------------
def paired_summary(diffs, margin, alpha, mode):
    """Summarize a vector of per-tweet differences (in percentage points).

    mode = "equivalence":    two one-sided tests (TOST) with margin +/- `margin`.
    mode = "noninferiority": H0: mean <= -margin (only a decrease matters).
    """
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    n = len(diffs)
    out = {"Mean": np.nan, "CI95_low": np.nan, "CI95_high": np.nan,
           "p": np.nan, "Conclusion": np.nan}
    if n < 2:
        return out

    mean = diffs.mean()
    se = diffs.std(ddof=1) / np.sqrt(n)
    df = n - 1
    out["Mean"] = mean

    if np.isclose(se, 0):  # all differences identical
        out["CI95_low"] = out["CI95_high"] = mean
        ok = abs(mean) < margin if mode == "equivalence" else mean > -margin
        out["p"] = 0.0 if ok else 1.0
    else:
        t_crit = stats.t.ppf(1 - alpha / 2, df)
        out["CI95_low"], out["CI95_high"] = mean - t_crit * se, mean + t_crit * se
        if mode == "equivalence":
            p_lower = 1 - stats.t.cdf((mean + margin) / se, df)  # H0: mu <= -margin
            p_upper = stats.t.cdf((mean - margin) / se, df)      # H0: mu >= +margin
            out["p"] = max(p_lower, p_upper)
        else:
            out["p"] = 1 - stats.t.cdf((mean + margin) / se, df)

    out["Conclusion"] = bool(out["p"] < alpha)
    return out


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def group_metrics(items, margin, alpha):
    """Metrics for a group of (matrix_4label, matrix_3label) pairs.

    `items` holds one pair per label (or per model x label). Per-tweet metrics are
    averaged over the items of the group, so the tweet stays the unit of analysis
    (N is not inflated).
    """
    per_tweet = {k: [] for k in ("prev4", "prev3", "within4", "within3", "between")}
    for m4, m3 in items:
        per_tweet["prev4"].append(prevalence(m4))
        per_tweet["prev3"].append(prevalence(m3))
        per_tweet["within4"].append(pair_agreement(m4))
        per_tweet["within3"].append(pair_agreement(m3))
        per_tweet["between"].append(pair_agreement(m4, m3))
    by_tweet = {k: np.nanmean(np.vstack(v), axis=0) for k, v in per_tweet.items()}

    prevalence_diff = 100 * (by_tweet["prev3"] - by_tweet["prev4"])
    within = np.nanmean(np.vstack([by_tweet["within4"], by_tweet["within3"]]), axis=0)
    agreement_delta = 100 * (by_tweet["between"] - within)

    prev_test = paired_summary(prevalence_diff, margin, alpha, "equivalence")
    agree_test = paired_summary(agreement_delta, margin, alpha, "noninferiority")

    stack4 = np.vstack([m4 for m4, _ in items])
    stack3 = np.vstack([m3 for _, m3 in items])
    majority4 = np.concatenate([majority(m4) for m4, _ in items])
    majority3 = np.concatenate([majority(m3) for _, m3 in items])
    both_defined = ~np.isnan(majority4) & ~np.isnan(majority3)

    return {
        "N_tweets": len(by_tweet["prev4"]),
        "Margin_pp": margin,
        # 1. Prevalence
        "YES_pct_4label": 100 * np.nanmean(by_tweet["prev4"]),
        "YES_pct_3label": 100 * np.nanmean(by_tweet["prev3"]),
        "Diff_YES_pp_(3-4)": prev_test["Mean"],
        "Diff_CI95_low": prev_test["CI95_low"],
        "Diff_CI95_high": prev_test["CI95_high"],
        "Diff_TOST_p": prev_test["p"],
        "Diff_equivalent": prev_test["Conclusion"],
        # 2. Agreement within / between conditions
        "Agree_within_4label_pct": 100 * np.nanmean(by_tweet["within4"]),
        "Agree_within_3label_pct": 100 * np.nanmean(by_tweet["within3"]),
        "Agree_between_pct": 100 * np.nanmean(by_tweet["between"]),
        "Delta_agree_pp_(between-within)": agree_test["Mean"],
        "Delta_CI95_low": agree_test["CI95_low"],
        "Delta_CI95_high": agree_test["CI95_high"],
        "Delta_noninferiority_p": agree_test["p"],
        "Delta_noninferior": agree_test["Conclusion"],
        # 3. Krippendorff's alpha
        "Alpha_4label": krippendorff_alpha(stack4),
        "Alpha_3label": krippendorff_alpha(stack3),
        "Alpha_10_runs_combined": krippendorff_alpha(np.hstack([stack4, stack3])),
        # 4. Majority vote
        "Majority_same_pct": (100 * np.mean(majority4[both_defined] == majority3[both_defined])
                              if both_defined.any() else np.nan),
        "Majority_kappa": cohen_kappa(majority4, majority3),
        "Majority_YES_to_NO": int(np.sum((majority4[both_defined] == 1)
                                         & (majority3[both_defined] == 0))),
        "Majority_NO_to_YES": int(np.sum((majority4[both_defined] == 0)
                                         & (majority3[both_defined] == 1))),
    }


def tweet_detail(model, ids, label, m4, m3):
    return pd.DataFrame({
        "Model": model, "Tweet_ID": ids, "Label": label,
        "YES_runs_4label": np.nansum(m4, axis=1),
        "YES_runs_3label": np.nansum(m3, axis=1),
        "Prev_4label": prevalence(m4),
        "Prev_3label": prevalence(m3),
        "Prev_diff_(3-4)": prevalence(m3) - prevalence(m4),
        "Agree_within_4label": pair_agreement(m4),
        "Agree_within_3label": pair_agreement(m3),
        "Agree_between": pair_agreement(m4, m3),
        "Majority_4label": majority(m4),
        "Majority_3label": majority(m3),
        "Majority_changed": majority(m4) != majority(m3),
    })


def build_summary(data, margin, alpha):
    """Summary rows (per model x label, per model overall, all models) and tweet detail."""
    summary_rows, detail_frames = [], []
    pooled = {label: [] for label in LABELS}  # per label, over models
    all_items = []                            # over models and labels

    for model in sorted(data):
        ids4, matrices4 = data[model][FOUR_LABEL]
        ids3, matrices3 = data[model][THREE_LABEL]
        if sorted(ids4) != sorted(ids3):
            raise SystemExit(f"{model}: tweet IDs differ between conditions.")
        # Align by tweet ID, not by row order
        position = {tweet_id: i for i, tweet_id in enumerate(ids3)}
        order = [position[t] for t in ids4]

        model_items = []
        for label in LABELS:
            m4 = matrices4[label]
            m3 = matrices3[label][order]
            model_items.append((m4, m3))
            pooled[label].append((m4, m3))
            summary_rows.append({"Model": model, "Label": label,
                                 **group_metrics([(m4, m3)], margin, alpha)})
            detail_frames.append(tweet_detail(model, ids4, label, m4, m3))
        all_items.extend(model_items)
        summary_rows.append({"Model": model, "Label": "OVERALL (3 labels)",
                             **group_metrics(model_items, margin, alpha)})

    # Aggregate over models: tweet as unit, averaging over models x labels
    # (all models are assumed to use the same tweets).
    if len(data) > 1:
        for label, items in pooled.items():
            summary_rows.append({"Model": "ALL_MODELS", "Label": label,
                                 **group_metrics(items, margin, alpha)})
        summary_rows.append({"Model": "ALL_MODELS", "Label": "OVERALL (3 labels)",
                             **group_metrics(all_items, margin, alpha)})

    return pd.DataFrame(summary_rows), pd.concat(detail_frames, ignore_index=True)


def build_notes(margin, alpha):
    return pd.DataFrame({"Notes": [
        f"Equivalence / non-inferiority margin: {margin} pp; alpha = {alpha}.",
        "Unit of analysis: tweet. Differences are computed per tweet and the CIs are "
        "Student's t intervals (no resampling).",
        "Diff_YES_pp_(3-4): YES prevalence with 3 labels minus YES prevalence with 4 labels. "
        "Diff_equivalent=True if the (1-2*alpha) TOST interval lies within +/- margin.",
        "Delta_agree_pp = agreement between conditions (25 cross pairs) minus the mean "
        "within-condition agreement (10 pairs each). Delta ~ 0 => changing the prompt adds "
        "no variability beyond the run-to-run noise.",
        "Delta_noninferior=True if H0: Delta <= -margin is rejected (agreement between "
        "conditions is not worse than within conditions by more than the margin).",
        "Alpha_10_runs_combined: Krippendorff's alpha with the 10 runs together; compare with "
        "Alpha_4label and Alpha_3label.",
        "OVERALL rows average per tweet over the 3 labels (and over models in ALL_MODELS); "
        "models are assumed to use the same tweets.",
        "With extreme prevalences (almost all YES or NO) alpha and kappa can be unstable; "
        "rely on the agreement percentages and the prevalence difference.",
        "No evaluation against the gold standard (not available in these files).",
    ]})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", default=".", help="Directory with the Excel files.")
    parser.add_argument("--output", default="prompt_equivalence.xlsx")
    parser.add_argument("--margin", type=float, default=5.0,
                        help="Equivalence / non-inferiority margin in percentage points "
                             "(default 5). Define it BEFORE looking at the results.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level.")
    return parser.parse_args()


def main():
    args = parse_args()
    data, issues = load_all_conditions(Path(args.input_dir))
    summary, detail = build_summary(data, args.margin, args.alpha)
    notes = build_notes(args.margin, args.alpha)

    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        detail.to_excel(writer, sheet_name="Tweet_Detail", index=False)
        issues.to_excel(writer, sheet_name="Extraction_Issues", index=False)
        notes.to_excel(writer, sheet_name="Notes", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    printed_columns = ["Model", "Label", "YES_pct_4label", "YES_pct_3label", "Diff_YES_pp_(3-4)",
                       "Diff_CI95_low", "Diff_CI95_high", "Diff_equivalent",
                       "Agree_within_4label_pct", "Agree_within_3label_pct", "Agree_between_pct",
                       "Delta_agree_pp_(between-within)", "Delta_noninferior",
                       "Majority_same_pct", "Majority_kappa"]
    print(summary[printed_columns].round(2).to_string(index=False))
    print(f"\nSaved to: {Path(args.output).resolve()}")
    if len(issues):
        print(f"WARNING: {len(issues)} extraction issue(s); review the Extraction_Issues sheet.")


if __name__ == "__main__":
    main()
