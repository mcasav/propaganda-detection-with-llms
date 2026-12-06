"""Step 7 - Regional analysis on matched (balanced) resampled subsets.

Re-analyses EXISTING LLM predictions (no model is re-run) on resampled subsets in which
every region (country of the diplomat) has

    (i)   the same share of propaganda / no-propaganda tweets, and
    (ii)  the same distribution of propaganda categories (label_task2),

and checks whether the region-dependent patterns reported in the paper (EU hardest,
Qwen3 best on USA / worst on China, Mistral over-flags China, ...) persist.

INPUT
    Workbook with the FULL DIPROMATS-2024 English train set (8,408 tweets), gold labels and
    the predictions of the five LLMs. Every sheet that contains the required columns is
    read and concatenated (duplicates removed by `id`). Required columns:
        id, country, label_task2 (gold categories),
        task2_mistral_preds, task2_gptoss_preds, task2_qwen30_preds,
        task2_deepseek_preds, task2_gemini_preds
    Optional columns: username, label_task1.

DESIGN (stratified bootstrap)
    * Strata of propaganda tweets = exact category combination (C, D, L, C+L, ...).
    * Combinations with fewer than --min_cell tweets in ANY region are dropped from the
      matched design (they cannot be matched across regions); dropped combinations are reported.
    * Target category mix (--mix): 'eu' (default; mix of the most constrained region),
      'pooled' (pooled over regions) or 'uniform'.
    * Per replicate and region: n_prop propaganda tweets (same count per category combination
      in every region) + n_non no-propaganda tweets, so that the propaganda share equals
      --prevalence in every region. Tweets are drawn WITH replacement within each
      (region, stratum) cell, so the percentile intervals reflect sampling uncertainty.
    * Optional controls for author concentration: --cap_per_account K (at most K tweets per
      account in each pool, re-drawn at every replicate) and --exclude_accounts a b c.

OUTPUT
    <out>/balanced_results.xlsx (design, original vs. balanced metrics, model-vs-mean
    differences, region effects, rankings, claim checks) and PNG figures.

Prediction convention (as in the paper): a tweet is predicted "propaganda" if the model
answers YES for at least one of the three DIPROMATS-2024 categories; '4 appeal to authority'
answers are ignored.

Usage
    python 07_balanced_resampling.py data/dipromats2024_en_train_llm_preds.xlsx --out balanced_outputs
    python 07_balanced_resampling.py data/dipromats2024_en_train_llm_preds.xlsx --B 2000 --prevalence 0.3 --mix pooled
    python 07_balanced_resampling.py data/dipromats2024_en_train_llm_preds.xlsx --cap_per_account 50
    python 07_balanced_resampling.py data/dipromats2024_en_train_llm_preds.xlsx --exclude_accounts secpompeo whitehouse45 realdonaldtrump statedept
"""
import argparse
import ast
import re
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # non-interactive backend: figures are only written to disk
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODELS = {  # display name -> prediction column
    "Mistral": "task2_mistral_preds",
    "GPT-OSS": "task2_gptoss_preds",
    "Qwen3": "task2_qwen3_preds",
    "DeepSeek": "task2_deepseek_preds",
    "Gemini": "task2_gemini_preds",
}
MODEL_NAMES = list(MODELS)
ORIGIN = {"Mistral": "France", "GPT-OSS": "USA", "Gemini": "USA",
          "Qwen3": "China", "DeepSeek": "China"}  # country of origin of each model

COL_ID, COL_COUNTRY, COL_USER = "id", "country", "username"
COL_GOLD, COL_BIN = "label_task2", "label_task1"

COUNTRIES = ["China", "European Union", "Russia", "USA"]
CATS = ["C", "D", "L"]  # commonality, discrediting, loaded language
CAT_FROM_DIGIT = {"1": "C", "2": "D", "3": "L"}  # '4' (authority) is ignored

# Table 1 of the paper (English train set): (country, is_propaganda) -> number of tweets
EXPECTED = {("China", False): 1487, ("China", True): 683,
            ("European Union", False): 1859, ("European Union", True): 184,
            ("Russia", False): 1600, ("Russia", True): 405,
            ("USA", False): 1491, ("USA", True): 699}
EXPECTED_N = sum(EXPECTED.values())  # 8,408

METRICS = ["tpr", "fpr", "precision", "f1_prop", "f1_noprop", "bal_acc",
           "rec_C", "rec_D", "rec_L"]
METRIC_IDX = {name: i for i, name in enumerate(METRICS)}


# ---------------------------------------------------------------------------
# Loading and preprocessing
# ---------------------------------------------------------------------------
def parse_labels(value):
    """"['1 appeal to commonality', '3 loaded language']" -> frozenset({'C', 'L'})."""
    if isinstance(value, (list, tuple, set)):
        items = value
    elif value is None or (isinstance(value, float) and np.isnan(value)):
        return frozenset()
    else:
        text = str(value).strip()
        if text in ("", "[]", "nan", "None"):
            return frozenset()
        try:
            items = ast.literal_eval(text)
        except (ValueError, SyntaxError):  # malformed list -> regex fallback
            items = re.findall(r"[1-4] (?:appeal|discrediting|loaded)[a-z ]*", text)
    categories = set()
    for item in items:
        digit = str(item).strip()[:1]
        if digit in CAT_FROM_DIGIT:
            categories.add(CAT_FROM_DIGIT[digit])
    return frozenset(categories)


def load_data(path, allow_partial):
    excel = pd.ExcelFile(path)
    required = {COL_ID, COL_COUNTRY, COL_GOLD, *MODELS.values()}
    frames = []
    for sheet_name in excel.sheet_names:
        sheet = excel.parse(sheet_name)
        if required.issubset(sheet.columns):
            frames.append(sheet)
            print(f"  sheet '{sheet_name}': {len(sheet)} rows")
    if not frames:
        sys.exit(f"No sheet contains the required columns: {sorted(required)}")

    df = pd.concat(frames, ignore_index=True).drop_duplicates(COL_ID, keep="first")
    if COL_USER not in df.columns:
        df[COL_USER] = "unknown"
    df = df[df[COL_COUNTRY].isin(COUNTRIES)].reset_index(drop=True)

    # Completeness check against Table 1 of the paper
    gold_bin = df[COL_GOLD].map(parse_labels).map(len) > 0
    observed = df.assign(_gold=gold_bin).groupby([COL_COUNTRY, "_gold"]).size().to_dict()
    mismatches = {key: (observed.get(key, 0), n) for key, n in EXPECTED.items()
                  if observed.get(key, 0) != n}
    if mismatches:
        message = ("\n*** The data do not match Table 1 of the paper "
                   f"(n={len(df)} vs {EXPECTED_N}). (country, propaganda): (found, expected)\n"
                   + "\n".join(f"    {key}: {value}" for key, value in mismatches.items()))
        if not allow_partial:
            sys.exit(message + "\n\nThe resampling is only valid on the COMPLETE dataset "
                     "(a file restricted to e.g. 'all models correct' / 'common mistakes' "
                     "tweets conditions on the outcome and biases every metric).\n"
                     "Use --allow_partial ONLY to test that the code runs.")
        print(message + "\n*** --allow_partial: results are NOT interpretable. ***\n")
    return df


def prepare(df):
    """Convert the dataframe into the numpy arrays used by the bootstrap."""
    gold = df[COL_GOLD].map(parse_labels)
    gold_cat = np.array([[k in s for k in CATS] for s in gold], dtype=bool)
    gold_bin = gold_cat.any(1)
    if COL_BIN in df.columns:
        n_inconsistent = int((df[COL_BIN].astype(bool).to_numpy() != gold_bin).sum())
        if n_inconsistent:
            print(f"WARNING: {n_inconsistent} tweets where label_task1 != (label_task2 non-empty)")
    stratum = np.array(["+".join(k for k in CATS if k in s) or "None" for s in gold])

    pred_cat, pred_bin = {}, {}
    for model, column in MODELS.items():
        sets = df[column].map(parse_labels)
        pred_cat[model] = np.array([[k in s for k in CATS] for s in sets], dtype=bool)
        pred_bin[model] = pred_cat[model].any(1)
    return dict(country=df[COL_COUNTRY].to_numpy(),
                user=df[COL_USER].astype(str).str.lower().to_numpy(),
                gold_bin=gold_bin, gold_cat=gold_cat, stratum=stratum,
                pred_cat=pred_cat, pred_bin=pred_bin)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _div(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def metrics_from_idx(data, model, idx):
    """All metrics in METRICS (same order) for one model on the tweets `idx`."""
    y, p = data["gold_bin"][idx], data["pred_bin"][model][idx]
    gold_cat, pred_cat = data["gold_cat"][idx], data["pred_cat"][model][idx]
    tp, fn = int((y & p).sum()), int((y & ~p).sum())
    fp, tn = int((~y & p).sum()), int((~y & ~p).sum())
    tpr, tnr = _div(tp, tp + fn), _div(tn, tn + fp)
    values = [tpr, _div(fp, fp + tn), _div(tp, tp + fp),
              _div(2 * tp, 2 * tp + fp + fn), _div(2 * tn, 2 * tn + fn + fp),
              np.nanmean([tpr, tnr])]
    for k in range(len(CATS)):  # per-category recall
        g = gold_cat[:, k]
        values.append(_div(int((g & pred_cat[:, k]).sum()), int(g.sum())))
    return values


# ---------------------------------------------------------------------------
# Design of the matched subsets
# ---------------------------------------------------------------------------
def largest_remainder(weights, total):
    """Apportion `total` units proportionally to `weights` (largest-remainder method)."""
    raw = weights / weights.sum() * total
    base = np.floor(raw).astype(int)
    for key in (raw - base).sort_values(ascending=False).index[: int(total - base.sum())]:
        base.loc[key] += 1
    return base


def build_design(data, min_cell, mix, prevalence, n_prop):
    cell = (pd.DataFrame({"c": data["country"], "s": data["stratum"], "y": data["gold_bin"]})
            .query("y").groupby(["s", "c"]).size().unstack("c")
            .reindex(columns=COUNTRIES).fillna(0).astype(int))
    support = cell.index[cell.min(axis=1) >= min_cell]
    dropped = cell.drop(index=support)
    if len(support) == 0:
        sys.exit("No category combination reaches --min_cell in every region; lower --min_cell.")

    if mix == "eu":
        weights = cell.loc[support, "European Union"].astype(float)
    elif mix == "pooled":
        weights = cell.loc[support].sum(axis=1).astype(float)
    else:
        weights = pd.Series(1.0, index=support)
    if n_prop is None:  # largest propaganda sample the scarcest region can support
        n_prop = int(cell.loc[support].sum().min())
    n_per_stratum = largest_remainder(weights, n_prop)
    n_per_stratum = n_per_stratum[n_per_stratum > 0]
    n_non = int(round(n_prop * (1 - prevalence) / prevalence))

    design = pd.DataFrame({"n_per_region": n_per_stratum})
    design["target_share"] = design.n_per_region / design.n_per_region.sum()
    for country in COUNTRIES:
        design[f"available_{country}"] = cell.loc[design.index, country]
    return design, n_non, cell, dropped


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
def cap_pool(idx, users, cap, rng):
    """Keep at most `cap` randomly chosen tweets per account (0 = no cap)."""
    if not cap:
        return idx
    idx = idx[rng.permutation(len(idx))]
    rank = pd.Series(users[idx]).groupby(users[idx]).cumcount().to_numpy()
    return idx[rank < cap]


def run_bootstrap(data, design, n_non, n_boot, cap_per_account, rng):
    """Returns an array of shape (n_boot, n_countries, n_models, n_metrics)."""
    pools_prop, pools_non = {}, {}
    for country in COUNTRIES:
        in_country = data["country"] == country
        for stratum in design.index:
            pools_prop[(country, stratum)] = np.where(
                in_country & data["gold_bin"] & (data["stratum"] == stratum))[0]
        pools_non[country] = np.where(in_country & ~data["gold_bin"])[0]

    results = np.full((n_boot, len(COUNTRIES), len(MODEL_NAMES), len(METRICS)), np.nan)
    for b in range(n_boot):
        for ci, country in enumerate(COUNTRIES):
            parts = [rng.choice(cap_pool(pools_prop[(country, s)], data["user"],
                                         cap_per_account, rng),
                                size=int(n), replace=True)
                     for s, n in design.n_per_region.items()]
            parts.append(rng.choice(cap_pool(pools_non[country], data["user"],
                                             cap_per_account, rng),
                                    size=n_non, replace=True))
            idx = np.concatenate(parts)
            for mi, model in enumerate(MODEL_NAMES):
                results[b, ci, mi] = metrics_from_idx(data, model, idx)
    return results


def original_metrics(data, n_boot, rng):
    """Reference: original (unbalanced) data; point estimate + plain bootstrap CI."""
    rows = []
    for country in COUNTRIES:
        idx_country = np.where(data["country"] == country)[0]
        for model in MODEL_NAMES:
            point = metrics_from_idx(data, model, idx_country)
            boot = np.array([metrics_from_idx(data, model, rng.choice(idx_country, len(idx_country)))
                             for _ in range(min(n_boot, 500))])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
            for t, name in enumerate(METRICS):
                rows.append(dict(country=country, model=model, metric=name,
                                 original=point[t], ci_lo=lo[t], ci_hi=hi[t]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------
def summarize(x):
    """Mean, 95% percentile interval and two-sided bootstrap p-value (H0: effect = 0)."""
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return dict(estimate=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan)
    lo, hi = np.percentile(x, [2.5, 97.5])
    p = min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean()))
    return dict(estimate=x.mean(), ci_lo=lo, ci_hi=hi, p=p)


def verdict(summary, expected_sign):
    """expected_sign: +1 / -1 direction claimed by the paper."""
    if summary["ci_lo"] > 0 or summary["ci_hi"] < 0:
        return "PERSISTS" if np.sign(summary["estimate"]) == expected_sign else "REVERSES"
    return "NOT DISTINGUISHABLE FROM 0"


def table_metrics(results):
    rows = []
    for ci, country in enumerate(COUNTRIES):
        for mi, model in enumerate(MODEL_NAMES):
            for t, name in enumerate(METRICS):
                x = results[:, ci, mi, t]
                x = x[~np.isnan(x)]
                if len(x) == 0:  # e.g. recall of a category absent from the design
                    continue
                rows.append(dict(country=country, model=model, metric=name, mean=x.mean(),
                                 ci_lo=np.percentile(x, 2.5), ci_hi=np.percentile(x, 97.5)))
    return pd.DataFrame(rows)


def table_vs_mean(results, metrics=("tpr", "fpr", "f1_prop", "bal_acc")):
    """Model minus mean of all models, same replicate, same region."""
    rows = []
    for ci, country in enumerate(COUNTRIES):
        for metric in metrics:
            values = results[:, ci, :, METRIC_IDX[metric]]
            diff = values - values.mean(axis=1, keepdims=True)
            for mi, model in enumerate(MODEL_NAMES):
                rows.append(dict(country=country, model=model, metric=metric,
                                 **summarize(diff[:, mi])))
    out = pd.DataFrame(rows)
    out["ci_excludes_0"] = (out.ci_lo > 0) | (out.ci_hi < 0)
    return out


def table_region_effect(results, metrics=("tpr", "fpr", "f1_prop", "bal_acc")):
    """Region minus mean of the other three regions, per model."""
    rows = []
    for metric in metrics:
        for mi, model in enumerate(MODEL_NAMES + ["ALL MODELS"]):
            for ci, country in enumerate(COUNTRIES):
                others = [j for j in range(len(COUNTRIES)) if j != ci]
                values = results[:, :, :, METRIC_IDX[metric]]
                values = values.mean(axis=2) if model == "ALL MODELS" else values[:, :, mi]
                rows.append(dict(model=model, metric=metric, country=country,
                                 **summarize(values[:, ci] - values[:, others].mean(axis=1))))
    out = pd.DataFrame(rows)
    out["ci_excludes_0"] = (out.ci_lo > 0) | (out.ci_hi < 0)
    return out


def table_rankings(results, metric="f1_prop"):
    """Probability that each model is the best / worst one in each region."""
    rows = []
    for ci, country in enumerate(COUNTRIES):
        values = results[:, ci, :, METRIC_IDX[metric]]
        best, worst = values.argmax(1), values.argmin(1)
        for mi, model in enumerate(MODEL_NAMES):
            rows.append(dict(country=country, model=model, metric=metric,
                             P_best=(best == mi).mean(), P_worst=(worst == mi).mean()))
    return pd.DataFrame(rows)


def check_claims(results):
    """Check the claims of the paper under the matched design."""
    rows = []
    model_idx = {m: i for i, m in enumerate(MODEL_NAMES)}
    country_idx = {c: i for i, c in enumerate(COUNTRIES)}

    def add(claim, model, metric, summary, expected_sign):
        rows.append(dict(claim=claim, model=model, metric=metric, **summary,
                         verdict=verdict(summary, expected_sign)))

    # 1) EU hardest to detect (all models): EU minus mean of other regions < 0
    for metric in ("tpr", "f1_prop", "bal_acc"):
        for model in MODEL_NAMES + ["ALL MODELS"]:
            values = results[:, :, :, METRIC_IDX[metric]]
            values = values.mean(2) if model == "ALL MODELS" else values[:, :, model_idx[model]]
            others = [country_idx[c] for c in COUNTRIES if c != "European Union"]
            add("1. EU propaganda is the hardest to detect (EU - others < 0)", model, metric,
                summarize(values[:, country_idx["European Union"]] - values[:, others].mean(1)), -1)

    # 2-3) Qwen3 best on USA / worst on China (F1 propaganda, among the 5 models)
    f1 = results[:, :, :, METRIC_IDX["f1_prop"]]
    for claim, country, pick in (("2. Qwen3 is the best model on USA propaganda (F1)", "USA", np.argmax),
                                 ("3. Qwen3 is the worst model on Chinese propaganda (F1)", "China", np.argmin)):
        prob = (pick(f1[:, country_idx[country], :], axis=1) == model_idx["Qwen3"]).mean()
        rows.append(dict(claim=claim, model="Qwen3", metric="f1_prop", estimate=prob,
                         ci_lo=np.nan, ci_hi=np.nan, p=np.nan,
                         verdict="PERSISTS" if prob >= 0.95 else
                         ("WEAK (0.75-0.95)" if prob >= 0.75 else "NOT SUPPORTED")))

    # 4) Qwen3 relative performance (vs mean of other models): USA minus China > 0
    for metric in ("f1_prop", "tpr"):
        def qwen_vs_others(country):
            values = results[:, country_idx[country], :, METRIC_IDX[metric]]
            return (values[:, model_idx["Qwen3"]]
                    - np.delete(values, model_idx["Qwen3"], axis=1).mean(1))
        add("4. Qwen3 relative to other models: USA minus China > 0", "Qwen3", metric,
            summarize(qwen_vs_others("USA") - qwen_vs_others("China")), +1)

    # 5) Mistral TPR vs mean of models: China > 0, other regions < 0
    for country in COUNTRIES:
        values = results[:, country_idx[country], :, METRIC_IDX["tpr"]]
        add(f"5. Mistral TPR vs model mean in {country} ({'>' if country == 'China' else '<'} 0)",
            "Mistral", "tpr", summarize(values[:, model_idx["Mistral"]] - values.mean(1)),
            +1 if country == "China" else -1)

    # 6) Chinese-origin models (Qwen3, DeepSeek) vs the rest: (USA minus China) gap
    chinese = [model_idx[m] for m in MODEL_NAMES if ORIGIN[m] == "China"]
    rest = [model_idx[m] for m in MODEL_NAMES if ORIGIN[m] != "China"]
    for metric in ("f1_prop", "tpr"):
        def origin_gap(country):
            values = results[:, country_idx[country], :, METRIC_IDX[metric]]
            return values[:, chinese].mean(1) - values[:, rest].mean(1)
        add("6. Chinese-origin models relative to others: USA minus China > 0",
            "Qwen3+DeepSeek", metric, summarize(origin_gap("USA") - origin_gap("China")), +1)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figures(results, vs_mean, out_dir):
    colors = ["#2e5e4e", "#1f3fff", "#2ca02c", "#ff0000", "#e67e22"]
    bar_width = 0.16

    for metric, title in (("f1_prop", "F1 (propaganda class)"), ("tpr", "True Positive Rate"),
                          ("fpr", "False Positive Rate")):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for mi, model in enumerate(MODEL_NAMES):
            values = results[:, :, mi, METRIC_IDX[metric]]
            mean = np.nanmean(values, 0)
            lo, hi = np.nanpercentile(values, [2.5, 97.5], axis=0)
            ax.bar(np.arange(len(COUNTRIES)) + (mi - 2) * bar_width, mean, bar_width,
                   yerr=[mean - lo, hi - mean], color=colors[mi], label=model, capsize=2)
        ax.set_xticks(range(len(COUNTRIES)))
        ax.set_xticklabels(COUNTRIES)
        ax.set_ylabel(title)
        ax.set_title(f"{title} on matched subsets (95% bootstrap CI)")
        ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_{metric}_balanced.png", dpi=200)
        plt.close(fig)

    tpr_diff = vs_mean[vs_mean.metric == "tpr"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, country in zip(axes.ravel(), COUNTRIES):
        s = tpr_diff[tpr_diff.country == country].set_index("model").loc[MODEL_NAMES]
        ax.barh(MODEL_NAMES, s.estimate,
                xerr=[s.estimate - s.ci_lo, s.ci_hi - s.estimate],
                color=["#5b9bd5" if e > 0 else "white" for e in s.estimate],
                edgecolor="k", capsize=2)
        ax.axvline(0, color="k", lw=.8)
        ax.invert_yaxis()
        ax.set_title(country)
    fig.supxlabel("TPR difference vs. mean of the five models (matched subsets, 95% CI)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_tpr_diff_vs_mean_balanced.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Regional analysis on matched resampled subsets.")
    parser.add_argument("xlsx", help="workbook with the full dataset, gold labels and predictions")
    parser.add_argument("--out", default="balanced_outputs", help="output directory")
    parser.add_argument("--B", type=int, default=1000, help="bootstrap replicates")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prevalence", type=float, default=0.5,
                        help="share of propaganda tweets in every matched region (0-1)")
    parser.add_argument("--mix", choices=["eu", "pooled", "uniform"], default="eu",
                        help="target category mix (default: mix of the EU)")
    parser.add_argument("--min_cell", type=int, default=20,
                        help="min. tweets per (category combination, region) to keep the combination")
    parser.add_argument("--n_prop", type=int, default=None,
                        help="propaganda tweets per region and replicate "
                             "(default: max supported by the scarcest region)")
    parser.add_argument("--cap_per_account", type=int, default=0, help="0 = no cap")
    parser.add_argument("--exclude_accounts", nargs="*", default=[])
    parser.add_argument("--allow_partial", action="store_true",
                        help="run even if the data do not match Table 1 (testing only!)")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("Loading data...")
    df = load_data(args.xlsx, args.allow_partial)
    if args.exclude_accounts:
        excluded = {u.lower() for u in args.exclude_accounts}
        n_before = len(df)
        df = df[~df[COL_USER].astype(str).str.lower().isin(excluded)].reset_index(drop=True)
        print(f"Excluded accounts {sorted(excluded)}: {n_before - len(df)} tweets removed")
    data = prepare(df)
    print(f"{len(df)} tweets | propaganda: " +
          ", ".join(f"{c}={int((data['gold_bin'] & (data['country'] == c)).sum())}/"
                    f"{int((data['country'] == c).sum())}" for c in COUNTRIES))

    design, n_non, cell, dropped = build_design(data, args.min_cell, args.mix,
                                                args.prevalence, args.n_prop)
    n_prop = int(design.n_per_region.sum())
    print(f"\nMatched design (per region and replicate): {n_prop} propaganda + {n_non} "
          f"no-propaganda = {n_prop + n_non} tweets (propaganda share {n_prop / (n_prop + n_non):.2f})")
    print(design.to_string())
    if len(dropped):
        coverage = 1 - dropped.sum() / cell.sum()
        print("\nCategory combinations dropped (insufficient support in some region):")
        print(dropped.to_string())
        print("Share of each region's propaganda tweets covered by the matched design:",
              {c: round(float(coverage[c]), 3) for c in COUNTRIES})

    print(f"\nBootstrap ({args.B} replicates)...")
    results = run_bootstrap(data, design, n_non, args.B, args.cap_per_account, rng)
    print("Reference metrics on original data...")
    original = original_metrics(data, args.B, rng)

    balanced = table_metrics(results)
    vs_mean = table_vs_mean(results)
    region_effect = table_region_effect(results)
    rankings = table_rankings(results)
    claims = check_claims(results)

    comparison = balanced.merge(original, on=["country", "model", "metric"], how="left")
    parameters = pd.DataFrame({
        "parameter": ["input", "B", "seed", "prevalence", "mix", "min_cell", "cap_per_account",
                      "exclude_accounts", "propaganda tweets / region",
                      "no-propaganda tweets / region"],
        "value": [args.xlsx, args.B, args.seed, args.prevalence, args.mix, args.min_cell,
                  args.cap_per_account, ", ".join(args.exclude_accounts) or "-", n_prop, n_non]})
    with pd.ExcelWriter(out_dir / "balanced_results.xlsx") as writer:
        parameters.to_excel(writer, sheet_name="parameters", index=False)
        design.to_excel(writer, sheet_name="design")
        cell.to_excel(writer, sheet_name="available_cells")
        dropped.to_excel(writer, sheet_name="dropped_combinations")
        comparison.to_excel(writer, sheet_name="original_vs_balanced", index=False)
        vs_mean.to_excel(writer, sheet_name="model_vs_mean", index=False)
        region_effect.to_excel(writer, sheet_name="region_effect", index=False)
        rankings.to_excel(writer, sheet_name="rankings_f1", index=False)
        claims.to_excel(writer, sheet_name="claims_check", index=False)
    make_figures(results, vs_mean, out_dir)

    pd.set_option("display.width", 220, "display.max_colwidth", 70)
    print("\n================ CLAIM CHECK (matched design) ================")
    print(claims.round(3).to_string(index=False))
    print(f"\nFiles written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
