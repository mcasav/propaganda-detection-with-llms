"""Step 5 - Repeated LLM predictions on a balanced sample (four-group prompt).

Draws a reproducible, class-balanced sample of the DIPROMATS-2024 English train set
(SAMPLE_SIZE/2 tweets without propaganda + SAMPLE_SIZE/2 with propaganda, according to
'label_task1') and queries the LLM N_REPETITIONS times per tweet with the same prompt
(four propaganda groups: commonality, discrediting, loaded language, authority).

Output workbook: id | prediction_1 | ... | prediction_<N_REPETITIONS>.
The script can be interrupted and resumed: tweets that already have all their
predictions are skipped.

Requirements: a running Ollama server with the model set in MODEL_NAME, and
`TweetNormalizer.py` importable.
"""
from pathlib import Path

import openpyxl
import pandas as pd
from ollama import ChatResponse, chat
from tqdm import tqdm
from TweetNormalizer import normalizeTweet

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_FILE = Path("data/dipromats2024_en_train_llm_preds.xlsx")  # must contain 'id', 'text', 'label_task1'
OUTPUT_FILE = Path("outputs/MRev_mistral_Dipromats_En_Train_Sample100_Answers.xlsx") # Change according to name of LLM

# Name of the local Ollama model (temperature 0). Models used in the paper:
# Mistral | Qwen3 | gptoss | Deepseek
MODEL_NAME = "Mistral"
SAMPLE_SIZE = 100    # number of tweets to sample (half per class)
N_REPETITIONS = 5    # predictions per tweet
RANDOM_SEED = 42     # same seed -> same sample in every run

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
PROMPT_PREFIX = (
    "You are a propaganda assessor evaluating whether or not a given tweet contains "
    "propaganda techniques. Consider the following definitions: "
    "There's a first group of propaganda called 'Appeal to Commonality' which consists in "
    "exhibiting patriotism or self-praise based on fallacious reasoning and/or emotions. "
    "There's a second group of propaganda called 'Discrediting the Opponent' which consists "
    "in showing hostility towards a third party (such as a political adversary) through "
    "fallacious reasoning and/or negative emotions. "
    "There's a third group of propaganda called 'Loaded Language' which involves hyperbolic "
    "language, evocative metaphors and specific words and phrases with strong emotional "
    "implications (either positive or negative) to influence an audience. "
    "There's a fourth group of propaganda called 'Appeal to Authority' which involves a third "
    "person or institution that is included to support, endorse, reinforce an idea, message "
    "or behavior for which he/she/it should not be considered as a valid reference. "
    "This group of propaganda also attempts to persuade the target audience to join in and "
    "take the course of action because someone else is taking the same action. "
    "Based on the previous four groups of propaganda, provide an assessment of whether the "
    "tweet below contains propaganda or not. "
    "The output must be in this format: "
    "Appeals to Commonality? = [YES/NO] - [Brief explanation of your answer]. "
    "Discredits the Opponent? = [YES/NO] - [Brief explanation of your answer]. "
    "Contains Loaded Language? = [YES/NO] - [Brief explanation of your answer]. "
    "Appeals to Authority? = [YES/NO] - [Brief explanation of your answer]. "
    "Be clear in your answers, choose decisively YES or NO, do not give half-baked answers. "
    "The tweet to be assessed is the following: '"
)


def clean_tweet(text):
    """Unescape '&amp;', drop quote characters (they would break the prompt) and normalize."""
    text = text.replace("&amp;", "&").replace("'", "").replace('"', "")
    return normalizeTweet(text)


def build_prompt(text):
    return PROMPT_PREFIX + clean_tweet(text) + "'"


# ---------------------------------------------------------------------------
# Sampling and output workbook
# ---------------------------------------------------------------------------
def load_balanced_sample(path, sample_size, seed):
    """Class-balanced random sample according to 'label_task1', shuffled."""
    data = pd.read_excel(path)
    print(data.shape)

    is_propaganda = data["label_task1"].astype(str).str.strip().str.lower().isin(["true", "1"])
    n_per_class = sample_size // 2
    without_propaganda = data[~is_propaganda].sample(n=n_per_class, random_state=seed)
    with_propaganda = data[is_propaganda].sample(n=n_per_class, random_state=seed)

    sample = (pd.concat([without_propaganda, with_propaganda])
              .sample(frac=1, random_state=seed)  # shuffle so classes are not grouped
              .reset_index(drop=True))
    print(f"Selected sample: {sample.shape[0]} tweets (seed={seed})")
    print(sample["label_task1"].value_counts())
    return sample


def open_output_workbook(path, header):
    if path.exists():
        print(f"File '{path}' already exists.")
        workbook = openpyxl.load_workbook(path)
    else:
        workbook = openpyxl.Workbook()
        workbook.active.title = "Sheet1"
        print(f"File '{path}' has been created.")
    sheet = workbook.active
    if sheet.max_row == 1 and sheet["A1"].value is None:  # new or header-less file
        for column, name in enumerate(header, start=1):
            sheet.cell(row=1, column=column, value=name)
    return workbook, sheet


def completed_ids(sheet, n_repetitions):
    """Ids of the tweets that already have all their predictions (used to resume)."""
    return {str(row[0])
            for row in sheet.iter_rows(min_row=2, values_only=True)
            if row[0] is not None and all(v is not None for v in row[1:n_repetitions + 1])}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    sample = load_balanced_sample(DATASET_FILE, SAMPLE_SIZE, RANDOM_SEED)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    header = ["id"] + [f"prediction_{i}" for i in range(1, N_REPETITIONS + 1)]
    workbook, sheet = open_output_workbook(OUTPUT_FILE, header)
    done = completed_ids(sheet, N_REPETITIONS)
    print(f"Tweets already processed: {len(done)}")

    for i in tqdm(range(len(sample))):
        tweet_id = sample.loc[i, "id"]
        if str(tweet_id) in done:
            continue

        prompt = build_prompt(sample.loc[i, "text"])
        predictions = []
        for _ in range(N_REPETITIONS):  # same prompt every time
            response: ChatResponse = chat(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
            )
            predictions.append(response.message.content)

        row = i + 2  # row 1 is the header
        sheet.cell(row=row, column=1, value=int(tweet_id))
        for repetition, prediction in enumerate(predictions):
            sheet.cell(row=row, column=2 + repetition, value=prediction)
        workbook.save(OUTPUT_FILE)  # save after every tweet so progress is not lost

    print("Done.")


if __name__ == "__main__":
    main()
