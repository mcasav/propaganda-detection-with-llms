"""Step 1 - Query a local LLM about every tweet of the DIPROMATS-2024 English train set.

For each tweet, the model is asked whether it contains each of four propaganda groups
(appeal to commonality, discrediting the opponent, loaded language, appeal to authority).
The raw answers are written to column A of an Excel workbook, starting at row 2
(row 1 is left empty), so that every answer sits on the same row as its tweet in the dataset.

Requirements:
    - A running Ollama server that serves the model set in MODEL_NAME.
    - `TweetNormalizer.py` importable (tweet normalization module).
    - The input workbook must contain a 'text' column. That column is not redistributed
      with this repository because of data redistribution restrictions.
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
MODEL_NAME = "name_of_LLM"  # must match the name of a model available in Ollama
INPUT_FILE = Path("data/dipromats2024_en_train_llm_preds.xlsx")
OUTPUT_FILE = Path("outputs/" + MODEL_NAME +"_Dipromats_En_Train_Answers.xlsx")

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
# Main
# ---------------------------------------------------------------------------
def main():
    tweets = pd.read_excel(INPUT_FILE)["text"]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_FILE.exists():
        print(f"File '{OUTPUT_FILE}' already exists.")
        workbook = openpyxl.load_workbook(OUTPUT_FILE)
    else:
        workbook = openpyxl.Workbook()
        workbook.active.title = "Sheet1"
        workbook.save(OUTPUT_FILE)
        print(f"File '{OUTPUT_FILE}' has been created.")
    sheet = workbook.active

    for i, text in enumerate(tqdm(tweets, total=len(tweets))):
        response: ChatResponse = chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": build_prompt(text)}],
        )
        sheet.cell(row=i + 2, column=1, value=response.message.content)
        workbook.save(OUTPUT_FILE)  # save after every tweet so progress is not lost


if __name__ == "__main__":
    main()
