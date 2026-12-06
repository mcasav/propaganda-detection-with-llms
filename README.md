# Propaganda Detection with Large Language Models: Effectiveness and Bias Across Geopolitical Contexts
This repository contains the files required to reproduce the experiments reported in the paper.

## Repository structure
- `data/`: results and prediction files

## Requirements

The experiments were conducted using Python 3.8.2

Install the required dependencies with:

pip install -r requirements.txt

## Dataset Access and Usage Restrictions

The experiments use tweets from the following track:

- [DIPROMATS (2024)](https://sites.google.com/view/dipromats2024/) 

We are not allowed to redistribute the full contents of the dataset, particularly the raw tweet texts. Therefore, the file *data/dipromats2024_en_train_llm_preds.xlsx* contains only the minimum set of columns required to evaluate the LLM-generated predictions produced during our research: `country`, `username`, `label_task1`, and `label_task2`. The LLM-generated predictions are included in columns F through O.

If you wish to reproduce the predictions using an LLM, you must first obtain access to the original dataset by contacting its creators. Once access has been granted, you may append the `text` column to the provided `.xlsx` file, ensuring that the IDs match correctly.


## Experimental Setup

The experiments involving LLMs evaluate the following open models:

| Model | Ollama ID| Temperature |
|---|:---:|---:|
| GPT-OSS | f38aa0c53da5 | 0 |
| Qwen3 | ad815644918f | 0 |
| DeepSeek-R1 | c333b7232bdb | 0 |
| Mistral | 6577803aa9a0 | 0 |


## Reproducing the experiments

- **01_generate_predictions.py**
  Query a local LLM about every tweet of the DIPROMATS-2024 English train set.

- **02_prepare_multilabels.py**
  Convert the raw LLM answers into multi-label annotations.

- **03_evaluate_overall.py**
  Evaluate the predictions of one LLM on the whole dataset.

- **04_evaluate_by_region.py**
  Evaluate the predictions of one LLM on the tweets of a single region.

- **05_generate_predictions_sample_4groups.py**
  Repeated LLM predictions on a balanced sample (four-group prompt).

- **06_generate_predictions_sample_3groups**
  Repeated LLM predictions on a balanced sample (three-group prompt).

- **07_balanced_resampling.py**
  Regional analysis on matched (balanced) resampled subsets.

- **08_inter_run_agreement.py**
  Inter-run consistency analysis of the LLM classifications.

- **09_prompt_equivalence_analysis.py**
  Analysis on the effect of including the fourth propaganda category (Appeal to Authority) in the prompt.


## Additional notes

- Experiments involving the generation of LLM predictions require the *TweetNormalizer.py* file to be placed in the repository's root directory. This file can be obtained from the [BERTweet GitHub repository](https://github.com/VinAIResearch/BERTweet/blob/master/TweetNormalizer.py).
