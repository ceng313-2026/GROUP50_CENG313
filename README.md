# GROUP50_CENG313

CENG313 Introduction to Data Science (Gazi University, Fall 2026-27). Kaggle project for Group 50.

## Team

| Name | Student ID | GitHub |
|---|---|---|
| Abdullah Akdağ | 23118080052 | [@akdagdev](https://github.com/akdagdev) |
| Cemal Berkay Bağrıaçık | 23118080042 | [@cemoal](https://github.com/cemoal) |

## Competition

[LLM Classification Finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning). Each row contains a user prompt and the responses of two large language models; a human chose the preferred response or declared a tie. The task is to predict the probability of three outcomes: model A wins, model B wins, or tie. Submissions are scored with multi-class log loss (lower is better). It is an ongoing Code Competition with a rolling leaderboard: submissions are made from Kaggle notebooks and scored on a hidden test set. The test data contains only the prompt and the two responses, not the model names, so model names cannot be used as features.

## Dataset

The data files are downloaded from Kaggle and stored in data/, which is excluded from Git.

train.csv contains 57,477 rows and 9 columns: id, model_a, model_b, prompt, response_a, response_b, winner_model_a, winner_model_b and winner_tie. Each row compares two model conversations for the same prompts. Questions and responses are stored as JSON lists, allowing multiple turns per conversation.

The three target classes are model A wins, model B wins and tie. Exactly one target column is 1 in each training row.

The downloaded test.csv contains 3 example rows with id, prompt, response_a and response_b. sample_submission.csv shows the required output format: id and the predicted probabilities for the three target classes.

## Approach

- **Assignment 1 (EDA and baseline):** `assignment1_eda_baseline.ipynb`. Data overview and quality checks, exploratory analysis of the target and response lengths, preprocessing, and two baselines (class proportions, and response length with logistic regression).
- **Assignment 2:** `assignment2_solution.ipynb`. Engineered text features (`src/data.py`), shared word/bigram TF-IDF + cosine similarity + L2-regularized multinomial logistic regression (`src/models.py`), CatBoost on the 25 dense features blended with the TF-IDF model, A/B response-swap test-time augmentation (TTA), unified model comparison on the shared `seed=42` split, and detailed error analysis. The [submitted notebook](bert/kaggle_submission.ipynb) combines this blend with BERT and scored **1.01480** on Kaggle.

## How to run

1. Open the notebook in Google Colab.
2. Download the competition data from Kaggle into `data/` (not committed).
3. Install the packages with `pip install -r requirements.txt` (Colab already has most of them).
4. Run all cells (Restart & Run All). Shared code is imported from `src/`.

## Results (Assignment 1)

Both baselines are evaluated with log loss on the same stratified 80/20 split of `train.csv` (random seed 42).

| Baseline | Validation log loss |
| --- | ---: |
| Class proportions | 1.0972 |
| Response length + logistic regression | 1.0709 |

Kaggle public score of the submitted length baseline (`kaggle_submission.ipynb` at tag `assignment1`): **1.07607** log loss, close to the validation score of 1.0709. Score evidence: `submissions/`.

## Results (Assignment 2)

The models in the table below use the same stratified 80/20 split of `train.csv` (`random_state=42`, 11,496 validation rows).

| Model | Validation log loss | vs Length baseline | Accuracy | Loss (A) | Loss (B) | Loss (Tie) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Class proportions (baseline) | 1.0972 | +0.0263 | 34.91% | 1.0525 | 1.0732 | 1.1744 |
| Response length + LR (baseline) | 1.0709 | 0.0000 | 43.23% | 1.0217 | 1.0343 | 1.1671 |
| Length + Text features + LR | 1.0610 | −0.0099 | 44.42% | 1.0114 | 1.0226 | 1.1595 |
| Pure TF-IDF `(1, 2)` 30k + LR (`C=0.15`) | 1.0432 | −0.0277 | 46.61% | 0.9924 | 1.0135 | 1.1334 |
| TF-IDF + Cosine + Text & Length + LR (`C=0.1`) | 1.0291 | −0.0418 | 48.33% | 0.9801 | 0.9966 | 1.1204 |
| CatBoost (25 dense features) | 1.0333 | −0.0376 | 47.03% | 0.9888 | 0.9938 | 1.1274 |
| Blend: 0.4 CatBoost + 0.6 TF-IDF LR | 1.0235 | −0.0474 | 49.03% | 0.9768 | 0.9885 | 1.1152 |
| **Blend: 0.4 CatBoost + 0.6 TF-IDF LR + A/B swap TTA** | **1.0216** | **−0.0493** | **49.29%** | **0.9848** | **0.9758** | **1.1140** |

Key takeaways from error analysis of the TF-IDF + LR model (`assignment2_solution.ipynb`):
- Probabilities are well-calibrated across all three classes with no A/B position bias.
- Improvements hold across every length regime, with the largest gain on equal-length pairs (`1.0973` → `0.9516`, −0.1457) where `cos_ab` separates ties from clear winners.
- Worst mistakes occur mainly on large length gaps (mean `|a_words - b_words|` = 500 words vs 102 overall) where humans preferred a concise answer over a verbose or off-topic one.

### BERT comparison

We reserved the original validation split to train the final logistic regression, so we compared both methods on a separate set of 9,197 rows. The A/B swap blend scored 1.0265 log loss on this split. Adding BERT predictions and length differences reduced it to 1.0168. These scores use a different split from the table above.

See [training instructions](bert/README.md) and the [BERT submission notebook](bert/kaggle_submission.ipynb). The root notebook reproduces the A/B swap baseline.

## Progress log

| Date        | Who      | What                                                                    |
| ----------- | -------- | ----------------------------------------------------------------------- |
| 2 Nov 2026  | Abdullah | Repository created.                                                     |
| 4 Nov 2026  | Abdullah | Project structure: README, both notebooks, `src/` helpers.              |
| 4 Nov 2026  | Cemal    | Response length EDA and the first baseline models.                      |
| 7 Nov 2026  | Abdullah | Data quality analysis (missing values, duplicates).                     |
| 9 Nov 2026  | Abdullah | More data quality checks, more visuals, data overview, general cleanup. |
| 10 Nov 2026 | Cemal    | EDA and baseline conclusions.                                           |
| 13 Nov 2026 | Abdullah | `src/` refactor, README update, Kaggle submission screenshots.          |
| 23 Dec 2026 | Abdullah | Engineered text features (`unique_ratio`, `repeat_ratio`, `prompt_overlap`, markdown cues) in `src/data.py`. |
| 24 Dec 2026 | Cemal    | TF-IDF + logistic regression (`src/models.py`), model comparison, error analysis (`assignment2_solution.ipynb`), and README update. |
| 27 Dec 2026 | Abdullah | CatBoost and blend with TF-IDF + LR (`src/models.py`, `assignment2_solution.ipynb`). |
| 28 Dec 2026 | Abdullah | `kaggle_submission.ipynb` now uses the blend. |
| 29 Dec 2026 | Cemal    | A/B response-swap TTA (`src/models.py`), validation comparison & model selection (`assignment2_solution.ipynb`), and `kaggle_submission.ipynb` update. |
| 30 Dec 2026 | Abdullah | Combined BERT with the A/B swap blend and compared both models on the same split. |
| 30 Dec 2026 | Abdullah | Submitted the BERT blend to Kaggle and recorded the public score. |

## Kaggle submission history

| # | Notebook | Model | Public score (log loss) | Evidence |
|---|---|---|---|---|
| 1 | `kaggle_submission.ipynb` at tag `assignment1` (Kaggle notebook version 5) | Response length features + logistic regression, fitted on all labelled rows | **1.07607** | `submissions/kaggle_score_public.png`, `submissions/kaggle_notebook_v5.png` |
| 2 | [bert/kaggle_submission.ipynb](bert/kaggle_submission.ipynb) (notebook5c56594ec9, version 1) | A/B swap blend + BERT + length differences | **1.01480** | [Scores](submissions/kaggle_score_assignment2.png), [Notebook](submissions/kaggle_bert_v1.png) |

Public log loss fell by 0.06127 from Assignment 1 to Assignment 2. Kaggle scored the notebook on hidden test data. [Sample predictions](submissions/sample_predictions.csv) cover only the three visible example rows.

For Assignment 1, earlier notebook versions (1 to 4) were development runs on Kaggle and were not submitted. For comparison, our held-out validation log loss for the same model was 1.0709 and a uniform prediction gives ln 3 = 1.0986.

## Repository structure

```
GROUP50_CENG313/
├── README.md
├── requirements.txt
├── .gitignore                         data/ is not committed
├── assignment1_eda_baseline.ipynb     Assignment 1: EDA and baseline
├── assignment2_solution.ipynb         Assignment 2: TF-IDF + LR, model comparison, error analysis
├── bert/                             BERT training, local comparison and Kaggle notebook
├── src/
│   ├── data.py                        loading, word counts, engineered text features, target, split
│   ├── models.py                      baselines, TF-IDF + LR models, evaluation & comparison helpers
│   └── utils.py                       seeding, submission writing
├── data/                              competition data (not committed)
└── submissions/                       sample predictions and score screenshots
```
