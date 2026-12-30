# LLM Preference Prediction

CENG313 Assignment 2, Group 50

We predict whether the user prefers response A, prefers B or declares a tie.

## Model

The baseline averages predictions from both response orders. For each order, we combine logistic regression on TF-IDF and text features (60%) with CatBoost on text features (40%).

A four-layer BERT model processes the prompt and both responses together. We reserve 80 tokens for the prompt, 214 per response and four special tokens.

A final logistic regression uses the six log probabilities from the baseline and BERT, plus the signed and absolute differences in log-transformed word counts.

## Local validation

| Model | Log loss |
|---|---:|
| Baseline | 1.0265 |
| Baseline + BERT and length features | 1.0168 |

We trained the baseline and BERT on 36,784 rows and used predictions on another 11,496 rows to fit the final regression. We then refit the baseline on all 48,280 rows. Both scores in `validation.csv` use the same 9,197 held-out rows. We used these scores for model selection.

## Kaggle

Run the commands below from `bert/` to generate the weights. Attach the competition data and add the contents of `rebuilt/` as a private Kaggle dataset. Trained weights are excluded from Git. Run `kaggle_submission.ipynb` with internet disabled. It writes `/kaggle/working/submission.csv` in the order of `sample_submission.csv`.

## Retraining

We used Python 3.13.5 and the packages in `requirements.txt`. Place `config.json`, `pytorch_model.bin` and `vocab.txt` from [Google BERT](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4/tree/387825ce42dbb39b87911cdf8e383ee3b25184f8) in `initial_bert/`. Run the following command with the competition training file. The script creates a new output directory named `rebuilt`.

```bash
python -m pip install -r requirements.txt
python train.py ../data/train.csv initial_bert rebuilt
```
