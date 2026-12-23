"""Data loading and preprocessing helpers."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
TARGET_COLS = ["winner_model_a", "winner_model_b", "winner_tie"]


def load_train(path=DATA_DIR / "train.csv") -> pd.DataFrame:
    """Load the competition training set."""
    return pd.read_csv(path)


def load_test(path=DATA_DIR / "test.csv") -> pd.DataFrame:
    """Load the competition test set."""
    return pd.read_csv(path)


def word_count(turns_json: str) -> int:
    """Total number of words in a JSON-encoded list of conversation turns.

    Null turns (None) are skipped, so rows with missing turns still get a count.
    """
    turns = json.loads(turns_json)
    return sum(len(turn.split()) for turn in turns if isinstance(turn, str))


def length_features(df: pd.DataFrame) -> pd.DataFrame:
    """Response length features: words in A, words in B and their difference."""
    a_words = df["response_a"].map(word_count)
    b_words = df["response_b"].map(word_count)
    return pd.DataFrame({
        "a_words": a_words,
        "b_words": b_words,
        "word_diff": a_words - b_words,
    })


def encode_target(df: pd.DataFrame) -> np.ndarray:
    """Turn the three one-hot winner columns into one label: 0 = A, 1 = B, 2 = tie."""
    return df[TARGET_COLS].to_numpy().argmax(axis=1)


def stratified_split(y, test_size: float = 0.20, seed: int = 42):
    """Stratified train/validation split. Returns (train_idx, val_idx) row positions."""
    return train_test_split(
        np.arange(len(y)), test_size=test_size, random_state=seed, stratify=y
    )


WORD_RE = re.compile(r"\w+")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.MULTILINE)
HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)


def join_turns(turns_json: str) -> str:
    """Join turns into one text, skip nulls."""
    turns = json.loads(turns_json)
    return "\n".join(turn for turn in turns if isinstance(turn, str))


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def unique_word_ratio(words: list[str]) -> float:
    """Different words / all words."""
    return len(set(words)) / len(words) if words else 0.0


def repeated_phrase_ratio(words: list[str], n: int = 3) -> float:
    """Share of n-word phrases that already appeared earlier in the text."""
    phrases = list(zip(*(words[i:] for i in range(n))))
    return 1 - len(set(phrases)) / len(phrases) if phrases else 0.0


def prompt_overlap(prompt_words: list[str], response_words: list[str]) -> float:
    """Share of the different prompt words that also appear in the response."""
    prompt_set = set(prompt_words)
    return len(prompt_set & set(response_words)) / len(prompt_set) if prompt_set else 0.0


def response_features(prompt_words: list[str], response: str) -> dict:
    words = tokenize(response)
    # Markdown marks inside code (e.g. "# comment") are not headings or lists.
    prose = CODE_BLOCK_RE.sub("", response)
    return {
        "unique_ratio": unique_word_ratio(words),
        "repeat_ratio": repeated_phrase_ratio(words),
        "prompt_overlap": prompt_overlap(prompt_words, words),
        "code_blocks": len(CODE_BLOCK_RE.findall(response)),
        "list_items": len(LIST_ITEM_RE.findall(prose)),
        "headings": len(HEADING_RE.findall(prose)),
    }


def text_features(df: pd.DataFrame) -> pd.DataFrame:
    """Text features for response A, response B and their difference (A - B)."""
    prompt_words = [tokenize(join_turns(p)) for p in df["prompt"]]
    sides = {}
    for side in ("a", "b"):
        rows = [
            response_features(words, join_turns(response))
            for words, response in zip(prompt_words, df[f"response_{side}"])
        ]
        sides[side] = pd.DataFrame(rows, index=df.index)
    diff = sides["a"] - sides["b"]
    return pd.concat(
        [sides["a"].add_prefix("a_"), sides["b"].add_prefix("b_"), diff.add_suffix("_diff")],
        axis=1,
    )
