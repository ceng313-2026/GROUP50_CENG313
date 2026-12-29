"""Baseline and proposed models."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data import join_turns, length_features, text_features


def class_prior_probs(y_train, n_rows: int, n_classes: int = 3) -> np.ndarray:
    """Baseline 1: predict the training class proportions for every row."""
    proportions = np.bincount(y_train, minlength=n_classes) / len(y_train)
    return np.tile(proportions, (n_rows, 1))


def build_length_model():
    """Baseline 2: scaled length features + multinomial logistic regression."""
    # Sparse matrix operations avoid the macOS Accelerate matmul warning.
    return make_pipeline(
        StandardScaler(),
        FunctionTransformer(csr_matrix),
        LogisticRegression(),
    )


def build_numeric_lr(C: float = 1.0, max_iter: int = 1000):
    """Scaled tabular features + multinomial logistic regression."""
    return make_pipeline(
        StandardScaler(),
        FunctionTransformer(csr_matrix),
        LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs"),
    )


def build_tfidf_vectorizer(
    max_features: int = 30000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 5,
) -> TfidfVectorizer:
    """Shared word/bigram TF-IDF vectorizer for conversation responses."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=min_df,
        dtype=np.float32,
    )


def fit_transform_tfidf(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    vectorizer: TfidfVectorizer | None = None,
):
    """Fit a shared TF-IDF vocabulary on training responses only, then transform train & val."""
    if vectorizer is None:
        vectorizer = build_tfidf_vectorizer()

    tr_p = df_train["prompt"].map(join_turns).tolist()
    tr_a = df_train["response_a"].map(join_turns).tolist()
    tr_b = df_train["response_b"].map(join_turns).tolist()

    va_p = df_val["prompt"].map(join_turns).tolist()
    va_a = df_val["response_a"].map(join_turns).tolist()
    va_b = df_val["response_b"].map(join_turns).tolist()

    vectorizer.fit(tr_a + tr_b)
    train_mats = (
        vectorizer.transform(tr_p),
        vectorizer.transform(tr_a),
        vectorizer.transform(tr_b),
    )
    val_mats = (
        vectorizer.transform(va_p),
        vectorizer.transform(va_a),
        vectorizer.transform(va_b),
    )
    return vectorizer, train_mats, val_mats


def tfidf_cosine_features(P, A, B) -> pd.DataFrame:
    """Pairwise cosine similarities from L2-normalized TF-IDF matrices."""
    cos_ab = np.asarray(A.multiply(B).sum(axis=1)).ravel()
    cos_pa = np.asarray(P.multiply(A).sum(axis=1)).ravel()
    cos_pb = np.asarray(P.multiply(B).sum(axis=1)).ravel()
    return pd.DataFrame({
        "cos_ab": cos_ab,
        "cos_pa": cos_pa,
        "cos_pb": cos_pb,
        "cos_p_diff": cos_pa - cos_pb,
    })


def combine_sparse_and_dense(A, B, dense_tr: np.ndarray, dense_va: np.ndarray | None = None):
    """Horizontally stack [A, B] TF-IDF matrices with scaled dense features."""
    if dense_va is None:
        return hstack([A, B, csr_matrix(dense_tr)], format="csr")
    return (
        hstack([A[0], B[0], csr_matrix(dense_tr)], format="csr"),
        hstack([A[1], B[1], csr_matrix(dense_va)], format="csr"),
    )


def build_tfidf_lr(C: float = 0.15, max_iter: int = 1000) -> LogisticRegression:
    """Multinomial logistic regression tuned for high-dimensional sparse TF-IDF matrices."""
    return LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")


def build_catboost(iterations: int = 1500) -> CatBoostClassifier:
    return CatBoostClassifier(
        loss_function="MultiClass",
        iterations=iterations,
        depth=6,
        learning_rate=0.06,
        l2_leaf_reg=20,
        random_seed=42,
        verbose=0,
        allow_writing_files=False,
    )


def blend(proba_first: np.ndarray, proba_second: np.ndarray, weight: float) -> np.ndarray:
    """Weighted average of two models; weight belongs to the first one."""
    return weight * proba_first + (1 - weight) * proba_second


def swap_responses(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with response_a and response_b swapped."""
    swapped = df.copy()
    swapped["response_a"] = df["response_b"]
    swapped["response_b"] = df["response_a"]
    return swapped


def swap_ab_proba(proba: np.ndarray) -> np.ndarray:
    """Swap A and B probabilities (cols 0 and 1) while keeping tie (col 2) unchanged."""
    proba = np.asarray(proba)
    return proba[:, [1, 0, 2]]


def build_blend_inputs(df: pd.DataFrame, vectorizer: TfidfVectorizer, scaler: StandardScaler):
    """Build [A, B, dense] sparse matrix and scaled 25-feature dense matrix for inference."""
    P = vectorizer.transform(df["prompt"].map(join_turns).tolist())
    A = vectorizer.transform(df["response_a"].map(join_turns).tolist())
    B = vectorizer.transform(df["response_b"].map(join_turns).tolist())

    cos_df = tfidf_cosine_features(P, A, B).reset_index(drop=True)
    len_df = length_features(df).reset_index(drop=True)
    txt_df = text_features(df).reset_index(drop=True)
    dense_df = pd.concat([cos_df, len_df, txt_df], axis=1)

    dense_in = dense_df if hasattr(scaler, "feature_names_in_") else dense_df.to_numpy()
    D = scaler.transform(dense_in)
    X_comb = hstack([A, B, csr_matrix(D)], format="csr")
    return X_comb, D


def predict_symmetric(predict_fn, df: pd.DataFrame) -> np.ndarray:
    """Evaluate predict_fn on (A, B) and swapped (B, A), flip A/B back, and average."""
    p_normal = predict_fn(df)
    p_swapped = predict_fn(swap_responses(df))
    return 0.5 * (p_normal + swap_ab_proba(p_swapped))


def predict_blend_symmetric(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    scaler: StandardScaler,
    lr_model: LogisticRegression,
    cat_model: CatBoostClassifier,
    catboost_weight: float,
) -> np.ndarray:
    """A/B-symmetric test-time augmentation for the CatBoost + TF-IDF LR blend."""
    def _predict_once(frame: pd.DataFrame) -> np.ndarray:
        X_comb, D = build_blend_inputs(frame, vectorizer, scaler)
        p_lr = lr_model.predict_proba(X_comb)
        p_cat = cat_model.predict_proba(D)
        return blend(p_cat, p_lr, catboost_weight)

    return predict_symmetric(_predict_once, df)


def evaluate_predictions(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Compute overall log loss, accuracy, and per-class log loss."""
    y_true = np.asarray(y_true)
    proba = np.clip(np.asarray(proba, dtype=np.float64), 1e-15, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    row_loss = -np.log(proba[np.arange(len(y_true)), y_true])
    return {
        "log_loss": float(log_loss(y_true, proba, labels=[0, 1, 2])),
        "accuracy": float(accuracy_score(y_true, proba.argmax(axis=1))),
        "loss_a": float(row_loss[y_true == 0].mean()),
        "loss_b": float(row_loss[y_true == 1].mean()),
        "loss_tie": float(row_loss[y_true == 2].mean()),
    }


def comparison_table(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    baseline_key: str = "Length + LR (baseline)",
) -> pd.DataFrame:
    """Build a summary comparison table across all models on the same validation split."""
    rows = []
    for name, proba in predictions.items():
        metrics = evaluate_predictions(y_true, proba)
        rows.append({"Model": name, **metrics})
    table = pd.DataFrame(rows).set_index("Model")
    if baseline_key in table.index:
        base_loss = table.loc[baseline_key, "log_loss"]
        table.insert(1, "vs_length_baseline", table["log_loss"] - base_loss)
    return table.sort_values("log_loss")
