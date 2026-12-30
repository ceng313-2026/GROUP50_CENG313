import json
import re
import numpy as np
from scipy.sparse import hstack
from scipy.special import softmax
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer


def join(raw):
    return '\n'.join(turn for turn in json.loads(raw) if isinstance(turn, str))


def describe(question, text):
    words = re.findall(r'\w+', text.lower())
    triples = list(zip(words, words[1:], words[2:]))
    prose = re.sub(r'```.*?```', '', text, flags=re.S)
    return [len(set(words)) / max(len(words), 1),
            1 - len(set(triples)) / len(triples) if triples else 0,
            len(question & set(words)) / max(len(question), 1),
            len(re.findall(r'```.*?```', text, re.S)),
            len(re.findall(r'^\s*(?:[-*+]|\d+[.)])\s+', prose, re.M)),
            len(re.findall(r'^#{1,6}\s+', prose, re.M))]


def texts(frame):
    return tuple(frame[c].map(join).tolist() for c in ['prompt','response_a','response_b'])


def features(vec, q, a, b):
    Q, A, B = map(vec.transform, (q, a, b))
    def cosine(x, y):
        return np.asarray(x.multiply(y).sum(axis=1)).ravel()
    qa, qb = cosine(Q, A), cosine(Q, B)
    questions = [set(re.findall(r'\w+', prompt.lower())) for prompt in q]
    def side(answers):
        return np.array([describe(p, s) for p, s in zip(questions, answers)])
    left, right = side(a), side(b)
    na, nb = [np.array([len(s.split()) for s in answers]) for answers in (a, b)]
    dense = np.column_stack([cosine(A, B), qa, qb, qa-qb, na, nb, na-nb,
                             left, right, left-right])
    return A, B, dense


def load_baseline(folder):
    weights = dict(np.load(folder/'base.npz'))
    words = json.loads((folder/'words.json').read_text())
    vec = TfidfVectorizer(vocabulary=words, ngram_range=(1,2), sublinear_tf=True, dtype=np.float32)
    vec.idf_ = weights['idf']
    cat = CatBoostClassifier().load_model(str(folder/'catboost.cbm'))
    return vec, weights, cat


def baseline(model, q, a, b):
    vec, w, cat = model
    def predict(first, second):
        A, B, dense = features(vec, q, first, second)
        scaled = (dense - w['mean']) / w['scale']
        x = hstack([A, B, scaled], format='csr')
        lr = softmax(x @ w['coef'].T + w['bias'], axis=1)
        return 0.6 * lr + 0.4 * cat.predict_proba(scaled)
    return (predict(a, b) + predict(b, a)[:, [1, 0, 2]]) / 2


def stack_inputs(base, bert, a, b):
    def lengths(answers):
        return np.log1p([len(s.split()) for s in answers])
    gap = lengths(a) - lengths(b)
    return np.column_stack([np.log(base), np.log(bert), abs(gap), gap])


def combine(x, weights):
    return softmax(x @ weights['coef'].T + weights['bias'], axis=1)
