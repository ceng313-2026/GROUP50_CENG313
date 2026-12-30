"""Optional full refit: python train.py train.csv initial_bert rebuilt"""
import sys
from pathlib import Path
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).parent/'model'))
from features import (np, json, hstack, CatBoostClassifier, TfidfVectorizer,
                      features, texts, baseline, stack_inputs, combine)


def split(y):
    pool, cal = train_test_split(np.arange(len(y)), test_size=.2, random_state=42, stratify=y)
    train, test = train_test_split(pool, test_size=.2, random_state=173, stratify=y[pool])
    return train, cal, test


def fit_base(frame, labels, folder=None):
    q, a, b = texts(frame)
    vec = TfidfVectorizer(max_features=30000, ngram_range=(1,2), min_df=5,
                          sublinear_tf=True, dtype=np.float32).fit(a + b)
    A, B, dense = features(vec, q, a, b)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(dense)
    lr = LogisticRegression(C=.1, max_iter=1000).fit(hstack([A, B, scaled], format='csr'), labels)
    cat = CatBoostClassifier(loss_function='MultiClass', iterations=445, depth=6, learning_rate=.06,
                             l2_leaf_reg=20, random_seed=42, verbose=0, allow_writing_files=False,
                             thread_count=3).fit(scaled, labels)
    params = dict(idf=vec.idf_, mean=scaler.mean_, scale=scaler.scale_, coef=lr.coef_, bias=lr.intercept_)
    if folder:
        np.savez(folder/'base.npz', **params)
        cat.save_model(str(folder/'catboost.cbm'))
        (folder/'words.json').write_text(json.dumps(vec.get_feature_names_out().tolist()))
    return vec, params, cat


def fit_stack(x, y, folder):
    lr = LogisticRegression(C=.1).fit(x, y)
    weights = dict(coef=lr.coef_, bias=lr.intercept_)
    np.savez(folder/'stack.npz', **weights)
    return weights


def fit_reader(initial, folder, frame, labels):
    from reader import torch, BertWordPieceTokenizer, BertForSequenceClassification, encode
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = BertWordPieceTokenizer(str(initial/'vocab.txt'), lowercase=True)
    batches = [encode(tokenizer, *texts(frame.iloc[i:i+256])) for i in range(0,len(frame),256)]
    ids, types = [torch.cat(parts) for parts in zip(*batches)]
    y = torch.tensor(labels, dtype=torch.long)
    net = BertForSequenceClassification.from_pretrained(initial, num_labels=3, local_files_only=True).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-5)
    steps = 3 * ((len(frame)+31)//32)
    def schedule(i):
        return min((i+1)/max(1,.06*steps), max(.05,(steps-i)/(.94*steps)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    net.train()
    for epoch in range(3):
        for rows in torch.randperm(len(frame)).split(32):
            opt.zero_grad(set_to_none=True)
            for idx in rows.split(8):
                tokens = ids[idx].to(device)
                logits = net(tokens, attention_mask=tokens.ne(0), token_type_ids=types[idx].to(device)).logits
                loss = torch.nn.functional.cross_entropy(logits, y[idx].to(device), reduction='sum')
                (loss / len(rows)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            scheduler.step()
        print('Epoch', epoch + 1)
    net.save_pretrained(folder)
    shutil.copy(initial/'vocab.txt',folder)
    return net.eval(), tokenizer


def main(csv, initial, folder):
    from reader import read_pair
    folder.mkdir(parents=True, exist_ok=False)
    for name in ['features.py', 'reader.py']:
        shutil.copy(Path(__file__).parent/'model'/name, folder)
    df = pd.read_csv(csv)
    y = df[['winner_model_a','winner_model_b','winner_tie']].to_numpy().argmax(1)
    tr, cal, test = split(y)
    reader = fit_reader(initial, folder, df.iloc[tr], y[tr])
    def inputs(base, rows):
        q, a, b = texts(df.iloc[rows])
        p = baseline(base, q, a, b)
        return stack_inputs(p, read_pair(reader, q, a, b), a, b)
    # Only out-of-sample predictions are used to train the last layer.
    x = inputs(fit_base(df.iloc[tr], y[tr]), cal)
    weights = fit_stack(x, y[cal], folder)
    pool = np.r_[tr, cal]
    held = inputs(fit_base(df.iloc[pool], y[pool], folder), test)
    print('Validation log loss:', log_loss(y[test], combine(held, weights)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
