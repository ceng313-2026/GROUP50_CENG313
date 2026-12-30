import torch
from tokenizers import BertWordPieceTokenizer
from transformers import BertForSequenceClassification


def encode(tokenizer, q, a, b):
    # Keep the beginning and end of long responses.
    def tokens(texts, limit):
        parts = tokenizer.encode_batch([s[:16000] for s in texts], add_special_tokens=False)
        head = 3 * limit // 4
        return [p.ids if len(p.ids) <= limit else p.ids[:head] + p.ids[head-limit:] for p in parts]
    ids = torch.zeros((len(q), 512), dtype=torch.long)
    types = torch.zeros_like(ids)
    for i, (prompt, left, right) in enumerate(zip(tokens(q, 80), tokens(a, 214), tokens(b, 214))):
        row = [101] + prompt + [102] + left + [102] + right + [102]
        ids[i, :len(row)] = torch.tensor(row)
        types[i, len(prompt)+len(left)+3:len(row)] = 1
    return ids, types


def load_reader(folder):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = BertForSequenceClassification.from_pretrained(folder, local_files_only=True)
    return model.to(device).eval(), BertWordPieceTokenizer(str(folder/'vocab.txt'), lowercase=True)


@torch.inference_mode()
def read_pair(reader, q, a, b):
    model, tokenizer = reader
    ids, types = encode(tokenizer, q, a, b)
    out = []
    for batch, segment in zip(ids.split(16), types.split(16)):
        batch = batch.to(model.device)
        logits = model(batch, attention_mask=batch.ne(0), token_type_ids=segment.to(model.device)).logits
        out.append(logits.softmax(-1).cpu())
    return torch.cat(out).numpy()
