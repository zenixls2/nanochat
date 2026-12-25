"""Small-vocabulary nanochat BPE. Persist token bytes, never load pickled code."""
import json
import torch
import tiktoken
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN


def restore(path):
    ranks = {bytes.fromhex(b): i for i, b in enumerate(json.loads(path.read_text()))}
    assert len(ranks) == 1024-len(SPECIAL_TOKENS)
    enc = tiktoken.Encoding(name="small", pat_str=SPLIT_PATTERN, mergeable_ranks=ranks,
                            special_tokens={s: len(ranks)+i for i, s in enumerate(SPECIAL_TOKENS)})
    return RustBPETokenizer(enc, "<|bos|>")


def build(train, val, path):
    text = train.numpy().tobytes().decode()
    tok = RustBPETokenizer.train_from_iterator(text.splitlines(keepends=True), 1024)
    bos = tok.get_bos_token_id()
    assert bos == 1024-len(SPECIAL_TOKENS)
    ranks = [tok.decode_single_token_bytes(i) for i in range(bos)]
    path.write_text(json.dumps([b.hex() for b in ranks]))
    replay = restore(path)
    lengths = torch.tensor([len(b) for b in ranks]+[0]*len(SPECIAL_TOKENS))
    def encode(s):
        ids = torch.tensor(tok.encode(s))
        assert ids.max() < bos and ids.min() >= 0
        assert replay.decode(ids.tolist()) == s and lengths[ids].sum() == len(s.encode())
        return ids
    # Stop at a token boundary immediately before 64 KiB, then at a full row.
    yt = encode(text)
    yv = encode(val.numpy().tobytes().decode())
    end = int((lengths[yv].cumsum(0) <= 65536).sum()) // 64 * 64
    assert end >= 2048
    print("PASS train-only BPE, replay and byte lengths; validation bytes", int(lengths[yv[:end]].sum()))
    return yt, yv[:end].view(-1, 64), lengths, bos
