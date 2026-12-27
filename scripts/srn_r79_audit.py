"""Frozen CommonsenseQA audit. No CORE tuning. Only the final tally uses query gold."""
import json, random, sys, zipfile
from pathlib import Path
from collections import Counter
import mlx.core as mx
import numpy as np
import yaml
from scripts.srn_r77_core import RUNS,BUNDLE,BPE,Compact,verified,restore,render,preflight
from nanochat.srn_hybrid import head


class Branch(Compact):
    def _forward(self,y,at):
        x = mx.concatenate([mx.full((1,y.shape[1]),1015,dtype=y.dtype),y[:-1]])
        a,b,r = head(self.params,x,16)
        a,b = [mx.softmax(v.reshape(-1,1024)[at],-1) for v in (a,b)]
        return {"a":a,"b":b,"equal":(a+b)*.5}[self.arm]


def scores(engine,rows):
    values = []
    for i in range(0,len(rows),32):
        batch = rows[i:i+32]
        nll = engine.score([r for group in batch for r in group])
        values.extend([v[:,0].mean() for v in nll])
    return np.split(np.array(values),np.cumsum([len(row) for row in rows])[:-1])


def report(name,s,gold):
    assert np.isfinite(np.concatenate(s)).all()
    pred = np.array([row.argmin() for row in s])
    print(name,"correct",int((pred==gold).sum()),"hist",np.bincount(pred,minlength=5),
          "ties",sum((r==r.min()).sum()>1 for r in s),
          "gap",np.mean([np.diff(np.sort(r)[:2])[0] for r in s]),flush=True)
    return pred


def main(data):
    mx.set_cache_limit(32<<20)
    engines = {}
    for arm in ("mix","cmfulrwXW","cmfulrwYZ","gpt"):
        folder,digest = RUNS[arm]
        run = data/folder
        tok = restore(verified(run/"bpe.json",BPE))
        if arm=="gpt":
            import torch
            from nanochat.gpt import GPT,GPTConfig
            torch.set_num_threads(4)
            p = GPT(GPTConfig(sequence_len=64,vocab_size=1024,n_layer=2,n_embd=32,n_head=1,
                              n_kv_head=1,window_pattern="L"),pad_vocab_size_to=1)
            p.load_state_dict(torch.load(verified(run/"gpt.pt",digest),map_location="cpu",weights_only=True))
            p.eval().requires_grad_(False)
        else:
            p = mx.load(str(verified(run/f"{arm}-final.npz",digest)))
        engines[arm] = Compact(p,arm)
        preflight(tok,engines[arm])
    p = engines["mix"].params
    ids = mx.arange(64,dtype=mx.int32)
    y = ids[:,None]
    x = mx.concatenate([mx.array([[1015]]),y[:-1]])
    a,b,r = head(p,x,16)
    a,b = mx.softmax(a[:,0],-1),mx.softmax(b[:,0],-1)
    for arm,ref in (("a",a),("b",b),("equal",(a+b)*.5)):
        e = engines[arm] = Branch(p,arm)
        np.testing.assert_allclose(e.forward(y,ids),ref,atol=2e-6)
        change = mx.concatenate([y[:31],y[31:]+1])
        np.testing.assert_allclose(e.forward(change,ids)[:32],ref[:32],atol=2e-6)
    print("PASS branch isolation",flush=True)
    with zipfile.ZipFile(verified(data/"nano_bundle.zip",BUNDLE)) as z:
        specs = yaml.safe_load(z.read("eval_bundle/core.yaml"))["icl_tasks"]
        spec, = [s for s in specs if s["label"]=="commonsense_qa"]
        items = [json.loads(s) for s in z.read("eval_bundle/eval_data/"+spec["dataset_uri"]).splitlines()]
    random.Random(1337).shuffle(items)
    meta = dict(task_type=spec["icl_task_type"],num_fewshot=spec["num_fewshot"][0],
                continuation_delimiter=spec.get("continuation_delimiter"," "))
    assert len(items)==1221 and meta["task_type"]=="multiple_choice"
    rows = [render(tok,items,i,meta) for i in range(len(items))]
    print("choice counts",Counter(map(len,rows)), "sample",str(items[0])[:450],flush=True)
    assert all(len(row)>=2 and all(len(s)>j for s,j in row) for row in rows)
    for i,item in enumerate(items):
        original = items[i]
        items[i] = dict(item,gold=(item["gold"]+1)%len(rows[i]))
        assert rows[i]==render(tok,items,i,meta)
        items[i] = original
    print("PASS gold isolation",meta, "choice tuples",Counter(tuple(i["choices"]) for i in items).most_common(2),
          "lengths",Counter(len(s)-j for row in rows for s,j in row),flush=True)
    # Exchange complete token prefixes while holding all five continuation token arrays fixed.
    swap,only = [],[]
    for i,row in enumerate(rows):
        other,j = rows[(i+1)%len(rows)][0]
        swap.append([(other[:j]+s[k:],j) for s,k in row])
        only.append([([1015]+s[k:],1) for s,k in row])
    gold = np.array([i["gold"] for i in items])
    print("gold counts",np.bincount(gold))
    for name,e in engines.items():
        s = scores(e,rows)
        for a,b in zip(scores(e,[g[::-1] for g in rows[:32]]),s[:32]):
            np.testing.assert_allclose(a[::-1],b,atol=1e-5)
        pred = report(name,s,gold)
        if name in ("mix","gpt","cmfulrwXW","cmfulrwYZ"):
            assert int((pred==gold).sum())==(492 if name=="mix" else 239)
        if name=="mix":
            report("exchange prefix",scores(e,swap),gold)
            report("BOS only",scores(e,only),gold)
            print("pred by gold",[np.bincount(pred[gold==i],minlength=5) for i in range(gold.max()+1)])


if __name__=="__main__":
    main(Path(sys.argv[1]))
