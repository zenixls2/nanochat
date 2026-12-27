"""Rotate displayed answer texts, holding demonstrations and candidate letters fixed."""
import json
from pathlib import Path
import random
import re
import sys
import zipfile
import mlx.core as mx
import numpy as np
import yaml
from scripts.srn_r79_audit import scores
from scripts.srn_r77_core import verified, RUNS, Compact, BPE, BUNDLE, restore, preflight, render


class Inside(Compact):
    def _forward(self,y,at):
        from nanochat.srn_inside import paths
        x = mx.concatenate([mx.full((1,y.shape[1]),1015,dtype=y.dtype),y[:-1]])
        joint,z = paths(self.params,x,16)
        q = joint.reshape(-1,2,2)[at].sum(-2)
        return (q[...,None]*mx.softmax(z.reshape(-1,2,1024)[at],-1)).sum(-2)


def verify_inside(engine):
    from nanochat.srn_inside import predict, loss
    y = mx.arange(64,dtype=mx.int32)[:,None]
    x = mx.concatenate([mx.array([[1015]]),y[:-1]])
    at = mx.arange(64)
    ref = predict(engine.params,x)
    np.testing.assert_allclose(engine.forward(y,at),ref[:,0],atol=2e-6)
    changed = mx.concatenate([y[:31],y[31:]+1])
    np.testing.assert_allclose(engine.forward(changed,at)[:32],ref[:32,0],atol=2e-6)
    seq = [1015]+list(range(68))
    v = engine.score([(seq,1)])[0][:,0]
    np.testing.assert_allclose(v[:64].mean(),loss(engine.params,x,None,y,16).item(),atol=3e-5)
    for i in range(65,69):
        ctx = mx.array([1015]+seq[i-63:i])[:,None]
        np.testing.assert_allclose(v[i-1],-mx.log(predict(engine.params,ctx)[-1,0,seq[i]]).item(),atol=3e-5)
    print("PASS E prediction, objective, suffix, sliding windows",flush=True)


def rotate(query,r):
    stem, options = query.rsplit("\nChoices:\n",1)
    lines = options.split("\n")
    assert len(lines)==5 and lines[4]=="Answer:",repr(options)
    assert all(line.startswith(letter+". ") for line,letter in zip(lines,"ABCD"))
    texts = [line[3:] for line in lines[:4]]
    assert all(texts) and not any(re.search(
        r"\b(?:all|none|both) of the above\b|\b(?:option|choice) [A-D]\b",t,re.I) for t in texts)
    body = "\n".join(letter+". "+texts[(i-r)%4] for i,letter in enumerate("ABCD"))
    return stem+"\nChoices:\n"+body+"\nAnswer:"


def inputs(data,tok):
    with zipfile.ZipFile(verified(data/"nano_bundle.zip",BUNDLE)) as z:
        specs = yaml.safe_load(z.read("eval_bundle/core.yaml"))["icl_tasks"]
        spec, = [s for s in specs if s["label"]=="commonsense_qa"]
        items = [json.loads(s) for s in z.read("eval_bundle/eval_data/"+spec["dataset_uri"]).splitlines()]
    random.Random(1337).shuffle(items)
    meta = dict(task_type=spec["icl_task_type"],num_fewshot=spec["num_fewshot"][0],
                continuation_delimiter=spec.get("continuation_delimiter"," "))
    assert meta["task_type"]=="multiple_choice" and len(items)==1221
    rows,vis = [],[]
    for i,item in enumerate(items):
        assert item["choices"]==list("ABCD")
        original = render(tok,items,i,meta)
        for r in range(4):
            q = rotate(item["query"],r)
            assert rotate(q,-r)==item["query"]
            items[i] = dict(item,query=q,gold=0)
            row = render(tok,items,i,meta)
            items[i] = dict(item,query=q,gold=3)
            assert render(tok,items,i,meta)==row
            items[i] = item
            assert r or row==original
            assert all(len(s)==j+1 and s[-1]==original[k][0][-1] for k,(s,j) in enumerate(row))
            s,j = row[0]
            assert all(a[:b]==s[:j] for a,b in row)
            visible = tok.decode(s[max(1,j-63):j])
            vis.append((q in visible,"\nChoices:\n" in visible,tuple(s[max(1,j-63):j])))
            rows.append(row)
    full,choices,windows = zip(*vis)
    full = np.array(full).reshape(-1,4).all(1)
    choices = np.array(choices).reshape(-1,4).all(1)
    print("PASS rotations, fixed candidates, gold isolation; full",full.sum(),"choices",choices.sum(),
          "identical",sum(len(set(windows[i:i+4]))==1 for i in range(0,len(rows),4)),flush=True)
    return rows,items,full,choices


def main(data,new=False):
    mx.set_cache_limit(32<<20)
    tok = restore(verified(data/"r78mix/bpe.json",BPE))
    rows,items,full,choices = inputs(data,tok)
    results = {}
    for arm in (("fast","E") if new else ("mix","cmfulrwXW","cmfulrwYZ","gpt")):
        if new:
            folder,file,digest = {
                "fast":("r80fast","fast.npz","0efd0684465920557151c3e771e65bd2f6402065a41904f99270f4142f1384b7"),
                "E":("r80full","E-75-final.npz","bb742dd237b0380b5d10e41a1616c28c7da6ac01ff932cc4575fd9acfa168c4e")
            }[arm]
            verified(data/folder/"bpe.json",BPE)
            p = mx.load(str(verified(data/folder/file,digest)))
        else:
            folder,digest = RUNS[arm]
        if arm=="gpt":
            import torch
            from nanochat.gpt import GPT,GPTConfig
            torch.set_num_threads(4)
            p = GPT(GPTConfig(sequence_len=64,vocab_size=1024,n_layer=2,n_embd=32,n_head=1,
                              n_kv_head=1,window_pattern="L"),pad_vocab_size_to=1)
            p.load_state_dict(torch.load(verified(data/folder/"gpt.pt",digest),
                                         map_location="cpu",weights_only=True))
            p.eval().requires_grad_(False)
        elif not new:
            p = mx.load(str(verified(data/folder/f"{arm}-final.npz",digest)))
        if arm=="E":
            engine = Inside(p,arm)
            verify_inside(engine)
        else:
            engine = Compact(p,"mix" if new else arm)
            preflight(tok,engine)
        s = np.array(scores(engine,rows)).reshape(-1,4,4)
        assert np.isfinite(s).all()
        winners = s.argmin(-1)
        if not new:
            assert (winners[:,0]==(2 if arm=="mix" else 0)).all()
        original = (winners-np.arange(4))%4
        gold = np.array([item["gold"] for item in items])
        hit = (original==gold[:,None]).mean(-1)
        results[arm] = hit
        confusion = np.zeros((4,4),dtype=int)
        np.add.at(confusion,((gold[:,None]+np.arange(4))%4,winners),1)
        gap = np.diff(np.sort(s,axis=-1)[...,:2],axis=-1)
        print(arm,"identity",int((winners[:,0]==gold).sum()),"hist",np.bincount(winners.ravel(),minlength=4),
              "balanced",hit.mean(),"ties",(gap==0).sum(),"mean_gap",gap.mean(),
              "fixed",np.all(winners==winners[:,:1],axis=1).sum(),
              "tracked",np.all(original==original[:,:1],axis=1).sum(),
              "hits",np.bincount((4*hit).astype(int),minlength=5),"confusion",confusion.tolist(),
              "by visibility",[(int(mask.sum()),float(hit[mask].mean())) for mask in
                               (full,choices&~full,~choices) if mask.any()],flush=True)
    stems = [i["query"].split("\nChoices:\n")[0].strip().casefold() for i in items]
    _,ids = np.unique(stems,return_inverse=True)
    counts = np.bincount(ids)
    for name in list(results)[1:]:
        ref = "fast" if new else "mix"
        delta = results[ref]-results[name]
        sums = np.bincount(ids,weights=delta)
        rng = np.random.default_rng(80)
        draws = rng.integers(len(counts),size=(2000,len(counts)))
        ci = np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975])
        print(ref,"minus",name,delta.mean(),ci,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:]==["new"])
