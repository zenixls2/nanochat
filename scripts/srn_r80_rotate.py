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


def main(data):
    mx.set_cache_limit(32<<20)
    tok = restore(verified(data/"r78mix/bpe.json",BPE))
    rows,items,full,choices = inputs(data,tok)
    results = {}
    for arm in ("mix","cmfulrwXW","cmfulrwYZ","gpt"):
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
        else:
            p = mx.load(str(verified(data/folder/f"{arm}-final.npz",digest)))
        engine = Compact(p,arm)
        preflight(tok,engine)
        s = np.array(scores(engine,rows)).reshape(-1,4,4)
        assert np.isfinite(s).all()
        winners = s.argmin(-1)
        assert (winners[:,0]==(2 if arm=="mix" else 0)).all()
        original = (winners-np.arange(4))%4
        gold = np.array([item["gold"] for item in items])
        hit = (original==gold[:,None]).mean(-1)
        results[arm] = hit
        confusion = np.zeros((4,4),dtype=int)
        np.add.at(confusion,((gold[:,None]+np.arange(4))%4,winners),1)
        gap = np.diff(np.sort(s,axis=-1)[...,:2],axis=-1)
        print(arm,"hist",np.bincount(winners.ravel(),minlength=4),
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
        delta = results["mix"]-results[name]
        sums = np.bincount(ids,weights=delta)
        rng = np.random.default_rng(80)
        draws = rng.integers(len(counts),size=(2000,len(counts)))
        ci = np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975])
        print("Mix minus",name,delta.mean(),ci,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
