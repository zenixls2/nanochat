"""Training split coverage and frozen likelihood diagnostics, no generation claims."""
from scripts.cfn_wiki import TRAIN,COUNT,tokens,digest,restore,load,cfn,mx,np,Path,sys
import hashlib
import re


def coverage(data,tok):
    phrases=["the capital of france is paris","paris is the capital of france",
             "paris , the capital of france","capital of france"]
    h=hashlib.sha256()
    n=0
    tail=""
    totals=np.zeros(len(phrases),int)
    windows=np.zeros(4,int)
    leftover=np.empty(0,"<u2")
    for i,pin in enumerate(TRAIN):
        path=data/f"wt103raw{i}.parquet"
        assert digest(path)==pin
        for a in tokens(path,tok):
            h.update(a[:max(0,COUNT-n)].tobytes())
            s=tail+tok.decode(a.tolist()).lower()
            totals+=[s.count(p)-tail.count(p) for p in phrases]
            tail=s[-80:]
            v=np.concatenate([leftover,a])
            end=len(v)//64*64
            leftover=v[end:]
            for j,row in enumerate(v[:end].reshape(-1,64)):
                t=tok.decode(row.tolist()).lower()
                if all(re.search(r"\b"+w+r"\b",t) for w in ("france","paris","capital")):
                    windows[int(n-n%64+j*64>=COUNT)]+=1
                    print("triple at",n-n%64+j*64,repr(t))
                if "capital of france" in t:
                    windows[2+int(n-n%64+j*64>=COUNT)]+=1
                    k=t.index("capital of france")
                    print("seen" if n-n%64+j*64<COUNT else "unused",repr(t[max(0,k-35):k+50]))
            n+=len(a)
    assert h.hexdigest()=="386e7df7074efeb941c78a0cbf7c1c05d8bbe113c57a3fda70d1acdc9e1093ff"
    print("PASS exact prefix",COUNT,"of",n,"fraction",COUNT/n,"full phrase counts",totals,
          "triple seen/unused, phrase seen/unused",windows,flush=True)


def score(z,tok,q,answer):
    prefix=[1015]+tok.encode(q)
    ids=tok.encode(" "+answer)
    assert prefix+ids==[1015]+tok.encode(q+" "+answer)
    # Each next-token distribution sees only preceding tokens.
    x=mx.array((prefix+ids[:-1]))[:,None]
    probs=np.asarray(cfn.predict(z,x)[0,len(prefix)-1:],float)
    assert np.allclose(probs.sum(1),1) and len(probs)==len(ids)
    for j in range(len(ids)):
        crop=cfn.predict(z,x[:len(prefix)+j],"scan")[0,-1]
        np.testing.assert_allclose(np.asarray(crop),probs[j],atol=1e-5,rtol=1e-4)
    return probs[np.arange(len(ids)),ids].prod()


def main(data):
    mx.set_cache_limit(48<<20)
    bpe=data/"r104full/bpe.json"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    tok=restore(bpe)
    cfg=cfn.config("r122")
    cfn.check(*cfg)
    coverage(data,tok)
    print("Paris pieces",[tok.decode([k]) for k in tok.encode(" Paris")])
    for name,pin in (("r122","f9c08279ffbe5b9711448846d216c8dadc6af32be82baab891cd0fb97b4dc408"),
                     ("r122wiki","d609b46d7f19ee3c9035fe9a30e9049bc389ac632765b7bcde25caf82659c484")):
        p=load(data,name,pin,cfn.initial(cfg[0]))
        z=cfn.expand(p,cfg[0])
        for template,subjects,answer in (("The capital of {} is",("France","Italy","Japan"),"Paris"),
                                         ("{} is the capital of",("Paris","Rome","Tokyo"),"France")):
            print(name,answer,[score(z,tok,template.format(s),answer) for s in subjects],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
