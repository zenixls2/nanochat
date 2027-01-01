"""Gate/value intervention on frozen R204, training suffix only."""
import json
from scripts.cfn182 import suffix,load,cf,predict,mx,np,torch,Path,sys


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    m=cf.partition(data,"r204full")
    assert m==(data/"r204full/head.bits").read_bytes()
    cf.check(m,True,False)
    p=load(data,"r204full","988940a992938f64f9f75d6dd95bd44a4d7279ef799bc2cca44cac3c419b14b5",cf.initial(m))
    z=cf.expand(p,m)
    a,b=suffix(data,342,1)[:,:,0].transpose(1,0,2)
    sizes=np.array([len(bytes.fromhex(s)) for s in json.loads((data/"r95full/bpe.json").read_text())])
    assert len(sizes)==1015 and sizes.min()>0
    def inputs(rows):
        return mx.array(np.column_stack([np.full(len(rows),1015,"i"),rows[:,:-1]]).T)
    @mx.compile
    def model(x,gv):
        return predict(dict(z,gate_value=gv/16.),x)
    arms=[(4,4),(5,3),(3,5),(5,5),(3,3)]
    x=inputs(a[:8])
    ref=predict(z,x)
    for pair in arms:
        gv=mx.array(pair,mx.float32)
        pr=model(x,gv)
        cf.compare(pr.sum(-1),mx.ones_like(pr[...,0]),6e-6,0)
        cf.compare(pr[:,:32],model(mx.concatenate([x[:32],(x[32:]+5)%1015]),gv)[:,:32],1e-5,0)
        if pair[0]==pair[1]:
            cf.compare(pr,predict(dict(z,cascade=gv[0]/16),x),1e-5,1e-4)
        if pair!=(4,4):
            assert mx.max(mx.abs(pr-ref)).item()>1e-5
    print("PASS shifted suffix, parity, causal intervention, uniform controls")
    def bits(rows,pair):
        result=[]
        for i in range(0,len(rows),18):
            t=rows[i:i+18]
            pr=model(inputs(t),mx.array(pair,mx.float32))
            prob=mx.take_along_axis(pr,mx.array(t[...,None]),-1)
            result.extend(-np.log2(np.asarray(prob,dtype=float)).sum((1,2)))
        assert np.isfinite(result).all()
        return np.array(result)
    scores=np.array([bits(a,pair).sum()/sizes[a].sum() for pair in arms])
    print("A",list(zip(arms,scores.tolist())))
    j=int(scores.argmin())
    if j not in (1,2):
        print("STOP no equal-sum winner; B unscored")
        return
    other=3+int(scores[3:].argmin())
    idx=np.random.default_rng(205).integers(len(b),size=(10000,len(b)))
    win=bits(b,arms[j])
    den=sizes[b].sum(1)
    for k in (0,other):
        delta=win-bits(b,arms[k])
        print("B",arms[j],"minus",arms[k],delta.sum()/den.sum(),"upper",
              np.quantile(delta[idx].sum(1)/den[idx].sum(1),.975))


if __name__=="__main__":
    main(Path(sys.argv[1]))
