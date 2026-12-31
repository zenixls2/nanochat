"""R133 with dense-coordinate Adam moments on the Walsh maps only."""
from pathlib import Path
import sys
import mlx.core as mx
from scripts import cfn107 as cf
from scripts.cfn105_train import train,shared,compare
from nanochat.cfn_grouped import Grouped,expand,loss,rate,adam_update


def pull(p,mode,g):
    def dot(w):
        z=expand(w,mode)
        return sum((z[k]*a).sum() for k,a in g.items())
    return mx.grad(dot)(p)


def gradients(p,mode,x,y):
    z=expand(p,mode)
    value,g=mx.value_and_grad(loss)(z,x,y)
    plain=pull(p,mode,{k:a for k,a in g.items() if k not in p or p[k].ndim!=3})
    return value,{k:g[k] if a.ndim==3 else plain[k] for k,a in p.items()}


class Projected(Grouped):
    def __init__(self,mode):
        super().__init__(mode,True)
        z=expand(self.params,mode)
        self.m={k:mx.zeros_like(z[k] if a.ndim==3 else a) for k,a in self.params.items()}
        self.v=self.m.copy()

    def build(self,depth):
        @mx.compile
        def step(p,m,v,x,unused,y,lr,c1,c2):
            value,g=gradients(p,self.multi,x,y)
            direction,first,second=adam_update({k:mx.zeros_like(a) for k,a in m.items()},
                                               m,v,g,mx.array(-1.),c1,c2)
            projected=pull(p,self.multi,{k:direction[k] for k,a in p.items() if a.ndim==3})
            eta=rate(lr,True)
            new={k:a-eta*(projected[k] if a.ndim==3 else direction[k]) for k,a in p.items()}
            return value,new,first,second
        return step


def check(mode):
    cf.check(mode,True)
    net=Projected(mode)
    p=net.params.copy()
    mx.random.seed(135)
    for k in ("out","other","gateproj"):
        p[k]=.04*mx.random.normal(p[k].shape)
    maps=[k for k,a in p.items() if a.ndim==3]
    z=expand(p,mode)
    back=pull(p,mode,{k:z[k] for k in maps})
    for k in maps:
        compare(back[k],p[k],1e-6,1e-6)
    x,d,y=cf.fixture()
    lr,c1,c2=map(mx.array,(.005,.1,.001))
    value,g=gradients(p,mode,x,y)
    adj=pull(p,mode,{k:g[k] for k in maps})
    base=Grouped(mode,True)
    ref,control,_,_=base.build(4)(p,base.m,base.v,x,d,y,lr,c1,c2)
    compare(value,ref,2e-5,0)
    compressed={k:adj[k] if k in maps else a for k,a in g.items()}
    same=adam_update(p,base.m,base.v,compressed,rate(lr,True),c1,c2)[0]
    # Use the same uncompiled arithmetic for tiny gradients near Adam epsilon.
    true=mx.grad(lambda w:loss(expand(w,mode),x,y))(p)
    for k in p:
        compare(compressed[k],true[k],1e-6,1e-4)
        compare(same[k],control[k],1e-4,1e-4)
    _,new,m,v=net.build(4)(p,net.m,net.v,x,d,y,lr,c1,c2)
    for k in p:
        compare(m[k],.1*g[k],1e-6,1e-4)
        compare(v[k],.001*g[k]**2,1e-7,1e-4)
    delta=expand({k:p[k]-new[k] for k in p},mode)
    residual={k:delta[k]-rate(lr,True)*(m[k]/c1)/(mx.sqrt(v[k]/c2)+1e-8) for k in maps}
    err=pull(p,mode,residual)
    for k in maps:
        compare(err[k],mx.zeros_like(p[k]),1e-6,0)
    assert mx.max(mx.abs(new["glu0"]-control["glu0"])).item()>1e-5
    print("PASS projected Adam isometry, compressed control, moments and orthogonal residual",
          len(maps),"maps; moment bytes",8*sum(a.size for a in m.values()),flush=True)


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    mode=cf.partition(data,"r133")
    train(data,out,lambda:Projected(mode),lambda:check(mode),48000,
          lambda p,*args:cf.measure(p,*args,multi=mode),prepare_data=shared)
    (out/"head.bits").write_bytes(mode)
