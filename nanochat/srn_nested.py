"""R68. Only change the outer edge law; keep R59 inner EM intact."""
from itertools import product, islice
import torch
from .srn import normalize
from .srn_residual import Residual
from .srn_conditional import Conditional


class Nested(Residual):
    def __init__(self, arm="base"):
        super().__init__(1024,16,5,64,1015,tilt=True)
        self.running_loss = torch.zeros(4)
        if arm not in ("base","shared","write"):
            raise ValueError(arm)
        self.arm = arm
        self.capture_edges = arm!="base"
        if self.capture_edges:
            self.register_buffer("mix",torch.tensor([[.75,.25]]*self.k))
            self.register_buffer("common",self.t.mean(1))
            if arm=="write":
                self.register_buffer("feedback",self.s.mean(1))

    def terms(self):
        a = super().operator().reshape(self.k,self.d,self.k,self.d)
        switch = (self.feedback[None,:,:,None] if self.arm=="write"
                  else self.s.permute(1,2,0)[:,None])
        b = self.common[:,None,None,:]*switch
        return a*self.mix[:,0,None,None,None],b*self.mix[:,1,None,None,None]

    def operator(self):
        if not self.capture_edges:
            return super().operator()
        a,b = self.terms()
        return (a+b).reshape(self.k*self.d,-1)

    def split(self):
        a,b = self.terms()
        x = self.edge_counts
        left,right = (x*(t/(a+b)) for t in (a,b))
        extra = [torch.stack([z.sum((1,2,3)) for z in (left,right)],1),right.sum((1,2))]
        if self.arm=="write":
            extra.append(right.sum((0,3)))
        s = left if self.arm=="write" else x
        return left.sum(2),s.sum(1).permute(2,0,1),extra

    def learn(self,y,depth,avg,i):
        self.forced = depth
        counts = Conditional.expected(self,y)
        del self.forced
        if not self.capture_edges:
            return self.update(counts,avg,i)
        counts[1],counts[2],extra = self.split()
        old,ema = (None,extra) if avg is None else avg
        if avg is not None:
            for a,b in zip(ema,extra,strict=True):
                a.lerp_(b,(i+1)**-.6)
        fields = [self.mix,self.common]
        if self.arm=="write":
            fields.append(self.feedback)
        for w,n in zip(fields,ema,strict=True):
            w.copy_(normalize(n+.001))
        return self.update(counts,old,i),ema


@torch.no_grad()
def future(m,prefix,chunk=16):
    """Next-token forecast with arbitrary None gaps, conditioned on known suffix."""
    from scripts.srn_adaptive import run
    if len(prefix)>=64 or any(v is not None and not 0<=v<1024 for v in prefix):
        raise ValueError("outside R59 row")
    gaps = [i for i,v in enumerate(prefix) if v is None]
    paths = product(range(1024),repeat=len(gaps))
    accum = torch.full((1024,),-torch.inf,dtype=torch.float64)
    while batch:=list(islice(paths,chunk)):
        x = torch.tensor([[m.bos]+[0 if v is None else v for v in prefix]]*len(batch))
        if gaps:
            x[:,[i+1 for i in gaps]] = torch.tensor(batch)
        p = (m.predict(x) if hasattr(m,"predict") else run(m,x,16)[0]).double()
        logw = p[:,:-1].gather(2,x[:,1:,None]).log().sum(1)
        accum = torch.logaddexp(accum,(logw+p[:,-1].log()).logsumexp(0))
    return accum.softmax(0)
