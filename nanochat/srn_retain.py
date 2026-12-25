"""Query-dependent identity or factored recurrent transition."""
import torch
from .srn import normalize
from .srn_conditional import Conditional


class Retain(Conditional):
    lags = (0,1,8,32)

    def __init__(self, vocab, sites, controllers, length, bos, rank=32):
        super().__init__(vocab,sites,controllers,length,bos,"both")
        rng = torch.Generator().manual_seed(87)
        self.register_buffer("lag",torch.full((4,),.25))
        self.register_buffer("u",normalize(torch.rand(vocab,rank,generator=rng)**4+.001))
        p = .01+.08*torch.rand(rank,sites*controllers,generator=rng)
        self.register_buffer("hold",torch.stack([1-p,p],-1))

    def context(self,tokens):
        ix = torch.stack([torch.nn.functional.pad(tokens,(lag,0),value=self.bos)
                          [:,:tokens.shape[1]] for lag in self.lags],-1)
        return ix,(self.u[ix]*self.lag[None,None,:,None]).sum(2) @ self.hold[:,:,1]

    def update(self,counts,avg,step):
        stats = counts[:5]+counts[7:]
        if avg is None:
            avg = stats
        else:
            for a,b in zip(avg,stats,strict=True):
                a.lerp_(b,(step+1)**-.6)
        expected = []
        for a,m in zip(avg[3:5],counts[5:7],strict=True):
            mass = m.sum(-1,keepdim=True)
            expected.append(torch.where(mass>0,m*(a.sum(-1,keepdim=True)/mass.clamp_min(1e-30)),a))
        self.maximize(avg[:5]+expected)
        for w,n in zip((self.lag,self.u,self.hold),avg[5:],strict=True):
            w.copy_(normalize(n+.001))
        return avg
