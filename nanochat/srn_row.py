"""R69: exact capped geometric marking and row-memory training."""
import torch
import mlx.core as mx
from .srn_geometric import Geometric, normalize


def mark(p,u):
    """Nonnegative occurrence counts, not a simplex-projected derivative."""
    eye = (torch.eye(p.shape[-1],dtype=p.dtype,device=p.device)
           if isinstance(p,torch.Tensor) else mx.eye(p.shape[-1]))
    tr = lambda x: x.mT if isinstance(x,torch.Tensor) else mx.swapaxes(x,-2,-1)
    s,h,levels = .5*eye,.5*p,[]
    for _ in range(5):
        levels.append((s,h))
        s,h = s+h@s,h@h
    direct = tr(s+h)@u
    a = b = u@tr(p)
    for s,h in reversed(levels):
        a,b = a+tr(h)@a,a@tr(s)+b@tr(h)+tr(h)@b
    return p*(direct+.5*b)


def protected(n,m,order,h):
    """Solve a-b*exp(L*d)-h*d=0; bracket from 0 to the GIS step."""
    a,b = n+.5,m+.5
    end = (a.log()-b.log())/order
    lo,hi = end.clamp_max(0),end.clamp_min(0)
    for _ in range(18):
        mid = (lo+hi)*.5
        pos = n-m-b*torch.expm1(order*mid)-h*mid > 0
        lo,hi = torch.where(pos,mid,lo),torch.where(pos,hi,mid)
    return torch.where(h==0,end,(lo+hi)*.5)


class Row(Geometric):
    def __init__(self,mode):
        super().__init__("base")
        assert mode in ("batch","quadratic","protected")
        self.mode = mode
        self.register_buffer("history",torch.zeros(86,1,dtype=torch.float64))

    def marked(self):
        p,_,d = self.outer()
        return mark(p,self.edge_counts.reshape_as(d)/d).reshape_as(self.edge_counts)

    def credit(self,W,aux):
        ids,prev,q,k,v,key,z,h,s,den,p,c,d,e,obs = aux
        f = W/obs
        final = (f[:,None,:]@d).squeeze(1)*e
        yes = mark(p,f[:,:,None]*e[:,None,:])
        proposal = (1-self.alpha)*mx.eye(self.d)+self.alpha*(q@h)
        no = yes.sum(-1,keepdims=True)*proposal*(1-s[:,None,:])/den
        # Split both types over the residual and the query route.
        weight = self.alpha*(yes+no)/proposal
        nq = q*(weight@mx.swapaxes(h,-2,-1)).sum(0)
        nh = q.T@weight
        extra = [mx.zeros((self.d,4)),nq,*self.prefix_credit(ids,prev,k,v,key,z,h,nh)]
        extra.extend(mx.zeros_like(v).at[ids.flatten()].add(t.sum(1)) for t in (yes,no))
        return final,extra

    def learn(self,y,step):
        stats = self.expected(y)
        edge = self.marked()
        eta = .1*(1+step/128)**(-.55)
        for w,n in zip((self.pi,self.t,self.s,self.query,self.value),
                       (stats[0],edge.sum(2),edge.sum(1).permute(2,0,1),stats[8],stats[9]),strict=True):
            w.lerp_(normalize(n+.001),eta)
        for w,n,m,L,H in ((self.b,stats[3],stats[5],4,self.history[:16]),
                          (self.gate,stats[4],stats[6],4,self.history[16:82]),
                          (self.key,stats[10],stats[11],1,self.history[82:])):
            z = w.log()
            z -= .5*(z.amax(-1,keepdim=True)+z.amin(-1,keepdim=True))
            if self.mode=="batch":
                z = (z+eta/L*((n+.5).log()-(m+.5).log())).clamp(-7,7)
            else:
                H.mul_(.99)
                if self.mode=="protected":
                    z = (z+eta*protected(n,m,L,H.float())).clamp(-7,7)
                H.add_(n.double().sum(1,keepdim=True)*(L/2))
                if self.mode=="quadratic":
                    z = z+(n-m)/H.float().clamp_min(1e-20)
            w.copy_(normalize(z.exp()) if w is not self.gate else (z-z.amax(-1,keepdim=True)).exp())
        yes,no = stats[12:14]
        self.accept.lerp_(((yes+.001)/(yes+no+.002)).clamp(.1,.9),eta)
        for name,w in self.named_buffers():
            if not torch.isfinite(w).all() or (w.min()<0 if name=="history" else w.min()<=0):
                raise ArithmeticError(name)
