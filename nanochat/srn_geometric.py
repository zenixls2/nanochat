"""R61 resolvents and batch-only damped EM, with causal prefix reads."""
import torch
import mlx.core as mx
from .srn import normalize, SRN
from .srn_conditional import Conditional
from .srn_nested import Nested


def geometric(p,eye):
    s,h = .5*eye,.5*p
    for _ in range(5):
        s,h = s+h@s,h@h
    c = s+h
    c = c/c.sum(-1,keepdims=True)
    return c,c@p


class Geometric(Nested):
    def __init__(self,arm="base"):
        super().__init__(arm)
        self.capture_edges = True

    def outer(self):
        p = SRN.operator(self) if self.arm=="base" else super().operator()
        c,d = geometric(p,torch.eye(len(p),dtype=p.dtype))
        return p,c,d

    def operator(self):
        return self.outer()[2]

    def reads(self,x):
        h = self.memory_rows(x)
        g = (1-self.alpha)*torch.eye(self.d,dtype=h.dtype)+self.alpha*(self.query@h)
        p = normalize(g*self.accept[x][...,None,:])
        return geometric(p,torch.eye(self.d,dtype=h.dtype))[1]

    def predict(self,x):
        gate = (self.features(x)@self.gate.log()).exp()
        z = gate@self.b.T
        read = self.reads(x)
        a = self.operator()
        p = self.pi.expand(len(x),-1)
        dest = []
        for t in range(x.size(1)):
            prior = p.view(len(x),self.k,self.d).sum(1)
            dest.append((prior[:,None,:]@read[:,t]).squeeze(1))
            if t+1<x.size(1):
                e = self.b.T[x[:,t+1]]/z[:,t]
                obs = (read[:,t]@e[...,None]).squeeze(-1)
                p = normalize(p*obs.repeat(1,self.k))@a
        return ((torch.stack(dest,1)/z)@self.b)*gate

    def forward(self,x):
        return self.predict(x).log()

    def expected(self,y,metal=True,*,depth_loss=False):
        return Conditional.expected(self,y,metal,depth_loss=depth_loss)

    def inner(self,x,emission):
        ids = mx.array(x.T.contiguous().int().numpy())
        prev = mx.concatenate([ids[:1],ids[:-1]])
        q,k,v,s = [mx.array(w.numpy()) for w in (self.query,self.key,self.value,self.accept)]
        key = k.T[prev]
        z = mx.cumsum(key,axis=0)
        h = (mx.cumsum(key[...,None]*v[ids][:,:,None,:],axis=0)/z[...,None]).reshape(-1,len(k),self.d)
        s = s[ids.flatten()]
        raw = ((1-self.alpha)*mx.eye(self.d)+self.alpha*(q@h))*s[:,None,:]
        den = raw.sum(-1,keepdims=True)
        p = raw/den
        c,d = geometric(p,mx.eye(self.d))
        e = emission.reshape(-1,self.d)
        obs = (d@e[...,None]).squeeze(-1)
        return obs.reshape(emission.shape),(ids,prev,q,k,v,key,z,h,s,den,p,c,d,e,obs)

    def credit(self,W,aux):
        ids,prev,q,k,v,key,z,h,s,den,p,c,d,e,obs = aux
        f = W/obs
        final = (f[:,None,:]@d).squeeze(1)*e
        l = 2*(f[:,None,:]@c).squeeze(1)
        r = (c@e[...,None]).squeeze(-1)
        source = l*(p@r[...,None]).squeeze(-1)
        def proposal(left,right):
            a = left/den.squeeze(-1)
            b = self.alpha*(a@q)
            target = ((1-self.alpha)*a+(b[:,None,:]@h).squeeze(1))*right
            nq = self.alpha*(a.T@(h@right[...,None]).squeeze(-1))
            return target,nq,b[...,None]*right[:,None,:]
        yes,yq,yh = proposal(l,s*r)
        no,nq,nh = proposal(source,1-s)
        extra = [mx.zeros((self.d,4)),q*(yq+nq),
                 *self.prefix_credit(ids,prev,k,v,key,z,h,yh+nh)]
        extra.extend(mx.zeros_like(v).at[ids.flatten()].add(t) for t in (yes,no))
        return final,extra

    def marked(self):
        p,c,d = self.outer()
        x = self.edge_counts.reshape_as(d)
        return (2*p*(c.T@(x/d)@c.T)).reshape_as(self.edge_counts)

    def update(self,counts,avg,step):
        raise RuntimeError("EMA disabled; use learn(y,step)")

    def learn(self,y,step):
        stats = self.expected(y)
        self.edge_counts = self.marked()
        edge = self.edge_counts
        extra,fields = [],[]
        if self.arm=="base":
            t,s = edge.sum(2),edge.sum(1).permute(2,0,1)
        else:
            t,s,extra = self.split()
            fields = [self.mix,self.common]
            if self.arm=="write":
                fields.append(self.feedback)
        eta = .1*(1+step/128)**(-.55)
        for w,n in zip([self.pi,self.t,self.s,self.query,self.value]+fields,
                       [stats[0],t,s,stats[8],stats[9]]+extra,strict=True):
            w.lerp_(normalize(n+.001),eta)
        for w,n,m,order in ((self.b,stats[3],stats[5],self.order),
                            (self.gate,stats[4],stats[6],self.order),
                            (self.key,stats[10],stats[11],1)):
            z = w.log()
            z -= .5*(z.amax(-1,keepdim=True)+z.amin(-1,keepdim=True))
            z = (z+eta/order*((n+.5).log()-(m+.5).log())).clamp(-7,7)
            w.copy_(normalize(z.exp()) if w is not self.gate else (z-z.amax(-1,keepdim=True)).exp())
        yes,no = stats[12:14]
        self.accept.lerp_(((yes+.001)/(yes+no+.002)).clamp(.1,.9),eta)
        if not all(torch.isfinite(w).all() and w.min()>0 for w in self.buffers()):
            raise ArithmeticError("invalid weight")
