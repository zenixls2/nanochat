"""R56: diagonal plus prefix read, optional learned evidence tilt."""
import mlx.core as mx
import torch
from .srn_depth import Depth


class Residual(Depth):
    alpha = .125

    def __init__(self,*args,tilt=False):
        super().__init__(*args)
        if tilt:
            self.register_buffer("accept",torch.full_like(self.value,.5))

    def operators(self,h,token):
        read,back = super().operators(h,token)
        a = self.alpha
        def proposal(p):
            return (1-a)*p+a*read(p)
        def likelihood(u):
            return (1-a)*u+a*back(u)
        if not hasattr(self,"accept"):
            return proposal,likelihood
        s = self.accept[token]
        z = likelihood(s)
        return lambda p: proposal(p/z)*s,lambda u: likelihood(u*s)/z

    def inner(self,x,emission):
        ids = mx.array(x.T.contiguous().int().numpy())
        prev = mx.concatenate([ids[:1],ids[:-1]])
        Q,K,V,C = [mx.array(w.numpy()) for w in (self.query,self.key,self.value,self.clock)]
        key = K.T[prev]
        z = mx.cumsum(key,axis=0)
        H = mx.cumsum(key[...,None]*V[ids][:,:,None,:],axis=0)/z[...,None]
        H = H.reshape(-1,Q.shape[1],self.d)
        a = self.alpha
        def back(v):
            return (1-a)*v+a*((H*v[:,None,:]).sum(2)@Q.T)
        s,Z = 1.,1.
        if hasattr(self,"accept"):
            s = mx.array(self.accept.numpy())[ids.flatten()]
            Z = back(s)
        u = [emission.reshape(-1,self.d)]
        steps = getattr(self,"forced",3)
        if hasattr(self,"forced"):
            C = mx.broadcast_to((mx.arange(steps+1)==steps).astype(Q.dtype),(self.d,steps+1))
        for _ in range(steps):
            u.append(back(s*u[-1])/Z)
        obs = sum(v*C[:,d] for d,v in enumerate(u))
        return obs.reshape(emission.shape),(ids,prev,Q,K,V,C,key,z,H,u,obs,s,Z)

    def credit(self,W,aux):
        ids,prev,Q,K,V,C,key,z,H,u,obs,s,Z = aux
        f = W/obs
        depth = C*mx.stack([(f*v).sum(0) for v in u],axis=1)
        g = f*C[:,-1]
        nq,L = mx.zeros_like(Q),mx.zeros_like(H)
        yes,no = mx.zeros_like(f),mx.zeros_like(f)
        a = self.alpha
        def pass_mass(l,r):
            nonlocal nq,L
            b = a*(l@Q)
            nq = nq+a*(l.T@(H*r[:,None,:]).sum(2))
            L = L+b[...,None]*r[:,None,:]
            return (1-a)*l+(b[...,None]*H).sum(1)
        for d in reversed(range(len(u)-1)):
            accepted = pass_mass(g/Z,s*u[d])*s
            if hasattr(self,"accept"):
                yes = yes+accepted*u[d]
                no = no+pass_mass(g*u[d+1]/Z,1-s)*(1-s)
            g = f*C[:,d]+accepted
        extra = [depth,Q*nq,*self.prefix_credit(ids,prev,K,V,key,z,H,L)]
        if hasattr(self,"accept"):
            extra.extend(mx.zeros_like(V).at[ids.flatten()].add(t) for t in (yes,no))
        if hasattr(self,"forced"):
            # The forced objective fits no entrance clock.
            extra[0] = mx.zeros((self.d,4))
        return g*u[0],extra

    def update(self,counts,avg,step):
        if not hasattr(self,"accept"):
            return super().update(counts,avg,step)
        base,rates = (None,counts[12:]) if avg is None else avg
        if avg is not None:
            for t,c in zip(rates,counts[12:],strict=True):
                t.lerp_(c,(step+1)**-.6)
        yes,no = rates
        self.accept.copy_(((yes+.001)/(yes+no+.002)).clamp(.1,.9))
        return super().update(counts,base,step),rates
