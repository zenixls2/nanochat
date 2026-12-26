"""R72: full site mass and a causal signed vector per site."""
import mlx.core as mx
import torch
from .srn_local import Local


def tilt(base, offset, lib):
    top = offset.amax(-1,keepdim=True) if lib is torch else offset.max(-1,keepdims=True)
    a = lib.exp(offset-top)
    raw = base*a
    z = raw.sum(-1)[...,None]
    return raw/z,base*(1-a)/z


class Vector(Local):
    def __init__(self,width=32):
        super().__init__("deep")
        if width not in (4,32):
            raise ValueError("expected 4 or 32 signed coordinates per site")
        # Conditional.width is the BPE gate radix, independent of state width.
        self.vector_width = width

    def layers(self,x,lib,depth):
        ids = x.T.contiguous()
        prev = torch.cat([ids[:1],ids[:-1]])
        Q,K,V,S = self.query,self.key,self.value,self.accept
        if lib is mx:
            ids,prev = (mx.array(w.int().numpy()) for w in (ids,prev))
            Q,K,V,S = (mx.array(w.numpy()) for w in (Q,K,V,S))
        s = S[ids]
        h = lib.zeros((*ids.shape,self.d,self.vector_width))
        banks = self.vector_width//Q.shape[1]
        gain = (lib.arange(banks)+.5)/banks+.5
        eye = lib.eye(self.d)
        for _ in range(depth):
            grouped = h.reshape(*h.shape[:-1],banks,Q.shape[1])
            query_offset = grouped.mean(-2)
            key_offset = (grouped*gain[:,None]).mean(-2).mean(-2)
            q,rq = tilt(Q,query_offset,lib)
            key = K.T[prev]*lib.exp(key_offset)
            v,rv = tilt(V[ids],h.mean(-1),lib)
            z = lib.cumsum(key,0)
            H = lib.cumsum(key[...,None]*v[...,None,:],0)/z[...,None]
            raw = ((1-self.alpha)*eye+self.alpha*(q@H))*s[...,None,:]
            den = raw.sum(-1)
            p = raw/den[...,None]
            drive = 4*(s-.5)[...,None]*(1+4*q)
            impulse = (drive[...,None,:]*gain[:,None]).reshape(h.shape)
            h = lib.tanh(.5*h+.5*(p@h)+impulse)
            yield p,h,(q,rq,key,v,rv,z,H,den,s,ids,prev)

    def vector_trace(self,x,prior,depth=16):
        """Yield (signed vectors, probabilities) at each position and depth."""
        for p,h,_ in self.layers(x,torch,depth):
            prior = (prior.unsqueeze(-2)@p.transpose(0,1)).squeeze(-2)
            yield h.transpose(0,1),prior

    def reads(self,x):
        out = torch.eye(self.d).expand(*x.T.shape,self.d,self.d)
        for p,_,_ in self.layers(x,torch,self.forced):
            out = out@p
        return out.transpose(0,1)

    def inner(self,x,emission):
        layers = [(p,aux) for p,_,aux in self.layers(x,mx,self.forced)]
        u = [emission]
        for p,_ in reversed(layers):
            u.append((p@u[-1][...,None]).squeeze(-1))
        return u[-1],(layers,u[::-1])

    def credit(self,W,aux):
        layers,u = aux
        f = W.reshape(u[0].shape)/u[0]
        nq = mx.zeros(self.query.shape)
        nk = mk = mx.zeros(self.key.shape)
        nv = yes = no = mx.zeros(self.value.shape)
        for l,(p,parts) in enumerate(layers):
            q,rq,key,v,rv,z,H,den,s,ids,prev = parts
            # Combine accepted and rejected proposals before the prefix scan.
            a = f/den
            right = s*u[l+1]
            fail = a*u[l]
            b = self.alpha*(a[...,None,:]@q).squeeze(-2)
            c = self.alpha*(fail[...,None,:]@q).squeeze(-2)
            proposal = (1-self.alpha)*a+(b[...,None,:]@H).squeeze(-2)
            rejected = (1-self.alpha)*fail+(c[...,None,:]@H).squeeze(-2)
            def scatter(t):
                return mx.zeros_like(nv).at[ids.flatten()].add(t.reshape(-1,self.d))
            yes = yes+scatter(proposal*right)
            no = no+scatter(rejected*(1-s))
            L = b[...,None]*right[...,None,:]+c[...,None]*(1-s)[...,None,:]
            qr = (H*right[...,None,:]).sum(-1)
            qf = (H*(1-s)[...,None,:]).sum(-1)
            n = self.alpha*q*(a[...,None]*qr[...,None,:]+fail[...,None]*qf[...,None,:])
            nq = nq+(n+n.sum(-1)[...,None]*rq).sum((0,1))
            back = mx.cumsum(L/z[...,None],axis=0,reverse=True)
            nc = v*(key[...,None]*back).sum(-2)
            nv = nv+scatter(nc+nc.sum(-1)[...,None]*rv)
            def keys(t):
                return mx.zeros_like(nk.T).at[prev.flatten()].add((key*t).reshape(-1,key.shape[-1])).T
            nk = nk+keys((back*v[...,None,:]).sum(-1))
            mk = mk+keys(mx.cumsum((L*H).sum(-1)/z,axis=0,reverse=True))
            f = (f[...,None,:]@p).squeeze(-2)
        return (f*u[-1]).reshape(W.shape),[mx.zeros((self.d,4)),nq,nv,nk,mk,yes,no]
