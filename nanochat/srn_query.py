"""R54: EM over repeated reads of directed prefix pairs."""
import mlx.core as mx
import torch
from .srn import normalize
from .srn_conditional import Conditional


class Query(Conditional):
    def __init__(self,vocab,sites,controllers,length,bos,routes=4):
        super().__init__(vocab,sites,controllers,length,bos,"both")
        rng = torch.Generator().manual_seed(154)
        def init(name,n,m):
            self.register_buffer(name,normalize(torch.rand(n,m,generator=rng)**3+.01))
        init("query",sites,routes)
        init("key",routes,vocab)
        init("value",vocab,sites)
        self.register_buffer("clock",torch.tensor([.94,.03,.02,.01]).repeat(sites,1))

    def inner(self,x,emission):
        ids = mx.array(x.T.contiguous().int().numpy())
        prev = mx.concatenate([ids[:1],ids[:-1]])
        Q,K,V,C = [mx.array(w.numpy()) for w in (self.query,self.key,self.value,self.clock)]
        key = K.T[prev]
        z = mx.cumsum(key,axis=0)
        H = mx.cumsum(key[...,None]*V[ids][:,:,None,:],axis=0)/z[...,None]
        H = H.reshape(-1,Q.shape[1],self.d)
        u = [emission.reshape(-1,self.d)]
        for _ in range(3):
            u.append((H*u[-1][:,None,:]).sum(2)@Q.T)
        obs = sum(a*C[:,d] for d,a in enumerate(u))
        return obs.reshape(emission.shape),(ids,prev,Q,K,V,C,key,z,H,u,obs)

    def credit(self,W,aux):
        ids,prev,Q,K,V,C,key,z,H,u,obs = aux
        f = W/obs
        depth = C*mx.stack([(f*a).sum(0) for a in u],axis=1)
        g = f*C[:,3]
        nq,L = mx.zeros_like(Q),mx.zeros_like(H)
        for d in (2,1,0):
            b = g@Q
            nq = nq+g.T@(H*u[d][:,None,:]).sum(2)
            L = L+b[...,None]*u[d][:,None,:]
            g = f*C[:,d]+(b[...,None]*H).sum(1)
        return g*u[0],[depth,Q*nq,*self.prefix_credit(ids,prev,K,V,key,z,H,L)]

    def prefix_credit(self,ids,prev,K,V,key,z,H,L):
        back = mx.cumsum(L.reshape(*z.shape,self.d)/z[...,None],axis=0,reverse=True)
        v = (key[...,None]*back).sum(2)
        nv = V*mx.zeros_like(V).at[ids.flatten()].add(v.reshape(-1,self.d))
        def by_key(a):
            return mx.zeros_like(K.T).at[prev.flatten()].add((key*a).reshape(-1,K.shape[0])).T
        nk = by_key((back*V[ids][:,:,None,:]).sum(3))
        mk = by_key(mx.cumsum((L*H).sum(2).reshape(z.shape)/z,axis=0,reverse=True))
        return nv,nk,mk

    def unroll(self,depth):
        # Conditional.expected's optional inner-clock hook.
        return [depth]

    def update(self,counts,avg,step):
        stats = counts[:5]+counts[7:11]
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
        self.clock.copy_(normalize(avg[5]+torch.tensor([.094,.003,.002,.001])))
        self.query.copy_(normalize(avg[6]+.001))
        self.value.copy_(normalize(avg[7]+.001))
        # Current-batch numerator/denominator share the same old keys.
        ratio = (counts[10]+.001)/(counts[11]+.001)
        self.key.copy_(normalize((self.key*ratio.pow(.5/(1+step)**.25)).clamp_min(1e-10)))
        return avg

    def memory_rows(self,x):
        prev = torch.cat([x[:,:1],x[:,:-1]],1)
        key = self.key.T[prev]
        return (key[...,None]*self.value[x][:,:,None,:]).cumsum(1)/key.cumsum(1)[...,None]

    def operators(self,h,token):
        def read(a):
            return ((a@self.query)[...,None]*h).sum(1)
        def likelihood(u):
            return (h*u[:,None,:]).sum(2)@self.query.T
        return read,likelihood

    def forward(self,x,targets=None,loss_reduction="mean",diagnose=False):
        D = (self.features(x)@self.gate.log()).exp()
        Z = D@self.b.T
        H = self.memory_rows(x)
        A = self.operator()
        p = self.pi.expand(len(x),-1)
        rows,forced,usage = [],[],[]
        for t in range(x.shape[1]):
            prior = p.reshape(len(x),self.k,self.d).sum(1)
            read,likelihood = self.operators(H[:,t],x[:,t])
            dest = prior*self.clock[:,3]
            for d in (2,1,0):
                dest = read(dest)+prior*self.clock[:,d]
            rows.append(dest)
            if diagnose:
                states = [prior]
                for _ in range(3):
                    states.append(read(states[-1]))
                forced.append(torch.stack(states,1))
                usage.append(prior@self.clock)
            if t+1<x.shape[1]:
                u = self.b.T[x[:,t+1]]/Z[:,t]
                obs = u*self.clock[:,0]
                for d in (1,2,3):
                    u = likelihood(u)
                    obs = obs+u*self.clock[:,d]
                p = normalize(p*obs.repeat(1,self.k))@A
        lp = (((torch.stack(rows,1)/Z)@self.b)*D).log()
        if diagnose:
            return lp,torch.stack(forced,1),torch.stack(usage,1),Z,D
        if targets is None:
            return lp
        loss = -lp.gather(-1,targets.clamp_min(0)[...,None]).squeeze(-1)
        return loss.masked_fill(targets==-1,0) if loss_reduction=="none" else loss[targets!=-1].mean()
