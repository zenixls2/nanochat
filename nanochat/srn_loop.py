"""Two clocks: one auxiliary anchored chain per observed token."""
import mlx.core as mx
import torch
from .srn import normalize
from .srn_conditional import Conditional


class Loop(Conditional):
    depth_bits = 3

    def __init__(self,vocab,sites,controllers,length,bos,memory=False):
        super().__init__(vocab,sites,controllers,length,bos,"both")
        rng = torch.Generator().manual_seed(145)
        self.register_buffer("q",normalize(torch.rand(sites,sites,generator=rng)**3+.01))
        self.register_buffer("clock",torch.tensor([.5,.5]))
        self.memory = memory
        if memory:
            self.register_buffer("read",normalize(torch.rand(sites,5,generator=rng)+torch.tensor([36.,0,0,0,0])))
            self.register_buffer("value",normalize(torch.rand(vocab,sites,generator=rng)**3+.01))

    def kernel(self,history=None):
        m = self.clock[0]*self.q
        c = self.clock[1]*torch.eye(self.d)
        for _ in range(self.depth_bits):
            if history is not None:
                history.append((m,c))
            m,c = m@m,c@m+c
        return m+c

    def unroll(self,D):
        history = []
        self.kernel(history)
        F,G = D,D
        for m,c in reversed(history):
            F,G = F@m.T+m.T@F+c.T@G,G@m.T+G
        # Restore expected draws before the last reset. They disappear
        # from the stochastic affine forward identity, but count in EM.
        eye = torch.eye(self.d)
        power,prior = eye,eye
        last,priors = [],[]
        for _ in range(1<<self.depth_bits):
            last.append(self.clock[1]*(D*power).sum(1))
            priors.append(prior)
            power,prior = power@m,prior@m+c
        waiting = torch.zeros(self.d)
        occupancy = torch.zeros_like(waiting)
        for mass,prior in zip(last,reversed(priors),strict=True):
            occupancy += waiting@prior
            waiting += mass
        adv = (F+occupancy[:,None])*m
        return [adv,torch.stack([adv.sum(),(G*c).sum()+self.clock[1]*occupancy.sum()])]

    def inner(self,x,emission):
        e = emission.reshape(-1,self.d)
        K = mx.array(self.kernel().numpy())
        base = e@K.T
        if not self.memory:
            return base.reshape(emission.shape),(e,K,base)
        ids = mx.array(x.T.contiguous().int().numpy())
        key = 1.+7.*((ids%4)[...,None]==mx.arange(4))
        z = mx.cumsum(key,axis=0)
        V,U = mx.array(self.value.numpy()),mx.array(self.read.numpy())
        H = mx.cumsum(key[...,None]*V[ids][:,:,None,:],axis=0)/z[...,None]
        H = H.reshape(-1,4,self.d)
        he = (H*e[:,None,:]).sum(2)
        obs = base*U[:,0]+he@U[:,1:].T
        return obs.reshape(emission.shape),(e,K,obs,ids,key,z,V,U,H,he,base)

    def credit(self,W,aux):
        e,K,obs = aux[:3]
        f = W/obs
        if not self.memory:
            return e*(f@K),[f.T@e]
        ids,key,z,V,U,H,he,base = aux[3:]
        a = f*U[:,0]
        b = f@U[:,1:]
        dest = e*(a@K+(b[...,None]*H).sum(1))
        router = U*mx.concatenate([(f*base).sum(0)[:,None],f.T@he],axis=1)
        future = (b[...,None]*e[:,None,:]).reshape(*ids.shape,4,self.d)/z[...,None]
        src = (key[...,None]*mx.cumsum(future,axis=0,reverse=True)).sum(2)
        value = V*mx.zeros_like(V).at[ids.flatten()].add(src.reshape(-1,self.d))
        return dest,[a.T@e,router,value]

    def forward(self,x,targets=None,loss_reduction="mean",anchors=False):
        D = (self.features(x)@self.gate.log()).exp()
        Z = D@self.b.T
        K,A = self.kernel(),self.operator()
        p = self.pi.expand(len(x),-1)
        if self.memory:
            key = 1.+7.*((x%4)[...,None]==torch.arange(4))
            H = (key[...,None]*self.value[x][:,:,None,:]).cumsum(1)/key.cumsum(1)[...,None]
        rows,priors = [],[]
        for t in range(x.shape[1]):
            prior = p.reshape(len(x),self.k,self.d).sum(1)
            if anchors:
                priors.append(prior)
            if self.memory:
                dest = (prior*self.read[:,0])@K+((prior@self.read[:,1:])[...,None]*H[:,t]).sum(1)
            else:
                dest = prior@K
            rows.append(dest)
            if t+1<x.shape[1]:
                e = self.b.T[x[:,t+1]]/Z[:,t]
                obs = e@K.T
                if self.memory:
                    obs = obs*self.read[:,0]+(H[:,t]*e[:,None,:]).sum(2)@self.read[:,1:].T
                p = normalize(p*obs.repeat(1,self.k))@A
        if anchors:
            return priors[-1]
        lp = (((torch.stack(rows,1)/Z)@self.b)*D).log()
        if targets is None:
            return lp
        loss = -lp.gather(-1,targets.clamp_min(0)[...,None]).squeeze(-1)
        loss.masked_fill_(targets==-1,0)
        return loss if loss_reduction=="none" else loss.sum()/targets.ne(-1).sum().clamp_min(1)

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
        weights = [self.q,self.clock]
        if self.memory:
            weights.extend([self.read,self.value])
        for w,n in zip(weights,avg[5:],strict=True):
            w.copy_(normalize(n+.001))
        return avg
