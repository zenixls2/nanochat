"""R70 matched repairs on R69 base, no historical count tensors."""
import torch
from .srn import SRN, normalize
from .srn_row import Row
from .srn_residual import Residual


ARMS = ("control","freeze","single","deep","scale","local")


class Local(Row):
    def __init__(self,variant):
        super().__init__("batch")
        self.variant = variant
        self.level = ARMS.index(variant)
        self.forced = 16

    def operator(self):
        return SRN.operator(self) if self.level>=2 else super().operator()

    def marked(self):
        return self.edge_counts if self.level>=2 else super().marked()

    def inner(self,x,emission):
        if self.level>=3:
            return Residual.inner(self,x,emission)
        return super().inner(x,emission)

    def credit(self,W,aux):
        if self.level>=3:
            return Residual.credit(self,W,aux)
        return super().credit(W,aux)

    def reads(self,x):
        if self.level<3:
            return super().reads(x)
        g = (1-self.alpha)*torch.eye(self.d)+self.alpha*(self.query@self.memory_rows(x))
        p = normalize(g*self.accept[x][:,:,None,:])
        for _ in range(4):
            p = p@p
        return p

    def learn(self,y,step,depth=16,record=False):
        self.forced = depth
        stats = self.expected(y)
        edge = self.marked()
        eta = .1*(1+step/128)**(-.55)
        measurements = {}
        for w,n in zip((self.pi,self.t,self.s,self.query,self.value),
                       (stats[0],edge.sum(2),edge.sum(1).permute(2,0,1),stats[8],stats[9]),strict=True):
            candidate = normalize(n+.001)
            if self.level:
                candidate = torch.where(n.sum(-1,keepdim=True)>0,candidate,w)
            w.lerp_(candidate,eta)
        for name,w,n,m,L,H in (("B",self.b,stats[3],stats[5],4,self.history[:16]),
                               ("G",self.gate,stats[4],stats[6],4,self.history[16:82]),
                               ("K",self.key,stats[10],stats[11],1,self.history[82:])):
            old = w.log()
            z = old-.5*(old.amax(-1,keepdim=True)+old.amin(-1,keepdim=True))
            mass = m.double().sum(1,keepdim=True)
            rate,prior = eta,.5
            if self.level>=4:
                rate = 1. if L==4 else .5/(1+step)**.25
                prior = .001
            if self.variant=="local":
                H.mul_(.99)
                prior = prior+m*(H/mass.clamp_min(1e-30)).clamp_max(1).float()
                H.add_(mass)
            z = (z+rate/L*((n+prior).log()-(m+prior).log())).clamp(-7,7)
            candidate = normalize(z.exp()) if name!="G" else (z-z.amax(-1,keepdim=True)).exp()
            w.copy_(torch.where(mass>0,candidate,w) if self.level else candidate)
            if record:
                diff = w.log()-old
                diff -= diff.mean(1,keepdim=True)
                for label,mask in (("hit",n>0),("miss",n==0)):
                    if mask.any():
                        measurements[name+label] = float(diff[mask].square().mean().sqrt())
        yes,no = stats[12:14]
        target = ((yes+.001)/(yes+no+.002)).clamp(.1,.9)
        self.accept.lerp_(torch.where(yes+no>0,target,self.accept) if self.level else target,eta)
        for name,w in self.named_buffers():
            if not torch.isfinite(w).all() or (w.min()<0 if name=="history" else w.min()<=0):
                raise ArithmeticError(name)
        return measurements
