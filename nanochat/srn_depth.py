"""R55: depth-conditioned EM followed by entropy-regularized calibration."""
import torch
from .srn_query import Query


def gibbs(gain, temperature):
    if temperature <= 0 or not torch.isfinite(gain).all():
        raise ValueError("invalid exit fit")
    return (gain.double()/temperature).softmax(-1).float()


class Depth(Query):
    def __init__(self,*args):
        super().__init__(*args)
        self.clock.fill_(.25)
        self.running_loss = None

    def weighted(self,y,weights):
        assert weights.shape==(4,) and (weights>=0).all()
        torch.testing.assert_close(weights.sum(),torch.tensor(1.))
        saved = self.clock.clone()
        total,losses = None,[]
        try:
            for d,w in enumerate(weights):
                self.clock.zero_()
                self.clock[:,d] = 1
                counts = super().expected(y,depth_loss=True)
                losses.append(counts.pop())
                if total is None:
                    total = [a*w for a in counts]
                else:
                    for a,b in zip(total,counts,strict=True):
                        a.add_(b,alpha=float(w))
        finally:
            self.clock.copy_(saved)
        return total,torch.stack(losses)

    def expected(self,y,metal=True):
        assert metal
        counts,loss = self.weighted(y,self.clock[0].clone())
        if self.running_loss is None:
            self.running_loss = loss
        else:
            self.running_loss.lerp_(loss,.05)
        return counts

    def update(self,counts,avg,step):
        avg = super().update(counts,avg,step)
        self.clock.copy_(gibbs(-self.running_loss,1.))
        return avg

    def calibrate(self,batches):
        score = torch.zeros_like(self.clock,dtype=torch.float64)
        mass = torch.zeros_like(score[:,:1])
        for y in batches:
            x = y.roll(1,1)
            x[:,0] = self.bos
            _,forced,_,z,_ = self(x,diagnose=True)
            prior = forced[:,:,0].reshape(-1,self.d).double()
            ll = (forced*(self.b.T[y]/z)[:,:,None,:]).sum(-1).double().log()
            score += prior.T@(ll-ll[:,:,:1]).reshape(-1,4)
            mass += prior.sum(0)[:,None]
        assert (mass>0).all()
        gain = score/mass
        self.clock.copy_(gibbs(gain,.1))
        return gain
