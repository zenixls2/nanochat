"""R26: observed-context transitions, marginalized branch and coordinate."""
import torch
from .srn import normalize
from .srn_conditional import Conditional


class Dynamic(Conditional):
    lags = (0, 1, 8, 32)

    def __init__(self, vocab, sites, controllers, length, bos, rank=32):
        super().__init__(vocab, sites, controllers, length, bos, "both")
        rng = torch.Generator().manual_seed(87)
        self.register_buffer("route", torch.tensor([.60,.16,.10,.08,.06]))
        for name, shape in (("u",(vocab, rank)), ("v",(rank, sites*controllers))):
            self.register_buffer(name, normalize(torch.rand(shape, generator=rng)**4+.001))

    def context(self, tokens):
        ix = torch.stack([torch.nn.functional.pad(tokens, (lag,0), value=self.bos)
                          [:,:tokens.shape[1]] for lag in self.lags], -1)
        return ix, (self.u[ix]*self.route[None,None,1:,None]).sum(2) @ self.v

    def update(self, counts, avg, step, shrink=True):
        stats = counts[:5]+counts[7:]
        if avg is None:
            avg = stats
        else:
            for a,b in zip(avg, stats, strict=True):
                a.lerp_(b, (step+1)**-.6)
        expected = []
        for a,m in zip(avg[3:5], counts[5:7], strict=True):
            mass = m.sum(-1, keepdim=True)
            expected.append(torch.where(mass>0, m*(a.sum(-1,keepdim=True)/mass.clamp_min(1e-30)), a))
        self.maximize(avg[:5]+expected)
        if shrink:
            self.gate.pow_(.997)
        for w,n in zip((self.route,self.u,self.v), avg[5:], strict=True):
            w.copy_(normalize(n+.001))
        return avg


def repeat(M, c, steps):
    """Compile repeated identical affine transitions for a row-vector belief."""
    if steps < 0:
        raise ValueError("negative depth")
    P, q = torch.eye(len(M), dtype=M.dtype, device=M.device), torch.zeros_like(c)
    while steps:
        if steps & 1:
            P, q = P@M, q@M+c
        steps >>= 1
        M, c = M@M, c@M+c
    return P, q
