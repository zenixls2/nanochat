"""R57: all-depth validation bound for frozen R56-M."""
from pathlib import Path
import sys
import torch
from nanochat.srn_residual import Residual
from scripts.srn_bpe import restore
from scripts.srn_mac import read,pair
from scripts.srn_checks import check_causal


class DoubleResidual(Residual):
    def features(self,x):
        return super().features(x).double()


def forward(m,v):
    # [depth,batch,time,site] observation vector. Independent filters.
    p = m.pi
    A = m.operator()
    bits = 0.
    for u in v.unbind(2):
        mass = p*u.repeat(1,1,m.k)
        scale = mass.sum(-1,keepdim=True)
        bits = bits-scale.squeeze(-1).log2()
        p = (mass/scale)@A
    return bits


def kernel(m,x):
    h = m.memory_rows(x).flatten(0,1)
    s = m.accept[x.flatten()]
    a = m.alpha
    z = (1-a)*s+a*((h*s[:,None,:]).sum(2)@m.query.T)
    def step(u):
        r = s*u
        return ((1-a)*r+a*((h*r[:,None,:]).sum(2)@m.query.T))/z
    return step


def check(m):
    x = torch.tensor([[m.bos,5,9,8],[m.bos,3,2,6]])
    check_causal(m,x)
    y = torch.tensor([[5,9,8,1],[3,2,6,7]])
    step = kernel(m,x)
    _,_,_,Z,D = m(x,diagnose=True)
    u = (m.b.T[y]/Z*D.gather(-1,y[...,None])).flatten(0,1)
    old = m.clock.clone()
    dense = matrices(m,x)
    torch.testing.assert_close(dense.sum(-1),torch.ones_like(u))
    assert (dense>0).all()
    for d in range(4):
        m.clock.zero_()
        m.clock[:,d] = 1
        expected = -m(x).gather(-1,y[...,None]).sum((1,2))/torch.log(torch.tensor(2.)).double()
        torch.testing.assert_close(forward(m,u.view(1,2,4,m.d))[0],expected)
        nxt = step(u)
        torch.testing.assert_close(nxt,(dense@u[...,None]).squeeze(2))
        assert (nxt.amax(1)<=u.amax(1)+1e-12).all()
        u = nxt
    m.clock.copy_(old)
    print("PASS causal dense powers, stochasticity and independent forced filters")


def matrices(m,x):
    ids = x.flatten()
    prev = torch.cat([x[:,:1],x[:,:-1]],1)
    k = m.key.T[prev]
    h = ((k[...,None]*m.value[x][:,:,None,:]).cumsum(1)/k.cumsum(1)[...,None]).flatten(0,1)
    B = (1-m.alpha)*torch.eye(m.d,dtype=h.dtype)+m.alpha*(m.query@h)
    P = B*m.accept[ids][:,None,:]
    return P/P.sum(2,keepdim=True)


@torch.inference_mode()
def load(root,bos):
    state = torch.load(root/"Residual.pt",weights_only=True)
    k,sites,_ = state["t"].shape
    assert (sites,k) in ((96,2),(16,5))
    m = DoubleResidual(1024,sites,k,64,bos,tilt=True)
    m.load_state_dict(state)
    m.double().eval()
    for t in (m.pi,m.t,m.s,m.query,m.key,m.value):
        t.div_(t.sum(-1,keepdim=True))
    return m


@torch.inference_mode()
def main(root):
    torch.set_num_threads(4)
    tok = restore(root/"bpe.json")
    bos = tok.get_bos_token_id()
    m = load(root,bos)
    check(m)
    text = read(root.parent,"validation").numpy().tobytes().decode()
    ids = torch.tensor(tok.encode(text))
    sizes = torch.tensor([len(tok.decode_single_token_bytes(i)) for i in range(bos)])
    end = int((sizes[ids].cumsum(0)<=65536).sum())//64*64
    val = ids[:end].view(-1,64)
    size = sizes[val].sum()
    assert int(size)==65405 and len(val)==414
    limit = 144
    scores,bounds,mix = [],[],[]
    for y in val.split(8):
        x,_ = pair(y,bos)
        P = matrices(m,x)
        common = P.amin(1).sum(1)
        mix.append((-torch.log(torch.tensor(100.,dtype=P.dtype))/torch.log1p(-common)).ceil())
        del P
        step = kernel(m,x)
        D = (m.features(x).double()@m.gate.log()).exp()
        u = (m.b.T[y]/(D@m.b.T)*D.gather(2,y[...,None])).flatten(0,1)
        rows = [u]
        for _ in range(limit):
            u = step(u)
            rows.append(u)
        v = torch.stack(rows).view(limit+1,len(x),64,m.d)
        scores.append(forward(m,v))
        bounds.append(-v.amax(3).log2().sum(2))
    score,bound = [torch.cat(t,1).sum(1)/size for t in (scores,bounds)]
    assert (score>=bound-1e-10).all() and (bound.diff()>=-1e-10).all()
    print("1% TV sufficient depths [min,median,p90,max]",torch.cat(mix).quantile(
        torch.tensor([0.,.5,.9,1.],dtype=torch.double)).tolist())
    print("depth BPB lower-bound-all-later")
    for i in range(limit+1):
        print(i,round(score[i].item(),8),round(bound[i].item(),8))
    later = (bound>score.min()+1e-7).nonzero()
    print("best",score.argmin().item(),"excluded from",int(later[0,0]) if len(later) else None)


if __name__=="__main__":
    main(Path(sys.argv[1]))
