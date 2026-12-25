import itertools
import torch
from nanochat.srn import SRN
from nanochat.srn_conditional import Conditional
from scripts.srn_checks import check_causal


def verify_conditional(mode):
    x = torch.tensor([[3, 0, 1]])
    y = torch.tensor([[0, 1, 2]])
    m = Conditional(4, 2, 2, 3, 3, mode)
    torch.testing.assert_close(m(x), SRN(4, 2, 2, 3)(x))
    m.gate.copy_(torch.linspace(.3, 2., m.gate.numel()).reshape_as(m.gate))
    check_causal(m, x)
    before = m(x)
    assert not torch.allclose(before, SRN(4, 2, 2, 3)(x))
    actual = m.expected(y)
    counts = [torch.zeros_like(a) for a in actual]
    total = 0.
    f = m.features(x)[0]
    D = (m.gate[None]**f[:, :, None]).prod(1)
    E = m.b[None]*D[:, None]
    E /= E.sum(-1, keepdim=True)
    for path in itertools.product(range(4), repeat=3):
        w = m.pi[path[0]].clone()
        for t, z in enumerate(path):
            w *= E[t, z%2, y[0,t]]
            if t:
                w *= m.operator()[path[t-1], z]
        counts[0][path[0]] += w
        for t, z in enumerate(path):
            i = z%2
            if t:
                k, j = divmod(path[t-1], 2)
                counts[1][k,j,i] += w
                counts[2][i,k,z//2] += w
            counts[3][i,y[0,t]] += w
            counts[4][:,y[0,t]] += w*f[t]
            counts[5][i] += w*E[t,i]
            counts[6] += w*f[t,:,None]*E[t,i]
        total += w
    torch.testing.assert_close((-m(x,y)*3).exp(), total)
    for a, b in zip(actual, counts, strict=True):
        torch.testing.assert_close(a, b/total, atol=2e-5, rtol=1e-4)
    m.maximize(actual, delta=0.)
    assert (-m(x,y)*3).exp() >= total-1e-6
    assert not torch.allclose(m(x), before)
    print("PASS conditional: flat parity, intervention, causal, 64 paths, N/M, ascent")


def diagnostics(model, val, bos, lengths):
    # Score the final position only. Keep BOS and most recent input fixed.
    x = val.roll(1, 1)
    x[:, 0] = bos
    changed = x.clone()
    changed[:, 1:-1] = x[:, 1:-1].flip(1)
    def predict(inputs):
        return torch.cat([model(b)[:, -1] for b in inputs.split(16)])
    a, b = predict(x), predict(changed)
    torch.testing.assert_close(a.exp().sum(-1), torch.ones(len(a)), atol=2e-5, rtol=1e-4)
    ids = val[:, -1:]
    delta = (a-b).gather(1, ids).sum()/lengths[ids].sum()/torch.log(torch.tensor(2.))
    s = torch.linalg.svdvals(a.double().exp())
    p = s/s.sum()
    print("diagnostic rows", len(a), "rank@1e-5", int((s>s[0]*1e-5).sum()),
          "entropy rank", float((-p*p.log()).sum().exp()), "reverse_delta_bpb", float(delta))
