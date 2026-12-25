"""Fail closed before training; tiny reference independent of the EM recurrence."""
import itertools
import torch
from nanochat.srn import SRN
from nanochat.core_eval import forward_model
from nanochat.loss_eval import evaluate_bpb


def verify(metal, device="cpu"):
    if not __debug__:
        raise RuntimeError("checks require assertions")
    model = SRN(5, 2, 2, 3)
    x = torch.tensor([[4, 1, 2]])
    y = torch.tensor([[1, 2, 1]])
    counts = [torch.zeros_like(a) for a in (model.pi, model.t, model.s, model.b)]
    total = 0.
    for path in itertools.product(range(4), repeat=3):
        mass = model.pi[path[0]].clone()
        events = [(0, path[0])]
        for i, z in enumerate(path):
            k, j = divmod(z, 2)
            events.append((3, (j, y[0, i])))
            mass *= model.b[j, y[0, i]]
            if i:
                l, r = divmod(path[i-1], 2)
                mass *= model.t[l, r, j]*model.s[j, l, k]
                events.extend([(1, (l, r, j)), (2, (j, l, k))])
        for a, key in events:
            counts[a][key] += mass
        total += mass.item()
    model.to(device)
    x, y = x.to(device), y.to(device)
    before = model(x)
    close = lambda a,b: torch.testing.assert_close(a.cpu(), b.cpu(), atol=2e-5, rtol=1e-4)
    loss = model(x, y, "none")
    close((-loss.sum()).exp(), torch.tensor(total))
    ref, pred = forward_model(model, x)
    close(ref[:, :-1], loss[:, :-1])
    assert torch.equal(pred, before.argmax(-1))
    if not torch.distributed.is_initialized():
        bpb = evaluate_bpb(model, [(x, y)], 1, torch.ones(5, device=device).long())
        close(torch.tensor(2.**(-3*bpb)), torch.tensor(total))
    for a, b in zip(model.expected(y, metal), counts, strict=True):
        close(a, b/total)
    y2 = torch.cat([y, (y+1)%4])
    expected = model.expected(y2, metal)
    for a, b in zip(expected, model.expected(y2), strict=True):
        close(a, b)
    model.maximize(expected)
    assert not torch.allclose(before, model(x))
    check_causal(model, x)
    print("PASS SRN: 64 paths, likelihood, counts, CORE adapter, learned predictions")


@torch.no_grad()
def check_causal(model, x):
    changed = x.clone()
    changed[:, -1] = (x[:, -1]+1) % model(x).shape[-1]
    z = model(x)
    torch.testing.assert_close(z[:, :-1], model(changed)[:, :-1])
    y = x.roll(-1, 1)
    direct = -z.log_softmax(-1).gather(-1, y[..., None]).squeeze(-1)
    torch.testing.assert_close(direct, model(x, y, loss_reduction="none").reshape_as(y),
                               atol=1e-5, rtol=1e-5)
