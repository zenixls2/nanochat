"""Discrete joint SRN. All learned quantities are row-stochastic buffers."""
import torch
from torch import nn


def normalize(x):
    return x / x.sum(-1, keepdim=True)


class SRN(nn.Module):
    def __init__(self, vocab, sites, controllers, length, seed=42):
        super().__init__()
        self.max_seq_len = length
        self.k, self.d = controllers, sites
        rng = torch.Generator(device="cpu").manual_seed(seed)
        for key, shape in dict(pi=(controllers*sites,), t=(controllers, sites, sites),
                               s=(sites, controllers, controllers), b=(sites, vocab)).items():
            self.register_buffer(key, normalize(torch.rand(shape, generator=rng)**3 + .01))

    def operator(self):
        return (self.t[:, :, None, :] * self.s.permute(1, 2, 0)[:, None]).reshape(
            self.k*self.d, -1)

    def get_device(self):
        return self.pi.device

    def forward(self, x, targets=None, loss_reduction="mean"):
        # The first input is BOS. Every later prediction sees only x through t.
        p = self.pi.expand(len(x), -1)
        A = self.operator()
        rows = []
        for i in range(x.shape[1]):
            if i:
                obs = self.b.T[x[:, i]].repeat(1, self.k)
                p = normalize(p * obs) @ A
            rows.append(p.view(len(x), self.k, self.d).sum(1))
        prior = torch.stack(rows, 1)
        if targets is None:
            return (prior @ self.b).log()
        loss = -(prior * self.b.T[targets.clamp_min(0)]).sum(-1).log()
        mask = targets != -1
        loss = loss.masked_fill(~mask, 0)
        return loss if loss_reduction == "none" else loss.sum()/mask.sum().clamp_min(1)

    def expected(self, y, metal=False):
        """Scaled smoothing. Same recurrence on MLX and torch, no vocabulary logits."""
        if metal:
            import mlx.core as mx
            import numpy as np
            def array(t):
                return mx.array(t.numpy())
            ids = array(y.int())
            pi, A, B = map(array, (self.pi, self.operator(), self.b))
            obs = mx.tile(B.T[ids.T], (1, 1, self.k))
            stack = mx.stack
            ones = mx.ones_like
        else:
            pi, A, B = self.pi, self.operator(), self.b
            obs = B.T[y.T].repeat(1, 1, self.k)
            stack, ones = torch.stack, torch.ones_like
        p = pi
        left, scales = [], []
        for i in range(len(obs)):
            raw = p * obs[i]
            c = raw.sum(-1)[:, None]
            left.append(raw/c)
            scales.append(c)
            p = left[-1] @ A
        h = ones(left[-1])
        right, gamma = [], []
        for i in reversed(range(len(obs))):
            gamma.append(left[i]*h)
            if i:
                right.append(obs[i]*h/scales[i])
                h = right[-1] @ A.T
        n = self.k*self.d
        edges = A * (stack(left[:-1]).reshape(-1, n).T @ stack(right[::-1]).reshape(-1, n))
        edges = edges.reshape(self.k, self.d, self.k, self.d)
        site = stack(gamma[::-1]).reshape(-1, self.k, self.d).sum(1)
        counts = [gamma[-1].sum(0), edges.sum(2)]
        if metal:
            emit = mx.zeros((B.shape[1], self.d)).at[ids.T.flatten()].add(site)
            counts.extend([edges.sum(1).transpose(2, 0, 1), emit.T])
            mx.eval(*counts)
            return [torch.from_numpy(np.array(v, copy=True)) for v in counts]
        emit = torch.zeros_like(B.T.contiguous()).index_add_(0, y.T.flatten(), site)
        return counts + [edges.sum(1).permute(2, 0, 1), emit.T]

    def maximize(self, counts, delta=.001):
        for weight, count in zip((self.pi, self.t, self.s, self.b), counts, strict=True):
            weight.copy_(normalize(count + delta))
