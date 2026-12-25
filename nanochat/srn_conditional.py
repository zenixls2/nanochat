"""Mac pilot: conditional categorical SRN, full smoothing and GIS."""
import mlx.core as mx
import numpy as np
import torch
from .srn import SRN, normalize


class Conditional(SRN):
    def __init__(self, vocab, sites, controllers, length, bos, mode):
        super().__init__(vocab, sites, controllers, length)
        self.mode, self.bos = mode, bos
        self.width = int(vocab**.5)
        assert self.width**2 == vocab and mode in ("trace", "pair", "both")
        self.pair = mode != "trace"
        self.trace = mode != "pair"
        self.order = 1 + 2*self.pair + self.trace
        self.register_buffer("gate", torch.ones(2*self.width*self.pair + 2*self.trace, vocab))

    def features(self, x):
        parts = []
        if self.pair:
            for a in (x//self.width, x%self.width):
                parts.append(torch.nn.functional.one_hot(a.long(), self.width).float())
        if self.trace:
            r = torch.zeros(len(x))
            rows = []
            for bit in (x.T%2):
                r = (r+bit)*.5
                rows.append(torch.stack([1-r, r], -1))
            parts.append(torch.stack(rows, 1))
        return torch.cat(parts, -1)

    def forward(self, x, targets=None, loss_reduction="mean"):
        D = (self.features(x) @ self.gate.log()).exp()
        Z = D @ self.b.T
        p = self.pi.expand(len(x), -1)
        A = self.operator()
        if hasattr(self, "hold"):
            stay = self.context(x[:, 1:])[1]
        if hasattr(self, "route"):
            A = A*self.route[0]
            jump = self.context(x[:, 1:])[1]
        rows = []
        for t in range(x.shape[1]):
            if t:
                obs = self.b.T[x[:, t]] / Z[:, t-1]
                # D(previous, observed) is shared across sites and cancels.
                f = normalize(p * obs.repeat(1, self.k))
                if hasattr(self, "hold"):
                    q = stay[:, t-1]
                    p = (f*(1-q)) @ A + f*q
                else:
                    p = f @ A
                if hasattr(self, "route"):
                    p = p+jump[:, t-1]
            rows.append(p.view(len(x), self.k, self.d).sum(1))
        logp = ((torch.stack(rows, 1)/Z @ self.b)*D).log()
        if targets is None:
            return logp
        loss = -logp.gather(-1, targets.clamp_min(0)[..., None]).squeeze(-1)
        loss.masked_fill_(targets == -1, 0)
        return loss if loss_reduction == "none" else loss.sum()/targets.ne(-1).sum().clamp_min(1)

    def expected(self, y, metal=True, *, depth_loss=False):
        assert metal and y.shape[1] >= 2
        x = y.roll(1, 1)
        x[:, 0] = self.bos
        pi, A, B, G, F = [mx.array(t.numpy()) for t in
                          (self.pi, self.operator(), self.b, self.gate, self.features(x))]
        ids = mx.array(y.T.contiguous().int().numpy())
        dynamic = hasattr(self, "route")
        retain = hasattr(self, "hold")
        if retain:
            indices, _ = self.context(y[:, :-1])
            ix = mx.array(indices.transpose(0,1).contiguous().int().numpy()).reshape(-1,len(self.lags))
            U, H, w = [mx.array(v.numpy()) for v in (self.u,self.hold,self.lag)]
            coord = U[ix]*w[None,:,None]
            C = coord.sum(1)
            stay = (C @ H[:,:,1]).reshape(len(ids)-1,ids.shape[1],-1)
        if dynamic:
            indices, jump = self.context(y[:, :-1])
            J = mx.array(jump.transpose(0, 1).contiguous().numpy())
            A = A*float(self.route[0])
        F = F.transpose(1, 0, 2).reshape(-1, G.shape[0])
        D = mx.exp(F @ mx.log(G))
        Z = D @ B.T
        emission = B.T[ids]/Z.reshape(*ids.shape, self.d)
        if hasattr(self,"clock"):
            emission,aux = self.inner(x,emission)
        obs = mx.tile(emission, (1, 1, self.k))
        p = pi
        left, scales = [], []
        for t in range(len(obs)):
            raw = p*obs[t]
            scales.append(raw.sum(-1, keepdims=True))
            left.append(raw/scales[-1])
            if retain and t+1 < len(obs):
                p = (left[-1]*(1-stay[t])) @ A + left[-1]*stay[t]
            else:
                p = left[-1] @ A
            if dynamic and t+1 < len(obs):
                p = p+J[t]
        h = mx.ones_like(left[-1])
        gamma, right = [], []
        for t in reversed(range(len(obs))):
            gamma.append(left[t]*h)
            if t:
                right.append(obs[t]*h/scales[t])
                h = right[-1] @ A.T
                if retain:
                    h = h*(1-stay[t-1])+right[-1]*stay[t-1]
                if dynamic:
                    h = h+(right[-1]*J[t-1]).sum(-1, keepdims=True)
        n = pi.size
        f = mx.stack(left[:-1]).reshape(-1,n)
        g = mx.stack(right[::-1]).reshape(-1,n)
        moving = f*(1-stay.reshape(-1,n)) if retain else f
        edges = A*(moving.T @ g)
        edges = edges.reshape(self.k, self.d, self.k, self.d)
        W = mx.stack(gamma[::-1]).reshape(-1, self.k, self.d).sum(1)
        if hasattr(self,"clock"):
            W,extra = self.credit(W,aux)
        R = W/Z
        N = mx.zeros_like(B.T).at[ids.flatten()].add(W).T
        NG = mx.zeros_like(G.T).at[ids.flatten()].add(F).T
        counts = [gamma[-1].sum(0), edges.sum(2), edges.sum(1).transpose(2, 0, 1),
                  N, NG, B*(R.T @ D), F.T @ (D*(R @ B))]
        if retain:
            go, keep = f*(g @ A.T), f*g
            credit = go @ H[:,:,0].T + keep @ H[:,:,1].T
            nr = coord*credit[:,None,:]
            counts.extend([nr.sum((0,2)),
                           mx.zeros_like(U).at[ix.flatten()].add(nr.reshape(-1,U.shape[1])),
                           H*mx.stack([C.T @ go,C.T @ keep],axis=-1)])
        if dynamic:
            g = mx.stack(right[::-1]).reshape(-1, n)
            ix = mx.array(indices.transpose(0,1).contiguous().int().numpy()).reshape(-1, len(self.lags))
            U, V, w = [mx.array(v.numpy()) for v in (self.u, self.v, self.route)]
            coord = U[ix]*w[None, 1:, None]
            nr = coord*(g @ V.T)[:, None, :]
            counts.extend([mx.concatenate([edges.sum().reshape(1), nr.sum((0,2))]),
                           mx.zeros_like(U).at[ix.flatten()].add(nr.reshape(-1,U.shape[1])),
                           V*(coord.sum(1).T @ g)])
        if hasattr(self,"clock"):
            counts.extend(extra)
        if depth_loss:
            # Scales omit the target gate, shared across all forced depths.
            gate_y = mx.take_along_axis(D,ids.reshape(-1,1),axis=1)
            counts.append(-mx.mean(mx.log(mx.stack(scales))+mx.log(gate_y.reshape(*ids.shape,1))))
        mx.eval(*counts)
        result = [torch.from_numpy(np.array(v, copy=True)) for v in counts]
        if getattr(self,"capture_edges",False):
            self.edge_counts = torch.from_numpy(np.array(edges,copy=True))
        if hasattr(self,"clock"):
            result[7:8] = self.unroll(result[7])
        return result

    def maximize(self, counts, delta=.001):
        for a, c in zip((self.pi, self.t, self.s), counts[:3], strict=True):
            a.copy_(normalize(c+delta))
        for w, N, M in zip((self.b, self.gate), counts[3:5], counts[5:], strict=True):
            # Repeated online GIS drives unused vocabulary entries below
            # FP32 range. Bound the log spread before exponentiating.
            logits = w.log()+((N+.001).log()-(M+.001).log())/self.order
            centered = logits-logits.amax(-1, keepdim=True)
            w.copy_(centered.clamp_min(-18).exp())
            if w is self.b:
                w.div_(w.sum(-1, keepdim=True))
            if not torch.isfinite(w).all() or w.min() <= 0:
                raise ArithmeticError("invalid conditional weight")
