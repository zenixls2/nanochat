"""Independent FP64 polynomial checks for SRN-r69 §6."""

import torch


def _series_counts(p, u):
    # D32 = sum_{n=1..32} 2^-n P^n + 2^-32 P^33.
    powers = [torch.eye(p.size(-1), dtype=p.dtype, device=p.device)]
    for _ in range(32):
        powers.append(powers[-1] @ p)

    grad = torch.zeros_like(p)
    for n in range(1, 34):
        weight = 2.0 ** -min(n, 32)
        # Mark each factor separately in P^left P P^right.
        for left in range(n):
            right = n - 1 - left
            grad.add_(powers[left].mT @ u @ powers[right].mT, alpha=weight)
    return p * grad


@torch.inference_mode()
def verify(mark):
    rng = torch.Generator().manual_seed(69)
    for batch in (None, (), (3,), (2, 3)):
        shape = (batch or ()) + (4, 4)
        u = torch.rand(shape, dtype=torch.double, generator=rng)
        if batch is None:
            p = torch.eye(4, dtype=torch.double)
        else:
            p = torch.rand(shape, dtype=torch.double, generator=rng)
            p /= p.sum(-1, keepdim=True)

        expected = _series_counts(p, u)
        actual = mark(p, u)
        assert (actual >= 0).all()
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)
