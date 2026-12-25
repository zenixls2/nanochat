def evaluate(model, val, bos, lengths):
    """Final-token BPB. Distance d swaps lags >= d, preserving lags 1..d-1."""
    import math
    import torch

    if val.shape != (414, 64) or val.device.type != "cpu":
        raise ValueError("expected 414 CPU validation rows of 64 tokens")
    labels = val[:, -1:].clone()
    sizes = lengths[labels.flatten()].double()
    if (sizes <= 0).any():
        raise ValueError("expected positive label byte counts")
    x = torch.cat((torch.full_like(labels, bos), val[:, :-1]), dim=1)
    half = len(x) // 2
    variants = {}
    for d in (8, 16, 32):
        cut = x.size(1) - d + 1
        alt = x.clone()
        alt[:, 1:cut] = x[:, 1:cut].roll(half, 0)
        # Verify against raw contexts independently, excluding both labels.
        if not (torch.equal(x[:, 1:], val[:, :-1])
                and (alt[:, 0] == bos).all()
                and torch.equal(alt[:half, 1:cut], val[half:, :cut-1])
                and torch.equal(alt[half:, 1:cut], val[:half, :cut-1])
                and torch.equal(alt[:, cut:], val[:, -d:-1])
                and torch.equal(labels, val[:, -1:])):
            raise ValueError(f"invalid context or label isolation at distance {d}")
        variants[d] = alt

    @torch.inference_mode()
    def bits(inputs):
        lp = torch.cat([model(batch)[:, -1].clone() for batch in inputs.split(16)])
        return -lp.gather(1, labels).flatten().double() / math.log(2)

    # Delete one contiguous block of nine reciprocal pairs per replicate.
    # Keep numerator and byte denominator paired in the ratio jackknife.
    def blocks(values):
        return values.reshape(2, 23, 9).sum((0, 2))

    total = sizes.sum()
    remaining = total - blocks(sizes)
    base = bits(x)
    result = {"base_bpb": float(base.sum() / total)}
    for d, alt in variants.items():
        swapped = bits(alt)
        diff = swapped - base
        loo = (diff.sum() - blocks(diff)) / remaining
        se = loo.std(correction=0) * math.sqrt(len(loo) - 1)
        result[d] = {"swapped_bpb": float(swapped.sum() / total),
                     "delta_bpb": float(diff.sum() / total), "se_bpb": float(se)}
    print("remote prefix swaps (paired block jackknife)", result, flush=True)
    return result
