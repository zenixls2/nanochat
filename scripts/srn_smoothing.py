import torch


@torch.no_grad()
def report(Q, rho, anchors):
    """Measure smoothing for x <- (1-rho) x Q + rho anchors on CPU."""
    if not 0 <= rho <= 1:
        raise ValueError("rho must be a restart probability")
    q, a = Q.double(), anchors.double()
    q = q/q.sum(1,keepdim=True)
    a = a/a.sum(1,keepdim=True)
    if len(a) < 2:
        raise ValueError("pair diagnostics require at least two anchors")
    i, j = torch.triu_indices(len(a), len(a), offset=1)

    def directions(x):
        # Project pairwise log ratios onto the zero-sum subspace.
        log_x = x.clamp_min(1e-15).log()
        delta = log_x[i] - log_x[j]
        delta -= delta.mean(dim=1, keepdim=True)
        norm = delta.norm(dim=1)
        return delta / norm.clamp_min(1e-12)[:, None], norm

    initial, base_norm = directions(a)
    results = {}

    def record(label, x, **checks):
        row = {"mean_pair_tv": (0.5 * torch.pdist(x, p=1).mean()).item()}
        if label.startswith("no_restart"):
            unit, norm = directions(x)
            valid = (base_norm > 1e-12) & (norm > 1e-12)
            row["resolved_pairs"] = int(valid.sum())
            row["mean_log_contrast_norm"] = norm.mean().item()
            row["mean_direction_cosine_to_input"] = (
                (unit[valid] * initial[valid]).sum(1).mean().item()
                if valid.any() else None
            )
        row.update(checks)
        results[label] = row
        print(label, row)

    record("no_restart/0", a)
    # H46: propagate the signed contrast independently of rounding
    # in two nearly identical probability vectors. Adjacent pairs only.
    delta = (a[::2]-a[1::2])[:,:-1]
    kernel = q[:-1,:-1]-q[-1,:-1]
    log_tv = torch.zeros(len(delta),dtype=q.dtype)
    for step in range(1025):
        tv = .5*(delta.abs().sum(1)+delta.sum(1).abs())
        log_tv += tv.log()
        if step in (0,1,8,64,1024):
            print("adjacent log10 mean TV",step,float((log_tv.logsumexp(0)-torch.tensor(len(delta)).double().log())/torch.log(torch.tensor(10.).double())))
        delta = (delta/tv.clamp_min(1e-300)[:,None])@kernel
    eye = torch.eye(q.size(0), dtype=q.dtype)
    for name, rate in (("no_restart", 0.0), ("restart", rho)):
        transition = (1 - rate) * q
        # Row blocks [x, a] propagate both the state and immutable prior.
        block = torch.cat((torch.cat((transition, torch.zeros_like(q)), 1),
                           torch.cat((rate * eye, eye), 1)), 0)
        serial = a
        previous = 0
        for depth in (1, 8, 64, 1024):
            for _ in range(previous, depth):
                serial = (1 - rate) * (serial @ q) + rate * a
            previous = depth
            powered = torch.cat((a, a), 1) @ torch.linalg.matrix_power(block, depth)[:, :q.size(0)]
            torch.testing.assert_close(serial,powered,atol=1e-11,rtol=1e-11)
            record(f"{name}/{depth}", serial,
                   serial_power_max_abs=(serial - powered).abs().max().item())

    if rho > 0:
        fixed = torch.linalg.solve((eye - (1 - rho) * q).T, (rho * a).T).T
        residual = (1 - rho) * (fixed @ q) + rho * a - fixed
        record("restart/fixed", fixed,
               residual_max_abs=residual.abs().max().item(),
               depth_1024_max_abs=(serial - fixed).abs().max().item())
    return results
