# R93: distinguish memory diversity from useful evidence

First compare R92 with the exact same training run constrained to turn=0.
Project out the 16 turn parameters at each update by using a zero
derivative; Adam starts at zero so this subspace remains invariant.
No other parameter or optimizer state is inherited. Check the identity
against the ordinary forward path. Log interval time excluding validation,
resident memory, MLX live and cached memory. These observations cannot
establish the cause of a previous run's slowdown.

For the innovation arm decompose the gated write w at memory m:

    b = m (mᵀ w)/(mᵀ m+ε)
    m' = m + α b + β (w−b)

ε regularizes the zero state; this is only an approximate projection.
Learn bounded α,β from evidence, both initialized to one. Compare centered
per-depth channel covariance C via tr(C²)/tr(C)² (inverse participation
ratio). An isotropic batch can still encode nuisance. Evaluate relevant
and irrelevant edits, strict graph transfer and cumulative Jacobian in
addition to BPB. No covariance or label enters the causal forward pass.

Predeclared no-turn short arms: innovation only, rank only, combined
4/8/16 channels. Both 48,000-step runs keep four channels to stay near
123k. The combined arm uses 2 sigmoid gains, β=.01 nats for the mean
normalized inverse participation penalty across four depths. Wider
screens trade extra parameters for capacity. All use the same training
stream and schedule. The control uses the same stored rotation slots,
fixed at zero. Gate writes remain independent of future positions.
