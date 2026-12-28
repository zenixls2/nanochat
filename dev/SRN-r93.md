# R93: distinguish memory diversity from useful evidence

First compare R92 with the exact same training run constrained to turn=0.
Project out the 16 turn parameters at each update by using a zero
derivative; Adam starts at zero so this subspace remains invariant.
No other parameter or optimizer state is inherited. Check the identity
against the ordinary forward path. Log interval time excluding validation,
resident memory, MLX live and cached memory. These observations cannot
establish the cause of a previous run's slowdown.

### Bounded worker lifetime

The original control reached 1350 MiB RSS by update 28672, while MLX
reported 2.18 MiB live, 48 MiB cached and 154.6 MiB peak. These counters
do not identify the owner of the growth. Read 128 consecutive minibatches
at a time and compare every token and random depth against the old stream.
At most every 8192 updates (earlier at sampled RSS >=950 MiB), drain the
queue, atomically save parameters, both Adam moments, step, elapsed training
time and generator state. Replace the worker image in the same PID under
the original guard. Recheck code pins and cache hashes on entry. Validation
is loaded separately; the training reader seeks directly to step * 4096.
The elapsed training clock includes recompilation but excludes process
replacement, integrity checks, checkpoint I/O and validation. The 950 MiB
trigger is sampled every 1024 updates; only the external watchdog enforces
the 1536 MiB budget. The small regression run forces replacement at 512
and compares the 1024-step result with the original run.

The guarded 512+512 smoke run passed the input, RNG, causal, optimizer
round-trip and gradient checks. Worker RSS sampled in the loop was 554.34
MiB before replacement, 307.86 after loading and 370.94 at 1024. BPB was
2.563834511 vs 2.563834355 without replacement. The weight archive digests
differed. This is numerical agreement, not bitwise training reproducibility.
The full run additionally checks a canonical digest of the actual parameter,
Adam and generator bytes across each exec, separately from the archive digest.

Full no-turn control: 48,000 updates, 98,304,000 targets, 935.08 training
seconds, 2.107484 BPB on the reused validation slice. All five boundary
digests and weight reloads passed. Sampled worker peak was 559.2 MiB,
ending at 369.33 MiB. At step 36864 RSS fell from 1373.67 to 368.59 MiB
versus the interrupted control. The runs already differ at 1024 before
the first full-run restart, so the matched boundary bytes do not imply
identical independent runs. Power conditions differed. Artifact:
`r93bounded/exits.npz`, SHA256 `526665f29ec7c24f8cd831a82341ee6d24691b5972050e8967af467c225b0684`.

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
