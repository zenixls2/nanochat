# CFN R103: logical clocks and switching

CFN is the architecture name. This experiment replaces repeated applications
of a shared block with a finite suffix expert and an independent field block.
At position t the input is the previous token. N sees only the last seven
inputs (neural 8-gram); F receives N's representation and all past writes.

Four learned positive clock increments define theta by prefix sums. With
real positive k and v in R^32 write k exp(-i theta) outer v; query with
q exp(i(theta + offset)). Take the real part and divide by sqrt(sum k²)
per channel (plus a unit floor), then sum over channels. The explicit kernel
is q_t k_s cos(theta_t + offset_t - theta_s). This controls independent
noise energy; it does not preserve single-write amplitude as occupancy grows.
Coordinate phases commute, so logical ordering comes from binding each write
to its own prefix time. Time encoding alone cannot perform arbitrary dependent
lookups. No inference claim follows from a long receptive field.

Let a=P(N→F), b=P(F→N) from the current input features. For previous filtered
field probability u, r=a(1-u)+(1-b)u. Score the next token with
(1-r)N+rF, then update u=sigmoid(logit(r)+log F(y)-log N(y)).
Only already observed tokens can change a subsequent prior. A forced expert
can be used while keeping both states live. All Markov paths are summed.
Equivalent unnormalised transfers diag(N,F) times the transposed transition
compose associatively in chronological order. A small Metal scan uses scaled
posterior coordinates; no depth loop over model weights. For upstream
adjoint g of u, dL/dr=g u(1-u)/(r(1-r)); likelihood-log adjoints are
±g u(1-u). Add direct prior cotangents before transferring by (1-a-b).
Transition floors bound the division even after posterior saturation.

## Streaming and precision contract

`cfn_stream.stream` supports automatic prediction and forcing either expert
without dropping the other state. Store a positive-phase write (the complex
conjugate convention gives the same real part). After each chunk of L
positions, multiply the accumulated field by exp(-i theta_L). Each new chunk
starts at zero. For any retained source s the relative angle to a later
query t is unchanged: subtracting the same origin from both angles cancels.
No learned clock needs an absolute FP32 timestamp. A real/imaginary pair
implements a two-dimensional orthogonal representation of U(1) on classical
hardware. The sum of writes is an open driven system; global norm conservation
and quantum computing speedups do not follow.

For one value coordinate and channel, let w_s=k_s v_s, D=sqrt(1+sum k²).
With fixed weights and only angle errors e_s, since cosine is 1-Lipschitz,

    |Δread| ≤ q sum_s |w_s| min(2, |e_query| + |e_s|) / D.

If |dt|≤3.13 and round-to-nearest prefix depth is m, within-chunk
accumulation error is at most 3.13 L γ_m, γ_m=mu/(1-mu), excluding errors
in generating dt. With serial additions, L=64, binary32 u=2^-24 this
conservative bound is 0.000753 rad; at L=4096 it exceeds 3 rad. Each
boundary rotation also costs precision: if its implemented operator has
error norm ≤δ, a contribution passing B boundaries has extra error at most
((1+δ)^B-1) times its norm, by telescoping. Rebase trades one error against
the other. Trig approximation, cancellation, filter errors and changing
weights need separate accounting. See [finite precision](CFN-r103-precision.md).

Carry: six local values (192 floats), complex field (256), four power
sums, last prior, two output vectors (64) and two log normalizers. Total
519 FP32 values = 2076 bytes/sequence excluding parameters and temporary
allocations. On arrival of a new ID the previous experts' shared vocabulary
bias cancels in the posterior log odds. No vocabulary-sized cache is needed.
Forcing N or F changes only the returned distribution; both experts still
run. The n-gram stores learned suffix features, no count table.

## Experimental scope

`scripts.cfn_r103` uses ClimbMix shard zero and the R93 bounded trainer.
The compatibility argument `4` to its optimizer does not instantiate four
layers. Model weights are fresh; no pretrained SRN or GPT is loaded. Two
separate blocks and a token filter replace iterative refinement. The filter
starts with u=1/2 before the first transition. It is serial over sequence
positions per Metal thread and parallel over examples, with a paired
reverse kernel. MLX prefix sums implement phase accumulation. The observed
log-softmax kernel is reused. The two-state temporal filter replaces R102's
four latent states across rounds; four frequencies are not four hypotheses.
All state claims concern observed histories. Unobserved future tokens can
create distinct neural states that cannot be merged by this filter alone.

## Guarded run and frozen audit

120,384 parameters, 48,000 Adam updates, 98,304,000 targets. Initial
3.957146, final 2.146370 BPB on the reused 262,007-byte shard 6542 slice.
Training intervals total 332.72 s (295.5k targets/s, excluding data prep,
validation and restarts), sampled peak RSS 520.2 MiB. R102 measured
834.67 s and 2.138129 BPB. Hardware conditions were not controlled across
runs. Final `r103full/exits.npz` SHA-256:
`a190d9842e51760cbde8b9db30119dd4461709b0638ca879024377795735b7f4`.

| Frozen intervention | BPB | Paired change, 95% adjacent-block bootstrap |
|---|---:|---:|
| Automatic | 2.146370 | — |
| Force N | 5.132739 | +2.98637 [2.91342,3.06695] |
| Force F | 2.656437 | +0.51007 [0.48678,0.53423] |
| Zero phase and offset | 2.149100 | +0.00273 [0.00209,0.00344] |
| Reset previous posterior to 1/2 | 2.188726 | +0.04236 [0.03998,0.04484] |
| Equal expert weights | 2.302644 | +0.15627 [0.15263,0.16006] |

Mean F prior 0.77044. These are jointly specialized heads; forcing a head
does not estimate standalone retraining. Automatic R87 four-choice accuracy
489/2048, strict 0/512 groups, unrestricted 0/2048. No evidence that the
clocks replaced adaptive multi-hop reasoning. Stream widths 1, 13 and 16
passed force/return replay. A concatenated 4096-input numerical stress
test comparing 16 vs 64 rebasing intervals at common boundaries gave
maximum TV 1.595e-6; neither is an exact oracle or long-context quality test.
Fresh weights-only gates, data and checkpoint hashes, suffix interventions,
explicit dense gradients and scoped streaming checks passed.
