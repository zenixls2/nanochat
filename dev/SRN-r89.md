# R89: preserve causal stem evidence across loop iterations

For every shifted position cache the first loop's input K,V once, after
the causal stem. The stem only consults current and earlier stem inputs,
but R88's previous-chunk blend can include deeper states. Thus this cache
is immutable **within** a chunk's reasoning loop, not independent of all
earlier cache decisions. Preserve the original LastKV path. At d>1 use
the new query against both memories, with the same positional biases,
and interpolate their reads by sigmoid(b). Batch by concatenating heads
in the batch axis before projection. Keep the original short read as well.

For update F use `h + sigmoid(c) (F(h,M) - h)` after round one.
At fixed evidence the direct Jacobian is I + s(J_F-I); its singular
values lie in [max(0,1-s||J_F-I||),1+s||J_F-I||]. This is a conditional
bound, not an invertibility guarantee. With input perturbations include
the evidence derivative. RMSNorm also suppresses radial motion, so compare
raw and normalized distances before attributing contraction to reasoning.

Start b=-1, c=0. Same R88 initialization plus two learned scalar logits.
Compare trained, disabled immutable read, and undamped late update under
identical D4 cache policy, not independently retrained ablations.

The immutable branch is implemented by batching the two reads, reusing
the learned projection **after** interpolation. Both paths pay attention
cost. Exact gradient comparisons against separate reads are mandatory.
The R88 limit turns off the anchor and sets the residual step to one.

Predeclared diagnostics: last position of each 16-input chunk, eight
seeded random sequences, local 32×32 finite differences with two step
sizes and reconstruction checks. Hold earlier tokens and stored evidence
fixed; recompute current Q/K/V. This is a conditional diagonal block,
not a sequence Jacobian. Report raw and RMS-normalized edit responses
on the R87 prompts and read each round through the existing projections
with D4 history. Simulate the first adjacent TV below .01 or .05,
falling back to D4. This does not skip physical computation and the
single-round readouts were not independently supervised.
See [derivative analysis](SRN-r89-jacobian.md) and
[persistence and controls](SRN-r89-memory.md).
