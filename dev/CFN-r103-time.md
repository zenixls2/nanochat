# CFN R103: when can logical time be a vector?

Design proposal; no measurements. Distinguish token position `i`, internal
round `r` and hardware execution order. A tensor `[batch, i, r, feature]`
can **store** a trajectory. Its shape says nothing about the dependency
depth required to compute it. The useful target is a compact representation
of how an interval acts on *any* incoming state.

## A constructive case

Freeze a causal input `x_i` for one pass. Generate all `R` operators from
`(x_i, e_r)` in parallel, where `e_r` is a learned clock embedding. For a
column state let `s_r = A_r s_{r-1} + u_r`. Represent an interval by `(A,u)`.
For interval L followed by H define

```
L then H = (A_H A_L, A_H u_L + u_H)
identity = (I, 0)
```

Both associations for three intervals give linear part `A_3 A_2 A_1`
and offset `A_3 A_2 u_1 + A_3 u_2 + u_3`. An ordered reduction gives the
endpoint; a work-efficient inclusive scan gives every prefix, each applied
to the same `s_0`. Never permute steps. For R102's **row** belief and
fixed transitions the corresponding product is `b_0 T_1 ... T_R`.
It marginalizes latent paths under those transitions. It does not branch
the shared hidden representation or evaluate alternative generated texts.

With bounded fan-in and fixed state width the scan takes O(R) combines
and O(log R) stages after operator generation. For dense width d, ordinary
composition costs O(R d³) versus O(R d²) serial matrix-vector work and
storing all products costs O(R d²). Diagonal affine maps or disjoint
fixed pairs of rotations plus offsets admit O(R d) work; changing the
pairing can destroy closure in that representation. At four rounds even
a small scan may lose to serial execution. Include operator generation,
memory traffic, synchronization and backward costs.

## Where feedback matters

In [R102](SRN-r102.md) the inclusive field sum over positions is already
scannable once the current sources exist. The next transition depends on
updated `h`; belief modulates keys and queries, the normalized read changes
`h`, and final sources cross the chunk boundary. Neither an additive field
nor an isometric skip makes the whole update affine. A product extracted
from a completed serial trace can replay that trace but cannot supply
its own factors in advance. Composition of arbitrary functions is
associative; a tree of unevaluated closures still executes the chain.
No general lower bound for learned reasoning follows from this observation.

For example, let `s_1=x+c` and `s_2=sign(s_1)` with `c` supplied at the
interval entrance and `x` fixed. A single affine summary in `c` cannot
match the jump. A richer summary could encode this threshold. For an
arbitrary deterministic machine with K states, tabulating all K successor
indices per step allows exact parallel composition by lookup, but K can
grow exponentially in state bits. Always specify the summary size and
precision alongside the claimed depth.

**Candidate experiment:** alternate a frozen-input block of clocked affine
steps with a learned causal read that refreshes the input for the next
block. Vary block length from 1 to R. Count refreshes on the critical
path. Independently predicting R vectors and pooling them is a useful
control for extra width. Simultaneously updating dependent slots from
the previous sweep is another control: on a simple chain with only the
initial state correct, one further slot is guaranteed correct per sweep
by induction. Fewer sweeps require evidence of approximation quality.
Teacher forcing provides known input tokens; future sampled tokens remain
unavailable during decoding.

## Validation contract

1. **Before running anything**, review training, inference, data and scoring
   for leakage and bypasses. Extend integrity coverage to every new path,
   including scan, serial reference and controls. Follow the repository's
   fresh guarded integrity procedure before each run; stop on failure or
   incomplete coverage. Preserve one worker, isolated splits and MATH-500
   exclusion. Only learned-weight outputs enter model scores.
2. **Check the algebra separately.** Compare serial and tree evaluation
   of identical weights and inputs at every prefix, endpoint, field mass,
   chunk carry and logit. Compare gradients of the same weighted sum of
   prefix outputs with respect to input, initial state and parameters.
   Include identity padding, odd lengths, noncommuting matrices, offsets,
   near-singular maps, long products and chunk edges 15/16/17. Use FP64
   as a reference; preregister absolute and relative tolerances by dtype
   and length. Report worst errors, nonfinite counts and drift. Reassociation
   changes rounding. A reversed product should fail on the noncommuting
   fixture inside integrity checks.
3. **Audit dependencies.** Perturb future tokens and require unchanged
   prefix logits. Intervene on an intermediate state while holding block
   input fixed: later precomputed operators must stay fixed and the endpoint
   difference must equal the remaining matrix product times the perturbation.
   Compare with recomputed feedback operators in R102. Inspect the execution
   trace for hidden serial factor construction, including preprocessing.
4. **Separate quality from scheduling.** First compare the same frozen
   model serially and by scan. Then train feedback, blocked and independent
   slot variants from scratch on identical data order per paired seed.
   Match parameter and training compute budgets where possible and publish
   residual differences. Fix checkpoint rules, seeds, primary held-out BPB
   margin and latency target before evaluation. Report paired differences
   with 95% intervals resampling seeds and independent documents, preserving
   pairing. Require the upper BPB degradation bound below the margin.
5. **Measure depth directly.** Sweep R and context length independently,
   including lengths beyond training where the clock is defined. Report
   synchronized warm median and p95 prefill and single-token decode latency,
   training throughput, peak bytes and sequential stages on the same device,
   precision and batch. Separate compilation and setup. Claim a scheduling
   gain only with numerical agreement and measured speedup; claim useful
   feedback removal only if the trained variant also clears the quality
   and latency criteria. Report integrity status and coverage with results.

Algorithmic reference: G. E. Blelloch, [Prefix Sums and Their Applications](https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf), 1993.
