# R102: a finite positive recurrent field

Use **four channels** as the smallest proposal and eight as a capacity
comparison. Each write carries one 32-dimensional value vector shared
across channels. The field replaces historical reads entirely: no ordinary
attention, pairwise score matrix, token cache or replay. This is a proposed
model change. Exactness below applies to its own kernel; it implies no
equivalence to R98 or guarantee about BPB.

## What survives a prefix?

For channel count C in {4, 8}, project a causal token representation into
q, k in R^C and v in R^32. Define

```
a_t = sigmoid(q_t)        # componentwise
b_i = softmax(k_i)        # across channels within one token
K(t,i) = a_tᵀ b_i
```

For finite real logits, 0 < K < 1 because each score is a convex
combination of query gates. Starting from zeros, update one matrix and
one mass vector per independent field:

```
S_t = S_{t-1} + b_t v_tᵀ       # C × 32
z_t = z_{t-1} + b_t            # C
r_t = S_tᵀ a_t / (z_tᵀ a_t)   # 32
```

Expanding both sums gives exactly `Σ_{i≤t} K(t,i) v_i / Σ_{i≤t} K(t,i)`.
The denominator is positive for any nonempty prefix. With input x_t
predicting x_{t+1}, include x_t. To read only earlier tokens, use both
states before the write and define the empty read as zero. Never write a
target before predicting it. Carry both states across compute chunks,
resetting together at the intended sequence boundaries.

The state costs 132 or 264 scalars (528 or 1,056 FP32 bytes) per stream
per field, independent of prefix length. Each write and read costs
O(32C), excluding projections. Since `Σ_c z_tc = t`, the read mixes
channel means `S_tc / z_tc` with weights proportional to `a_tc z_tc`.
Mixing means by query gates alone would discard channel occupancy.

## Rank and retrieval limits

The unmasked score matrix `A Bᵀ` has rank at most C. The bound is tight
for at least C rows on each side: choose C gate rows and C key rows
arbitrarily close to distinct coordinate vectors, giving invertible
square submatrices. Positive row normalization preserves rank. Causal
masking changes the claim: the inclusive triangular matrix has positive
diagonal and full sequence rank. Every block from a common past prefix
to later queries still has rank at most C, even after normalization.

Two histories with identical S and z are indistinguishable to the field
given the same query. Equal query gates yield the ordinary prefix mean.
Even a selective query cannot separate writes with identical b. With
uniformly bounded logits, scores have a fixed positive lower bound, so
one token's normalized weight is at most O(1/t). Eight channels offer
more distinct mixtures but do not remove this dilution. Preserve a local
residual path for current-token detail.

## Efficient training

Project all tokens in a layer together when their inputs are available
from the previous layer. For each chunk, reduce `(b vᵀ, b)` by addition;
an exclusive scan of chunk totals gives incoming states. Seed a local
inclusive scan with each incoming state and contract immediately with
the queries. Tile over value coordinates and save chunk boundaries for
backward recomputation to avoid storing a C × 32 matrix at every token.
Use segmented scans for resets. If a write depends on the previous
read within the same layer, this parallel schedule no longer applies.

For upstream gradient g, write `d = zᵀa`, `u = g/d` and `h = −uᵀr`.
The read contributes `a uᵀ` to S, `h a` to z and `S u + h z` to a.
Reverse cumulative sums of the first two contributions give adjoints
G and H at each inclusive write. Then `∂L/∂v = Gᵀ b` and
`∂L/∂b = G v + H`. Backpropagate through both feature maps and the
projections. Carry adjoints across chunk boundaries for full gradients;
detaching state changes the training objective's gradient.

Accumulate in FP32 and use stable channel softmax. A common positive
rescaling of a cancels, so `softmax(logsigmoid(q))` can stabilize tiny
gates. An additive denominator epsilon changes the formula. Underflow
and summation order can still cause differences from a serial reference.

## BPB pitfalls

Follow `nanochat/loss_eval.py`: sum target negative log probabilities
in nats over valid, positive-byte targets, then divide by `ln(2)` times
their total byte count. Mask ignored indices before byte lookup. Aggregate
both totals across batches and workers before dividing. Averaging chunk
BPB or dividing each token loss by its own byte length changes weighting.

Compare on identical held-out bytes, tokenizer, target shifts, context
boundaries and warm-up masks. Score each target once. Start evaluation
with clean state and keep streams independent. An accidental reset loses
history; carrying state across unrelated examples changes the conditioning
context. Track BPB by prefix length alongside channel occupancy to expose
dilution that an aggregate can hide. A fair four-versus-eight comparison
should report training budget and projection cost as well as state size.
No training or evaluation was run for this note.
