# R96-E: Where can the nonlinear wave run in parallel?

`nanochat/srn_wave.py` has two different dependencies: a state update
within each chunk and a KV handoff between chunks. The useful scheduling
choice is **when to release the next chunk**. The commit depth already
specifies that boundary per batch example. Keep all four emissions.

## Criterion for expanding the loop

Fix the inputs, parameters and evidence for one chunk. Write `X_i =
(h_i, ell_i)` for the state entering refinement `i`. Scale follows from
`ell_i` and `centers[i-1]`. Let `P_i(X_i)` produce the query and slot
`K_i` (both key and value), and `F_i(X_i)` produce `X_{i+1}`. Condition
on the depth-one anchor once built; the first read uses its own history
source. Subsequent reads share fixed evidence.

A work-efficient parallel prefix construction would suffice if:

1. Each step has a summary computable independently of the unknown
   incoming state, given the available evidence and step index.
2. Ordered composition of summaries is associative, stays compact, and
   costs little enough to beat sequential evaluation.
3. Applying each prefix to `X_1` recovers the corresponding state cheaply.
   Parallel local evaluations must also recover every slot and emission.

For example, in lifted coordinates `y_{i+1} = A_i y_i + b_i`, the summary
of step `i` followed by `j` is `(A_j A_i, A_j b_i + b_j)`. Even this can
lose at four steps if dense matrix products replace matrix-vector products.
Composing arbitrary functions as nested calls is associative but leaves
the evaluation chain intact.

Here `norm(h_i)` and scale determine the query. The read determines both
the normalized GLU input and part of the gated write. In particular,

```
ell_{i+1} = ell_i + sigmoid(gate_i) * value_i
[value_i, gate_i] = [norm(h_i), norm(att_i), scale_i] W / sqrt(68)
```

The increments are unavailable before the preceding updates. Likewise
the damping coefficients are known, but their candidate hidden states
depend on the live state. Fixed keys remove evidence updates from the
chain; they do not supply fixed attention weights. No cheap closed summary
follows from these equations. This is a dependency argument for this
implementation, not an impossibility theorem for nonlinear recurrences.

An exact alternative expansion illustrates the cost: initialize the first
boundary correctly and guess the rest, then update every boundary from
its **previous sweep** predecessor in parallel. By induction one more
boundary is guaranteed correct per sweep. Four sweeps recover four updates
even without contraction, costing 16 step evaluations if all lanes run
each sweep. Pruning already correct prefixes costs 10 and still takes four
rounds. Stopping on small residuals would require separate error analysis
([R95 bound](SRN-r95-bound.md)).

## Exact schedule from the commit mask

For example `b` and chunk `c < 3`, define `d` as the largest member of
`{1} union {i in 2..4 : ds[c,b] >= i}`. This reproduces the `mx.where`
chain even at the lower boundary. `K_d` is ready at **projection d**,
after only `d-1` refinements. Publish it immediately along with `stem_kv`
and `K_1`. The successor uses the same two blends with this commit and
the same older history as `read_history`. Append only `K_1` to the anchor
bank. In chunk 3 there is no successor; only the anchor and outputs matter.

| Commit | Updates required before release | Updates free to overlap successor |
|---|---|---|
| 1 | none after stem initialization | 1–4 |
| 2 | 1 | 2–4 |
| 3 | 1–2 | 3–4 |
| 4 | 1–3 | 4 (already exploited by R95) |

For each example the path to the last stem crosses `sum_c (d_c-1)`
refinement updates for `c=0,1,2`, plus stem and projection work. This
counts dependencies, not elapsed time. At full commits the nine updates
on that path remain. A first implementation could specialize batches
with a known uniform commit pattern:

1. Run each stem, first projection and required prefix. Save the pending
   refinement inputs, its source and the earlier emissions. Start the next
   stem immediately after publication.
2. Drain pending work in increasing depth, batching chunks ready at that
   depth. For uniform `d=2`, run update 1 per chunk, then updates 2, 3,
   4 as three successive batched calls with fresh queries each round.
   Beyond the commit, unused KV columns can be omitted if the projection
   layout permits. Chunk 3 also needs only queries after depth one.
3. Restore `(depth, batch, token)` order for both hidden outputs and
   post-write scales before the existing prior, transport and fusion.

For deferred update 1 preserve the **blended source** for each chunk;
the full fixed bank generally gives a different answer. For updates 2–4
the concatenated bank works with the original causal mask and correct
query offsets, as in R95's final call. Arbitrarily packing chunks into
adjacent token positions can silently change relative biases. Use original
prefix reads or explicit positions and masks for irregular groups.

With mixed commits a dense batch can release at its maximum depth.
Earlier per-example release needs grouping or a ready queue: gather the
same examples' history and anchors, preserve sampled `ds`, and scatter
outputs back. Avoid synchronizing the device for each depth decision.
Small groups and extra masked attention can erase any gain. For four
16-token chunks, a dense 64-square read covers 4,096 score positions
versus 2,560 across four rectangular prefixes before causal pruning.

## Smaller independent work inside a step

After `att` is available, compute the gated write alongside the hidden
FFN. The next `norm(h) @ memory2` needs only the hidden branch; the
radius correction needs only the write branch. Join at the next Q/K
addition. The short residual and output normalization can wait off the
handoff path. These branches already exist in the lazy graph; explicit
streams or fusion would need to demonstrate a scheduling benefit.

Exactness here means the same real-valued computation and gradient paths.
Keep shared anchors attached to autodiff and sum all consumer gradients.
Changed GEMM shapes and reduction order can change floating-point results.
This is a source analysis only; no equivalence tests or timings were run.
