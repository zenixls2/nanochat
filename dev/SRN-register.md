# R64: finite latent queries and exact missing-token propagation

For a belief-dependent kernel, merging branches requires
`F(sum p_i b_i)=sum p_i F(b_i)` for every mixture, where `F(b)=bT(b)`.
Continuity and this equality imply affinity on the simplex (expand in
vertices). For instance F(x)=x² sends a half-mixture of 0 and 1 to .25
instead of .5. So a generic nonlinear controller cannot keep R62's merge.
Use a query at each latent vertex. Its mean depends on the current belief;
no single mean query is reapplied to every vertex.

Let state s=(i,r) consist of 16 working sites and a four-valued persistent
register. It resets at BOS. Emit v from site i using one B row and three
R61-style gate rows addressed by the last token (32+32+32). Then draw
key k~K[v] and action a~Q[i,r,k]. Four stochastic operators:

    H(s) = s                   hold
    M(s) = (j,r), j~A[i]       move
    W_k(s) = (i,k)             write
    R(s) = (j,r), j~V[r]       read
    L_k[s,t] = sum_a Q[s,k,a] O_ka[s,t]
    T_v = sum_k K[v,k] L_k

Q, K and V are learned categorical tables, not dot-product attention.
The register is one finite random variable, not a history of KV pairs.
Each row of the query changes with the working site, register and key.
The token-to-flattened-transition matrix has rank at most four. R63's
Jacobian on the simplex now includes the directed read and write paths:
`dp'=dq T_v`, `dT_v=sum_k dK_vk L_k + K_vk dL_k`. For a mass-zero
perturbation TV contracts by at most delta(T_v). This does not guarantee
nonvanishing gradients. While the register is never overwritten its
identity survives arbitrarily many moves; it can still be ignored.

R62's W[h,i,r] and emission J[v,i,r] use the full joint. Apply T_v to
each J[v] independently. Backward contraction uses its transpose. Keep
all symbols, keys and states. No explicit branch truncation. FP32 only.

For scaled post-emission left rows X and right columns D (next emission
times beta divided by its scale), aggregate H_k = X.T diag(K[:,k]) D
across sampled edges, where K here indexes their observed tokens. Then
the responsibilities for query/action are Q[s,k,a] times the row dot of
H_k with O_ka. The key count on an edge is K[v,k]*(X L_k D). Summing
Q*H weights over the corresponding source and destination indices and
multiplying by A or V gives move/read counts. Normalize expected rows
with pseudocounts; use damped GIS on B and gates. Online stochastic
updates have no epoch-wide ascent guarantee. Compile the four L_k once
per batch. A single 64x256 matrix multiply per position evaluates every
key. No per-position dense transition tape is needed.

Budget: 114688 emission scalars + 4096 keys + 1024 queries + 256 move
+ 64 read + 64 initial = 120192. Train from empty on the first ClimbMix
shard with R61 windows, tokenizer, damping schedule and validation split.
Fix the final step in advance. Check read and write removal by routing
their mass to hold on the same checkpoint. Re-evaluate the seven R62
offsets. This is a smaller joint state than R61 (64 vs 256).

## R64 results

The [closure](SRN-r64-closure.md) and [EM](SRN-r64-em.md) notes cover
related variants. The implemented key is soft and shared by routing and
write destination as defined above. Guarded `nano_research.py r64climb`
trained 48,397 steps (99,117,056 targets) in 191.91 update seconds on M3.
MLX peak 29.92 MiB, worker RSS 538.1 MiB. Full 262,007-byte validation:

| Frozen intervention | BPB | mean bits / 7 offsets | offset 64 |
|---|---:|---:|---:|
| trained | 3.177275 | 8.916639 | 9.164582 |
| write to hold | 3.178336 | 8.921710 | 9.153420 |
| read to hold | 3.209106 | 8.987149 | 9.207983 |

No improvement over R61 (3.089545 BPB). Intervention costs measure
dependence, not causal gains of retraining. `r64audit` initially caught
4.20e-6 transition row drift after FP32 blends; projecting the five
categorical tables to unit sum for the audit gave 3.17727551 BPB vs
3.17727542 raw. Keeping the conditional action probabilities unchanged
and rotating only write destinations by 1/2/3 gave 3.179709/3.177834/
3.179485. The checkpoint remains raw. On 878 observed symbols the median
worst-case transport TV coefficient was .999903; for two different initial
registers with identical site marginal, unconditional forecast TV after
1/8/16/32 skips was .03569/.001834/.0000521/8.53e-8. This direction
decays rapidly despite the loose worst-case bound. Values near FP32
roundoff should not be interpreted as evidence of retention.

Integrity suite, tokenizer and training digests, all 1,024 tiny strings,
masked posterior, causal prefix invariance, weight interventions, reload,
and all-block finite differences (max 3.68e-6) passed. One seed, reused
validation, 130 forecast anchors. No Transformer weights or solver.
Final checkpoint SHA256 `9a51f4b42e9194e085f412c3bc9d1f71999bdc2cf6c1ca06e2111f4c04072f39`.
