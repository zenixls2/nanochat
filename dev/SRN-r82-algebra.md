# R82: exact reuse in R81 LastKV

In `srn_lastkv.chunk`, only the final round's two reads share Q, K, V and
`P = read2`. The long and short windows are 48 and 12. For each causal row
let `s_j = q·k_j/√8`, `w_j = sigmoid(q)·sigmoid(k_j)`. For window W:

```
a_W = softmax(s + position_W[lag]) over 0 <= lag < W
L_W = Σ a_Wj v_j
D_W = 1e-6 + Σ_remote w_j       (remote: lag >= W)
R_W = Σ_remote w_j v_j / D_W
X_W = L_W + R_W;   A_W = X_W P
```

Compute local scores once through lag 47, with independent biases and
softmax normalizers. Accumulate remote numerator and mass once for lag ≥48;
add the 12–47 band for short, counting epsilon once. The shared tail
generally **does not cancel** because the denominators differ.

## Reverse pass

Let B be the gradient into long attention via the residual **including**
the GLU backward, and F the gradient into `diff = A_12 - A_48`.
Then `G_48 = B - F`, `G_12 = F`, `dP = Σ_W X_Wᵀ G_W`, `U_W = G_W Pᵀ`.
For each row, zero terms outside their respective masks:

```
c_Wj = a_Wj U_W·(v_j - L_W)             local score and bias gradient
t_Wj = U_W·(v_j - R_W) / D_W            remote weight gradient
dV_j += Σ_W (a_Wj + remote_Wj w_j/D_W) U_W
```

Reduce each `c_W` by lag into its own bias table. With `C = Σ_W c_W`,
`T = Σ_W t_W`, `Q' = sigmoid(Q)`, `K' = sigmoid(K)`:

```
dQ = C K / √8 + (T K') ⊙ Q' ⊙ (1-Q')
dK = Cᵀ Q / √8 + (Tᵀ Q') ⊙ K' ⊙ (1-K')
```

Thus one backward traversal suffices; lags 12–47 contribute to both C
and T. Sum dV over queries and add all future cache uses before QKV
backprop. For previous-chunk blend `Y = I + g(H-I)`, send `(1-g)dY`
to layer I, `g dY` to final H and `g(1-g)⟨dY,H-I⟩` to the blend logit.
Final-round and older direct reads add to H without blending.

## Cache limits

Remote final KV can use prefix sums of `K'ᵀ V` and `Σ K'` at each cutoff,
with reverse suffix sums for gradients. At chunk size 16, lag ≥48 always
uses completed final KV, so these statistics can span rounds. Keep recent
rows for moving cutoffs, local scores and previous-chunk blends; sigmoid
must follow key blending. Tied weights do not imply identical queries or
current KV. Preserve BPTT across promotions. These identities hold in real
arithmetic; reordered FP32 reductions can differ. No speedup is assumed.
