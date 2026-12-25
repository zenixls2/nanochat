# R63: differentiating the actual transition

Use row distributions. Differentiate hidden states with the input symbols
fixed; categorical symbols themselves have no ordinary derivative.

## nanochat GPT

For a fixed causal mask on a sequence X, suppress head concatenation.
Let R denote RMSNorm and include the rotary transform, QK normalization
and optional gated value embeddings inside Q,K,V. The block in `gpt.py` is

    D = lambda X + mu X0
    A = softmax_rows(Q K^T / sqrt(d) + mask)      (Q,K,V from R(D))
    Y = D + A V Wo
    X' = Y + M(R(Y)),   M(Z) = ReLU(Z W1)^2 W2.

For row a, J(a)=diag(a)-a^T a. With weights fixed,

    dA_i = [(dQ K^T + Q dK^T)/sqrt(d)]_i J(A_i)
    dY = dD + (dA V + A dV) Wo
    dX' = dY + [2 ReLU(R(Y) W1) * (dR(Y) W1)] W2
    dR(x) = dx/r - x (x dx^T)/(d r^3), r^2 = ||x||²/d + eps.

Hence the local block Jacobian in columnized coordinates is
`(I+J_M J_R)(I+J_att J_R) lambda` holding X0 fixed, plus the separate
initial-input path when X0 varies. nanochat also subtracts a cached
midpoint before final normalization. The identity term crosses layers;
cross-token shortcuts come from the accessible values and the score
derivative. During decoding KV memory persists by append. Identity terms
do not lower-bound singular values of a sum.

## R61/R62

    P = kron_f A_f, C = rho (I-(1-rho)P)^-1, T = CP
    e_i(v|h) = U_iv G_hv / sum_w U_iw G_hw
    U_iv = product_f B[f,i_f,v]
    q = normalize(p * e), p' = qT

Here h is the preceding symbol and v is now observed. R61 evaluates C
by tail-capped doubling. In the infinite limit for fixed rho,

    dP = sum_f A_1 kron ... kron dA_f kron ... kron A_F
    dT = C dP C / rho
    dq = (dp diag(e) + p diag(de)) (I - 1 q) / (p e^T)
    dp' = dq T + q dT.

For fixed observations the state Jacobian is the normalized Bayes map
followed by T. The filter can amplify perturbations. For unknown symbols
the joint (last token,site) step is a stochastic matrix and thus
nonexpansive in TV. A T eigenmode from P eigenvalue z has multiplier
rho*z/(1-(1-rho)z); the restart does not skip the mandatory last P.

## R63: a token-dependent transition with an identity path

    (a,b,c)_v = softmax(L_v), r_v = kron_f R[f,v,:]
    T_v = a_v I + b_v T + c_v 1 r_v
    dp' = dq(a I+b T) + b q dT + da q + db qT + dc r + c dr.

For a fixed token, dq sums to zero. The first term preserves a direct
fraction of the posterior and the new token selects the routing and write.
The Jacobian can still contract: its transport TV coefficient is bounded
by a+b*delta(T). The write can override history. No dense KV retrieval
is claimed. Missing tokens use W'[v,:]=J[v,:] T_v with J from R62;
backward messages use T_v on the matching row. R62's *training* adjoint
assumes constant T and must not be used on this adapter.

With frozen R61 parameters, let q be the normalized posterior immediately
after an emission, u the backward likelihood of the suffix, and
D=q T_v u. Expected gate counts are
`(a q u, b q T u, c r u)/D`; write destination counts are `c r * u / D`.
Marginalize the latter along the other axes and normalize per token for
the exact categorical M-step with additive priors. Exclude the final
unobserved outgoing transition. Fit by batch EM on fixed 64-token rows.
Compare frozen base, identity-only extension, write-only extension and
both. No held-out tuning. Gate-only adds two weights per token; the full
model adds 35 per token (two 16-way rows and three gate entries).

## Pilot results

Guarded `nano_research.py r63climb`: freeze the R61 ClimbMix checkpoint;
sample 4,096 disjoint training rows without replacement (seed 63), six
EM rounds, gate pseudocounts three times initial probabilities and 0.05
per write entry. Disabled arms are stored as fixed placeholders. No
validation-based early stopping. Same validation protocol as R62.

| Enabled extensions | 262,007 bytes BPB | 130 anchors, mean bits | 64-step bits |
|---|---:|---:|---:|
| none | 3.089545 | 8.826859 | 9.106304 |
| hold | 3.087937 | 8.827496 | 9.105260 |
| write | 3.086022 | 8.849080 | 9.122007 |
| both | 3.085712 | 8.847538 | 9.119595 |

Both: mean training gates (hold, base, write)=(.08996,.89192,.01812).
The gain on teacher-forced BPB does not carry over to the small separate
forecast sample, including at offset one. This is an adapter trained with
sequence likelihood, no endpoint fine-tuning. The 159,264-scalar combined
model is larger than R61. No claim of matched budget or a long-range win.
Training per arm 3.32–3.38 s; MLX peak 45.46 MiB; RSS sampled 528.5 MiB.
Guard and split digests passed. Independent dense reference on 1,024
strings, masked smoothing, causal prefix, weight intervention, R61 limit,
and reload passed. Max tiny gate/write logit finite difference error
2.38e-4 or less. Reused validation, one seed.
