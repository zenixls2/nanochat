# R68: Exact future propagation with R59 writes

For [R59](SRN-climb.md) at fixed depth 16, one specified continuation
requires one filter pass. Marginalizing unknown tokens requires carrying
their effects on subsequent reads. The 80 controller–site states alone
do not record those effects. The derivation follows `scripts/srn_adaptive.py`
(`run`), `srn_query.py` (`memory_rows`), `srn_residual.py` (`operators`)
and `srn_conditional.py` (`features`) with fixed weights and row beliefs.

## State just before prediction

For observed row history `h=y_1…y_n`, set `x_-1=x_0=BOS` and
`x_i=y_i` for `1≤i≤n`. Keep `m=(x_n,C,Z,r_n)` with

    Z[a]   = Σ_{i=0}^n K[a,x_{i-1}]
    C[a,j] = Σ_{i=0}^n K[a,x_{i-1}] V[x_i,j]
    H[a,j] = C[a,j]/Z[a]
    r_-1   = 0
    r_i    = (r_{i-1} + x_i mod 2)/2.

Thus even the empty history has one BOS→BOS pair and one trace
update. After scoring token `y`, the write `F(m,y)` adds `K[:,x_n]`
to Z and its outer product with `V[y,:]` to C, advances the trace
with y and replaces the last token by y. H alone loses the scale
needed for the next update. Include the row position for resets.

Let `f` concatenate the two width-32 one-hot vectors for the quotient
and remainder of `x_n` by 32 and the pair `(1-r_n,r_n)`. Define

    D[y]   = exp((f log gate)[y])
    E[j,y] = b[j,y] D[y] / Σ_z b[j,z] D[z]
    L      = (7 I + Q H)/8
    s      = accept[x_n,:]
    P[i,j] = L[i,j] s[j] / (L s)[i]
    e_m(y)[k,i] = (P^16 E)[i,y].

Here `log` is elementwise. Each inner step uses the same memory.
The tilted read integrates out the emission site; the persistent outer
transition starts at the **entrance** site:

    A[ki,ℓj] = t[k,i,j] S[j,k,ℓ]
    B_m(y)   = diag(e_m(y)) A
    Σ_y B_m(y) = A.

Start with `p_empty=pi`. The next-token probability is `p_h B_m(y) 1`
and `p_hy = p_h B_m(y)/(p_h B_m(y) 1)` on positive mass. The common
factor D[y] cancels in this conditional update but belongs in the
branch probability. The separately scored stationary read replaces
each row of `P^16` by the stationary distribution of P where unique;
its dependence on m survives even though the entrance dependence vanishes.

## All histories, including unknown intermediate tokens

Condition on h. Set `w_ε=p_h`, `m_ε=m_h`. For every future string u,

    w_uy = w_u B_{m_u}(y)       m_uy = F(m_u,y)
    Pr(u | h) = w_u 1
    Pr(Y_{n+d+1}=z | h) = Σ_{|u|=d} w_u e_{m_u}(z).

Induction follows by multiplying the normalized filter by its path
probability; summing children preserves parent mass. Restrict children
at constrained positions to get joint event mass, then divide by the
conditioning event mass if positive. In particular, two steps require
`Σ_y p_h B_m(y) e_{F(m,y)}(z)`. Although `Σ_{|u|=d} w_u=p_h A^d`
within a row, this marginal loses the joint dependence of memory and
latent state. Reading from the average memory also fails in general:
normalization, tilt and the exponential gate are nonlinear.

## Replay, branching and closure

* A supplied suffix of length d takes d updates at fixed model size.
  Replaying a complete row from BOS reconstructs both belief and memory.
  Replaying only the latest d tokens from BOS changes the conditioning
  history unless a reset occurred there or a sufficient starting state
  was saved. Teacher forcing follows one branch.
* At finite horizon the vocabulary gives finite branching. With no
  merging there are `1024^d` length-d histories; depth-first traversal
  saves frontier storage but still visits the tree. Exact merging adds
  **unnormalized vectors** for equal memories at the same position, since
  both B and the successor map then agree. Equal next-token probabilities
  alone do not justify merging.
* A finite set of memory classes c with identical B within each class
  and deterministic successor class `δ(c,y)` gives a closed construction:

      T_y[(c,i),(c',j)] = B_c(y)[i,j] 1{c'=δ(c,y)}
      T = Σ_y T_y
      Pr(Y_{n+d+1}=z | h) = (δ_{c_h} ⊗ p_h) T^d T_z 1.

  Here i,j index joint outer states. R59's 64-target reset makes the
  literal prefix tree finite (`Σ_{n=0}^{63} 1024^n` possible contexts
  before pruning). At the last position replace B by `e_m(y) pi`
  (outer product) and send every child to the empty context. This
  specifies independent rows if forecasting across boundaries. It
  provides no economical bound for a long uninterrupted history.

Without resets, exact arithmetic allows unbounded key totals and
`2^n` distinct trace values at fixed n when both parities are available:
the latest parity is the leading binary digit, with the common BOS
contribution shifted down by n bits. Even a repeated token can retain
length information through the weight of the initial BOS pair.
Fixed scalar count therefore does not imply finitely many memory
values. These observations neither prove a minimal state count nor
exclude another linear representation or special weight degeneracies.
Finite precision, quantization, truncation or [suspending writes](SRN-r65-closure.md)
need separate semantics; none establishes exact compact closure for the
unbounded real-valued R59 law. This is an analytical derivation only.
