# R68: exact EM for a shared site-transition gate

Start a sequence from P[k,i], emit y_t from B[i,:], then, only if
t < n, draw a Bernoulli branch with probability w[k] of using J.
Write T for the private R59 rows and U for the effective rows:

    U[k,i,j] = (1-w[k]) T[k,i,j] + w[k] J[r(k,i),j]
    A[ki,lj] = U[k,i,j] S[j,k,l].

Choose one tying rule:

* Controller: r(k,i) = k. The shared draw forgets the source site.
* Write: r(k,i) = i. The shared draw carries site evidence into j
  through the same kernel for every controller.

In both cases k sets the gate and remains available to S. The branch
has no other effect. All conditional tables normalize over their last
index; P normalizes jointly. Assume free categorical rows and ML fitting.

## E-step

Use old parameters throughout. With predictive mass a_1 = P, compute

    c_t      = sum_ki a_t[k,i] B[i,y_t]
    f_t[k,i] = a_t[k,i] B[i,y_t] / c_t
    m_t[k,j] = sum_i f_t[k,i] U[k,i,j]
    a_{t+1}[l,j] = sum_k m_t[k,j] S[j,k,l].

The last two lines apply only to transitions. Log likelihood is the sum
of log c_t; a zero c_t means the sequence posterior is undefined.
Initialize scaled suffix likelihood b_n = 1. For t = n-1 down to 1:

    L[l,j]   = B[j,y_{t+1}] b_{t+1}[l,j] / c_{t+1}
    d[k,j]   = sum_l S[j,k,l] L[l,j]
    b_t[k,i] = sum_j U[k,i,j] d[k,j].

The smoothed edge mass is f_t[k,i] U[k,i,j] S[j,k,l] L[l,j].
Substitute each summand of U and marginalize l to obtain the private
and shared counts. Marginalize i and branch for the controller counts:

    X[k,i,j] += f_t[k,i] (1-w[k]) T[k,i,j] d[k,j]
    Y[k,i,j] += f_t[k,i] w[k] J[r(k,i),j] d[k,j]
    C[j,k,l] += m_t[k,j] S[j,k,l] L[l,j].

These increments need no division by U, even on impossible edges.
For each (k,j), summing the increments of X+Y over i gives the same
mass m_t[k,j] d[k,j] as summing C's increments over l. Each transition
contributes one expected gate draw. No four-index edge array is needed.

At every token, including the last, gamma_t = f_t * b_t elementwise.
Accumulate gamma_1 for P and sum_k gamma_t[k,i] for B[i,y_t].
Restart messages at sequence boundaries and pool counts across sequences.

## M-step

The branch-dependent expected log likelihood is

    sum_kij X[k,i,j] log((1-w[k]) T[k,i,j])
          + Y[k,i,j] log(w[k] J[r(k,i),j])

where both terms are inside the sum and zero counts contribute zero.
Thus, writing norm for last-index normalization,

    w'[k] = sum_ij Y[k,i,j] / sum_ij (X+Y)[k,i,j]
    T' = norm(X)
    S' = norm(C)
    J'[k,:] = norm(sum_i Y[k,i,:])    controller
    J'[i,:] = norm(sum_k Y[k,i,:])    write.

Normalize the initial counts jointly and emission counts by site.
Keep the old parameter whenever its denominator is zero. Y can be
streamed directly into the appropriate J counts and gate totals.

## Redundancy and exact zeros

With unrestricted T, folding U into R59 preserves every path likelihood.
Conversely w = 0 embeds every R59 model. Even fixing U and J, for each
k any 0 <= w[k] < 1 satisfying

    w[k] <= min_{i,j : J[r(k,i),j] > 0} U[k,i,j] / J[r(k,i),j]

admits T[k,i,j] = (U[k,i,j] - w[k] J[r(k,i),j]) / (1-w[k]).
Positive U therefore allows a continuum of decompositions. A zero in U
opposite positive shared mass forces that controller's gate to zero.
At w[k] = 1 the effective rows must equal the shared rows and the
private rows are unobserved. Gate values alone cannot establish how
much memory the data require. Pooling can affect EM trajectories;
an expressivity gain would require changing the model assumptions.

At exactly w[k] = 0 all corresponding Y increments vanish. ML EM
keeps that gate closed, even if other controllers learn the write
kernel. With all gates zero, X and C reduce exactly to R59 counts,
J receives no counts, and the entire ML iteration reproduces R59
given matching initialization and empty-row conventions. At one the
private branch is likewise locked out. Exact zeros in individual T or
J entries also persist under these updates. To learn both branches,
start with interior gates and positive supported rows. A positive
pseudocount on the gate changes the update and breaks the exact
zero-gate control unless the gate is explicitly frozen.
