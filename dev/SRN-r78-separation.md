# R78 T02/03/08/10 — one workload separating both output heads

For every integer width \(d\ge1\), the same next-token law has zero
excess log loss with two dynamic shared-embedding softmaxes and strictly
positive infimum excess loss with either comparator below. Width counts
coordinates **per softmax input**. The proof allows arbitrary causal
encoders for both comparators.

## Workload and realizing weights

Use \(V=d+2\) symbols with embedding rows
\[
 E_0=0,\quad E_+=e_1,\quad E_-=-e_1,\quad E_j=e_j\ (2\le j\le d),
\]
where the \(e_j\) are coordinate vectors. Draw a one-token prefix \(i\)
uniformly. Flip an independent fair coin to select \(k=1,2\), then draw
the next token \(v\) with probability proportional to
\(2^{k E_i^\top E_v}\). Score only this next token, without revealing
the coin. Thus the target row is
\[
 P_i=\tfrac12 S(x_i)+\tfrac12 S(2x_i),\qquad
 S(x)=\operatorname{softmax}(Ex),\quad x_i=(\log 2)E_i.
\]
This is also the implementation: one tied lookup, two scalar gains,
one shared vocabulary matrix, zero biases and a constant equal gate.
Both emissions change with the prefix. No conditional probability table
is needed. For \(d=1\), in order \(0,+,-\), the rows are
\((28,28,28)/84,(20,56,8)/84,(20,8,56)/84\).

## Two fixed emissions

Allow any two vocabulary distributions \(a,b\) and any prefix-dependent
weight \(g_i\in[0,1]\). All rows \(g_i a+(1-g_i)b\) lie on one line.
Project onto coordinates \(p_0,p_+-p_-\). The uniform row projects to
\((1/V,0)\); the two signed prefixes project to \((c,\pm t)\), where
\[
 c=\tfrac12[(V+1/2)^{-1}+(V+9/4)^{-1}]<1/V,\qquad t>0.
\]
Indeed the two normalizers replace two unit weights by \(2,1/2\)
or \(4,1/4\), and both components favor the matching sign. These three
points form a triangle. This rules out even an unrestricted filter over
two fixed emissions.

## One width-d affine softmax

Write \(L_{iv}=\log(P_{iv}/P_{i0})\) for \(v\ne0\). For a single head
\(\operatorname{softmax}(Wh_i+b)\), subtracting the prefix-0 row of
log odds cancels the bias and gives entries
\((W_v-W_0)^\top(h_i-h_0)\), hence rank at most \(d\).

For the target the prefix-0 log odds already vanish. Delete that row.
In order \(+,-,2,\ldots,d\) the resulting square matrix is block
diagonal: each unsigned prefix \(j\ge2\) changes only its own odds,
giving a strictly positive diagonal entry. The signed block is
\[
 \begin{pmatrix}\log A&\log B\\\log B&\log A\end{pmatrix},
 \quad A=2w+4(1-w),\quad B=w/2+(1-w)/4,
\]
where \(w=(V+1/2)^{-1}/[(V+1/2)^{-1}+(V+9/4)^{-1}]\).
Dividing by the reference probability gives these normalized weights.
Since \(A>B\) and \(AB=1+w(1-w)/2>1\), both eigenvalues
\(\log(A/B),\log(AB)\) are positive. The rank is \(d+1\), including
when the unsigned block is empty.

## Loss gap and budget limits

Excess population cross entropy in nats is
\(V^{-1}\sum_i D_{\rm KL}(P_i\Vert Q_i)\). If its infimum were zero,
Pinsker's inequality would give a sequence converging rowwise to \(P\).
Collinearity is closed by the triangle determinant; the vanishing
log-odds determinant is also preserved at this strictly positive limit
by continuity. Each contradicts its respective calculation above.
Thus each gap is positive for every fixed \(d\); no width-independent
gap is claimed.

The construction stores \(Vd\) embedding scalars plus at most two gains.
It can reuse one vocabulary projection by doubling its logits, but still
uses two normalizations and a probability average. General independent
dynamic states can require two projections and \(2d\) state coordinates.
This is a representability result, with no equal-latency, training or
parameter-matched performance claim. A single affine head of width
\(d+1\) can emit arbitrary positive rows using their log odds as states;
at \(V\le d+1\) even width \(d\) suffices. With \(V\) fixed point-mass
emissions an unrestricted gate also suffices. The proof does not cover
extra context-dependent vocabulary biases, nonlinear output transforms,
or architectural constraints that prevent the two indicated gains.
