# R88 — What can hidden fusion express?

Fix one prefix and its exit states. Keep the trajectory and cache commits
unchanged. [R87](SRN-r87.md) bounds particular routers over frozen exit
probabilities. The following are representational statements, with no
claim about fit, generalization or BPB.

## Fixed logits: two different sets of distributions

Let $p_i=\mathrm{softmax}(z_i)$ and let $a$ range over the simplex.
Probability fusion gives $m=\sum_i a_i p_i$. Thus every token probability
lies between its exit extrema, even for an arbitrary prefix-dependent
router. A floor $a_i\ge e$ shrinks the hull to
$e\sum_i p_i+(1-Ke)\operatorname{conv}\{p_i\}$ for $K$ exits and
$0\le e\le 1/K$.

If $z_i=Wh_i+b$ with a shared affine head, applying it to
$\sum_i a_i h_i$ gives

$$
g_t=\mathrm{softmax}\left(\sum_i a_i z_i\right)_t
=\frac{\prod_i p_{it}^{a_i}}{\sum_s\prod_i p_{is}^{a_i}}.
$$

Here **log odds** lie in the convex hull: relative to a common reference
token, the entire log-odds vector is the same weighted average of exit
log odds. The normalization can raise a token above every exit.

For example, take $p_1=(.8,.1,.1)$ and $p_2=(.1,.8,.1)$, realized by
$z_i=\log p_i$. Every arithmetic pool has third probability $.1$.
The equal geometric pool gives $1/(1+2\sqrt8)>.1$. Conversely, the
arithmetic midpoint $(.45,.45,.1)$ requires equal first and second
probabilities, forcing equal geometric weights by their log ratio, which
gives the wrong third probability. Neither set contains the other.
Duplicating each exit gives four exits. For binary outputs with unrestricted
simplex weights both sets fill the same interval by continuity.

This identity uses states **at the affine input**. Renormalizing after
fusion, applying a nonlinear logit cap after averaging, or using different
heads breaks the derivation in general. Averaging final logits directly
always gives the geometric pool.

## Trainable readout: what products add

Freeze the features and allow an affine head on their concatenation.
Each pairwise log odds then has form $c+\sum_i w_i^\top h_i$.
This includes constant-weight affine hidden pooling and permits independent
depth coefficients. The old fixed-logit hull no longer constrains it.
Even a new bias can move one prefix outside that hull; the substantive
constraint is sharing parameters across prefixes.

Hold other features constant and consider two scalar exit coordinates
$x,y\in\{-1,1\}$ varying independently. For any additive score
$s=f(x)+g(y)+c$,

$$
s(1,1)+s(-1,-1)-s(1,-1)-s(-1,1)=0.
$$

Consequently no such log odds can be strictly positive on agreement and
strictly negative on disagreement. Appending $xy$ permits $s=\lambda xy$
for $\lambda>0$, with mixed difference $4\lambda$. Retaining the original
features makes this a strict extension on that support. For vectors,
$w^\top(h_i\odot h_j)$ gives a diagonal bilinear form; products of $r$
projected pairs give $h_i^\top U^\top\mathrm{diag}(w)Vh_j$ of rank at
most $r$. These feature products differ from multiplying probabilities,
which adds log odds.

The witness assumes a trainable coefficient on the product. A frozen head
may annihilate it in every logit difference. Real exits share a trajectory:
the four combinations may never occur, or an exit may already encode the
interaction. A learned input-dependent gate or nonlinear head can also
introduce interactions. The mixed-difference proof concerns additive log
odds only. To attribute a gain to products, compare against a retrained
additive head on the same frozen features and split, controlling parameter
budget and optimization; a frozen probability router alone cannot isolate it.
