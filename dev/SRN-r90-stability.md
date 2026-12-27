# R90 — Stability of a log-radius lift

For one width-$n$ token let $r^2=h^\top h/n+\epsilon$,
$\epsilon=10^{-5}$, $u=h/r$ and $\ell=\log(r/r_0)$ for fixed $r_0>0$.
The exact derivatives are

$$
B=Du=I/r-hh^\top/(nr^3),\qquad D\ell=h^\top/(nr^2).
$$

At nonzero $h$, $B$ has tangent gain $1/r$ and radial gain
$\epsilon/r^3$. The log radius sees only radial changes. At zero,
$B=I/\sqrt{\epsilon}$ and $D\ell=0$.

## What the lift preserves

Measure the direction in RMS units and the scalar in natural log units:
$L=(u/\sqrt n,\ell)$. With $q=\epsilon/r^2$ and $P=hh^\top/(h^\top h)$,

$$
DL^\top DL=\frac{I-P+(1-q+q^2)P}{nr^2}.
$$

Thus relative to input length $\|\delta h\|/(\sqrt n\,r)$, tangent gain
is one and radial gain is $\sqrt{1-q+q^2}$, close to one when
$r^2\gg\epsilon$. This local result depends on the scalar weighting.
For a learned additive lift $v=u+b\ell$, the derivative is instead
$B+bD\ell$; tangent and radial outputs can cancel. For $v=a(\ell)u$
it is $aB+a'uD\ell$, with signed radial gain
$(aq+a'(1-q))/r$. Use the actual readout derivative.

## Conditional diagnostics

* Freeze weights and earlier cache. For the [R89](SRN-r89-jacobian.md)
  raw transition $J$, estimate extreme singular values of
  $R_{\rm out}^{-1}JR_{\rm in}$, where $R$ stacks token blocks $rI$.
  Repeat for depth products and the lifted exit
  $DL_{\rm out}J\sqrt n R_{\rm in}$ using JVPs and VJPs.
* Report radial and tangent gains separately by depth and radius.
  Near-isometry requires both extremes near one on the stated input
  subspace. A mean gain can hide a collapsed direction. A query-only
  output cannot preserve every independent chunk perturbation.
* Repeat matched edits with cache changes propagated. Compare raw,
  normalized and lifted differences with answer log-odds changes.
  A lift confined to exits leaves the raw recurrence unchanged.

These are proposed diagnostics; no stability measurements are claimed.
