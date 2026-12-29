# CFN R104: connected responses around a learned checkpoint

Can a change in distant history alter how a learned CFN prediction responds
to weight noise? Does the joint response across histories have structure
beyond Gaussian covariance? These are proposed measurements, with no results
claimed here.

Demirtas et al., [Neural Network Field Theories: Non-Gaussianity, Actions,
and Locality](https://arxiv.org/abs/2307.03223), describe neural network
ensembles through their function distributions and connected correlators.
Here the ensemble is conditional on one trained checkpoint. The random
field is a scalar function on prediction probes. The [CFN memory
field](CFN-r103.md) is one internal mechanism that can influence it.

## Define the ensemble before looking at responses

Freeze weights `w`, tokenizer, evaluation mode, reset rules and precision.
For draw `s` use `w_s = w + ε D z_s`, with all entries of all `z_s` iid
standard normal. The simplest choice is `D = I`. For a block study fix a
diagonal mask and optional per-tensor RMS scales from `w` in advance;
report them, since scaling changes the ensemble. Perturb each unique
parameter once, preserving weight tying. Start each draw from `w` and
reuse the same `w_s` for every probe and position. Recompute all writes,
clocks and filter states from the fixed observed prefixes. Independent
noise per probe would erase the cross-probe covariance of interest.

Let `i` specify a prefix, prediction position, mode (N, F or automatic)
and two preselected vocabulary entries `a,b`. Use the learned response

```
f_i(w) = log P_w(a | prefix, mode) - log P_w(b | prefix, mode)
R_i(s) = f_i(w_s) - f_i(w)
X_i(s) = R_i(s) - E_s R_i(s).
```

Compute automatic probabilities by mixing expert probabilities before
taking logs. Use stable log arithmetic. Fix token pairs independently of
targets and perturbed predictions. No sampled continuation enters a probe.
Report mean drift separately: subtracting the clean response alone does
not center a nonlinear response.

## Connected functions

Derivatives at zero of `log E exp(Σ_i J_i X_i)` give cumulants (use a
formal series through degree four when only moments are assumed). Thus

```
C_ij     = E[X_i X_j]
K_ijkl   = E[X_i X_j X_k X_l]
           - C_ij C_kl - C_ik C_jl - C_il C_jk
K_iijj   = Cov(X_i², X_j²) - 2 C_ij²
K_iiii   = E[X_i⁴] - 3 C_ii².
```

`C` measures shared sensitivity. Even a jointly Gaussian pair can have
correlated squared responses; `K_iijj` removes that contribution. The
connected four-point can have either sign. Zero at selected indices does
not establish joint Gaussianity.

For smooth responses admitting a Taylor expansion under the expectation,
let `g_i = Dᵀ ∇f_i(w)`. The linear response is `ε g_iᵀ z`, so
`C_ij = ε² g_iᵀ g_j + O(ε⁴)`. Gaussian pairings cancel the order `ε⁴`
four-point and odd Gaussian moments remove order `ε⁵`. Hence
`K_ijkl = O(ε⁶)`, with contributions from two quadratic terms or one
cubic term alongside linear terms. Where all linear variances are positive,
`K_ijkl / sqrt(C_ii C_jj C_kk C_ll)` is `O(ε²)`. This is a small-noise
prediction. Kinks, rounding, vanishing gradients or non-Gaussian noise
can change it. In particular iid noise alone does not imply Wick pairing.

## Estimation and proposed checks

For `n ≥ 4` independent draws, let `m_ij` and `m_ijkl` be sample central
products averaged with divisor `n`, centering each probe by its sample
mean. Use the unbiased multivariate k-statistics:

```
Ĉ_ij = n m_ij / (n-1)
S = m_ij m_kl + m_ik m_jl + m_il m_jk
K̂_ijkl = n² [(n+1) m_ijkl - (n-1) S] / [(n-1)(n-2)(n-3)].
```

The minimum sample size only defines the estimator. Predeclare indices,
noise scales and draw budget. Bootstrap whole draw vectors, retaining
paired modes and scales if they share noise. Report intervals, independent
seed replication and sensitivity to extreme draws. Adjust for multiple
probes. Report raw estimates alongside normalized ratios; suppress ratios
below a declared variance floor. Ratios need not be unbiased.

1. **Estimator controls.** Verify zero response at `ε=0`, covariance
   symmetry and positive semidefiniteness up to roundoff, and permutation
   symmetry of `K̂`. For a Gaussian linear projection with shared noise,
   recover the gradient Gram covariance and zero connected four-point
   within sampling uncertainty. A scalar symmetric ±1 fixture has fourth
   cumulant `-2`. Keep synthetic fixtures confined to integrity checks.
2. **History contrast.** Pair equal-length prefixes differing only before
   the last seven inputs, with identical positions and reset boundaries.
   Compute `R_i - R_j` per draw. Its variance is `C_ii+C_jj-2C_ij`.
   R103 forced N should give zero contrast up to numerical error. Forced F
   can retain a contrast; automatic mode can also carry filter history.
   Compare `K_iijj` and the fourth cumulant of the contrast across modes.
   A shared suffix alone can produce large covariance in every mode.
3. **Scale and mechanism.** Sweep decreasing `ε` and compare `C/ε²`
   with the linear prediction. Check whether normalized fourth cumulants
   shrink before reaching the sampling or precision floor. Repeat with
   clock, write and routing parameters perturbed separately where these
   blocks are distinct. Compare within matched perturbation budgets and
   repeat in higher precision to diagnose numerical effects.

Before any local run, extend the repository integrity checks to cover the
new perturbation, inference, data and estimator paths and use the required
guarded runner. Preserve split isolation and MATH-500 exclusion. Only
weighted predictions enter model measurements.

These intervals describe perturbation uncertainty conditional on fixed
probes and weights. Generalization across training seeds requires separate
checkpoints. A nonzero connected response can arise from normalization,
filtering or the output transform alone. It establishes neither useful
long-range inference nor a local quartic action. No independent-neuron
width law, translation symmetry across positions or posterior over trained
weights is assumed.
