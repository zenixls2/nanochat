# R92 — Four gated writes under rotation

Analytical proposal extending [R91](SRN-r91.md). No measurements. Assume
simultaneous updates from the pre-step state, with the sigmoid gating the
innovation. The gate placement matters; variants are given below.

## One read and write

Use columns, stacking all current tokens. Per token, h has 32 coordinates,
m has four, and e is the projected attended evidence. For loop i = 1…4,
omit the index and hold weights and incoming cache c fixed:

    u = N(h),   s = (m − center_i)/4,   e = A(h,m;c)
    b = W_h u + W_e e + W_m s + bias,   g = sigmoid(b)
    v = V(u,e,s),   w = g ⊙ v
    h⁺ = R h + λ_i F(h,e,m),   m⁺ = m + w

Here F is the undamped block minus h; λ is fixed with respect to state.
For an R91-style innovation use V = U u / √32 with four rows. Broadcast
a scalar gate to four rows if shared. For raw h or m gate inputs replace
the corresponding preprocessing derivative by identity. R acts on the
16 pairs (j,j+16), each by angle 2 atan(turn_j). Shared learned turns
are constant during a state perturbation.

Let B = I/r − hhᵀ/(32r³), r² = hᵀh/32 + ε, be the tokenwise derivative
of N. With H = A_h and M = A_m, total gate-logit and candidate derivatives are

    L_h = W_h B + W_e H             L_m = W_m/4 + W_e M
    T_h = V_u B + V_e H             T_m = V_s/4 + V_e M
    K_x = diag(g) T_x + diag(v ⊙ g ⊙ (1−g)) L_x,   x ∈ {h,m}.

Thus the local Jacobian in (h,m) order is

    J = [ P  Q ] = [ R + λ(F_h + F_e H)    λ(F_m + F_e M) ]
        [ C  D ]   [ K_h                    I₄ + K_m        ].

F subscripts denote partials holding its other arguments fixed. For
a = h + N(h) + e and block = a + G(N(a)), set Y = I + DG(N(a)) DN(a);
then F_h = Y(I+B) − I, F_e = Y and F_m = 0. For a chunk these identities
and R repeat per token; H and M generally couple tokens. For each softmax
read with weights p, values z_j and scores l_j, before output projection,

    δread = Σ_j p_j δz_j + Σ_j p_j (z_j − read) δl_j.

Include both query and key terms in δl, and all live value paths. This
separates changes in content from changes in selection. A cached source
can change under a prompt edit even when fixed for the local Jacobian.

If the gate instead scales the residual write, for f = λF replace its
total derivative f_x by diag(g) f_x + diag(f ⊙ g ⊙ (1−g)) L_x using
32 broadcast rows, and use T_x alone for an ungated memory write.
If F consumes m⁺ instead of m, replace its explicit F_m contributions
in the top row by F_m C and F_m D respectively, keeping e pre-step.
For dynamic turns add to each rotated pair the variation
`(-y₂,y₁) 2 δturn_j/(1+turn_j²)` where y is the rotated pair.

## Four reads

Evaluate each J on its own trajectory point. Define the two-step blocks
for (b,a) = (2,1), (4,3):

    P_ba = P_b P_a + Q_b C_a       Q_ba = P_b Q_a + Q_b D_a
    C_ba = C_b P_a + D_b C_a       D_ba = C_b Q_a + D_b D_a

The full derivative from post-stem state to fourth state is

    J₄ J₃ J₂ J₁ =
    [ P₄₃ P₂₁ + Q₄₃ C₂₁    P₄₃ Q₂₁ + Q₄₃ D₂₁ ]
    [ C₄₃ P₂₁ + D₄₃ C₂₁    C₄₃ Q₂₁ + D₄₃ D₂₁ ].

Even if D_i = I, h → m → h feedback enters after two reads. For stem
initialization m₀ = φ(h₀), right-multiply by [I; Dφ]. For an external
edit ξ, add Σ_i (J₄ … J_{i+1}) ∂state_i/∂ξ|state_{i−1} with empty
product I. Include cache commits and any reused anchor in that forcing
or augment the state. Differentiate each exit through normalization,
memory lift, short-minus-long correction and mixture probabilities,
including direct edit paths. Raw state gain need not survive decoding.

Let d_i = ‖J_i − blockdiag(R_i,I)‖₂. The full singular values lie between
∏ max(0,1−d_i) and ∏(1+d_i) by orthogonality and product bounds.
The gate term obeys ‖K_x‖₂ ≤ ‖T_x‖₂ + ‖v‖∞ ‖L_x‖₂/4. Saturation
suppresses logit feedback but an open gate still passes candidate
derivatives. These bounds permit amplification and cancellation.

## Diagnostics that distinguish selection from gain

* At each depth report raw h and m RMS, write RMS, gate quantiles,
  mean g(1−g), and extreme singular values of local and cumulative J
  at fixed cache. Specify state units; rescaling m changes singular
  values. Compare normalized exit sensitivity on the same examples.
* Pair a relevant source edit with an irrelevant edit matched for
  distance, number of changed tokens and destinations, and embedding
  displacement. Keep query fixed; recompute affected caches. Report both
  RMS changes in target log odds, their difference and ratio with a
  declared floor, plus signed preference for the new over old answer
  on answer-changing edits. Bootstrap by original prompt. A rising
  ratio with vanishing relevant response gives weak evidence of use.
* Measure attention mass on relevant versus matched distractor sources
  and project the two read-derivative terms above separately onto the
  same exit log odds. Report signed contributions and their sum;
  high mass can accompany identical values or downstream cancellation.
* Replay the clean gate on edited inputs, then freeze only W_e e in
  the gate logits while allowing the residual evidence path to change.
  Compare relevant-minus-control effects to intact inference at every
  exit. Also replay clean attention weights with edited values to isolate
  rerouting. These frozen-weight interventions assess pathway dependence;
  use matched retraining to assess net predictive benefit.

These are proposed diagnostics only. Integrity coverage for the new
paths must be reviewed and extended before running or scoring them.
