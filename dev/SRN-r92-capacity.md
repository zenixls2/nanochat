# R92: four memory channels and two routing states

At one position let L ∈ ℝ⁴ be the incoming memory, s its centered,
rescaled value, q the current query and e its causal attention result.
One possible shared write is

    g = sigmoid(Aq + Be + Cs + b)
    L′ = L + g ⊙ (Uq + Ve + a).

Compute q and e before committing L′. A dense C lets one channel gate
another. Even with fixed increments, reversing two reads can change the
result: a first write changes the second gate. The additive skip contributes
I to the Jacobian; derivatives through the gate and evidence can cancel it.

## Capacity at one depth

Holding the directional stream fixed, a linear lift W s into Q, K or
answer features has rank at most four. This bound is attainable: with
constant gates 1/2, U = 0 and four independent rows of V, one write
transmits four independent evidence perturbations if the evidence spans
those directions and W has full column rank. A scalar lift transmits at
most one. Replicating one initial log radius still supplies only one
independent initial coordinate. Tied writes or insensitive downstream
projections can leave the extra channels unused.

The bound concerns a single memory interface. Earlier exits and the
vector stream provide other paths. A continuous four-coordinate summary
cannot distinguish every point of an open five-dimensional history space;
at b bits per channel it has at most 2^(4b) configurations.

## Exact finite probability closure

Condition on the prefix. If all routes share the same deterministic
trajectory (including memory and cache), each round has one row-stochastic
2×2 transition T_d. For normalized initial row r₀ and depth weights π,

    r_d = r_{d−1} T_d,    a_db = π_d r_db,    m_b = Σ_d a_db.

By induction each entry sums all paths ending at that site: extending
each predecessor path multiplies its mass by the same transition entry.
Thus the eight endpoint masses across four exits sum to one. For m_b > 0,
set t_db = a_db v_db / m_b using the lifted view. [R88](SRN-r88.md)
needs only H_b = Σ_d t_db and J_b = Σ_d t_db² (coordinatewise):

    f_b = H_b + (H_b² − J_b)/8
    p(y) = Σ_{b:m_b>0} m_b softmax(logits_b(f_b))[y].

This is normalized and exact in real arithmetic for this fusion rule.
It need not equal a mixture of per-exit softmaxes. If sampled routes
write distinct memories, paths meeting at one site can have different
future gates. Two masses then generally cease to suffice: even the mean
memory cannot determine the mean sigmoid gate. Exact finite-depth
enumeration remains possible, potentially exponential in depth.
