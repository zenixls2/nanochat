# SRN: categorical emission before scaling

This experiment targets the **base** LM. No pretrained weights, sphere,
answer programs, neural readout, diffusion or SFT. The reference is
`dev/LEADERBOARD.md` at 92d63d4: full CORE > 0.256525 on 8 H100s,
training iterations timed separately, report validation BPB as well.
Run 6 averaged 0.262634 in 99 minutes. Local BPB cannot establish eligibility.

## Derivation before implementation

Can EM maximize the output in closed form? Yes for free categorical rows.
For the same observed token the mixture of paths must be summed **before**
predicting; selecting a single best path would change the objective.

Let a state be (controller k, site i). After observing the row's fixed BOS,
draw the first predicting state from pi. Each state emits a target y via
B[i,y], then moves according to A[ki,lj] = T[k,i,j] S[j,k,l].
Thus the joint likelihood of the row is pi[z1] times the product of
emissions and the product of the n-1 transitions. Reset only between packed
rows; a BOS inside the row is an ordinary observed symbol. For the local
byte pilot a separate BOS starts each row. All tables are stochastic.

For prior p_t let c_t = p_t b_t, with b_t the column of repeated site
likelihoods. Filter a_t = p_t .* b_t / c_t and predict p_{t+1}=a_t A.
The reverse message is h_n=1, h_t=A(b_{t+1} .* h_{t+1})/c_{t+1}.
Then gamma_t=a_t .* h_t, xi_t=diag(a_t) A diag(b_{t+1} .* h_{t+1}/c_{t+1}).
Aggregate xi via one matrix multiply over flattened batch/time; sum out
l for T, i for S. For B, scatter gamma summed over controllers by observed
token. For pi use gamma_1. These counts belong to the parameters at the
time of inference; never re-factor old derivatives with new weights.

Each M-step row maximizes sum_i (N_i + delta) log theta_i subject to
sum theta = 1. Stationarity gives theta_i = (N_i+delta)/(sum N + d delta).
Positive delta gives a strictly concave row problem and the unique MAP
solution under Dirichlet(1+delta); delta=0 gives ML when total > 0,
otherwise the old row is admissible. This is a conditional M-step, not a
global maximum of the observed likelihood. Shared logit parameters and
coupled smoothing generally lose the formula. Exact full batch EM improves
the matching penalized objective; streaming averages of expected counts
do not have that guarantee.

For prediction argmax_v sum_i p_site(i) B[i,v] is exact, with upper bound
max_i B[i,v] for any fixed v. The clean prediction matrix has rank at most
the site count. Increasing controller count alone cannot fix this bottleneck.
This is a falsifiable baseline, not an expectation of parity. Training stores
O(batch * length * states + states² + sites * vocabulary) values, never a
batch of vocabulary logits. Work is O(batch * length * states²).
