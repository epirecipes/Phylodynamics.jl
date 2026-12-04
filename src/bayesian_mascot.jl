# ==============================================================================
# bayesian_mascot.jl
# Fast Exact Skygrowth Skyline + Constant-Island :MASCOT Likelihood and
# Bayesian Posterior MCMC Sampler (Vihola Robust Adaptive Metropolis +
# Bactrian Block/Coordinate Proposals + Exact Posterior Root Probabilities
# + Multi-Tree Parallel Posterior Pooling).
# ==============================================================================

using LinearAlgebra
using Random
using Statistics

"""
    MascotSkylineCache

Precomputed tree event and `rateShift` interval schedule for zero-overhead
repeated evaluation of [`mascot_skyline_colik`](@ref) during MCMC or optimisation.
"""
struct MascotSkylineCache
    et::Vector{Float64}               # merged tree event + rateShift heights
    extant::Vector{Vector{Int}}       # extant node indices on each [et[i], et[i+1]]
    coal_nodes::Vector{Vector{Int}}   # coalescent internal nodes at height et[i+1] (in order)
    shift_idx::Vector{Int}            # rateShift interval index (1..n_shifts) for each subinterval
    shift_mid::Vector{Float64}        # midpoint height of each rateShift interval (matching BEAST2 RateShifts)
    knot_heights::Vector{Float64}     # Skygrowth knot heights [0, ..., maxHeight] (length n_epochs)
    root_node::Int                    # root node index (argmax heights)
    n_shifts::Int
    n_epochs::Int
    m::Int
    n::Int
    ntot::Int
end

"""
    prepare_mascot_skyline_cache(bdt::DatedTree; n_epochs::Int=6, n_rate_shifts::Int=20) -> MascotSkylineCache

Precompute the merged tree-event and MASCOT `rateShifts` breakpoint schedule so each
call to [`mascot_skyline_colik`](@ref) skips sorting/extant-lineage reconstruction.
Matches BEAST 2 `mascot.dynamics.StructuredSkyline` with uniform `rateShifts` in
`[0, 1] * maxHeight` and `Skygrowth` knot positions `(e - 1)/(n_epochs - 1) * maxHeight`.
"""
function prepare_mascot_skyline_cache(
    bdt::DatedTree;
    n_epochs::Int = 6,
    n_rate_shifts::Int = 20
)::MascotSkylineCache
    maxH = bdt.maxHeight
    n_shifts = n_epochs == 1 ? 1 : max(1, n_rate_shifts)

    # Shift boundaries matching BEAST 2 StructuredSkyline: 0, 1/n_shifts, ..., 1.0 * maxH
    shift_bounds = [maxH * (i / n_shifts) for i in 0:n_shifts]
    shift_mid = [0.5 * (shift_bounds[i] + shift_bounds[i + 1]) for i in 1:n_shifts]

    knot_heights = if n_epochs == 1
        [0.0]
    else
        [maxH * ((e - 1) / (n_epochs - 1)) for e in 1:n_epochs]
    end

    # Merge unique tree event heights with shift boundaries inside (0, maxH)
    raw_et = Float64[]
    append!(raw_et, bdt.heights)
    if n_shifts > 1
        for i in 1:(n_shifts - 1)
            push!(raw_et, shift_bounds[i + 1])
        end
    end
    et = sort!(unique(raw_et))

    ext_list, nah = eventTimes2extant(et, bdt.heights, bdt.parentheight)
    n_int = length(et) - 1
    coal_nodes = Vector{Vector{Int}}(undef, n_int)
    shift_idx = Vector{Int}(undef, n_int)

    for ih in 1:n_int
        h0 = et[ih]
        h1 = et[ih + 1]
        hm = 0.5 * (h0 + h1)
        if n_shifts == 1
            shift_idx[ih] = 1
        else
            si = clamp(floor(Int, (hm / maxH) * n_shifts) + 1, 1, n_shifts)
            shift_idx[ih] = si
        end
        newNodes = [u for u in nah[ih + 1] if u > bdt.n]
        if isempty(newNodes)
            coal_nodes[ih] = Int[]
        else
            coal_nodes[ih] = _new_nodes_order(newNodes, ext_list[ih], bdt)
        end
    end

    root_node = argmax(bdt.heights)
    return MascotSkylineCache(
        et, ext_list, coal_nodes, shift_idx, shift_mid, knot_heights,
        root_node, n_shifts, n_epochs, bdt.m, bdt.n, bdt.n + bdt.Nnode
    )
end

# Evaluate BEAST 2 Skygrowth piecewise-linear logNe(h) at height h
@inline function _skygrowth_logne(
    logNe_knots::AbstractMatrix{T},
    knot_heights::Vector{Float64},
    k::Int,
    h::Float64
)::T where {T<:Real}
    ne = length(knot_heights)
    if ne == 1 || h <= knot_heights[1]
        return logNe_knots[k, 1]
    end
    if h >= knot_heights[ne]
        return logNe_knots[k, ne]
    end
    @inbounds for j in 1:(ne - 1)
        if h < knot_heights[j + 1]
            w = (h - knot_heights[j]) / (knot_heights[j + 1] - knot_heights[j])
            return logNe_knots[k, j] + T(w) * (logNe_knots[k, j + 1] - logNe_knots[k, j])
        end
    end
    return logNe_knots[k, ne]
end

"""
    mascot_skyline_colik(bdt::DatedTree, logNe_knots::AbstractMatrix{<:Real},
                         mig_mat::AbstractMatrix{<:Real};
                         cache=nothing, rate_mode=:forward, n_rate_shifts=20,
                         max_rate=100.0, rtol=1e-4, atol=1e-6,
                         return_root=false)

Exact Müller et al. (2018) / BEAST 2 `StructuredSkyline` + `Skygrowth` structured coalescent
log-likelihood using adaptive Dormand–Prince RK45 (`_dopri5_mascot_diag!`).

- `logNe_knots`: `(m × n_epochs)` matrix of log effective population sizes at evenly spaced
  knots from present (`h = 0`) to root (`h = maxHeight`). Set `n_epochs = 1` for constant island.
- `mig_mat`: `(m × m)` matrix of migration rates:
  - `rate_mode = :forward` (matches BEAST 2 `MASCOT-Skyline`): `mig_mat[a, b] = f_{a → b}`
    (forward per-lineage rate from `a` to `b`), giving backward transition rate
    `R[a, b](t) = min(max_rate, f_{a → b} * Ne_a(t) / Ne_b(t))`.
  - `rate_mode = :backward` (matches `PhyDyn PopModelIsland` / `MASCOT Constant`):
    `mig_mat[l, k] = b_{l → k}` (backward rate from `l` to `k`), giving `R[k, l] = b_{l → k}`.
- When `return_root=true`, returns `(loglik, root_probs)` at zero extra ODE cost.
"""
function mascot_skyline_colik(
    bdt::DatedTree,
    logNe_knots::AbstractMatrix{T1},
    mig_mat::AbstractMatrix{T2};
    cache::Union{Nothing,MascotSkylineCache} = nothing,
    rate_mode::Symbol = :forward,
    n_rate_shifts::Int = 20,
    max_rate::Float64 = 100.0,
    rtol::Float64 = 1e-4,
    atol::Float64 = 1e-6,
    return_root::Bool = false
) where {T1<:Real, T2<:Real}
    T = promote_type(Float64, T1, T2)
    m, n_epochs = size(logNe_knots)
    m == bdt.m || throw(DimensionMismatch("logNe_knots rows ($m) != bdt.m ($(bdt.m))"))
    size(mig_mat) == (m, m) || throw(DimensionMismatch("mig_mat must be ($m, $m)"))

    sc = cache === nothing ? prepare_mascot_skyline_cache(bdt; n_epochs=n_epochs, n_rate_shifts=n_rate_shifts) : cache
    z_T = zero(T)

    # Precompute Ne, coal_rate, and backward transition generator R for each rateShift interval
    n_shifts = sc.n_shifts
    coal_shifts = Vector{Vector{T}}(undef, n_shifts)
    R_shifts = Vector{Matrix{T}}(undef, n_shifts)
    Ne_tmp = Vector{T}(undef, m)

    @inbounds for s in 1:n_shifts
        hm = sc.shift_mid[s]
        cr = Vector{T}(undef, m)
        for k in 1:m
            ln_ne = _skygrowth_logne(logNe_knots, sc.knot_heights, k, hm)
            ln_p = _primal_val(ln_ne)
            if !isfinite(ln_p) || ln_p < -20.0 || ln_p > 20.0
                return return_root ? (T(-Inf), fill(1.0 / m, m)) : T(-Inf)
            end
            nek = exp(ln_ne)
            Ne_tmp[k] = nek
            cr[k] = one(T) / nek
        end
        coal_shifts[s] = cr

        R = zeros(T, m, m)
        for l in 1:m
            col_sum = z_T
            for k in 1:m
                if k != l
                    raw_r = if rate_mode === :forward
                        # Forward a=k -> b=l gives backward l -> k at rate f[k, l] * Ne[k] / Ne[l]
                        T(mig_mat[k, l]) * Ne_tmp[k] * cr[l]
                    else
                        # Backward l -> k directly
                        T(mig_mat[l, k])
                    end
                    rp = _primal_val(raw_r)
                    if rp < 0.0 || !isfinite(rp)
                        return return_root ? (T(-Inf), fill(1.0 / m, m)) : T(-Inf)
                    end
                    r = rp > max_rate ? T(max_rate) : raw_r
                    R[k, l] = r
                    col_sum += r
                end
            end
            R[l, l] = -col_sum
        end
        R_shifts[s] = R
    end

    # Preallocate RK45 work buffers once across the tree
    mstates = fill(T(NaN), m, sc.ntot)
    @inbounds for j in 1:sc.n, k in 1:m
        mstates[k, j] = T(bdt.sampleStates[j, k])
    end

    max_ext = sc.n
    P_buf  = zeros(T, m, max_ext)
    P_tmp  = zeros(T, m, max_ext)
    P_new  = zeros(T, m, max_ext)
    k1_buf = zeros(T, m, max_ext)
    k2_buf = zeros(T, m, max_ext)
    k3_buf = zeros(T, m, max_ext)
    k4_buf = zeros(T, m, max_ext)
    k5_buf = zeros(T, m, max_ext)
    k6_buf = zeros(T, m, max_ext)
    k7_buf = zeros(T, m, max_ext)
    A_buf  = zeros(T, m)
    c_buf  = zeros(T, m)
    pa_buf = zeros(T, m)
    root_probs = fill(1.0 / m, m)

    L = z_T
    loglik = z_T
    et = sc.et

    for ih in 1:(length(et) - 1)
        h0 = et[ih]
        h1 = et[ih + 1]
        extantLines = sc.extant[ih]
        nextant = length(extantLines)
        nextant == 0 && continue

        si = sc.shift_idx[ih]
        R = R_shifts[si]
        coal_rate = coal_shifts[si]

        @inbounds for j in 1:nextant
            u = extantLines[j]
            for k in 1:m
                P_buf[k, j] = mstates[k, u]
            end
        end

        L_int = _dopri5_mascot_diag!(
            view(P_buf, :, 1:nextant),
            view(P_tmp, :, 1:nextant),
            view(P_new, :, 1:nextant),
            view(k1_buf, :, 1:nextant),
            view(k2_buf, :, 1:nextant),
            view(k3_buf, :, 1:nextant),
            view(k4_buf, :, 1:nextant),
            view(k5_buf, :, 1:nextant),
            view(k6_buf, :, 1:nextant),
            view(k7_buf, :, 1:nextant),
            R, coal_rate, A_buf, c_buf,
            h0, h1, rtol, atol
        )
        if !isfinite(_primal_val(L_int))
            return return_root ? (T(-Inf), root_probs) : T(-Inf)
        end
        L += L_int

        @inbounds for j in 1:nextant
            u = extantLines[j]
            for k in 1:m
                mstates[k, u] = P_buf[k, j]
            end
        end

        cnodes = sc.coal_nodes[ih]
        isempty(cnodes) && continue

        # Evaluate coalescent rate at exact coalescent height h1 (Skygrowth continuous or shift)
        # Note: BEAST 2 StructuredSkyline uses the interval's coal_rate at the coalescent event
        for alpha in cnodes
            u = bdt.daughters[alpha, 1]
            v = bdt.daughters[alpha, 2]
            corate = z_T
            @inbounds for k in 1:m
                val = mstates[k, u] * mstates[k, v] * coal_rate[k]
                pa_buf[k] = val
                corate += val
            end
            cr_p = _primal_val(corate)
            if cr_p <= 0.0 || !isfinite(cr_p) || !isfinite(_primal_val(L))
                return return_root ? (T(-Inf), root_probs) : T(-Inf)
            end
            inv_cr = one(T) / corate
            @inbounds for k in 1:m
                pa_k = pa_buf[k] * inv_cr
                pa_buf[k] = pa_k
                mstates[k, alpha] = pa_k
            end
            if return_root && alpha == sc.root_node
                @inbounds for k in 1:m
                    root_probs[k] = Float64(_primal_val(pa_buf[k]))
                end
            end
            loglik += log(corate) - L
            if !isfinite(_primal_val(loglik))
                return return_root ? (T(-Inf), root_probs) : T(-Inf)
            end
            L = z_T
        end
    end

    return return_root ? (loglik, root_probs) : loglik
end

# ------------------------------------------------------------------------------
# Geyer Initial Positive Sequence ESS & exact 95% HPD helpers
# ------------------------------------------------------------------------------
function _compute_ess(x::AbstractVector{Float64})::Float64
    n = length(x)
    n < 10 && return Float64(n)
    mu = mean(x)
    xc = x .- mu
    v = dot(xc, xc) / n
    v <= 0.0 && return Float64(n)
    maxlag = min(n ÷ 2, 1000)
    tau = 1.0
    k = 1
    while k + 1 < maxlag
        ac1 = dot(view(xc, 1:(n - k)), view(xc, (k + 1):n)) / (v * n)
        ac2 = dot(view(xc, 1:(n - k - 1)), view(xc, (k + 2):n)) / (v * n)
        sp = ac1 + ac2
        sp <= 0.0 && break
        tau += 2.0 * sp
        k += 2
    end
    return max(1.0, n / tau)
end

function _compute_hpd95(samples::AbstractVector{Float64})::Tuple{Float64,Float64}
    s = sort(samples)
    n = length(s)
    n < 2 && return (s[1], s[1])
    k = max(1, floor(Int, 0.95 * n))
    best_w = Inf
    best_i = 1
    @inbounds for i in 1:(n - k)
        w = s[i + k] - s[i]
        if w < best_w
            best_w = w
            best_i = i
        end
    end
    return (s[best_i], s[best_i + k])
end

# Bactrian bimodal random-walk draw (Yang & Rodriguez 2013, m=0.95; matches BEAST 2)
@inline function _randn_bactrian(rng::AbstractRNG, m_bact::Float64 = 0.95)::Float64
    s = sqrt(1.0 - m_bact * m_bact)
    sgn = rand(rng) < 0.5 ? 1.0 : -1.0
    return sgn * m_bact + s * randn(rng)
end

"""
    MascotMCMCResult

Posterior summary and thinned MCMC samples returned by [`mascot_mcmc`](@ref) or
[`mascot_ensemble_mcmc`](@ref).
"""
struct MascotMCMCResult
    demes::Vector{String}
    n_epochs::Int
    rate_mode::Symbol
    n_samples::Int
    # Posterior arrays (post-burn-in thinned draws)
    ne_gmean_samples::Matrix{Float64}     # (n_samples × m) geometric mean Ne across epochs
    logne_knot_samples::Array{Float64,3}  # (n_samples × m × n_epochs)
    f_fwd_samples::Array{Float64,3}       # (n_samples × m × m) forward migration rates f_{a -> b}
    b_mig_samples::Array{Float64,3}       # (n_samples × m × m) backward migration rates b_{l -> k}
    root_prob_samples::Matrix{Float64}    # (n_samples × m) exact posterior root state probabilities
    loglik_samples::Vector{Float64}
    logpost_samples::Vector{Float64}
    # Posterior summaries
    ne_median::Vector{Float64}
    ne_hpd_lo::Vector{Float64}
    ne_hpd_hi::Vector{Float64}
    f_fwd_median::Matrix{Float64}
    f_fwd_hpd_lo::Matrix{Float64}
    f_fwd_hpd_hi::Matrix{Float64}
    root_probs_mean::Vector{Float64}
    # Diagnostics
    ess_logpost::Float64
    ess_ne_min::Float64
    ess_ne_med::Float64
    ess_mig_min::Float64
    ess_mig_med::Float64
    accept_ram::Float64
    accept_coord::Float64
    elapsed_sec::Float64
end

function _summarize_mcmc_arrays(
    demes::Vector{String},
    n_epochs::Int,
    rate_mode::Symbol,
    logne_draws::Array{Float64,3},
    f_draws::Array{Float64,3},
    b_draws::Array{Float64,3},
    root_draws::Matrix{Float64},
    ll_draws::Vector{Float64},
    lp_draws::Vector{Float64},
    accept_ram::Float64,
    accept_coord::Float64,
    elapsed_sec::Float64
)::MascotMCMCResult
    ns, m, _ = size(logne_draws)
    ne_gm = Matrix{Float64}(undef, ns, m)
    for i in 1:ns, k in 1:m
        ne_gm[i, k] = exp(mean(view(logne_draws, i, k, :)))
    end

    ne_med = Vector{Float64}(undef, m)
    ne_lo = Vector{Float64}(undef, m)
    ne_hi = Vector{Float64}(undef, m)
    ne_esses = Float64[]
    for k in 1:m
        col = view(ne_gm, :, k)
        ne_med[k] = median(col)
        ne_lo[k], ne_hi[k] = _compute_hpd95(collect(col))
        push!(ne_esses, _compute_ess(collect(col)))
    end

    f_med = zeros(Float64, m, m)
    f_lo = zeros(Float64, m, m)
    f_hi = zeros(Float64, m, m)
    mig_esses = Float64[]
    for a in 1:m, b in 1:m
        if a != b
            col = collect(view(f_draws, :, a, b))
            f_med[a, b] = median(col)
            f_lo[a, b], f_hi[a, b] = _compute_hpd95(col)
            push!(mig_esses, _compute_ess(col))
        end
    end

    r_mean = vec(mean(root_draws; dims=1))
    r_sum = sum(r_mean)
    if r_sum > 0.0
        r_mean ./= r_sum
    end

    return MascotMCMCResult(
        copy(demes), n_epochs, rate_mode, ns,
        ne_gm, logne_draws, f_draws, b_draws, root_draws, ll_draws, lp_draws,
        ne_med, ne_lo, ne_hi, f_med, f_lo, f_hi, r_mean,
        _compute_ess(lp_draws),
        minimum(ne_esses), median(ne_esses),
        minimum(mig_esses), median(mig_esses),
        accept_ram, accept_coord, elapsed_sec
    )
end

"""
    mascot_mcmc(bdt::DatedTree;
                n_epochs::Int=1,
                rate_mode::Symbol=:forward,
                n_steps::Int=80_000,
                burnin_frac::Float64=0.25,
                thin::Int=80,
                n_rate_shifts::Int=20,
                logne_prior_mean::Float64=2.5,
                logne_prior_sd::Float64=2.0,
                gmrf_sd::Float64=0.35,
                logne_bounds::Tuple{Float64,Float64}=(-0.7, 7.0),
                mig_prior_type::Symbol=:exponential,
                mig_exp_mean::Float64=0.25,
                mig_bounds::Tuple{Float64,Float64}=(1e-5, 10.0),
                rtol::Float64=1e-4,
                atol::Float64=1e-6,
                seed::Int=202612) -> MascotMCMCResult

Bayesian MCMC posterior sampling for the exact `:MASCOT` structured coalescent
(both Constant-Island `n_epochs=1` and Skygrowth GMRF Skyline `n_epochs=6`).

Uses a hybrid kernel combining:
1. Vihola (2012) Robust Adaptive Metropolis (RAM) full-covariance updates in unconstrained/bounded
   log-space (adapting the Cholesky factor during burn-in to target acceptance 0.234),
2. Joint deme-level `logNe` / epoch-trajectory Bactrian random-walk proposals,
3. Single-coordinate Bactrian random-walk updates (`m = 0.95`, matching BEAST 2),

with exact log-transform Jacobians (`+log(r)` for Exponential migration rate priors) and
zero-extra-cost posterior-averaged root state probabilities at every thinned draw.
"""
function mascot_mcmc(
    bdt::DatedTree;
    n_epochs::Int = 1,
    rate_mode::Symbol = :forward,
    n_steps::Int = 80_000,
    burnin_frac::Float64 = 0.25,
    thin::Int = 80,
    n_rate_shifts::Int = 20,
    logne_prior_mean::Float64 = 2.5,
    logne_prior_sd::Float64 = 2.0,
    gmrf_sd::Float64 = 0.35,
    logne_bounds::Tuple{Float64,Float64} = (-0.7, 7.0),
    mig_prior_type::Symbol = :exponential,
    mig_exp_mean::Float64 = 0.25,
    mig_bounds::Tuple{Float64,Float64} = (1e-5, 10.0),
    rtol::Float64 = 1e-4,
    atol::Float64 = 1e-6,
    seed::Int = 202612
)::MascotMCMCResult
    t_start = time()
    rng = MersenneTwister(seed)
    m = bdt.m
    n_ne = m * n_epochs
    n_mig = m * (m - 1)
    dim = n_ne + n_mig

    sc = prepare_mascot_skyline_cache(bdt; n_epochs=n_epochs, n_rate_shifts=n_rate_shifts)
    lo_ne, hi_ne = logne_bounds
    lo_lm = log(mig_bounds[1])
    hi_lm = log(mig_bounds[2])
    inv_var_ne = 1.0 / (logne_prior_sd^2)
    inv_var_gmrf = 1.0 / (gmrf_sd^2)
    inv_mig_mean = 1.0 / mig_exp_mean

    # Unpack parameter vector x = [logNe (m × n_epochs, col-major); log_mig (m*(m-1) off-diag)]
    logNe_buf = Matrix{Float64}(undef, m, n_epochs)
    mig_buf = zeros(Float64, m, m)

    function unpack!(x::Vector{Float64})
        idx = 1
        @inbounds for e in 1:n_epochs, k in 1:m
            logNe_buf[k, e] = x[idx]
            idx += 1
        end
        @inbounds for a in 1:m, b in 1:m
            if a != b
                mig_buf[a, b] = exp(x[idx])
                idx += 1
            else
                mig_buf[a, b] = 0.0
            end
        end
    end

    # Exact log-prior in x = (logNe, log_mig) coordinates, including Jacobian +sum(log_mig)
    function log_prior(x::Vector{Float64})::Float64
        lp = 0.0
        # Bounds check
        @inbounds for i in 1:n_ne
            v = x[i]
            (v < lo_ne || v > hi_ne) && return -Inf
        end
        @inbounds for i in (n_ne + 1):dim
            v = x[i]
            (v < lo_lm || v > hi_lm) && return -Inf
        end
        # First-epoch logNe ~ Normal(logne_prior_mean, logne_prior_sd)
        @inbounds for k in 1:m
            d0 = x[k] - logne_prior_mean
            lp -= 0.5 * d0 * d0 * inv_var_ne
        end
        # GMRF first-order differences across epochs (matches BEAST 2 mascot.util.Difference)
        if n_epochs > 1
            @inbounds for e in 1:(n_epochs - 1), k in 1:m
                v_prev = x[(e - 1) * m + k]
                v_curr = x[e * m + k]
                dd = v_curr - v_prev
                lp -= 0.5 * dd * dd * inv_var_gmrf
            end
        end
        # Migration rate prior in log-rate space u = log(r):
        # Exp(mean=mu): p(r) = (1/mu)*exp(-r/mu) => log p(u) = -exp(u)/mu + u + const
        if mig_prior_type === :exponential
            @inbounds for i in (n_ne + 1):dim
                u = x[i]
                lp += -exp(u) * inv_mig_mean + u
            end
        else
            # LogNormal(-2.3, 1.25) => Normal(-2.3, 1.25) on u directly
            @inbounds for i in (n_ne + 1):dim
                d = x[i] + 2.3
                lp -= 0.5 * (d / 1.25)^2
            end
        end
        return lp
    end

    function eval_state(x::Vector{Float64}; need_root::Bool = false)
        lp = log_prior(x)
        if !isfinite(lp)
            return (-Inf, -Inf, -Inf, fill(1.0 / m, m))
        end
        unpack!(x)
        if need_root
            ll, rp = mascot_skyline_colik(bdt, logNe_buf, mig_buf; cache=sc, rate_mode=rate_mode, rtol=rtol, atol=atol, return_root=true)
            return (ll + lp, ll, lp, rp)
        else
            ll = mascot_skyline_colik(bdt, logNe_buf, mig_buf; cache=sc, rate_mode=rate_mode, rtol=rtol, atol=atol, return_root=false)
            return (ll + lp, ll, lp, Float64[])
        end
    end

    # Neutral starting state (matching BEAST 2 initial values: Ne=10, mig=0.08)
    x_curr = Vector{Float64}(undef, dim)
    x_curr[1:n_ne] .= log(10.0)
    x_curr[(n_ne + 1):dim] .= log(0.08)
    lpost_curr, llik_curr, lpri_curr, rp_curr = eval_state(x_curr; need_root=true)

    # Adaptive proposal state
    # 1. Vihola (2012) RAM lower-triangular Cholesky factor S (dim × dim)
    S = Matrix{Float64}(I, dim, dim) .* (0.35 / sqrt(dim))
    target_acc_ram = 0.234
    ram_gamma = 0.66
    ram_iter = 0

    # 2. Per-coordinate Bactrian RW step sizes (adapted during burn-in to ~0.35)
    coord_scale = fill(0.45, dim)
    coord_acc = zeros(Int, dim)
    coord_try = zeros(Int, dim)

    # 3. Per-deme Skyline trajectory shift scale (shifts all epochs of deme k together)
    deme_shift_scale = fill(0.35, m)

    burnin = floor(Int, n_steps * burnin_frac)
    n_keep = div(n_steps - burnin, thin) + 1
    logne_draws = Array{Float64,3}(undef, n_keep, m, n_epochs)
    f_draws = Array{Float64,3}(undef, n_keep, m, m)
    b_draws = Array{Float64,3}(undef, n_keep, m, m)
    root_draws = Matrix{Float64}(undef, n_keep, m)
    ll_draws = Vector{Float64}(undef, n_keep)
    lp_draws = Vector{Float64}(undef, n_keep)

    x_prop = similar(x_curr)
    u_vec = Vector{Float64}(undef, dim)
    Su_vec = Vector{Float64}(undef, dim)
    S_new_cov = Matrix{Float64}(undef, dim, dim)

    n_ram_try = 0
    n_ram_acc = 0
    n_coord_try = 0
    n_coord_acc = 0
    keep_idx = 0

    for step in 1:n_steps
        r_move = rand(rng)
        if r_move < 0.45 && step > 500
            # Vihola RAM full-covariance multivariate proposal
            ram_iter += 1
            @inbounds for i in 1:dim
                u_vec[i] = randn(rng)
            end
            mul!(Su_vec, S, u_vec)
            @inbounds for i in 1:dim
                x_prop[i] = x_curr[i] + Su_vec[i]
            end
            lpost_p, llik_p, lpri_p, _ = eval_state(x_prop; need_root=false)
            log_alpha = isfinite(lpost_p) ? min(0.0, lpost_p - lpost_curr) : -Inf
            alpha = isfinite(log_alpha) ? exp(log_alpha) : 0.0
            if step > burnin
                n_ram_try += 1
            end
            if log(rand(rng)) < log_alpha
                x_curr .= x_prop
                lpost_curr = lpost_p
                llik_curr = llik_p
                lpri_curr = lpri_p
                if step > burnin
                    n_ram_acc += 1
                end
            end
            # Adapt S during burn-in only (maintains strict stationarity post-burn-in!)
            if step <= burnin
                eta = min(0.5, ram_iter^(-ram_gamma))
                unorm2 = dot(u_vec, u_vec)
                if unorm2 > 1e-12
                    delta = eta * (alpha - target_acc_ram) / unorm2
                    # Update S * (I + delta * u * u') * S' safely via Cholesky
                    # Compute S_cov = S * S' + delta * (S*u)*(S*u)'
                    mul!(S_new_cov, S, transpose(S))
                    @inbounds for j in 1:dim, i in 1:dim
                        S_new_cov[i, j] += delta * Su_vec[i] * Su_vec[j]
                    end
                    # Small ridge for numerical positive definiteness
                    @inbounds for i in 1:dim
                        S_new_cov[i, i] = max(S_new_cov[i, i], 1e-8)
                    end
                    F = cholesky(Symmetric(S_new_cov); check=false)
                    if issuccess(F)
                        copyto!(S, F.L)
                    end
                end
            end
        elseif n_epochs > 1 && r_move < 0.65
            # Joint per-deme Skyline shift (moves all epochs of one deme together)
            k = rand(rng, 1:m)
            dz = deme_shift_scale[k] * _randn_bactrian(rng)
            x_prop .= x_curr
            @inbounds for e in 1:n_epochs
                x_prop[(e - 1) * m + k] += dz
            end
            lpost_p, llik_p, lpri_p, _ = eval_state(x_prop; need_root=false)
            log_alpha = isfinite(lpost_p) ? min(0.0, lpost_p - lpost_curr) : -Inf
            if log(rand(rng)) < log_alpha
                x_curr .= x_prop
                lpost_curr = lpost_p
                llik_curr = llik_p
                lpri_curr = lpri_p
            end
        else
            # Single-coordinate Bactrian random walk
            j = rand(rng, 1:dim)
            x_prop .= x_curr
            x_prop[j] += coord_scale[j] * _randn_bactrian(rng)
            lpost_p, llik_p, lpri_p, _ = eval_state(x_prop; need_root=false)
            log_alpha = isfinite(lpost_p) ? min(0.0, lpost_p - lpost_curr) : -Inf
            if step <= burnin
                coord_try[j] += 1
            else
                n_coord_try += 1
            end
            if log(rand(rng)) < log_alpha
                x_curr .= x_prop
                lpost_curr = lpost_p
                llik_curr = llik_p
                lpri_curr = lpri_p
                if step <= burnin
                    coord_acc[j] += 1
                else
                    n_coord_acc += 1
                end
            end
            # Periodic per-coordinate tuning during burn-in
            if step <= burnin && coord_try[j] >= 40
                rate_j = coord_acc[j] / coord_try[j]
                if rate_j > 0.40
                    coord_scale[j] = min(2.5, coord_scale[j] * 1.25)
                elseif rate_j < 0.25
                    coord_scale[j] = max(0.02, coord_scale[j] * 0.80)
                end
                coord_acc[j] = 0
                coord_try[j] = 0
            end
        end

        # Record thinned post-burn-in sample (including exact root probs!)
        if step >= burnin && ((step - burnin) % thin == 0)
            keep_idx += 1
            if keep_idx <= n_keep
                lpost_r, llik_r, _, rp_r = eval_state(x_curr; need_root=true)
                unpack!(x_curr)
                @inbounds for e in 1:n_epochs, k in 1:m
                    logne_draws[keep_idx, k, e] = logNe_buf[k, e]
                end
                # Compute both forward f_{a->b} and backward b_{l->k}
                # Note: for Skyline with rate_mode=:forward, f_{a->b} is constant across epochs;
                # for rate_mode=:backward, f_{a->b} = b_{b->a} * Ne_b / Ne_a (using geometric mean Ne)
                ne_gm_now = [exp(mean(view(logNe_buf, k, :))) for k in 1:m]
                @inbounds for a in 1:m, b in 1:m
                    if a == b
                        f_draws[keep_idx, a, b] = 0.0
                        b_draws[keep_idx, a, b] = 0.0
                    elseif rate_mode === :forward
                        f_draws[keep_idx, a, b] = mig_buf[a, b]
                        b_draws[keep_idx, a, b] = mig_buf[b, a] * ne_gm_now[b] / ne_gm_now[a]
                    else
                        b_draws[keep_idx, a, b] = mig_buf[a, b]
                        f_draws[keep_idx, a, b] = mig_buf[b, a] * ne_gm_now[b] / ne_gm_now[a]
                    end
                end
                @inbounds for k in 1:m
                    root_draws[keep_idx, k] = rp_r[k]
                end
                ll_draws[keep_idx] = llik_r
                lp_draws[keep_idx] = lpost_r
            end
        end
    end

    actual_n = min(keep_idx, n_keep)
    return _summarize_mcmc_arrays(
        bdt.demes, n_epochs, rate_mode,
        logne_draws[1:actual_n, :, :],
        f_draws[1:actual_n, :, :],
        b_draws[1:actual_n, :, :],
        root_draws[1:actual_n, :],
        ll_draws[1:actual_n],
        lp_draws[1:actual_n],
        n_ram_try > 0 ? n_ram_acc / n_ram_try : 0.0,
        n_coord_try > 0 ? n_coord_acc / n_coord_try : 0.0,
        time() - t_start
    )
end

"""
    mascot_ensemble_mcmc(trees::AbstractVector{DatedTree}; kwargs...) -> MascotMCMCResult

Tier 2b empirical-tree Bayesian marginalisation: runs independent [`mascot_mcmc`](@ref)
chains in parallel across `trees` using `Threads.@threads` and pools their post-burn-in
posterior draws directly (`p(θ | data) ≈ (1/M) ∑_t p(θ | T_t)`).
"""
function mascot_ensemble_mcmc(
    trees::AbstractVector{DatedTree};
    seed::Int = 202612,
    kwargs...
)::MascotMCMCResult
    t_start = time()
    nt = length(trees)
    nt >= 1 || throw(ArgumentError("trees must be non-empty"))
    results = Vector{MascotMCMCResult}(undef, nt)
    Threads.@threads for i in 1:nt
        results[i] = mascot_mcmc(trees[i]; seed = seed + 1009 * i, kwargs...)
    end

    demes = results[1].demes
    n_epochs = results[1].n_epochs
    rate_mode = results[1].rate_mode
    m = length(demes)
    tot_n = sum(r.n_samples for r in results)

    logne_all = Array{Float64,3}(undef, tot_n, m, n_epochs)
    f_all = Array{Float64,3}(undef, tot_n, m, m)
    b_all = Array{Float64,3}(undef, tot_n, m, m)
    root_all = Matrix{Float64}(undef, tot_n, m)
    ll_all = Vector{Float64}(undef, tot_n)
    lp_all = Vector{Float64}(undef, tot_n)

    pos = 1
    for r in results
        k = r.n_samples
        logne_all[pos:(pos + k - 1), :, :] .= r.logne_knot_samples
        f_all[pos:(pos + k - 1), :, :] .= r.f_fwd_samples
        b_all[pos:(pos + k - 1), :, :] .= r.b_mig_samples
        root_all[pos:(pos + k - 1), :] .= r.root_prob_samples
        ll_all[pos:(pos + k - 1)] .= r.loglik_samples
        lp_all[pos:(pos + k - 1)] .= r.logpost_samples
        pos += k
    end

    return _summarize_mcmc_arrays(
        demes, n_epochs, rate_mode,
        logne_all, f_all, b_all, root_all, ll_all, lp_all,
        mean(r.accept_ram for r in results),
        mean(r.accept_coord for r in results),
        time() - t_start
    )
end
