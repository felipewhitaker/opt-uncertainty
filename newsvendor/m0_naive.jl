# ============================================================================
# M0: Naive (non-coupled) newsvendor with advertising
# Single LP, piecewise-linear (convex-hull) approximation of uplift g(a)
# ============================================================================
module NewsvendorNaive

using JuMP, HiGHS, Distributions, Printf

export PARAMS, demand_scenarios, uplift_breakpoints, g_exact,
    analytical_solution, solve_m0

# ---------------------------------------------------------------------------
# Parameters (shared across all model files)
# ---------------------------------------------------------------------------
const PARAMS = (
    p = 2.5,          # selling price per newspaper
    c = 1.2,          # purchase cost per newspaper
    s = 0.1,          # salvage value per leftover newspaper
    alpha = 300.0,     # uplift saturation level
    beta = 0.01,       # uplift saturation rate
    A_max = 500.0,     # ad spend cap
    xi_mean = 1000.0,  # base demand mean
    xi_std = 200.0,     # base demand std
    n_scenarios = 25,  # discrete demand scenarios (equiprobable)
    n_segments = 12,   # PWL breakpoints for the uplift curve
)

"""
    demand_scenarios(mu, sigma, n) -> (xi, prob)

Equiprobable discretization of Normal(mu, sigma^2) via mid-quantiles.
Mid-point (rather than endpoint) quantiles reproduce the mean and are
less biased than naive sampling for moderate n.
"""
function demand_scenarios(mu, sigma, n::Int)
    prob = fill(1.0 / n, n)
    xi = [quantile(Normal(mu, sigma), (i - 0.5) / n) for i in 1:n]
    return max.(xi, 0.0), prob
end

"""
    uplift_breakpoints(A_max, n_pts) -> (a_bp, g_bp)

Breakpoints of the concave uplift curve g(a) = α(1 - exp(-βa)).
Used by ALL PWL approximations (naive and coupled).
"""
function uplift_breakpoints(A_max, n_pts::Int)
    a_bp = collect(range(0.0, A_max; length = n_pts))
    g_bp = g_exact.(a_bp)
    return a_bp, g_bp
end

g_exact(a) = PARAMS.alpha * (1 - exp(-PARAMS.beta * a))

"""
    analytical_solution() -> NamedTuple

Closed-form M0 optimum: a* = ln(αβ(p-c))/β, q* = g(a*) + F⁻¹(fractile).
Serves as ground truth for validating the LP (up to discretization error).
"""
function analytical_solution(; params = PARAMS)
    (; p, c, s, alpha, beta, xi_mean, xi_std, A_max) = params
    margin = p - c
    fractile = margin / (p - s)
    xi_q = quantile(Normal(xi_mean, xi_std), fractile)
    inner = alpha * beta * margin
    a_star = inner <= 1 ? 0.0 : min(A_max, log(inner) / beta)
    return (
        a_star = a_star,
        q_star = g_exact(a_star) + xi_q,
        g_star = g_exact(a_star),
        fractile = fractile,
    )
end

"""
    solve_m0(; params, n_scenarios, n_segments) -> NamedTuple

Non-coupled model: independent caps q ∈ [0, ∞), a ∈ [0, A_max].

PWL uplift via convex-combination (lambda) formulation. No SOS2 / binaries:
g is concave, we maximize, and more uplift can only relax the demand caps —
so the LP relaxation's optimum sits on the upper hull automatically.
"""
function solve_m0(;
        params = PARAMS, n_scenarios = params.n_scenarios,
        n_segments = params.n_segments
    )
    (; p, c, s, A_max, xi_mean, xi_std) = params

    xi, prob = demand_scenarios(xi_mean, xi_std, n_scenarios)
    a_bp, g_bp = uplift_breakpoints(A_max, n_segments)
    n_bp = length(a_bp)
    K = n_scenarios

    model = Model(HiGHS.Optimizer)
    set_silent(model)

    # --- first stage -------------------------------------------------------
    @variable(model, q >= 0)                # newspapers bought
    @variable(model, 0 <= a <= A_max)        # ad spend
    @variable(model, λ[1:n_bp] >= 0)        # PWL weights over breakpoints
    @variable(model, z >= 0)                # uplift z = g(a)

    @constraint(model, sum(λ[i] for i in 1:n_bp) == 1)
    @constraint(model, a == sum(a_bp[i] * λ[i] for i in 1:n_bp))
    @constraint(model, z == sum(g_bp[i] * λ[i] for i in 1:n_bp))

    # --- second stage (scenario-indexed recourse) --------------------------
    @variable(model, w[1:K] >= 0)           # sold per scenario
    @variable(model, r[1:K] >= 0)           # salvaged per scenario
    @constraint(model, [k in 1:K], w[k] <= xi[k] + z)
    @constraint(model, [k in 1:K], w[k] + r[k] == q)

    @objective(
        model, Max,
        sum(prob[k] * (p * w[k] + s * r[k]) for k in 1:K) - c * q - a
    )

    optimize!(model)
    @assert termination_status(model) == MOI.OPTIMAL "M0 did not solve to optimality"

    w_val, r_val = value.(w), value.(r)
    return (
        q = value(q), a = value(a), z = value(z),
        obj = objective_value(model),
        w = w_val, r = r_val,
        exp_sales = sum(prob[k] * w_val[k] for k in 1:K),
        exp_leftover = sum(prob[k] * r_val[k] for k in 1:K),
        xi = xi, prob = prob, a_bp = a_bp, g_bp = g_bp,
        model = model,
    )
end

end # module
