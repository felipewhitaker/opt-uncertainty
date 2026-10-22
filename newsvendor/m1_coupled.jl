# ============================================================================
# M1: Budget-coupled newsvendor with advertising (c*q + a ≤ B)
# Contains BOTH piecewise-linear formulations of the concave uplift:
#   :lambda       — convex combination over breakpoints
#   :incremental  — segment variables with decreasing slopes
# For concave g in a maximization both coincide at the optimum (upper hull),
# so both are plain LPs — no SOS2, no binaries.
# ============================================================================
module NewsvendorCoupled

using JuMP, HiGHS, Printf
import ..NewsvendorNaive: PARAMS, demand_scenarios, uplift_breakpoints,
    g_exact, analytical_solution

export solve_m1

# ---------------------------------------------------------------------------
# Shared scaffolding: variables + recourse + budget, uplift added separately
# ---------------------------------------------------------------------------
function _build_base(model, params, xi, prob)
    (; p, c, s) = params
    K = length(xi)
    @variable(model, q >= 0)
    @variable(model, w[1:K] >= 0)
    @variable(model, r[1:K] >= 0)
    @constraint(model, [k in 1:K], w[k] <= xi[k] + model[:z])   # z injected later
    @constraint(model, [k in 1:K], w[k] + r[k] == q)
    @objective(
        model, Max,
        sum(prob[k] * (p * w[k] + s * r[k]) for k in 1:K) - c * q - model[:a]
    )
    return model
end

"""
    solve_m1(; method, B, params, n_scenarios, n_segments) -> NamedTuple

Coupled model: shared cash pool, `c*q + a ≤ B`.

method = :lambda
    Breakpoint convex combination: Σλ=1, a=Σaᵢλᵢ, z=Σgᵢλᵢ.

method = :incremental
    Segment deltas: δᵢ ∈ [0, wᵢ], a=Σδᵢ, z=Σmᵢδᵢ with slopes mᵢ decreasing.
    The solver fills high-slope segments first (best uplift per dollar),
    which is exactly the concave upper hull — so, again, no fill-order
    binaries are needed. This formulation is the one that maps most
    directly onto SDDP.jl's piecewise-linear machinery later.

Both must return identical objectives; `run_all.jl` asserts this.
"""
function solve_m1(;
        method::Symbol = :lambda, B = 1600.0, params = PARAMS,
        n_scenarios = params.n_scenarios, n_segments = params.n_segments
    )
    (; p, c, s, A_max, xi_mean, xi_std) = params

    xi, prob = demand_scenarios(xi_mean, xi_std, n_scenarios)
    a_bp, g_bp = uplift_breakpoints(A_max, n_segments)

    model = Model(HiGHS.Optimizer)
    set_silent(model)

    if method == :lambda
        n_bp = length(a_bp)
        @variable(model, λ[1:n_bp] >= 0)
        @variable(model, z >= 0)
        @variable(model, 0 <= a <= A_max)
        @constraint(model, sum(λ) == 1)
        @constraint(model, a == sum(a_bp[i] * λ[i] for i in 1:n_bp))
        @constraint(model, z == sum(g_bp[i] * λ[i] for i in 1:n_bp))
    elseif method == :incremental
        seg_width = diff(a_bp)
        seg_slope = diff(g_bp) ./ seg_width     # decreasing by concavity
        n_seg = length(seg_width)
        @variable(model, 0 <= delta[i = 1:n_seg] <= seg_width[i])
        @variable(model, z >= 0)
        @variable(model, 0 <= a <= A_max)
        @constraint(model, a == sum(delta))
        @constraint(model, z == sum(seg_slope[i] * delta[i] for i in 1:n_seg))
    else
        error("Unknown method: $method (use :lambda or :incremental)")
    end

    # Base structure references model[:z] and model[:a]
    (; p, c, s) = params
    K = length(xi)
    @variable(model, w[1:K] >= 0)
    @variable(model, r[1:K] >= 0)
    @constraint(model, [k in 1:K], w[k] <= xi[k] + z)
    @constraint(model, [k in 1:K], w[k] + r[k] == q)
    # (q declared here so both branches share it)
    @objective(
        model, Max,
        sum(prob[k] * (p * w[k] + s * r[k]) for k in 1:K) - c * q - a
    )

    # --- THE coupling: one cash pool for papers and ads --------------------
    budget = @constraint(model, c * q + a <= B)

    optimize!(model)
    @assert termination_status(model) == MOI.OPTIMAL "M1 did not solve to optimality"

    w_val, r_val = value.(w), value.(r)
    return (
        method = method, B = B,
        q = value(q), a = value(a), z = value(z),
        obj = objective_value(model),
        budget_slack = B - (c * value(q) + value(a)),
        budget_shadow = dual(budget),          # d(obj)/d(B), > 0 when binding
        w = w_val, r = r_val,
        exp_sales = sum(prob[k] * w_val[k] for k in 1:K),
        exp_leftover = sum(prob[k] * r_val[k] for k in 1:K),
        xi = xi, prob = prob, a_bp = a_bp, g_bp = g_bp,
        model = model,
    )
end

end # module
