# ============================================================================
# Visualization utilities for the newsvendor-advertising models
# ============================================================================
module NewsvendorPlots

using Plots, Printf, Distributions
import ..NewsvendorNaive: PARAMS, g_exact, analytical_solution

export plot_uplift_approx, plot_demand_and_order,
    plot_scenario_outcomes, plot_budget_frontier

default(fontfamily = "sans-serif", size = (800, 480))

"""
Exact vs piecewise-linear uplift curve, with operating point(s) marked.
Works for any results named tuple carrying `a` and `z`.
"""
function plot_uplift_approx(a_bp, g_bp, solutions::NamedTuple...; title = "")
    plt = plot(
        a -> g_exact(a), 0, PARAMS.A_max;
        label = "g(a) exact", lw = 2.5, xlabel = "Ad spend a",
        ylabel = "Demand uplift", title = isempty(title) ? "Uplift: exact vs PWL" : title
    )
    plot!(
        plt, a_bp, g_bp; label = "PWL (both formulations)", lw = 2,
        ls = :dash, marker = :circle, ms = 3
    )
    for (name, res) in pairs(solutions)
        scatter!(plt, [res.a], [res.z]; label = name, ms = 8)
    end
    return plt
end

"""
Discrete demand scenarios (sorted) with order level(s) overlaid.
"""
function plot_demand_and_order(xi, orders::Pair{<:Any, <:Real}...; title = "Demand vs order")
    idx = sortperm(xi)
    plt = bar(
        idx, xi[idx];
        label = "Base demand ξ (scenarios)", alpha = 0.55,
        xlabel = "Scenario (sorted)", ylabel = "Newspapers",
        legend = :topleft, title = title
    )
    for (name, qv) in orders
        hline!(plt, [qv]; label = name, lw = 2)
    end
    return plt
end

"""
Per-scenario sales vs demand for one solved model: shows where stockouts
(w < ξ + z) and leftovers (r > 0) occur.
"""
function plot_scenario_outcomes(res; label = "model", title = "Sales by scenario")
    idx = sortperm(res.xi)
    d = res.xi[idx] .+ res.z
    plt = plot(
        idx, d; seriestype = :scatter, label = "Demand + uplift",
        ms = 5, alpha = 0.8, xlabel = "Scenario (sorted)", ylabel = "Newspapers",
        legend = :topleft, title = title
    )
    plot!(plt, idx, res.w[idx]; label = "Sold ($label)", lw = 2, marker = :diamond, ms = 4)
    hline!(plt, [res.q]; label = "Order q ($label)", ls = :dash, lw = 1.5)
    return plt
end

"""
Sweep the budget B and trace q*, a*, and expected profit.
Reveals (i) the unconstrained plateau for large B, (ii) the region where
the constraint binds, (iii) how the vendor substitutes ads for papers.
"""
function plot_budget_frontier(solve_fn; B_range = 800:50:2400.0, params = PARAMS)
    Bs = collect(B_range)
    objs = Float64[]
    qs = Float64[]
    as = Float64[]
    for B in Bs
        res = solve_fn(B = B)
        push!(objs, res.obj)
        push!(qs, res.q)
        push!(as, res.a)
    end
    bench = analytical_solution(; params = params)

    p1 = plot(
        Bs, objs; lw = 2, label = "M1 optimal profit", xlabel = "Budget B",
        ylabel = "Expected profit", title = "Value of budget",
        legend = :bottomright
    )
    hline!(p1, [bench.q_star * 0 + NaN][1:0]; label = "")  # no-op keeps layout clean
    vline!(
        p1, [PARAMS.c * bench.q_star + bench.a_star]; label = "M0 spend (uncoupled)",
        ls = :dash, lw = 1.5
    )

    p2 = plot(
        Bs, qs; lw = 2, label = "q*", xlabel = "Budget B", ylabel = "Level",
        title = "Decisions vs budget", legend = :topleft
    )
    plot!(p2, Bs, as; lw = 2, label = "a*")
    vline!(
        p2, [PARAMS.c * bench.q_star + bench.a_star]; ls = :dash, lw = 1.5,
        label = "M0 spend"
    )

    return plot(p1, p2; layout = (2, 1), size = (800, 700))
end

end # module
