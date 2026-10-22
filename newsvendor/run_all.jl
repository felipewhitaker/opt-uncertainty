# ============================================================================
# Driver: solves M0 and M1 (both PWL formulations), validates against the
# analytical solution, and produces the visualizations.
# ============================================================================
include("m0_naive.jl")
include("m1_coupled.jl")
include("visualizations.jl")

using .NewsvendorNaive
using .NewsvendorCoupled
using .NewsvendorPlots
using Printf

const P = PARAMS
const B_DEFAULT = 1600.0   # deliberately below M0's total spend (~$1630)
# so the coupling actually bites

function main()
    println("="^68)
    println("NEWSVENDOR WITH ADVERTISING — M0 (naive) vs M1 (coupled)")
    println("="^68)

    # ------------------------------------------------------------------ M0 --
    res0 = solve_m0()
    bench = analytical_solution()

    println("\n[M0] Non-coupled solution:")
    @printf("    q* = %7.1f   a* = %6.1f   z* = g(a*) = %6.1f\n", res0.q, res0.a, res0.z)
    @printf(
        "    expected sales = %.1f, leftover = %.1f, profit = %.2f\n",
        res0.exp_sales, res0.exp_leftover, res0.obj
    )

    println("\n[M0] Analytical benchmark (continuous demand):")
    @printf(
        "    q* = %7.1f   a* = %6.1f   g(a*) = %6.1f\n",
        bench.q_star, bench.a_star, bench.g_star
    )
    dq = abs(res0.q - bench.q_star) / bench.q_star
    da = abs(res0.a - bench.a_star) / bench.a_star
    @printf(
        "    relative deviation: q %.2f%%, a %.2f%%  (PWL + discretization)\n",
        100dq, 100da
    )
    if max(dq, da) > 0.05
        @warn "Large deviation from analytic solution — check n_segments/n_scenarios"
    end

    # ------------------------------------------------------------------ M1 --
    res1_lambda = solve_m1(method = :lambda, B = B_DEFAULT)
    res1_incr = solve_m1(method = :incremental, B = B_DEFAULT)

    println("\n[M1] Coupled solution (B = $(B_DEFAULT)):")
    for res in (res1_lambda, res1_incr)
        @printf(
            "    %-13s q* = %7.1f  a* = %6.1f  z* = %6.1f  profit = %8.2f\n",
            string(":", res.method), res.q, res.a, res.z, res.obj
        )
    end

    gap = abs(res1_lambda.obj - res1_incr.obj) / abs(res1_lambda.obj)
    @printf(
        "    formulation gap: %.4f%% (should be ~0: both sit on the upper hull)\n",
        100gap
    )
    @assert gap < 1.0e-4 "PWL formulations disagree — check model!"

    println("\n    budget utilization: c*q + a = %.1f (slack %.1f)\n")
    @printf(
        "    budget shadow price: %.3f  (expected profit per extra \$1 of cash)\n",
        res1_lambda.budget_shadow
    )
    if res1_lambda.budget_slack < 1.0e-6
        println("    → constraint BINDS: vendor is cash-constrained")
    end
    @printf(
        "    vs M0: Δq = %+7.1f, Δa = %+7.1f, Δprofit = %+8.2f\n",
        res1_lambda.q - res0.q, res1_lambda.a - res0.a,
        res1_lambda.obj - res0.obj
    )

    # ------------------------------------------------------------- plots ----
    dir = "figs"
    isdir(dir) || mkdir(dir)

    plt1 = plot_uplift_approx(
        res0.a_bp, res0.g_bp;
        M0 = res0, M1 = res1_lambda
    )
    savefig(plt1, "$dir/uplift_pwl.png")

    plt2 = plot_demand_and_order(
        res0.xi,
        "q* M0" => res0.q, "q* M1" => res1_lambda.q
    )
    savefig(plt2, "$dir/demand_vs_orders.png")

    plt3 = plot_scenario_outcomes(res1_lambda; label = "M1")
    savefig(plt3, "$dir/scenario_outcomes.png")

    plt4 = plot_budget_frontier(B -> solve_m1(method = :lambda, B = B))
    savefig(plt4, "$dir/budget_frontier.png")

    println("\nSaved 4 figures to ./$dir/ :")
    println("  uplift_pwl.png        — exact vs PWL uplift, operating points")
    println("  demand_vs_orders.png  — scenarios vs order levels")
    println("  scenario_outcomes.png — sales / stockouts / leftovers")
    println("  budget_frontier.png   — profit & decisions swept over B")
    return println("="^68)
end

main()
