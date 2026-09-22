using JuMP
using GLPK
using Distributions

using Plots

function newsvendor(d::Array{Float64}; m::Model = Model(GLPK.Optimizer), c::Float64 = 10.0, r::Float64 = 5.0, q::Float64 = 25.0)::Tuple{Model, VariableRef, Vector{VariableRef}, Vector{VariableRef}}

    Q(y, z) = -q * y - r * z

    N = length(d)

    # Define the variables
    @variable(m, 0 <= x)
    @variable(m, y[1:N] >= 0)
    @variable(m, z[1:N] >= 0)

    @constraint(m, y[1:N] <= d[1:N])
    @constraint(m, y[1:N] + z[1:N] .<= x)

    # Define the objective function
    @objective(m, Min, c * x + 1 / N * sum(Q.(y, z)))

    return m, x, y, z
end

U = Uniform(50, 150)

# 1)

function iterate_lb(; M = 1:10, Ns = 50:50:1000)

    results = Vector{Vector{Float64}}()
    for N in Ns
        local LB_values = Vector{Float64}()
        for _ in M
            # Generate a random demand vector of length N
            d = rand(U, N)

            # Run the newsvendor optimization for this demand vector
            m, x, _, _ = newsvendor(d)
            optimize!(m)

            # Get the optimized objective value
            # lb = objective_value(m)
            lb = value(x)

            # Store the objective value
            push!(LB_values, lb)
        end

        # Store the iteration's results
        push!(results, LB_values)
    end
    return results
end

# Ns = 50:50:1000
# lbs = iterate_lb(;Ns=Ns)  # `mean(lbs[end]) = 125.03`, with reducing `std.(lbs)`
# plot(Ns, mean.(lbs), ribbon=1.96 * std.(lbs), label="lb")

# 2)

function iterate_ub(; M = 1:10)
    results = Vector{Float64}()

    ub, ub_ = nothing, Inf

    for _ in M
        N = 1000
        d = rand(U, N)
        m, x, _, _ = newsvendor(d)
        optimize!(m)
        xhat = value(x)

        if isnothing(x)
            ub = xhat
        end

        K = 1000
        d = rand(U, K)
        m, x, _, _ = newsvendor(d)
        @constraint(m, x == xhat)
        optimize!(m)

        if objective_value(m) < ub_
            ub, ub_ = value(x), objective_value(m)
        end

        push!(results, ub)
    end
    return results
end

# xhat = mean(iterate_ub())  # 124.34

function ub_ci(xhat::Float64; Ns = 100:100:1000)
    results = Vector{Vector{Float64}}()
    for K in Ns
        local ub_values = Vector{Float64}()
        for _ in 1:10

            K = 1000
            d = rand(U, K)
            m, x, _, _ = newsvendor(d)
            @constraint(m, x == xhat)
            optimize!(m)

            push!(ub_values, objective_value(m))
        end
        push!(results, ub_values)
    end
    return results
end

# 3)

# Ns = 100:100:1000
# ubs = ub_ci(124.34, Ns=Ns)
# plot!(Ns, mean.(ubs), ribbon=1.96 * std.(ubs), label="ub")

# 4)

function gap(; Ns = 100:100:1000, M = 1:10)
    results = Vector{Vector{Float64}}()
    for N in Ns
        gap_values = Vector{Float64}()
        for _ in M

            d = rand(U, N)
            m, x, _, _ = newsvendor(d)
            optimize!(m)

            x_lb = value(x)

            @constraint(m, x == xhat)
            optimize!(m)

            x_ub = value(x)

            push!(gap_values, x_ub - x_lb)
        end
        push!(results, gap_values)
    end
    return results
end

Ns = 100:100:1000
results = gap(Ns = Ns)
plot(Ns, mean.(results), ribbon = 1.96 * std.(results), label = "gap")
