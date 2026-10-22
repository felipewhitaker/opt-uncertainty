using JuMP
using Distributions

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

using GLPK

using Pkg
Pkg.instantiate()

using cuOpt

U = Uniform(50, 150)

# N
# 1_000     0.0636
# 10_000    7.0253
# 100_000   >5min    1.74
# 1_000_000          74.542
N = 10
d = rand(U, N)

model = Model(cuOpt.Optimizer)
# model = Model(GLPK.Optimizer)
_, x, _, _ = newsvendor(d, m = model)
optimize!(model)
# value(x)
solve_time(model)
