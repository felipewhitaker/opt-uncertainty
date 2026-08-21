using JuMP
using GLPK
using Distributions

# Define the model
m = Model(GLPK.Optimizer)

N = 1

U = Uniform(50, 150)

c = 10
r = 5
q = 25
Q(y, z, d) = -q * y - r * z

d = rand(U, N)

# Define the variables
@variable(m, 0 <= x)
@variable(m, y[1:N] >= 0)
@variable(m, z[1:N] >= 0)

@constraint(m, y[1:N] <= d[1:N])
@constraint(m, y[1:N] + z[1:N] .<= x)

# Define the objective function
@objective(m, Min, c * x + 1 / N * sum(Q.(y, z, d)))

# Solve the model
optimize!(m)

# Print the solution
println("x: ", value(x))
println("y: ", value(y))
println("z: ", value(z))
