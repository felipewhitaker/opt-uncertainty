using JuMP
using GLPK
using Distributions

# Define the model
m = Model(GLPK.Optimizer)

CROPS = 3 + 1
SCENARIO = 3

@variable(m, X[1:CROPS] >= 0)  # km2 per crop
@constraint(m, sum(X) <= 500)

@variable(m, Y[1:CROPS, 1:SCENARIO] >= 0)  # produce kept
@variable(m, W[1:CROPS, 1:SCENARIO] >= 0)  # produce sold

@constraint(m, Y .>= [200 240 0 0]')  # must keep at least

plnt = [150 230 260 260]   # cost to plant each km2
cost = [238 210   0   0]   # if not enough Y, then must buy
recv = [170 150  36  36]   # if sold to the cooperative

produce = [
    2.0 2.4 16 16
    2.5 3.0 20 20
    3.0 3.6 24 24
]

@constraint(m, Y + W .<= produce' .* X)
@constraint(m, W[:, 3] .<= 6000)

@objective(
    m,
    Min,
    sum(plnt * X) + 1 / 3 * sum(cost * Y - recv * W)
)

optimize!(m)

value.(X)
value.(Y)
value.(W)
