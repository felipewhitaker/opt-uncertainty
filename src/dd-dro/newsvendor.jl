using JuMP, Ipopt

α, β = 150.0, 2.0
γ0, μmax = 10.0, 150.0
c, q, r = 10.0, 25.0, 5.0
p_lo, p_hi = 1.0, 70.0
k = 1 + γ0 / μmax                     # multiplicative ambiguity scaling

m = Model(Ipopt.Optimizer)
set_silent(m)

@variables(m, begin
    x >= 0
    p_lo <= p <= p_hi
    y >= 0
    s >= 0
    u >= 0
end)

@expression(m, d_worst, k * (α - β * p))   # decision-dependent worst case

@constraint(m, demand_balance, y + s == d_worst)  # sold + shortage
@constraint(m, stock_balance, y + u == x)         # sold + leftover

@objective(m, Max, p * y - c * x - q * s - r * u)

optimize!(m)

println("price p:           ", value(p))
println("stock x:           ", value(x))
println("sold y:            ", value(y))
println("shortage s:        ", value(s))
println("leftover u:    1    ", value(u))
println("profit:            ", objective_value(m))
println("closed form check: p* = ", (α + β*c) / (2β))