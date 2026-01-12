using MixedModels
using Test
using Random
using Distributions
using LinearAlgebra

Random.seed!(42)
n = 1000

# Simulate data with heterogeneous variance
# Two groups: M (sigma=1.0) and F (sigma=2.0)
gender = rand(["M", "F"], n)
sigma_M = 1.0
sigma_F = 2.0

epsilon = map(g -> rand(Normal(0, g == "M" ? sigma_M : sigma_F)), gender)
beta_0 = 10.0
beta_gender_Diff = 2.0
y = beta_0 .+ (gender .== "M") .* beta_gender_Diff .+ epsilon

df = (y = y, gender = gender, row_number = string.(1:n))

form = @formula(y ~ 1 + gender + (0 + gender | row_number))
m_hetero = fit(LinearMixedModel, form, df; residuals=false)

println("Model Fit Summary:")
println(m_hetero)

# Check fixed effects
beta_est = fixef(m_hetero)
println("Fixed Effects: ", beta_est)
@test isapprox(beta_est[1], beta_0, atol=0.2)

println("Gender Coef: ", beta_est[2])
@test isapprox(abs(beta_est[2]), beta_gender_Diff, atol=0.25) 

se = stderror(m_hetero)
println("Standard Errors: ", se)
@test all(isfinite, se)
@test se[1] < 0.1 

reterm = m_hetero.reterms[1]
vals = reterm.λ
levs = reterm.cnames

idx_F = findfirst(==("gender: F"), levs)
idx_M = findfirst(==("gender: M"), levs)

sigma_F_est = sqrt(sum(abs2, vals[idx_F, :]))
sigma_M_est = sqrt(sum(abs2, vals[idx_M, :]))

println("Sigma F: $sigma_F_est (Target: $sigma_F)")
println("Sigma M: $sigma_M_est (Target: $sigma_M)")

@test isapprox(sigma_F_est, sigma_F, rtol=0.1)
@test isapprox(sigma_M_est, sigma_M, rtol=0.1)
