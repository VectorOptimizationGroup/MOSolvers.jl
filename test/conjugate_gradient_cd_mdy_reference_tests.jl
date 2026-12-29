# Independent references of ConjugateGradient with the β rules :CD (conjugate descent) and :mDY
# (modified Dai–Yuan). They are written from the formulas of Lucambio Pérez and Prudente (SIAM J.
# Optim. 28 (2018), §5.2 and §5.3) and from the documented behaviour of the solver (first trial
# step, restarts, stopping test), not from its source: the strong Wolfe search is called
# directly, the Jacobian is evaluated again at every accepted point (no reuse), and the products
# f(x, u) = maxᵢ(JF(x)u)ᵢ are computed explicitly. With m = 1 a second reference uses only the
# scalar recurrences, with gradients and inner products and no subproblem.
#
# The file has a module of its own, so that it shares no name with the other test files.
module ConjugateGradientCDmDYReference

using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Random
using Test

const SEARCH = Wolfe(condition=:strong, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10)
const SEARCH_03 = Wolfe(condition=:strong, c_1=1e-4, c_2=0.3, minstep=1e-15, maxstep=1e10)

# Parameter of a rule in the type of the run: η of :CD and of :DY, τ of :mDY. `nothing` is the
# default of the solver: η = 0.99(1 - σ) for :CD, η = 0.99(1 - σ)/(1 + σ) for :DY, τ = 1.02.
function rule_parameter(::Type{T}, rule, par, search) where {T}
    par === nothing || return T(par)
    σ = T(search.c_2)
    rule === :CD && return T(0.99) * (1 - σ)
    rule === :mDY && return T(1.02)
    return T(0.99) * (1 - σ) / (1 + σ)
end

fdir(J, u) = maximum(J * u)                                          # f(x, u), J = JF(x)
steepest(J) = -(J' * MOSolvers.steepest_descent_weights(J)[1])       # v(x)
# Bound of the rounding in f(x, v + βd) ≤ f(x, v) + βf(x, d), β ≥ 0, all products computed.
rounding(J, v, β, d) = (length(d) + 8) * eps(eltype(d)) * maximum(abs.(J) * (abs.(v) + β * abs.(d)))

# β of the article, with fxv = f(xₖ, v(xₖ)), fxdprev = f(xₖ, dₖ₋₁), θprev = f(xₖ₋₁, dₖ₋₁):
#   CD   η·fxv/θprev
#   mDY  -fxv/(fxdprev - τ·θprev)
#   DY   η·(-fxv)/(fxdprev - θprev)
# `nothing` when the direction restarts: denominator of DY or mDY not positive, β not finite or
# negative.
function article_beta(rule, p, fxv, fxdprev, θprev)
    if rule === :CD
        β = p * fxv / θprev
    else
        den = rule === :mDY ? fxdprev - p * θprev : fxdprev - θprev
        den > 0 || return nothing
        β = rule === :mDY ? -fxv / den : p * (-fxv) / den
    end
    return isfinite(β) && β >= 0 ? β : nothing
end

# First trial step of the search: 1/‖v(x₀)‖, or max(1/‖v(x₀)‖, 1), in the first iteration; then
# αₖ₋₁·f(xₖ₋₁, dₖ₋₁)/f(xₖ, dₖ) truncated to [1e-2, 1e2]. No trial step exceeds `maxstep`.
function first_trial(::Type{T}, rule, nv, maxstep) where {T}
    rule === :at_least_one && return min(max(inv(nv), one(T)), maxstep)
    return min(inv(nv), maxstep)
end
next_trial(::Type{T}, αprev, θprev, θ, maxstep) where {T} =
    min(max(αprev * θprev / θ, T(1e-2)), min(T(1e2), maxstep))

# Multiobjective reference. Per iteration it keeps β (NaN when the direction is v(xₖ)),
# θₖ = f(xₖ, dₖ), f(xₖ, v(xₖ)), f(xₖ, dₖ₋₁), the bound of the rounding of θₖ (zero when the direction
# is v(xₖ)) and whether the search ended with a warning.
function reference(f, Jf, x0::AbstractVector{T}, rule; par=nothing, search=SEARCH, first_step=:inverse_norm,
                   opt_tol=5sqrt(eps(T)), max_iter=5000) where {T}
    p = rule_parameter(T, rule, par, search)
    maxstep = T(search.maxstep)
    x, F, J = copy(x0), f(x0), Jf(x0)
    nf, nJ = 1, 1
    trial!(Fy, Dy, y, d) = (nf += 1; nJ += 1; Fy .= f(y); Dy .= Jf(y) * d; nothing)
    ls = configure_linesearch(search, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = trial!)
    xs, alphas, betas, thetas, fxvs, fxds, slacks, warned = [copy(x)], T[], T[], T[], T[], T[], T[], Bool[]
    nres, after_warning = 0, false
    dprev, θprev, αprev = similar(x0), zero(T), zero(T)
    finish(status) = (; status, x, iter=length(alphas), nf, nJ, nres, xs, alphas, betas, thetas, fxvs, fxds, slacks,
                       warned)
    while true
        v = steepest(J)
        all(isfinite, v) || return finish(:subproblem_failure)
        (dot(v, v) / 2 < opt_tol || iszero(v)) && return finish(:optimality_tolerance)
        k = length(alphas)
        k >= max_iter && return finish(:max_iter)
        fxv = fdir(J, v)
        fxd = k == 0 ? T(NaN) : fdir(J, dprev)
        β = k == 0 || after_warning ? nothing : article_beta(rule, p, fxv, fxd, θprev)
        d = β === nothing ? copy(v) : v + β * dprev
        slopes = J * d
        if β !== nothing && !(all(isfinite, slopes) && maximum(slopes) < 0)   # not a descent direction
            β, d = nothing, copy(v)
            slopes = J * d
        end
        k > 0 && β === nothing && (nres += 1)
        θ = maximum(slopes)
        (all(isfinite, slopes) && θ < 0) || return finish(:numerical_failure)
        α0 = k == 0 ? first_trial(T, first_step, norm(v), maxstep) : next_trial(T, αprev, θprev, θ, maxstep)
        r = perform_linesearch!(ls, x, d, F; slopes, alpha0=α0)
        r.status === :failure &&
            return finish(r.reason === :evaluation_failure ? :evaluation_failure : :line_search_failure)
        r.status === :warning && r.x_trial == x && return finish(:line_search_failure)
        after_warning = r.status === :warning
        push!(alphas, r.alpha); push!(betas, β === nothing ? T(NaN) : β); push!(thetas, θ)
        push!(fxvs, fxv); push!(fxds, fxd); push!(warned, after_warning)
        push!(slacks, β === nothing ? zero(T) : rounding(J, v, β, dprev))
        dprev, θprev, αprev = d, θ, r.alpha
        x, F = copy(r.x_trial), copy(r.F_trial)
        push!(xs, copy(x))
        J = Jf(x); nJ += 1
    end
end

# Scalar reference (m = 1), with g the gradient: d = -g + β·dₖ₋₁ and
#   CD   β = η‖gₖ‖²/(-gₖ₋₁ᵀdₖ₋₁)
#   mDY  β = ‖gₖ‖²/(gₖᵀdₖ₋₁ - τ·gₖ₋₁ᵀdₖ₋₁)
# Inner products are taken as a row times a vector, the order of summation of a 1 × n Jacobian
# times a vector. With `dot` the last bits differ and the iterations amplify them: on the
# quadratic the iterates differ by up to 1e-8 in Float64, with the same iterations and counts,
# and in Float32 the runs on the Wood function separate after a dozen iterations.
rowdot(a, b) = only(reshape(a, 1, :) * b)
function scalar_reference(f, g, x0::AbstractVector{T}, rule; par=nothing, search=SEARCH, first_step=:inverse_norm,
                          opt_tol=5sqrt(eps(T)), max_iter=5000) where {T}
    p = rule_parameter(T, rule, par, search)
    maxstep = T(search.maxstep)
    x, F, gx = copy(x0), [f(x0)], g(x0)
    nf, nJ = 1, 1
    trial!(Fy, Dy, y, d) = (nf += 1; nJ += 1; Fy[1] = f(y); Dy[1] = rowdot(g(y), d); nothing)
    ls = configure_linesearch(search, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = trial!)
    xs, alphas, betas, thetas, fxvs, fxds, slacks, warned = [copy(x)], T[], T[], T[], T[], T[], T[], Bool[]
    nres, after_warning = 0, false
    dprev, θprev, αprev = similar(x0), zero(T), zero(T)
    finish(status) = (; status, x, iter=length(alphas), nf, nJ, nres, xs, alphas, betas, thetas, fxvs, fxds, slacks,
                       warned)
    while true
        dot(gx, gx) / 2 < opt_tol && return finish(:optimality_tolerance)
        k = length(alphas)
        k >= max_iter && return finish(:max_iter)
        gg = rowdot(gx, gx)
        gd = k == 0 ? T(NaN) : rowdot(gx, dprev)
        β = nothing
        if k > 0 && !after_warning
            if rule === :CD
                β = p * gg / (-θprev)
            else
                den = gd - p * θprev
                β = den > 0 ? gg / den : T(NaN)
            end
            isfinite(β) && β >= 0 || (β = nothing)
        end
        d = β === nothing ? -gx : -gx + β * dprev
        θ = rowdot(gx, d)
        if β !== nothing && !(isfinite(θ) && θ < 0)   # not a descent direction
            β, d = nothing, -gx
            θ = rowdot(gx, d)
        end
        k > 0 && β === nothing && (nres += 1)
        (isfinite(θ) && θ < 0) || return finish(:numerical_failure)
        α0 = k == 0 ? first_trial(T, first_step, norm(gx), maxstep) : next_trial(T, αprev, θprev, θ, maxstep)
        r = perform_linesearch!(ls, x, d, F; slopes=[θ], alpha0=α0)
        r.status === :failure && return finish(:line_search_failure)
        r.status === :warning && r.x_trial == x && return finish(:line_search_failure)
        after_warning = r.status === :warning
        push!(alphas, r.alpha); push!(betas, β === nothing ? T(NaN) : β); push!(thetas, θ)
        push!(fxvs, -gg); push!(fxds, gd); push!(warned, after_warning)
        push!(slacks, β === nothing ? zero(T) : rounding(reshape(gx, 1, :), gx, β, dprev))
        dprev, θprev, αprev = d, θ, r.alpha
        x, F = copy(r.x_trial), copy(r.F_trial)
        push!(xs, copy(x))
        gx = g(x); nJ += 1
    end
end

# The solver, with the calls of the user functions counted and the trace of iterates.
rule_keyword(rule, par) = rule === :mDY ? (; tau=par) : (; beta_factor=par)
function solve(f, Jf, x0, rule; par=nothing, search=SEARCH, first_step=:inverse_norm, max_iter=5000)
    nf, nJ = Ref(0), Ref(0)
    opts = ConjugateGradient_options(; verbose=0, store_level=:medium, max_iter, beta=rule, first_step,
                                     rule_keyword(rule, par)...)
    r = ConjugateGradient(x -> (nf[] += 1; f(x)), x -> (nJ[] += 1; Jf(x)), x0, opts; linesearch=search)
    return r, (nf[], nJ[])
end

# Largest distance between the iterates of the solver and of a reference, relative to the size
# of the iterate, over the iterates that both have.
function deviation(r, ref)
    n = min(length(r.x_trace), length(ref.xs))
    return maximum(k -> norm(r.x_trace[k] - ref.xs[k]) / max(norm(ref.xs[k]), 1), 1:n)
end

function compare(r, calls, ref; rtol)
    @test r.status === ref.status
    @test r.iter == ref.iter
    @test length(r.x_trace) == ref.iter + 1
    @test deviation(r, ref) <= rtol
    @test (r.n_f_evals, r.n_Jf_evals) == calls
    # The accepted step reuses the Jacobian of its last trial: one evaluation less per iteration.
    @test r.n_f_evals == ref.nf && r.n_Jf_evals == ref.nJ - ref.iter
    @test r.n_restarts == ref.nres
    @test r.n_scaled_directions == 0
end

# Sufficient descent of the reference iterations, f(xₖ, dₖ) ≤ c·f(xₖ, v(xₖ)): c = 1 - σ for
# 0 ≤ β ≤ β^CD (Lemma 5.3 of the article) and c = τ/(τ + σ) for β^mDY ((25) in Theorem 5.7),
# with the strong Wolfe search, up to the bound `rounding`; it is trivial when the direction is
# v(xₖ).
function descent_constant(::Type{T}, rule, par, search) where {T}
    σ = T(search.c_2)
    rule === :CD && return 1 - σ
    τ = rule_parameter(T, rule, par, search)
    return τ / (τ + σ)
end
sufficient_descent(ref, c) = all(k -> ref.thetas[k] <= c * ref.fxvs[k] + ref.slacks[k], eachindex(ref.thetas))

# 0 ≤ β^mDY ≤ β^DY in the conjugate iterations of a reference run with τ ≥ 1: the numerators are
# equal, and the denominator of β^DY, f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁), is positive and not larger.
function below_dai_yuan(ref, tol)
    return all(2:length(ref.betas)) do k
        β = ref.betas[k]
        isnan(β) && return true
        den = ref.fxds[k] - ref.thetas[k-1]
        return den > 0 && 0 <= β <= (1 + tol) * (-ref.fxvs[k]) / den
    end
end

# Two runs of the solver with the same iterates, bit by bit, and the same counts.
same_run(a, b) = a.status === b.status && a.iter == b.iter && a.x_trace == b.x_trace && a.x == b.x &&
                 (a.n_f_evals, a.n_Jf_evals, a.n_restarts) == (b.n_f_evals, b.n_Jf_evals, b.n_restarts)

# Rules and parameters of the comparisons: the defaults, the conjugate descent β without the
# factor (η = 1) and with η = 0 (steepest descent), and the modified Dai–Yuan β with τ = 1 (the
# Dai–Yuan β) and with a larger τ.
const CASES = ((:CD, nothing), (:CD, 1), (:CD, 0), (:mDY, nothing), (:mDY, 1), (:mDY, 1.5))

# Float32 runs: the Float64 functions, rounded.
in32(f) = x -> Float32.(f(Float64.(x)))
scalar32(f) = x -> Float32(f(Float64.(x)))

# Scalar test functions (m = 1): Rosenbrock (n = 2), a convex quadratic with condition number
# 1e3 (n = 8) and the Wood function (n = 4).
rosenbrock(x) = 100(x[2] - x[1]^2)^2 + (1 - x[1])^2
rosenbrock_g(x) = [-400x[1] * (x[2] - x[1]^2) - 2(1 - x[1]), 200(x[2] - x[1]^2)]
const QUAD_D = exp10.(range(0, 3; length=8))
const QUAD_B = collect(1.0:8.0)
quadratic(x) = dot(x, QUAD_D .* x) / 2 - dot(QUAD_B, x)
quadratic_g(x) = QUAD_D .* x .- QUAD_B
wood(x) = 100(x[1]^2 - x[2])^2 + (x[1] - 1)^2 + (x[3] - 1)^2 + 90(x[3]^2 - x[4])^2 +
          10.1((x[2] - 1)^2 + (x[4] - 1)^2) + 19.8(x[2] - 1) * (x[4] - 1)
wood_g(x) = [400x[1] * (x[1]^2 - x[2]) + 2(x[1] - 1),
             -200(x[1]^2 - x[2]) + 20.2(x[2] - 1) + 19.8(x[4] - 1),
             2(x[3] - 1) + 360x[3] * (x[3]^2 - x[4]),
             -180(x[3]^2 - x[4]) + 20.2(x[4] - 1) + 19.8(x[2] - 1)]
const SCALAR_PROBLEMS = (("Rosenbrock", rosenbrock, rosenbrock_g, [-1.2, 1.0]),
                         ("quadratic", quadratic, quadratic_g, fill(1.0, 8)),
                         ("Wood", wood, wood_g, [-3.0, -1.0, -3.0, -1.0]))

# Multiobjective test problems: two and three objectives in ℝ⁴ (convex quadratics with opposite
# scalings, a quartic term and a nonconvex term), and seven objectives in ℝ³ (convex quadratics
# with a nonconvex term; subproblem by the minimum-norm-point algorithm).
const A4 = [1.0, 3.0, 9.0, 27.0]
const C7 = [[cos(2π * i / 7), sin(2π * i / 7), i / 7 - 0.5] for i in 1:7]
const W7 = [1.0, 2.5, 0.6, 3.0, 1.4, 0.8, 2.0]
two(x) = [dot(A4, (x .- 1) .^ 2) / 2, dot(reverse(A4), (x .+ 1) .^ 2) / 2 + x[1]^4 / 4]
two_J(x) = vcat((A4 .* (x .- 1))', (reverse(A4) .* (x .+ 1) .+ [x[1]^3, 0, 0, 0])')
three(x) = [dot(A4, (x .- 1) .^ 2) / 2, dot(reverse(A4), (x .+ 1) .^ 2) / 2,
            sum(abs2, x) / 2 + log1p((x[1] - x[2])^2)]
three_J(x) = (u = x[1] - x[2]; w = 2u / (1 + u^2);
              vcat((A4 .* (x .- 1))', (reverse(A4) .* (x .+ 1))', (x .+ [w, -w, 0, 0])'))
seven(x) = [W7[i] * sum(abs2, x .- C7[i]) / 2 + sin(x[2] + i) / 4 for i in 1:7]
seven_J(x) = reduce(vcat, [(W7[i] .* (x .- C7[i]) .+ [0, cos(x[2] + i) / 4, 0])' for i in 1:7])
const VECTOR_PROBLEMS = (("two", two, two_J, [2.0, -1.5, 0.7, -2.5]),
                         ("three", three, three_J, [2.0, -1.5, 0.7, -2.5]),
                         ("seven", seven, seven_J, [2.0, -2.0, 1.5]))

# Tolerances of the comparison of iterates and of the inequalities, per type.
rtol_of(::Type{Float64}) = 1e-10
rtol_of(::Type{Float32}) = 1f-4
tol_of(::Type{Float64}) = 1e-8
tol_of(::Type{Float32}) = 1f-3

# Every problem as (name, F, JF, x⁰), the scalar ones with one objective.
const ALL_PROBLEMS = (((name, x -> [f(x)], x -> reshape(g(x), 1, :), x0) for (name, f, g, x0) in SCALAR_PROBLEMS)...,
                      VECTOR_PROBLEMS...)
typed(::Type{Float64}, f, Jf, x0) = (f, Jf, x0)
typed(::Type{Float32}, f, Jf, x0) = (in32(f), in32(Jf), Float32.(x0))

@testset "ConjugateGradient :CD and :mDY with m = 1 against the scalar recurrences ($name)" for (name, f, g, x0) in SCALAR_PROBLEMS
    for T in (Float64, Float32), (rule, par) in CASES
        fT, gT = T === Float64 ? (f, g) : (scalar32(f), in32(g))
        F, J = x -> [fT(x)], x -> reshape(gT(x), 1, :)
        r, calls = solve(F, J, T.(x0), rule; par)
        @test eltype(r.x) === T
        scalar = scalar_reference(fT, gT, T.(x0), rule; par)
        compare(r, calls, scalar; rtol=rtol_of(T))
        compare(r, calls, reference(F, J, T.(x0), rule; par); rtol=rtol_of(T))
        @test sufficient_descent(scalar, descent_constant(T, rule, par, SEARCH))
        rule === :mDY && @test below_dai_yuan(scalar, tol_of(T))
        # The defaults converge in Float64.
        par === nothing && T === Float64 && @test converged(r)
    end
end

@testset "ConjugateGradient :CD and :mDY against the multiobjective reference ($name)" for (name, f, Jf, x0) in VECTOR_PROBLEMS
    for T in (Float64, Float32), (rule, par) in CASES
        fT, JT, xT = typed(T, f, Jf, x0)
        r, calls = solve(fT, JT, xT, rule; par)
        @test eltype(r.x) === T
        ref = reference(fT, JT, xT, rule; par)
        compare(r, calls, ref; rtol=rtol_of(T))
        @test sufficient_descent(ref, descent_constant(T, rule, par, SEARCH))
        rule === :mDY && @test below_dai_yuan(ref, tol_of(T))
        par === nothing && T === Float64 && @test converged(r)
    end
end

# The default η of :CD follows the c_2 of the search (0.693 with c_2 = 0.3), and the first trial
# step of the first iteration follows `first_step`.
@testset "ConjugateGradient :CD and :mDY with another search and another first step ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), rule in (:CD, :mDY),
            (search, first_step) in ((SEARCH_03, :inverse_norm), (SEARCH, :at_least_one))
        fT, JT, xT = typed(T, f, Jf, x0)
        r, calls = solve(fT, JT, xT, rule; search, first_step)
        ref = reference(fT, JT, xT, rule; search, first_step)
        compare(r, calls, ref; rtol=rtol_of(T))
        @test sufficient_descent(ref, descent_constant(T, rule, nothing, search))
    end
    # The two first steps differ at x⁰ of these problems (‖v(x⁰)‖ > 1).
    a, _ = solve(f, Jf, x0, :CD)
    b, _ = solve(f, Jf, x0, :CD; first_step=:at_least_one)
    @test a.x_trace[2] != b.x_trace[2]
end

@testset "ConjugateGradient :CD and :mDY: identities between rules ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32)
        fT, JT, xT = typed(T, f, Jf, x0)
        go(rule; kw...) = solve(fT, JT, xT, rule; max_iter=500, kw...)[1]
        # τ = 1 is the Dai–Yuan β without the factor.
        @test same_run(go(:mDY; par=1), go(:DY; par=1))
        # η = 0 is the steepest descent method, whatever the rule.
        @test same_run(go(:CD; par=0), go(:DY; par=0))
        # The defaults, written out.
        @test same_run(go(:mDY), go(:mDY; par=T(1.02)))
        @test same_run(go(:CD), go(:CD; par=T(0.99) * (1 - T(SEARCH.c_2))))
        # The rules differ with the defaults.
        cd, mdy, dy = go(:CD), go(:mDY), go(:DY)
        if cd.iter > 1
            @test cd.x_trace[3] != dy.x_trace[3] && mdy.x_trace[3] != dy.x_trace[3] && cd.x_trace[3] != mdy.x_trace[3]
        end
    end
end

# Properties on a seeded net of problems, besides the comparison with the reference. The
# direction of each iteration is rebuilt from the iterates of the solver: dₖ is v(xₖ) (restart)
# or v(xₖ) + βdₖ₋₁ with the β of the article, according to the β of the reference (NaN on a
# restart), whose iterates are those of the solver. The step does not tell them apart when
# their angle is below the rounding of xₖ₊₁ - xₖ: with a small βdₖ₋₁, or with a step of the size of
# the rounding of xₖ. Then dₖ is parallel to xₖ₊₁ - xₖ, f(xₖ, dₖ) < 0, no objective increases in a
# step of a search that ends without a warning, and the sufficient descent condition of the rule
# holds up to the bound `rounding` (trivially on a restart).
#
# Two limits of the rebuilt direction, both met in Float32. A step of the size of the rounding
# of xₖ (‖xₖ₊₁ - xₖ‖ below eps·‖xₖ‖/√tol; they come from searches that end with a warning) has no
# direction to compare, and the test of the direction skips it. And the Armijo condition holds
# in floating point with an equality when c_1·α·f(xₖ, dₖ) is below the rounding of fᵢ(xₖ), so
# the decrease of the objectives is tested with ≤. A search that ends with a warning has not
# verified that condition at the step that the solver accepts, where an objective may increase:
# these steps, marked by the reference (`warned`), are left out of the test of the decrease.
function random_problem(rng, n, m, convex)
    As = [(Q = randn(rng, n, n); Q' * Q / n + I / 10) for _ in 1:m]
    as = [randn(rng, n) for _ in 1:m]
    ps = [randn(rng, n) for _ in 1:m]
    c = convex ? 0.0 : 1.0
    f(x) = [dot(x - as[i], As[i] * (x - as[i])) / 2 + c * sum(cos.(x .+ ps[i])) for i in 1:m]
    Jf(x) = reduce(vcat, [(As[i] * (x - as[i]) - c * sin.(x .+ ps[i]))' for i in 1:m])
    return f, Jf
end

function check_properties(f, Jf, r, rule, par, ref, ::Type{T}) where {T}
    p = rule_parameter(T, rule, par, SEARCH)
    c = descent_constant(T, rule, par, SEARCH)
    tol = tol_of(T)
    xs = r.x_trace
    ok_dir = ok_step = ok_descent = ok_sufficient = ok_decrease = ok_bound = true
    dprev, θprev = nothing, zero(T)
    # The limit and the NaN are only met by a run that differs from the reference
    for k in 1:min(length(xs) - 1, ref.iter)
        x, s = xs[k], xs[k+1] - xs[k]
        J = Jf(x)
        v = steepest(J)
        fxv = fdir(J, v)
        d, slack = v, zero(T)
        if !isnan(ref.betas[k])
            fxd = fdir(J, dprev)
            β = something(article_beta(rule, p, fxv, fxd, θprev), T(NaN))
            d, slack = v + β * dprev, rounding(J, v, β, dprev)
            if rule === :mDY && fxd - θprev > 0
                ok_bound &= 0 <= β <= (1 + tol) * (-fxv) / (fxd - θprev)
            end
        end
        if norm(s) >= eps(T) * norm(x) / sqrt(tol)
            ok_dir &= dot(s, d) / (norm(s) * norm(d)) > 1 - tol
            ok_step &= dot(s, d) > 0
        end
        θ = fdir(J, d)
        ok_descent &= θ < 0
        ok_sufficient &= θ <= c * fxv + slack
        ok_decrease &= ref.warned[k] || all(f(xs[k+1]) .<= f(x))
        dprev, θprev = d, θ
    end
    @test ok_dir
    @test ok_step
    @test ok_descent
    @test ok_sufficient
    @test ok_decrease
    @test ok_bound
    @test r.n_restarts <= r.iter
    if converged(r)
        @test r.abs_theta < 5sqrt(eps(T))
        v = steepest(Jf(r.x))
        @test dot(v, v) / 2 < 5sqrt(eps(T)) || iszero(v)
    end
end

const STATUSES = (:optimality_tolerance, :max_iter, :max_time, :callback, :evaluation_failure,
                  :subproblem_failure, :line_search_failure, :numerical_failure)

@testset "ConjugateGradient :CD and :mDY: properties on a seeded net (m = $m)" for m in (1, 2, 3, 7)
    rng = MersenneTwister(20261224 + m)
    n = 5
    max_iter = m == 7 ? 300 : 2000
    # The β without the factor (η = 1, τ = 1) can take thousands of iterations: a cap keeps the
    # net short. In Float32 some of these runs have a search that ends with a warning, and the
    # restart that follows it.
    for convex in (true, false), _ in 1:2
        f, Jf = random_problem(rng, n, m, convex)
        x0 = 3randn(rng, n)
        for (rule, par) in CASES, T in (Float64, Float32)
            fT, JT, xT = typed(T, f, Jf, x0)
            r, calls = solve(fT, JT, xT, rule; par, max_iter)
            @test eltype(r.x) === T && r.status in STATUSES
            ref = reference(fT, JT, xT, rule; par, max_iter)
            compare(r, calls, ref; rtol=rtol_of(T))
            check_properties(fT, JT, r, rule, par, ref, T)
        end
    end
end

# The β of the solver against the β of the article on a grid of values, the restart cases
# included (zero, subnormal, infinite and NaN arguments). This is the only test of the file
# that calls an internal function of the solver, and it was written after the comparisons
# above. The solver also restarts the conjugate descent rule when f(xₖ₋₁, dₖ₋₁) is not negative;
# with f(xₖ₋₁, dₖ₋₁) > 0 and f(xₖ, v(xₖ)) > 0 the quotient of the article is positive, a case
# that no run reaches (the previous direction passed the descent test).
@testset "ConjugateGradient :CD and :mDY: β on a grid of values ($T)" for T in (Float64, Float32)
    values = T[-Inf, -1e3, -1, -1e-3, -floatmin(T), 0, floatmin(T), 1e-3, 1, 1e3, Inf, NaN]
    for (rule, p) in ((:CD, T(0.891)), (:CD, one(T)), (:CD, zero(T)), (:mDY, T(1.02)), (:mDY, one(T)), (:mDY, T(2)))
        internal = rule === :CD ? MOSolvers._CDRule{T}(p) : MOSolvers._mDYRule{T}(p)
        ok, valid_cases = true, 0
        for fxv in values, fxd in values, θprev in values
            β, valid = rule === :CD ? MOSolvers._conjugate_beta(internal, fxv, θprev) :
                       MOSolvers._conjugate_beta(internal, fxv, fxd, θprev)
            expected = article_beta(rule, p, fxv, fxd, θprev)
            rule === :CD && !(θprev < 0) && (expected = nothing)
            ok &= expected === nothing ? (!valid && iszero(β)) : (valid && β === expected)
            valid_cases += valid
        end
        @test ok
        @test valid_cases > 0
    end
end

# Ranges of the parameters: η ∈ [0, 1] for :CD, τ ≥ 1 for :mDY, and each rule takes only its own
# parameter.
@testset "ConjugateGradient :CD and :mDY: accepted and rejected parameters" begin
    f, Jf, x0 = two, two_J, [2.0, -1.5, 0.7, -2.5]
    attempt(; kw...) = ConjugateGradient(f, Jf, x0, ConjugateGradient_options(; verbose=0, max_iter=3, kw...))
    for kw in ((beta=:CD, beta_factor=-0.1), (beta=:CD, beta_factor=1.01), (beta=:CD, beta_factor=NaN),
               (beta=:CD, tau=1.02), (beta=:DY, tau=1.02),
               (beta=:mDY, tau=0.99), (beta=:mDY, tau=Inf), (beta=:mDY, tau=NaN), (beta=:mDY, beta_factor=0.5))
        @test_throws ArgumentError attempt(; kw...)
    end
    for kw in ((beta=:CD, beta_factor=0), (beta=:CD, beta_factor=1), (beta=:CD, beta_factor=0.9),
               (beta=:mDY, tau=1), (beta=:mDY, tau=1.02), (beta=:mDY, tau=10))
        @test attempt(; kw...).status in STATUSES
    end
end

end # module
