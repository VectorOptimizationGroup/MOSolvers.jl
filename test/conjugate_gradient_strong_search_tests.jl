# ConjugateGradient with `search_condition = :strong`, the default of the β rules :PRPplus, :HSplus
# and :FR: validation, defaults, a first step by hand, and an independent reference.
#
# The reference is written from the method and the experiments of Lucambio Pérez and Prudente
# (SIAM J. Optim. 28 (2018), §4, §5 and §6): dₖ = v(xₖ) + βₖdₖ₋₁, steps that satisfy the strong
# Wolfe conditions, and the sufficient descent condition f(x, d) ≤ c·f(x, v(x)) with c = 0.1,
# imposed by the line search. The first search of an iteration is `Wolfe(condition=:strong)`
# itself, called directly, and not the search with an upper tolerance that the solver uses. The
# article does not state how the search reduces f(xₖ, dₖ₋₁) when the condition fails: the
# reference takes the documented tolerance of the repeated search. The Jacobian is evaluated
# again at every point that a search returns, and the products f(x, u) = maxᵢ(JF(x)u)ᵢ are
# computed explicitly.
#
# The runs of the solver and of the reference are compared bit by bit. The properties are
# tested on numbers that the reference computed, with no tolerance.
module ConjugateGradientStrongSearch

using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Random
using Test

const RULES = (:PRPplus, :HSplus, :FR)
search_of(condition; c_2=0.1, kw...) = Wolfe(; condition, c_1=1e-4, c_2, minstep=1e-15, maxstep=1e10, kw...)

fdir(J, u) = maximum(J * u)                                          # f(x, u), J = JF(x)
steepest(J) = -(J' * MOSolvers.steepest_descent_weights(J)[1])       # v(x)
gradient_step(J) = -vec(J)                                           # v(x) = -∇f(x), m = 1
descent(slopes) = all(isfinite, slopes) && maximum(slopes) < 0

# β of the article, with fxv = f(xₖ, v(xₖ)), fpv = f(xₖ₋₁, v(xₖ)), fpvp = f(xₖ₋₁, v(xₖ₋₁)),
# fxd = f(xₖ, dₖ₋₁) and θprev = f(xₖ₋₁, dₖ₋₁):
#   PRP+  max{(-fxv + fpv)/(-fpvp), 0}
#   HS+   max{(-fxv + fpv)/(fxd - θprev), 0}
#   FR    0.98·fxv/fpvp
# `nothing` when the direction restarts: f(xₖ, v(xₖ)) not negative, denominator of the wrong
# sign, or quotient not finite.
function article_beta(rule, fxv::T, fpv::T, fpvp::T, fxd::T, θprev::T) where {T}
    fxv < 0 || return nothing
    den = rule === :HSplus ? fxd - θprev : -fpvp
    den > 0 || return nothing
    q = rule === :FR ? T(0.98) * fxv / fpvp : (-fxv + fpv) / den
    isfinite(q) || return nothing
    return max(q, zero(q))
end

# One iteration goes from xₖ₋₁ along dₖ₋₁. The first search asks for the strong Wolfe
# conditions. While the direction at the point obtained fails the test f(x, d) ≤ ρc·f(x, v), the
# search is repeated from the rejected step with f(x, dₖ₋₁) ≤ ε,
# ε = min{-0.75(1 - c)·f(x, v)/β, f(x, dₖ₋₁)/2}, unless ε < eps(T)/2: then d = v(x). A point
# returned with a warning, or that meets the stopping test, is accepted without the test.
# `rounds` keeps, per search that returned a point, the tolerance (NaN in the first one), f at
# that point along the direction of the search and θ = f(xₖ₋₁, dₖ₋₁).
function reference(f, Jf, x0::AbstractVector{T}, rule; c=nothing, ρ=nothing, limits=(;), first_step=:inverse_norm,
                   opt_tol=5sqrt(eps(T)), max_iter=5000, v_of=steepest) where {T}
    c, ρ = c === nothing ? T(0.1) : T(c), ρ === nothing ? one(T) : T(ρ)
    x, F, J = copy(x0), f(x0), Jf(x0)
    n_eval = 1
    trial!(Fy, Dy, y, d) = (n_eval += 1; Fy .= f(y); Dy .= Jf(y) * d; nothing)
    prepare(condition) = configure_linesearch(search_of(condition; limits...), (Fy, y) -> error("unused"), copy(x0),
                                              copy(F); value_derivative! = trial!)
    strong, tolerance = prepare(:strong), prepare(:tolerance)
    xs, Fs, thetas, fxvs, scaled, rounds = [copy(x)], [copy(F)], T[], T[], Bool[], NamedTuple[]
    nres, nrep, αprev, θprev = 0, 0, zero(T), zero(T)
    v = v_of(J)
    d, kind = copy(v), :first
    finish(status) = (; status, x, iter=length(xs) - 1, n_eval, nres, nrep, xs, Fs, thetas, fxvs, scaled, rounds, c, ρ,
                      σ=T(search_of(:strong; limits...).c_2))
    while true
        (dot(v, v) / 2 < opt_tol || iszero(v)) && return finish(:optimality_tolerance)
        k = length(xs) - 1
        k >= max_iter && return finish(:max_iter)
        slopes = J * d
        # Descent safeguard: the direction of the objectives scaled by 1/max(1, ‖∇fᵢ(xₖ)‖∞)
        safeguard = kind !== :conjugate && !descent(slopes)
        safeguard && !MOSolvers._scaled_descent_direction!(d, slopes, J) && return finish(:numerical_failure)
        kind === :restart && (nres += 1)
        θ = maximum(slopes)
        push!(thetas, θ); push!(fxvs, fdir(J, v)); push!(scaled, safeguard)
        α0 = k > 0 ? min(max(αprev * θprev / θ, T(1e-2)), T(1e2)) :
             first_step === :at_least_one ? max(inv(norm(d)), one(T)) : inv(norm(d))
        ε = nothing
        local α, xn, Fn, Jn, vn, dn, kindn
        while true
            r = ε === nothing ? perform_linesearch!(strong, x, d, F; slopes, alpha0=α0) :
                perform_linesearch!(tolerance, x, d, F; slopes, alpha0=α0, upper_tol=ε)
            r.status === :failure &&
                return finish(r.reason === :evaluation_failure ? :evaluation_failure : :line_search_failure)
            warn = r.status === :warning
            warn && r.x_trial == x && return finish(:line_search_failure)
            α, xn, Fn = r.alpha, copy(r.x_trial), copy(r.F_trial)
            Jn = Jf(xn)
            vn = v_of(Jn)
            fxd = fdir(Jn, d)
            push!(rounds, (; ε=ε === nothing ? T(NaN) : ε, fxd, θ, warn))
            dn, kindn = vn, :restart
            (warn || dot(vn, vn) / 2 < opt_tol || iszero(vn)) && break
            fxv = fdir(Jn, vn)
            β = article_beta(rule, fxv, fdir(J, vn), fdir(J, v), fxd, θ)
            β === nothing && break
            candidate = vn + β * d
            all(isfinite, Jn * candidate) || break
            if fdir(Jn, candidate) <= (ρ * c) * fxv
                dn, kindn = candidate, :conjugate
                break
            end
            εn = min(-T(0.75) * (1 - c) * fxv / β, fxd / 2)
            εn >= eps(T) / 2 || break
            nrep += 1
            α0, ε = α, εn
        end
        αprev, θprev = α, θ
        x, F, J, v, d, kind = xn, Fn, Jn, vn, copy(dn), kindn
        push!(xs, copy(x)); push!(Fs, copy(F))
    end
end

# The solver. An evaluation of F beyond the 100 000th throws, which ends the run: a scheme of
# repeated searches that does not terminate gives a failed comparison and not an endless run.
function solve(f, Jf, x0, rule; c=nothing, ρ=nothing, limits=(;), search=search_of(:tolerance; limits...),
               condition=:strong, kw...)
    options = ConjugateGradient_options(; verbose=0, store_level=:medium, max_iter=5000, beta=rule,
                                        search_condition=condition, sufficient_descent=c, sufficient_descent_factor=ρ, kw...)
    n = Ref(0)
    limited(x) = (n[] += 1) > 100_000 ? error("too many evaluations") : f(x)
    return ConjugateGradient(limited, Jf, x0, options; linesearch=search)
end

same_bits(A, B) = length(A) == length(B) &&
                  all(k -> length(A[k]) == length(B[k]) && all(A[k] .=== B[k]), eachindex(A))

# One line per comparison, for the counts of the last test set.
const LEDGER = NamedTuple[]

function compare(r, ref; group, rule, T)
    @test eltype(r.x) === T
    @test r.status === ref.status
    @test r.iter == ref.iter
    @test same_bits(r.x_trace, ref.xs)
    @test same_bits(r.Fval_trace, ref.Fs)
    @test (r.n_f_evals, r.n_Jf_evals) == (ref.n_eval, ref.n_eval)
    @test r.n_restarts == ref.nres
    @test r.n_repeated_searches == ref.nrep
    @test r.n_scaled_directions == count(ref.scaled)
    # The sufficient descent condition of every direction, except that of the scaled objectives
    @test all(k -> ref.scaled[k] || ref.thetas[k] <= (ref.ρ * ref.c) * ref.fxvs[k], eachindex(ref.thetas))
    # Every step of a search without a warning satisfies |f(xₖ₊₁, dₖ)| ≤ σ|f(xₖ, dₖ)|, also those
    # of the repeated searches, whose tolerance is smaller
    @test all(q -> q.warn || abs(q.fxd) <= ref.σ * abs(q.θ), ref.rounds)
    @test all(q -> isnan(q.ε) || q.ε < ref.σ * abs(q.θ) && (q.warn || q.fxd <= q.ε), ref.rounds)
    push!(LEDGER, (; group, rule, T, c=ref.c, repeated=ref.nrep, restarts=ref.nres, scaled=count(ref.scaled),
                   warned=count(q -> q.warn, ref.rounds)))
    return nothing
end

# Problems (name, F, JF, x⁰): Rosenbrock and a convex quadratic (m = 1), two and three objectives
# in ℝ⁴, and seven objectives in ℝ³.
const D8 = exp10.(range(0, 3; length=8))
const A4 = [1.0, 3.0, 9.0, 27.0]
const C7 = [[cos(2π * i / 7), sin(2π * i / 7), i / 7 - 0.5] for i in 1:7]
const W7 = [1.0, 2.5, 0.6, 3.0, 1.4, 0.8, 2.0]
rosenbrock(x) = [100(x[2] - x[1]^2)^2 + (1 - x[1])^2]
rosenbrock_J(x) = [-400x[1] * (x[2] - x[1]^2) - 2(1 - x[1]) 200(x[2] - x[1]^2)]
quadratic(x) = [dot(x, D8 .* x) / 2 - dot(1.0:8.0, x)]
quadratic_J(x) = Matrix((D8 .* x .- (1.0:8.0))')
two(x) = [dot(A4, (x .- 1) .^ 2) / 2, dot(reverse(A4), (x .+ 1) .^ 2) / 2 + x[1]^4 / 4]
two_J(x) = vcat((A4 .* (x .- 1))', (reverse(A4) .* (x .+ 1) .+ [x[1]^3, 0, 0, 0])')
three(x) = [dot(A4, (x .- 1) .^ 2) / 2, dot(reverse(A4), (x .+ 1) .^ 2) / 2,
            sum(abs2, x) / 2 + log1p((x[1] - x[2])^2)]
three_J(x) = (u = x[1] - x[2]; w = 2u / (1 + u^2);
              vcat((A4 .* (x .- 1))', (reverse(A4) .* (x .+ 1))', (x .+ [w, -w, 0, 0])'))
seven(x) = [W7[i] * sum(abs2, x .- C7[i]) / 2 + sin(x[2] + i) / 4 for i in 1:7]
seven_J(x) = reduce(vcat, [(W7[i] .* (x .- C7[i]) .+ [0, cos(x[2] + i) / 4, 0])' for i in 1:7])
const PROBLEMS = (("Rosenbrock", rosenbrock, rosenbrock_J, [-1.2, 1.0]),
                  ("quadratic", quadratic, quadratic_J, fill(1.0, 8)),
                  ("two", two, two_J, [2.0, -1.5, 0.7, -2.5]),
                  ("three", three, three_J, [2.0, -1.5, 0.7, -2.5]),
                  ("seven", seven, seven_J, [2.0, -2.0, 1.5]))

# The functions in the type of the run, evaluated in Float64, under one type per type of result
# (the methods are compiled once per element type and not once per problem).
struct Typed{R} <: Function
    f::Any
end
(t::Typed{R})(x) where {R} = R(t.f(Float64.(x)))::R
typed(::Type{T}, f, Jf, x0) where {T} = (Typed{Vector{T}}(f), Typed{Matrix{T}}(Jf), T.(x0))

# (c, ρ): the defaults (c = 0.1, ρ = 1), the factor 0.99, the constant of the other search, two
# constants near 1, which make the test fail more often, and c = 1, with no repeated search.
const PARAMETERS = ((nothing, nothing), (nothing, 0.99), (0.4, nothing), (0.95, nothing), (0.99, 0.99), (1, nothing))

@testset "ConjugateGradient search_condition: validation" begin
    for beta in RULES, search_condition in (nothing, :standard, :strong)
        @test ConjugateGradient_options(; beta, search_condition).search_condition === search_condition
        @test ConjugateGradient_options(; beta, search_condition, sufficient_descent=0.3).sufficient_descent == 0.3
    end
    for beta in (:DY, :CD, :mDY, :HZ, :HZplus)
        @test ConjugateGradient_options(; beta).search_condition === nothing
        for search_condition in (:standard, :strong)
            @test_throws "`sufficient_descent_factor` and `search_condition`" ConjugateGradient_options(; beta, search_condition)
        end
    end
    for beta in RULES, search_condition in (:tolerance, :Strong, :weak)
        @test_throws "`search_condition` must be `nothing` or one of" ConjugateGradient_options(; beta, search_condition)
    end
    # The search given in the call is still the one with an upper tolerance.
    calls = Ref(0)
    F(x) = (calls[] += 1; [x[1]^2 / 2])
    for beta in RULES, condition in (:strong, :standard)
        @test_throws "`search_condition = :strong`" ConjugateGradient(
            F, x -> reshape(x, 1, 1), [2.0], ConjugateGradient_options(; verbose=0, beta, search_condition=:strong);
            linesearch=search_of(condition))
    end
    @test calls[] == 0
end

@testset "ConjugateGradient search_condition: defaults ($T, $beta)" for T in (Float64, Float32), beta in RULES
    params(; kw...) = MOSolvers._convert_conjugate_gradient_options(T, ConjugateGradient_options(; beta, kw...))
    search = MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH
    rule(; kw...) = MOSolvers._conjugate_gradient_rule(params(; kw...), search)
    header(; kw...) = MOSolvers._solver_header_pairs(params(; kw...))
    @test (rule(search_condition=:standard).c, rule(search_condition=:strong).c) === (T(0.4), T(0.1))
    @test rule(search_condition=:strong).factor === one(T)
    @test rule(search_condition=:strong, sufficient_descent=0.3).c === T(0.3)
    @test MOSolvers._conjugate_gradient_linesearch(nothing, params(search_condition=:strong)) === search
    @test ("Suff. Descent (c)" => "0.1") in header(search_condition=:strong)
    @test ("Search Condition" => "strong") in header(search_condition=:strong)
    @test ("Suff. Descent (c)" => "0.4") in header(search_condition=:standard)
    @test !any(p -> first(p) == "Search Condition", header())
end

# F(x) = 2x² from x⁰ = 0.6. The first trial step moves x by 1, to -0.4, where F decreases and the
# directional derivative is 2/3 of its absolute value at x⁰. The standard Wolfe conditions accept
# this step. The strong ones need |x¹| ≤ σ|x⁰|. With `opt_tol = 2` both points stop the run
# (‖∇F‖²/2 = 8x²), so the sufficient descent test repeats no search.
@testset "ConjugateGradient search_condition: first step by hand ($T, $beta)" for T in (Float64, Float32), beta in RULES
    F, J, x0 = typed(T, x -> [2x[1]^2], x -> reshape(4x, 1, 1), [0.6])
    for c_2 in (0.1, 0.3)
        go(condition) = solve(F, J, x0, beta; condition, limits=(; c_2), opt_tol=2)
        r = go(:standard)
        @test r.iter == 1 && r.n_f_evals == 2 && r.x[1] ≈ T(-0.4)
        for condition in (nothing, :strong)
            r = go(condition)
            @test r.iter == 1 && r.n_f_evals > 2 && abs(r.x[1]) <= T(c_2) * x0[1] * (1 + 8eps(T))
        end
    end
end

# Without the option the three rules run as with `:strong` written out, and the constant c, the
# search and the header are those of `:strong`. The scheme of `:standard` is compared with its own
# references in the files of the rules.
@testset "ConjugateGradient search_condition: the default is :strong ($T, $beta)" for T in (Float64, Float32), beta in RULES
    params(; kw...) = MOSolvers._convert_conjugate_gradient_options(T, ConjugateGradient_options(; beta, kw...))
    search = MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH
    rule(; kw...) = MOSolvers._conjugate_gradient_rule(params(; kw...), search)
    header(; kw...) = MOSolvers._solver_header_pairs(params(; kw...))
    @test params().search_condition === nothing
    @test rule().c === T(0.1) && rule() === rule(search_condition=:strong)
    @test rule(sufficient_descent=0.3).c === T(0.3) && rule(sufficient_descent_factor=0.99).c === T(0.1)
    @test MOSolvers._conjugate_gradient_linesearch(nothing, params()) === search
    @test ("Suff. Descent (c)" => "0.1") in header()
    @test header(search_condition=:strong) == [header(); "Search Condition" => "strong"]
    @test ("Search Condition" => "standard") in header(search_condition=:standard)
    @test ("Suff. Descent (c)" => "3.00e-01") in header(sufficient_descent=0.3)
    differ = 0
    for (_, f, Jf, x0) in PROBLEMS
        F, J, xT = typed(T, f, Jf, x0)
        for kw in ((;), (; search=nothing), (; c=0.4), (; c=0.95, ρ=0.99), (; limits=(; c_2=0.3)),
                   (; first_step=:at_least_one), (; limits=(; max_iters=2, max_inner_iters=1)))
            default, strong, standard =
                (solve(F, J, xT, beta; condition, max_iter=300, kw...) for condition in (nothing, :strong, :standard))
            @test default.status === strong.status && default.message == strong.message
            @test same_bits(default.x_trace, strong.x_trace) && same_bits(default.Fval_trace, strong.Fval_trace)
            @test default.abs_theta_trace == strong.abs_theta_trace
            @test (default.iter, default.n_f_evals, default.n_Jf_evals, default.n_restarts, default.n_repeated_searches,
                   default.n_scaled_directions) ==
                  (strong.iter, strong.n_f_evals, strong.n_Jf_evals, strong.n_restarts, strong.n_repeated_searches,
                   strong.n_scaled_directions)
            differ += !same_bits(default.x_trace, standard.x_trace)
        end
    end
    @test differ > 0   # `:standard` gives other runs
end

# The rules that do not take the option keep their constant and their search.
@testset "ConjugateGradient search_condition: the other β rules ($T)" for T in (Float64, Float32)
    for beta in (:DY, :CD, :mDY, :HZ, :HZplus)
        params = MOSolvers._convert_conjugate_gradient_options(T, ConjugateGradient_options(; beta))
        search = MOSolvers._conjugate_gradient_linesearch(nothing, params)
        @test search.condition === (beta in (:HZ, :HZplus) ? :tolerance : :strong)
        beta in (:HZ, :HZplus) && @test MOSolvers._conjugate_gradient_rule(params, search).c === T(0.4)
    end
end

@testset "ConjugateGradient search_condition = :strong against the reference ($name)" for (name, f, Jf, x0) in PROBLEMS
    for T in (Float64, Float32), rule in RULES
        F, J, xT = typed(T, f, Jf, x0)
        for (c, ρ) in PARAMETERS
            # With one objective the reference uses v(x) = -∇f(x), without the subproblem.
            v_of = length(F(xT)) == 1 ? gradient_step : steepest
            r = solve(F, J, xT, rule; c, ρ, max_iter=1000)
            compare(r, reference(F, J, xT, rule; c, ρ, v_of, max_iter=1000); group=:fixed, rule, T)
            isone(something(c, 0)) && @test r.n_repeated_searches == 0
        end
        # The default search, the constant c = 0.1 written out, and the default condition
        base = solve(F, J, xT, rule; max_iter=1000)
        for other in (solve(F, J, xT, rule; search=nothing, max_iter=1000), solve(F, J, xT, rule; c=0.1, max_iter=1000),
                      solve(F, J, xT, rule; condition=nothing, max_iter=1000))
            @test same_bits(base.x_trace, other.x_trace) && base.n_f_evals == other.n_f_evals
        end
        # Another c_2, another inner criterion of the search, and the other first step
        for (limits, first_step) in (((; c_2=0.3), :inverse_norm), ((; inner_upper=:outer), :inverse_norm),
                                     ((;), :at_least_one))
            r = solve(F, J, xT, rule; limits, first_step, max_iter=1000)
            compare(r, reference(F, J, xT, rule; limits, first_step, max_iter=1000); group=:search, rule, T)
        end
        # Searches with small limits of iterations, which often end with a warning
        for c in (nothing, 0.95), (max_iters, max_inner_iters) in ((2, 1), (3, 2))
            limits = (; max_iters, max_inner_iters)
            r = solve(F, J, xT, rule; c, limits, max_iter=200)
            compare(r, reference(F, J, xT, rule; c, limits, max_iter=200); group=:warnings, rule, T)
        end
    end
end

# Convex quadratics, and the same with a sum of cosines, with matrices of a seeded generator.
function random_problem(rng, n, m, convex)
    As = [(Q = randn(rng, n, n); Q' * Q / n + I / 10) for _ in 1:m]
    as, ps = [randn(rng, n) for _ in 1:m], [randn(rng, n) for _ in 1:m]
    a = convex ? 0.0 : 1.0
    f(x) = [dot(x - as[i], As[i] * (x - as[i])) / 2 + a * sum(cos.(x .+ ps[i])) for i in 1:m]
    Jf(x) = reduce(vcat, [(As[i] * (x - as[i]) - a * sin.(x .+ ps[i]))' for i in 1:m])
    return f, Jf
end

@testset "ConjugateGradient search_condition = :strong on a seeded net (m = $m)" for m in (1, 2, 3, 7)
    rng = MersenneTwister(20261229 + m)
    for convex in (true, false), _ in 1:3
        f, Jf = random_problem(rng, 5, m, convex)
        x0 = 3randn(rng, 5)
        for T in (Float64, Float32), rule in RULES, (c, ρ) in PARAMETERS
            F, J, xT = typed(T, f, Jf, x0)
            r = solve(F, J, xT, rule; c, ρ, max_iter=300)
            compare(r, reference(F, J, xT, rule; c, ρ, max_iter=300); group=:net, rule, T)
        end
    end
end

# Descent safeguard: problem AP4 of Ansary and Panda (2014) near a point where v(x⁰) fails the
# descent test by rounding. The tolerance of the first search comes from the direction of the
# scaled objectives. Whether v(x) fails the test depends on the last bits of JF(x): the runs
# start at the first point, a few units of rounding away from AP4_X0, where it fails.
ap4(x) = [((x[1] - 1)^4 + 2(x[2] - 2)^4 + 3(x[3] - 3)^4) / 9, exp(sum(x) / 3) + sum(abs2, x),
          (3exp(-x[1]) + 4exp(-x[2]) + 3exp(-x[3])) / 12]
function ap4_J(x)
    e = exp(sum(x) / 3) / 3
    return [4(x[1] - 1)^3/9 8(x[2] - 2)^3/9 12(x[3] - 3)^3/9
            e + 2x[1]       e + 2x[2]       e + 2x[3]
            -exp(-x[1])/4   -exp(-x[2])/3   -exp(-x[3])/4]
end
const AP4_X0 = [81.32733364707173, -79.1921185612469, 19.469459108660686]
@testset "ConjugateGradient search_condition = :strong with the descent safeguard ($rule)" for rule in RULES
    F, J, _ = typed(Float64, ap4, ap4_J, AP4_X0)
    points = (AP4_X0 .* (1 .+ i * eps() .* [1, -1, 2]) for i in 0:199)
    x0 = first(Iterators.filter(x -> (Jx = J(x); !descent(Jx * steepest(Jx))), points))
    ref = reference(F, J, x0, rule; max_iter=100)
    compare(solve(F, J, x0, rule; max_iter=100), ref; group=:safeguard, rule, T=Float64)
    @test ref.scaled[1]
end

# What the comparisons cover, by the counts of the reference: repeated searches, restarts and
# searches that end with a warning, for each rule and type.
@testset "ConjugateGradient search_condition = :strong: coverage of the comparisons" begin
    for rule in RULES, T in (Float64, Float32)
        mine = filter(q -> q.rule === rule && q.T === T, LEDGER)
        @test sum(q -> q.repeated, mine) > 0
        @test sum(q -> q.restarts, mine) > 0
        @test sum(q -> q.warned, mine) > 0
    end
end

end # module
