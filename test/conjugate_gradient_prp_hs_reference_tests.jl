# Independent references of ConjugateGradient with the β rules :PRPplus (Polak–Ribière–Polyak)
# and :HSplus (Hestenes–Stiefel), both truncated at zero. They are written from the formulas of
# Lucambio Pérez and Prudente (SIAM J. Optim. 28 (2018), §5.4), from the scheme of Algorithm 1 of
# Gonçalves and Prudente (Comput. Optim. Appl. 76 (2020)), which repeats the line search with an
# upper tolerance until the direction passes the sufficient descent test, and from the
# documented behaviour of the solver (first trial step, restarts, stopping test), not from its
# source: the Wolfe search with an upper tolerance is called directly, the Jacobian is evaluated
# again at every point that a search returns (no reuse), and the products
# f(x, u) = maxᵢ(JF(x)u)ᵢ are computed explicitly. With m = 1 a second reference uses only the
# scalar recurrences, with gradients and inner products and no subproblem.
#
# The runs of the solver and of a reference are compared bit by bit: iterates, values of F,
# status, iterations, evaluations, restarts and repeated searches. The result has no trace of
# steps; equal iterates and equal numbers of trial steps are what the comparison sees of them.
#
# The references were written and compared with the solver before its source was read. Three
# points of their bookkeeping, which the documentation leaves open, were set afterwards: an
# iteration whose search fails counts its restart and its direction of the scaled objectives,
# and a Jacobian that is not finite at the point returned by a search ends the run before the
# iteration is recorded.
#
# The file has a module of its own, so that it shares no name with the other test files.
module ConjugateGradientPRPHSReference

using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Random
using Test

const SEARCH = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10)
const SEARCH_03 = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.3, minstep=1e-15, maxstep=1e10)

# Constant c of the sufficient descent test and factor ρ that relaxes it, in the type of the
# run. `nothing` is the default of the solver: c = 0.4 and ρ = 1.
constants(::Type{T}, c, ρ) where {T} = (c === nothing ? T(0.4) : T(c), ρ === nothing ? one(T) : T(ρ))

fdir(J, u) = maximum(J * u)                                          # f(x, u), J = JF(x)
steepest(J) = -(J' * MOSolvers.steepest_descent_weights(J)[1])       # v(x)
descent(slopes) = all(isfinite, slopes) && maximum(slopes) < 0

# β of the article, with fxv = f(xₖ, v(xₖ)), fpv = f(xₖ₋₁, v(xₖ)), fpvp = f(xₖ₋₁, v(xₖ₋₁)),
# fxd = f(xₖ, dₖ₋₁) and θprev = f(xₖ₋₁, dₖ₋₁):
#   PRP+  max{(-fxv + fpv)/(-fpvp), 0}
#   HS+   max{(-fxv + fpv)/(fxd - θprev), 0}
# `nothing` when the direction restarts: f(xₖ, v(xₖ)) not negative, denominator not positive,
# or quotient not finite.
function article_beta(rule, fxv, fpv, fpvp, fxd, θprev)
    fxv < 0 || return nothing
    den = rule === :PRPplus ? -fpvp : fxd - θprev
    den > 0 || return nothing
    q = (-fxv + fpv) / den
    isfinite(q) || return nothing
    return max(q, zero(q))
end

# Upper tolerance of the next search of the same iteration, after a direction with β > 0 that
# failed the test: min{-0.75(1 - c)·f(xₖ, v(xₖ))/β, f(xₖ, dₖ₋₁)/2}. The constant c enters
# without the factor ρ.
next_tolerance(c::T, fxv::T, β::T, fxd::T) where {T} = min(-T(0.75) * (1 - c) * fxv / β, fxd / 2)

# First trial step of the search: 1/‖d₀‖, or max(1/‖d₀‖, 1), in the first iteration; then
# αₖ₋₁·f(xₖ₋₁, dₖ₋₁)/f(xₖ, dₖ) truncated to [1e-2, 1e2]. No trial step exceeds `maxstep`. A
# repeated search starts at the step that the test rejected.
function first_trial(::Type{T}, rule, nd, maxstep) where {T}
    rule === :at_least_one && return min(max(inv(nd), one(T)), maxstep)
    return min(inv(nd), maxstep)
end
next_trial(::Type{T}, αprev, θprev, θ, maxstep) where {T} =
    min(max(αprev * θprev / θ, T(1e-2)), min(T(1e2), maxstep))

# Kinds of direction of an iteration. :first is d₀; :conjugate has β > 0 and :truncated has
# β = 0, both accepted by the test; the others are restarts (d = v(xₖ)): after a search that
# ended with a warning, with a β that is not valid, with a direction whose slopes are not
# finite, and with a tolerance below eps(T)/2 (:cut).
const RESTARTS = (:warning, :invalid, :nonfinite, :cut)

# Multiobjective reference. One iteration goes from xₖ₋₁ along dₖ₋₁, in rounds: a search with
# the upper tolerance ε (none in the first round), the Jacobian and v at the point obtained, β
# and the direction there, and the test f(x, d) ≤ ρc·f(x, v). A direction that fails gives the
# tolerance of the next round, or a restart when that tolerance is below eps(T)/2. A point
# returned with a warning, or that meets the stopping test, is accepted without the test.
#
# Per iteration it keeps the step, β (NaN when the direction is not conjugate), θₖ = f(xₖ, dₖ),
# f(xₖ, v(xₖ)), the kind of the direction, whether the direction is that of the scaled
# objectives and whether the search ended with a warning; per round, the tolerance, the step
# and f at the point obtained along the direction of the search; per point, ‖v(x)‖²/2 and the
# change of x in the ∞-norm, relative to max(1, ‖x‖∞) of the previous point. The kind of a
# direction and the restart are recorded when the direction is formed, so they include an
# iteration whose search fails; `pending` is the kind of the direction that no iteration used.
function reference(f, Jf, x0::AbstractVector{T}, rule; c=nothing, ρ=nothing, search=SEARCH,
                   first_step=:inverse_norm, opt_tol=5sqrt(eps(T)), max_iter=5000) where {T}
    c, ρ = constants(T, c, ρ)
    σ, maxstep = T(search.c_2), T(search.maxstep)
    x, F, J = copy(x0), f(x0), Jf(x0)
    nf, nJ = 1, 1
    trial!(Fy, Dy, y, d) = (nf += 1; nJ += 1; Fy .= f(y); Dy .= Jf(y) * d; nothing)
    ls = configure_linesearch(search, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = trial!)
    xs, Fs, alphas, betas, thetas, fxvs = [copy(x)], [copy(F)], T[], T[], T[], T[]
    kinds, scaled, warned, rounds = Symbol[], Bool[], Bool[], NamedTuple[]
    nres, nrep = 0, 0
    v = steepest(J)
    measures, progress = [dot(v, v) / 2], [T(NaN)]
    d, β, kind = copy(v), T(NaN), :first
    θprev, αprev = zero(T), zero(T)
    finish(status; repeated=false) =
        (; status, x, iter=length(alphas), nf, nJ, nres, nrep, nscaled=count(scaled), c, ρ, σ, pending=kind,
         failed_repeated=repeated, xs, Fs, measures, progress, alphas, betas, thetas, fxvs, kinds, scaled, warned,
         rounds)
    all(isfinite, v) || return finish(:subproblem_failure)
    while true
        (dot(v, v) / 2 < opt_tol || iszero(v)) && return finish(:optimality_tolerance)
        k = length(alphas)
        k >= max_iter && return finish(:max_iter)
        fxv = fdir(J, v)
        slopes = J * d
        # Descent safeguard: when v(xₖ) fails the descent test, the direction is that of the
        # objectives scaled by 1/max(1, ‖∇fᵢ(xₖ)‖∞). A direction accepted by the sufficient
        # descent test is a descent direction.
        safeguard = !(kind === :conjugate || kind === :truncated) && !descent(slopes)
        safeguard && !MOSolvers._scaled_descent_direction!(d, slopes, J) && return finish(:numerical_failure)
        push!(kinds, kind); push!(scaled, safeguard)
        k > 0 && kind in RESTARTS && (nres += 1)
        θ = maximum(slopes)
        α0 = k == 0 ? first_trial(T, first_step, norm(d), maxstep) : next_trial(T, αprev, θprev, θ, maxstep)
        ε = nothing
        local α, xn, Fn, Jn, vn, dn, βn, kindn, warn
        while true
            r = perform_linesearch!(ls, x, d, F; slopes, alpha0=α0, upper_tol=ε)
            r.status === :failure &&
                return finish(r.reason === :evaluation_failure ? :evaluation_failure : :line_search_failure;
                              repeated=ε !== nothing)
            warn = r.status === :warning
            warn && r.x_trial == x && return finish(:line_search_failure; repeated=ε !== nothing)
            α, xn, Fn = r.alpha, copy(r.x_trial), copy(r.F_trial)
            Jn = Jf(xn)
            all(isfinite, Jn) || return finish(:numerical_failure; repeated=ε !== nothing)
            vn = steepest(Jn)
            all(isfinite, vn) || return finish(:subproblem_failure; repeated=ε !== nothing)
            fxd = fdir(Jn, d)
            push!(rounds, (; iter=k + 1, ε=ε === nothing ? T(Inf) : ε, α, fxd, θ, warn))
            dn, βn = vn, T(NaN)
            kindn = :warning
            warn && break
            kindn = :stop
            (dot(vn, vn) / 2 < opt_tol || iszero(vn)) && break
            fxvn = fdir(Jn, vn)
            b = article_beta(rule, fxvn, fdir(J, vn), fdir(J, v), fxd, θ)
            kindn = :invalid
            b === nothing && break
            candidate = vn + b * d
            kindn = :nonfinite
            all(isfinite, Jn * candidate) || break
            if fdir(Jn, candidate) <= (ρ * c) * fxvn
                dn, βn, kindn = candidate, b, b > 0 ? :conjugate : :truncated
                break
            end
            εn = next_tolerance(c, fxvn, b, fxd)
            kindn = :cut
            εn >= eps(T) / 2 || break
            nrep += 1
            α0, ε = α, εn
        end
        push!(alphas, α); push!(betas, β); push!(thetas, θ); push!(fxvs, fxv); push!(warned, warn)
        push!(measures, dot(vn, vn) / 2); push!(progress, norm(xn - x, Inf) / max(1, norm(x, Inf)))
        θprev, αprev = θ, α
        x, F, J, v = xn, Fn, Jn, vn
        d, β, kind = copy(dn), βn, kindn
        push!(xs, copy(x)); push!(Fs, copy(F))
    end
end

# Scalar reference (m = 1), with g the gradient: v = -g, d = -g + β·dₖ₋₁ and
#   PRP+  β = max{(‖gₖ‖² - gₖ₋₁ᵀgₖ)/‖gₖ₋₁‖², 0}
#   HS+   β = max{(‖gₖ‖² - gₖ₋₁ᵀgₖ)/(gₖᵀdₖ₋₁ - gₖ₋₁ᵀdₖ₋₁), 0}
# with the test gₖᵀdₖ ≤ -ρc‖gₖ‖² and the tolerance min{0.75(1 - c)‖gₖ‖²/β, gₖᵀdₖ₋₁/2}. It has no
# descent safeguard. Inner products are taken as a row times a vector, the order of summation
# of a 1 × n Jacobian times a vector, and the numerator and the denominator keep the two
# products apart, as in the vector formulas: with yₖ = gₖ - gₖ₋₁ in a single product
# (gₖᵀyₖ/‖gₖ₋₁‖² and gₖᵀyₖ/dₖ₋₁ᵀyₖ) the last bits differ and the iterations amplify them.
# `ydev` is the largest distance between the two forms, relative to the size of their terms.
rowdot(a, b) = only(reshape(a, 1, :) * b)
function scalar_reference(f, g, x0::AbstractVector{T}, rule; c=nothing, ρ=nothing, search=SEARCH,
                          first_step=:inverse_norm, opt_tol=5sqrt(eps(T)), max_iter=5000) where {T}
    c, ρ = constants(T, c, ρ)
    σ, maxstep = T(search.c_2), T(search.maxstep)
    x, F, gx = copy(x0), [f(x0)], g(x0)
    nf, nJ = 1, 1
    trial!(Fy, Dy, y, d) = (nf += 1; nJ += 1; Fy[1] = f(y); Dy[1] = rowdot(g(y), d); nothing)
    ls = configure_linesearch(search, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = trial!)
    xs, Fs, alphas, betas, thetas, fxvs = [copy(x)], [copy(F)], T[], T[], T[], T[]
    kinds, scaled, warned, rounds = Symbol[], Bool[], Bool[], NamedTuple[]
    nres, nrep, ydev = 0, 0, zero(T)
    measures, progress = [dot(gx, gx) / 2], [T(NaN)]
    d, β, kind = -gx, T(NaN), :first
    θprev, αprev = zero(T), zero(T)
    finish(status; repeated=false) =
        (; status, x, iter=length(alphas), nf, nJ, nres, nrep, nscaled=0, c, ρ, σ, ydev, pending=kind,
         failed_repeated=repeated, xs, Fs, measures, progress, alphas, betas, thetas, fxvs, kinds, scaled, warned,
         rounds)
    all(isfinite, gx) || return finish(:subproblem_failure)
    while true
        (dot(gx, gx) / 2 < opt_tol || iszero(gx)) && return finish(:optimality_tolerance)
        k = length(alphas)
        k >= max_iter && return finish(:max_iter)
        gg = rowdot(gx, gx)
        θ = rowdot(gx, d)
        (isfinite(θ) && θ < 0) || return finish(:numerical_failure)
        push!(kinds, kind); push!(scaled, false)
        k > 0 && kind in RESTARTS && (nres += 1)
        α0 = k == 0 ? first_trial(T, first_step, norm(d), maxstep) : next_trial(T, αprev, θprev, θ, maxstep)
        ε = nothing
        local α, xn, Fn, gn, dn, βn, kindn, warn
        while true
            r = perform_linesearch!(ls, x, d, F; slopes=[θ], alpha0=α0, upper_tol=ε)
            r.status === :failure && return finish(:line_search_failure; repeated=ε !== nothing)
            warn = r.status === :warning
            warn && r.x_trial == x && return finish(:line_search_failure; repeated=ε !== nothing)
            α, xn, Fn = r.alpha, copy(r.x_trial), copy(r.F_trial)
            gn = g(xn)
            all(isfinite, gn) || return finish(:numerical_failure; repeated=ε !== nothing)
            gd = rowdot(gn, d)
            push!(rounds, (; iter=k + 1, ε=ε === nothing ? T(Inf) : ε, α, fxd=gd, θ, warn))
            dn, βn = -gn, T(NaN)
            kindn = :warning
            warn && break
            kindn = :stop
            (dot(gn, gn) / 2 < opt_tol || iszero(gn)) && break
            ggn = rowdot(gn, gn)
            num = ggn - rowdot(gx, gn)
            den = rule === :PRPplus ? gg : gd - θ
            kindn = :invalid
            (ggn > 0 && den > 0 && isfinite(num / den)) || break
            b = max(num / den, zero(T))
            y = gn - gx
            ydev = max(ydev, abs(num - rowdot(gn, y)) / (ggn + norm(gx) * norm(gn)))
            rule === :HSplus && (ydev = max(ydev, abs(den - rowdot(d, y)) / (norm(d) * (norm(gn) + norm(gx)))))
            candidate = -gn + b * d
            θn = rowdot(gn, candidate)
            kindn = :nonfinite
            isfinite(θn) || break
            if θn <= (ρ * c) * (-ggn)
                dn, βn, kindn = candidate, b, b > 0 ? :conjugate : :truncated
                break
            end
            εn = min(T(0.75) * (1 - c) * ggn / b, gd / 2)
            kindn = :cut
            εn >= eps(T) / 2 || break
            nrep += 1
            α0, ε = α, εn
        end
        push!(alphas, α); push!(betas, β); push!(thetas, θ); push!(fxvs, -gg); push!(warned, warn)
        push!(measures, dot(gn, gn) / 2); push!(progress, norm(xn - x, Inf) / max(1, norm(x, Inf)))
        θprev, αprev = θ, α
        x, F, gx = xn, Fn, gn
        d, β, kind = dn, βn, kindn
        push!(xs, copy(x)); push!(Fs, copy(F))
    end
end

# The solver, with the calls of the user functions counted and the trace of iterates.
function solve(f, Jf, x0, rule; c=nothing, ρ=nothing, search=SEARCH, first_step=:inverse_norm,
               opt_tol=nothing, max_iter=5000)
    nf, nJ = Ref(0), Ref(0)
    opts = ConjugateGradient_options(; verbose=0, store_level=:medium, max_iter, opt_tol, beta=rule, first_step,
                                     search_condition=:standard, sufficient_descent=c, sufficient_descent_factor=ρ)
    r = ConjugateGradient(x -> (nf[] += 1; f(x)), x -> (nJ[] += 1; Jf(x)), x0, opts; linesearch=search)
    return r, (nf[], nJ[])
end

# Two lists of vectors with the same bits.
same_bits(A, B) = length(A) == length(B) &&
                  all(k -> length(A[k]) == length(B[k]) && all(A[k] .=== B[k]), eachindex(A))

# One line per comparison with a reference, for the counts of the last test set.
const LEDGER = NamedTuple[]

function compare(r, calls, ref; group, rule, T)
    @test r.status === ref.status
    @test r.iter == ref.iter
    @test same_bits(r.x_trace, ref.xs)
    @test same_bits(r.Fval_trace, ref.Fs)
    @test all(r.x .=== ref.x)
    @test length(r.abs_theta_trace) == length(ref.measures) &&
          all(isapprox.(r.abs_theta_trace, ref.measures; rtol=16eps(T)))
    @test isequal(r.norm_progress_trace, ref.progress)
    @test (r.n_f_evals, r.n_Jf_evals) == calls
    # The solver reuses the Jacobian of the last trial step of a search, and the counts of the
    # reference leave out the Jacobians that it evaluates again.
    @test (r.n_f_evals, r.n_Jf_evals) == (ref.nf, ref.nJ)
    @test r.n_restarts == ref.nres
    @test r.n_repeated_searches == ref.nrep
    @test r.n_scaled_directions == ref.nscaled
    push!(LEDGER, (; group, rule, T, c=ref.c, ρ=ref.ρ, status=ref.status, iter=ref.iter, repeated=ref.nrep,
                   restarts=ref.nres, used=(; (kind => count(==(kind), ref.kinds[2:end]) for kind in RESTARTS)...),
                   scaled=ref.nscaled, scaled_last=length(ref.scaled) > ref.iter && ref.scaled[end],
                   pending=ref.pending, failed_repeated=ref.failed_repeated,
                   repeated_last=count(q -> q.iter == ref.iter && isfinite(q.ε), ref.rounds),
                   repeated_warned=count(q -> isfinite(q.ε) && q.warn, ref.rounds)))
    return nothing
end

# Properties of a reference run, with no tolerance: they compare numbers that the reference
# computed.
#  - Every direction satisfies f(xₖ, dₖ) ≤ ρc·f(xₖ, v(xₖ)), the restarts trivially. The
#    direction of the scaled objectives is left out.
#  - β ≥ 0 in the conjugate iterations, and the restarts counted are the iterations after the
#    first whose direction is a restart.
#  - A repeated search that ends without a warning returns a step with
#    σ·f(xₖ₋₁, dₖ₋₁) ≤ f(x, dₖ₋₁) ≤ ε, and the tolerance of the next round is at most ε/2.
#  - With c = 1 no search is repeated.
function check_reference(ref)
    @test all(k -> ref.scaled[k] || ref.thetas[k] <= (ref.ρ * ref.c) * ref.fxvs[k], eachindex(ref.thetas))
    @test all(k -> ref.kinds[k] in (:conjugate, :truncated) ? ref.betas[k] >= 0 : isnan(ref.betas[k]),
              eachindex(ref.betas))
    @test ref.nres == count(in(RESTARTS), ref.kinds[2:end])
    @test ref.nrep == count(q -> isfinite(q.ε), ref.rounds) + ref.failed_repeated
    ok_bounds = ok_halved = true
    for (j, q) in enumerate(ref.rounds)
        isfinite(q.ε) || continue
        q.warn || (ok_bounds &= ref.σ * q.θ <= q.fxd <= q.ε)
        previous = ref.rounds[j-1]
        ok_halved &= previous.iter == q.iter && q.ε <= previous.fxd / 2 && (isinf(previous.ε) || q.ε <= previous.ε / 2)
    end
    @test ok_bounds
    @test ok_halved
    isone(ref.c) && @test ref.nrep == 0
end

# Cases of the comparisons: the two rules with the defaults (c = 0.4, ρ = 1), with the factor
# ρ = 0.99, with a smaller and a larger constant, and with c = 1, where a direction that fails
# the test always restarts.
const PARAMETERS = ((nothing, nothing), (nothing, 0.99), (0.1, nothing), (0.9, nothing), (0.9, 0.99), (1, nothing))
const CASES = Tuple((rule, c, ρ) for rule in (:PRPplus, :HSplus) for (c, ρ) in PARAMETERS)

# Float32 runs: the Float64 functions, rounded.
in32(f) = x -> Float32.(f(Float64.(x)))
scalar32(f) = x -> Float32(f(Float64.(x)))

# The functions of every problem go to the solver and to the references under one type per
# type of result, so that the methods are compiled once per element type and not once per
# problem.
struct Erased{R} <: Function
    f::Any
end
(e::Erased{R})(x) where {R} = e.f(x)::R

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

# Tolerance of the inequalities on directions rebuilt from the iterates, per type.
tol_of(::Type{Float64}) = 1e-8
tol_of(::Type{Float32}) = 1f-3

# Every problem as (name, F, JF, x⁰), the scalar ones with one objective.
const ALL_PROBLEMS = (((name, x -> [f(x)], x -> reshape(g(x), 1, :), x0) for (name, f, g, x0) in SCALAR_PROBLEMS)...,
                      VECTOR_PROBLEMS...)
typed(::Type{Float64}, f, Jf, x0) = (Erased{Vector{Float64}}(f), Erased{Matrix{Float64}}(Jf), x0)
typed(::Type{Float32}, f, Jf, x0) = (Erased{Vector{Float32}}(in32(f)), Erased{Matrix{Float32}}(in32(Jf)), Float32.(x0))
# A scalar function and its gradient, and the same problem with one objective.
function scalar_typed(::Type{T}, f, g) where {T}
    fT = Erased{T}(T === Float64 ? f : scalar32(f))
    gT = Erased{Vector{T}}(T === Float64 ? g : in32(g))
    return fT, gT, Erased{Vector{T}}(x -> [fT(x)]), Erased{Matrix{T}}(x -> reshape(gT(x), 1, :))
end

@testset "ConjugateGradient :PRPplus and :HSplus with m = 1 against the scalar recurrences ($name)" for (name, f, g, x0) in SCALAR_PROBLEMS
    for T in (Float64, Float32), (rule, c, ρ) in CASES
        fT, gT, F, J = scalar_typed(T, f, g)
        r, calls = solve(F, J, T.(x0), rule; c, ρ)
        @test eltype(r.x) === T
        scalar = scalar_reference(fT, gT, T.(x0), rule; c, ρ)
        compare(r, calls, scalar; group=:scalar, rule, T)
        check_reference(scalar)
        @test scalar.ydev <= 64eps(T)
        ref = reference(F, J, T.(x0), rule; c, ρ)
        compare(r, calls, ref; group=:fixed, rule, T)
        check_reference(ref)
        # The defaults converge in Float64.
        c === nothing && T === Float64 && @test converged(r)
    end
end

@testset "ConjugateGradient :PRPplus and :HSplus against the multiobjective reference ($name)" for (name, f, Jf, x0) in VECTOR_PROBLEMS
    for T in (Float64, Float32), (rule, c, ρ) in CASES
        fT, JT, xT = typed(T, f, Jf, x0)
        r, calls = solve(fT, JT, xT, rule; c, ρ)
        @test eltype(r.x) === T
        ref = reference(fT, JT, xT, rule; c, ρ)
        compare(r, calls, ref; group=:fixed, rule, T)
        check_reference(ref)
        c === nothing && T === Float64 && @test converged(r)
    end
end

# The search given in the call is the one used: another c_2, the upper bound ε in the inner
# criterion of the search (`inner_upper = :outer`), and the first trial step of the first
# iteration that follows `first_step`.
const SEARCH_OUTER = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10, inner_upper=:outer)
@testset "ConjugateGradient :PRPplus and :HSplus with another search and another first step ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), rule in (:PRPplus, :HSplus),
            (search, first_step) in ((SEARCH_03, :inverse_norm), (SEARCH_OUTER, :inverse_norm), (SEARCH, :at_least_one))
        fT, JT, xT = typed(T, f, Jf, x0)
        r, calls = solve(fT, JT, xT, rule; search, first_step)
        ref = reference(fT, JT, xT, rule; search, first_step)
        compare(r, calls, ref; group=:fixed, rule, T)
        check_reference(ref)
    end
    # The two first steps differ at x⁰ of these problems (‖v(x⁰)‖ > 1).
    f64, J64, _ = typed(Float64, f, Jf, x0)
    a, _ = solve(f64, J64, x0, :PRPplus)
    b, _ = solve(f64, J64, x0, :PRPplus; first_step=:at_least_one)
    @test a.x_trace[2] != b.x_trace[2]
end

# Two runs of the solver with the same iterates, bit by bit, and the same counts.
same_run(a, b) = a.status === b.status && a.iter == b.iter && same_bits(a.x_trace, b.x_trace) &&
                 (a.n_f_evals, a.n_Jf_evals, a.n_restarts, a.n_repeated_searches) ==
                 (b.n_f_evals, b.n_Jf_evals, b.n_restarts, b.n_repeated_searches)

@testset "ConjugateGradient :PRPplus and :HSplus: the defaults written out ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), rule in (:PRPplus, :HSplus)
        fT, JT, xT = typed(T, f, Jf, x0)
        go(; kw...) = solve(fT, JT, xT, rule; max_iter=500, kw...)[1]
        base = go()
        @test same_run(base, go(; c=T(0.4)))
        @test same_run(base, go(; c=0.4, ρ=1))
        # The default search of these rules has the constants of SEARCH.
        @test same_run(base, go(; search=nothing))
        # With c = 1 a direction that fails the test restarts, and no search is repeated.
        @test go(; c=1).n_repeated_searches == 0
    end
end

# Descent safeguard. Problem AP4 of Ansary and Panda (2014) near a point where f₃ ≈ 8.2e33 and
# ‖v(x)‖ ≈ 780: v(x⁰) fails the descent test by rounding, and the first direction is that of
# the scaled objectives. Then f(x⁰, v(x⁰)) ≥ 0, the denominator of β^PRP at x¹ is not positive,
# and the second direction of :PRPplus is a restart.
ap4(x) = [((x[1] - 1)^4 + 2(x[2] - 2)^4 + 3(x[3] - 3)^4) / 9,
          exp(sum(x) / 3) + sum(abs2, x),
          (3exp(-x[1]) + 4exp(-x[2]) + 3exp(-x[3])) / 12]
function ap4_J(x)
    e = exp(sum(x) / 3) / 3
    return [4(x[1] - 1)^3/9 8(x[2] - 2)^3/9 12(x[3] - 3)^3/9
            e + 2x[1]       e + 2x[2]       e + 2x[3]
            -exp(-x[1])/4   -exp(-x[2])/3   -exp(-x[3])/4]
end
const AP4_X0 = [81.32733364707173, -79.1921185612469, 19.469459108660686]
# Whether v(x) fails the test at a given point depends on the last bits of JF(x): the runs start
# at the first point, a few units of rounding away from AP4_X0, where it fails.
function ap4_start(Jf)
    points = (AP4_X0 .* (1 .+ i * eps() .* [1, -1, 2]) for i in 0:199)
    return first(Iterators.filter(x -> (J = Jf(x); !descent(J * steepest(J))), points))
end

@testset "ConjugateGradient :PRPplus and :HSplus with the descent safeguard (AP4)" begin
    f, Jf, _ = typed(Float64, ap4, ap4_J, AP4_X0)
    x0 = ap4_start(Jf)
    # With c = 1 the runs do not converge in thousands of iterations: a cap keeps them short.
    for (rule, c, ρ) in CASES
        r, calls = solve(f, Jf, x0, rule; c, ρ, max_iter=300)
        ref = reference(f, Jf, x0, rule; c, ρ, max_iter=300)
        compare(r, calls, ref; group=:safeguard, rule, T=Float64)
        check_reference(ref)
        @test ref.scaled[1]
        rule === :PRPplus && @test ref.kinds[2] === :invalid
    end
end

# Restarts by overflow. At x⁰ = 0 the gradient of every objective is (-a, 0) with a small, and
# the first trial step, 1/a, leads to a point where the gradients have norm 3S.
#  - :quotient. With S² finite and S/a not, the quotients of β^PRP and of β^HS are not finite:
#    β is not valid.
#  - :slopes. With S²/a² finite and S³/a not, β^PRP ≈ 9S²/a² is valid and the slopes of
#    v(x¹) + βd₀ are not finite. The slopes of the direction of β^HS ≈ 3S/a are finite.
# In both cases the second direction is a restart. The stopping tolerance is the smallest
# positive number of the type, so that the run does not stop at x⁰.
flat_scales(::Type{Float64}, variant) = variant === :quotient ? (1e150, 1e-160) : (1e100, 1e-50)
flat_scales(::Type{Float32}, variant) = variant === :quotient ? (1f18, 1f-22) : (1f12, 1f-4)
function flat_start(::Type{T}, m, variant) where {T}
    S, a = flat_scales(T, variant)
    f1(x) = S * cos(4x[1]) - a * x[1] + S * x[2]^2 / 2
    g1(x) = [-4S * sin(4x[1]) - a, S * x[2]]
    m == 1 && return Erased{Vector{T}}(x -> [f1(x)]), Erased{Matrix{T}}(x -> reshape(g1(x), 1, :))
    f2(x) = S * cos(4x[1]) - a * x[1] + S * x[2]^2
    g2(x) = [-4S * sin(4x[1]) - a, 2S * x[2]]
    return Erased{Vector{T}}(x -> [f1(x), f2(x)]), Erased{Matrix{T}}(x -> vcat(g1(x)', g2(x)'))
end

const FLAT_STARTS = Tuple((T, m, variant) for T in (Float64, Float32) for m in (1, 2) for variant in (:quotient, :slopes))
@testset "ConjugateGradient :PRPplus and :HSplus: restarts by overflow ($T, m = $m, $variant)" for (T, m, variant) in FLAT_STARTS
    f, Jf = flat_start(T, m, variant)
    x0 = zeros(T, 2)
    search = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=T === Float64 ? 1e200 : 1e30)
    opt_tol = nextfloat(zero(T))
    for (rule, c, ρ) in CASES
        r, calls = solve(f, Jf, x0, rule; c, ρ, search, opt_tol, max_iter=3)
        ref = reference(f, Jf, x0, rule; c, ρ, search, opt_tol, max_iter=3)
        compare(r, calls, ref; group=:overflow, rule, T)
        check_reference(ref)
        variant === :quotient && @test ref.iter >= 2 && ref.kinds[2] === :invalid
        variant === :slopes && rule === :PRPplus && @test ref.iter >= 2 && ref.kinds[2] === :nonfinite
        if m == 1
            scalar = scalar_reference(Erased{T}(x -> f(x)[1]), Erased{Vector{T}}(x -> vec(Jf(x))), x0, rule;
                                      c, ρ, search, opt_tol, max_iter=3)
            compare(r, calls, scalar; group=:scalar, rule, T)
        end
    end
end

# Properties on a seeded net of problems, besides the comparison with the reference. The
# direction of each iteration is rebuilt from the iterates of the solver: dₖ is v(xₖ) (restart)
# or v(xₖ) + βdₖ₋₁ with the β of the article, according to the kind of the direction in the
# reference, whose iterates are those of the solver. The step does not tell them apart when
# their angle is below the rounding of xₖ₊₁ - xₖ: with a small βdₖ₋₁, or with a step of the size of
# the rounding of xₖ. Then dₖ is parallel to xₖ₊₁ - xₖ, f(xₖ, dₖ) < 0, no objective increases in a
# step of a search that ends without a warning, and the sufficient descent test holds with the
# constant ρc.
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

function check_properties(f, Jf, r, rule, c, ρ, ref, ::Type{T}) where {T}
    c, ρ = constants(T, c, ρ)
    tol = tol_of(T)
    xs = r.x_trace
    ok_dir = ok_step = ok_descent = ok_sufficient = ok_decrease = true
    dprev, θprev, Jprev, vprev = nothing, zero(T), nothing, nothing
    # The limit and the NaN are only met by a run that differs from the reference
    for k in 1:min(length(xs) - 1, ref.iter)
        x, s = xs[k], xs[k+1] - xs[k]
        J = Jf(x)
        v = steepest(J)
        fxv = fdir(J, v)
        d = v
        if ref.kinds[k] in (:conjugate, :truncated)
            β = article_beta(rule, fxv, fdir(Jprev, v), fdir(Jprev, vprev), fdir(J, dprev), θprev)
            d = v + something(β, T(NaN)) * dprev
        end
        if norm(s) >= eps(T) * norm(x) / sqrt(tol)
            ok_dir &= dot(s, d) / (norm(s) * norm(d)) > 1 - tol
            ok_step &= dot(s, d) > 0
        end
        θ = fdir(J, d)
        ok_descent &= θ < 0
        ok_sufficient &= θ <= ρ * c * fxv
        ok_decrease &= ref.warned[k] || all(f(xs[k+1]) .<= f(x))
        dprev, θprev, Jprev, vprev = d, θ, J, v
    end
    @test ok_dir
    @test ok_step
    @test ok_descent
    @test ok_sufficient
    @test ok_decrease
    @test r.n_restarts <= r.iter
    if converged(r)
        @test r.abs_theta < 5sqrt(eps(T))
        v = steepest(Jf(r.x))
        @test dot(v, v) / 2 < 5sqrt(eps(T)) || iszero(v)
    end
end

const STATUSES = (:optimality_tolerance, :max_iter, :max_time, :callback, :evaluation_failure,
                  :subproblem_failure, :line_search_failure, :numerical_failure)

@testset "ConjugateGradient :PRPplus and :HSplus: properties on a seeded net (m = $m)" for m in (1, 2, 3, 7)
    rng = MersenneTwister(20261226 + m)
    n = 5
    max_iter = m == 7 ? 300 : 2000
    for convex in (true, false), _ in 1:2
        f, Jf = random_problem(rng, n, m, convex)
        x0 = 3randn(rng, n)
        for (rule, c, ρ) in CASES, T in (Float64, Float32)
            fT, JT, xT = typed(T, f, Jf, x0)
            r, calls = solve(fT, JT, xT, rule; c, ρ, max_iter)
            @test eltype(r.x) === T && r.status in STATUSES
            ref = reference(fT, JT, xT, rule; c, ρ, max_iter)
            compare(r, calls, ref; group=:net, rule, T)
            check_reference(ref)
            check_properties(fT, JT, r, rule, c, ρ, ref, T)
            if m == 1
                scalar = scalar_reference(Erased{T}(x -> fT(x)[1]), Erased{Vector{T}}(x -> vec(JT(x))), xT, rule;
                                          c, ρ, max_iter)
                compare(r, calls, scalar; group=:scalar, rule, T)
                @test scalar.ydev <= 64eps(T)
            end
        end
    end
end

# Runs stopped by `max_iter`. The direction is also tested at the last point: the searches
# repeated there count, and a restart decided there does not, since no iteration uses it.
@testset "ConjugateGradient :PRPplus and :HSplus stopped by max_iter ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), rule in (:PRPplus, :HSplus), c in (nothing, 0.9, 1), max_iter in 1:6
        fT, JT, xT = typed(T, f, Jf, x0)
        r, calls = solve(fT, JT, xT, rule; c, max_iter)
        ref = reference(fT, JT, xT, rule; c, max_iter)
        compare(r, calls, ref; group=:max_iter, rule, T)
        check_reference(ref)
    end
end

# Evaluations that fail. From the N-th evaluation on, F is NaN: the search in course finds no
# finite value and fails, also when it is a repeated search, and the run ends at the last
# accepted point.
function failing(f, N, ::Type{T}) where {T}
    n = Ref(0)
    return Erased{Vector{T}}(x -> (n[] += 1; y = f(x); n[] >= N ? fill!(y, T(NaN)) : y))
end

@testset "ConjugateGradient :PRPplus and :HSplus with evaluations that fail ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), rule in (:PRPplus, :HSplus), c in (nothing, 0.9), N in 2:20
        fT, JT, xT = typed(T, f, Jf, x0)
        r, calls = solve(failing(fT, N, T), JT, xT, rule; c)
        ref = reference(failing(fT, N, T), JT, xT, rule; c)
        compare(r, calls, ref; group=:failing, rule, T)
        check_reference(ref)
    end
end

# Searches with small limits of iterations, which often end with a warning: the step is
# accepted and the next direction is a restart, also when the search is a repeated one. Some
# of these runs diverge, and one of them ends in an iteration that used the direction of the
# scaled objectives and whose search failed.
@testset "ConjugateGradient :PRPplus and :HSplus with searches that end with a warning ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), rule in (:PRPplus, :HSplus), c in (nothing, 0.1, 0.9),
            (outer, inner) in ((2, 1), (3, 2), (5, 3))
        search = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10,
                       max_iters=outer, max_inner_iters=inner)
        fT, JT, xT = typed(T, f, Jf, x0)
        r, calls = solve(fT, JT, xT, rule; c, search, max_iter=200)
        ref = reference(fT, JT, xT, rule; c, search, max_iter=200)
        compare(r, calls, ref; group=:warnings, rule, T)
        check_reference(ref)
    end
end

# The β of the solver against the β of the article on a grid of values, the restart cases
# included (zero, subnormal, infinite and NaN arguments). This is the only test of the file
# that calls an internal function of the rules of the solver, and it was written after the
# comparisons above.
@testset "ConjugateGradient :PRPplus and :HSplus: β on a grid of values ($T)" for T in (Float64, Float32)
    values = T[-Inf, -1e3, -1, -1e-3, -floatmin(T), 0, floatmin(T), 1e-3, 1, 1e3, Inf, NaN]
    prp, hs = MOSolvers._PRPRule{T}(T(0.4), one(T)), MOSolvers._HSRule{T}(T(0.4), one(T))
    same(got, expected) = expected === nothing ? (!got[2] && iszero(got[1])) : (got[2] && got[1] === expected)
    ok_prp = ok_hs = true
    valid_cases = truncated = 0
    for fxv in values, fpv in values, a in values
        expected = article_beta(:PRPplus, fxv, fpv, a, T(NaN), T(NaN))
        ok_prp &= same(MOSolvers._conjugate_beta(prp, fxv, fpv, a), expected)
        valid_cases += expected !== nothing
        truncated += expected !== nothing && iszero(expected)
        for θprev in values
            expected = article_beta(:HSplus, fxv, fpv, T(NaN), a, θprev)
            ok_hs &= same(MOSolvers._conjugate_beta(hs, fxv, fpv, a, θprev), expected)
            valid_cases += expected !== nothing
            truncated += expected !== nothing && iszero(expected)
        end
    end
    @test ok_prp
    @test ok_hs
    @test 0 < truncated < valid_cases
end

# Ranges of the parameters: c and ρ in (0, 1]; each rule takes only its own parameters and its
# own condition of the search.
@testset "ConjugateGradient :PRPplus and :HSplus: accepted and rejected parameters" begin
    f, Jf, x0 = typed(Float64, two, two_J, [2.0, -1.5, 0.7, -2.5])
    attempt(; search=nothing, kw...) =
        ConjugateGradient(f, Jf, x0, ConjugateGradient_options(; verbose=0, max_iter=3, kw...); linesearch=search)
    strong = Wolfe(condition=:strong, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10)
    for rule in (:PRPplus, :HSplus)
        for bad in (0, -0.1, 1.01, Inf, NaN)
            @test_throws ArgumentError attempt(; beta=rule, sufficient_descent=bad)
            @test_throws ArgumentError attempt(; beta=rule, sufficient_descent_factor=bad)
        end
        @test_throws ArgumentError attempt(; beta=rule, beta_factor=0.5)
        @test_throws ArgumentError attempt(; beta=rule, tau=1.02)
        @test_throws ArgumentError attempt(; beta=rule, search=strong)
        for kw in ((;), (sufficient_descent=1e-3,), (sufficient_descent=1,), (sufficient_descent_factor=1e-3,),
                   (sufficient_descent=0.9, sufficient_descent_factor=0.99), (search=SEARCH_03,))
            @test attempt(; beta=rule, search_condition=:standard, kw...).status in STATUSES
        end
    end
    for rule in (:DY, :CD, :mDY)
        @test_throws ArgumentError attempt(; beta=rule, sufficient_descent=0.4)
        @test_throws ArgumentError attempt(; beta=rule, sufficient_descent_factor=0.99)
        @test_throws ArgumentError attempt(; beta=rule, search=SEARCH)
    end
end

# What the comparisons above cover, by the counts of the reference runs: searches repeated,
# restarts by the tolerance below eps(T)/2 (also with c < 1), restarts by a β that is not
# valid, restarts by slopes that are not finite (:PRPplus only), restarts after a warning of
# the search, repeated searches that end with a warning or that fail, runs stopped by
# `max_iter` with a search repeated in the last iteration or with a restart that no iteration
# used, and the direction of the scaled objectives.
@testset "ConjugateGradient :PRPplus and :HSplus: coverage of the comparisons" begin
    runs = filter(q -> q.group !== :scalar, LEDGER)
    for rule in (:PRPplus, :HSplus), T in (Float64, Float32)
        mine = filter(q -> q.rule === rule && q.T === T, runs)
        net = filter(q -> q.group === :net, mine)
        @test count(q -> q.repeated > 0, net) > 0
        @test count(q -> q.used.cut > 0, net) > 0
        @test count(q -> q.used.invalid > 0, mine) > 0
        @test count(q -> q.used.warning > 0, mine) > 0
        @test count(q -> q.repeated_warned > 0, mine) > 0
        @test count(q -> q.failed_repeated, mine) > 0
        @test count(q -> q.status === :max_iter && q.repeated_last > 0, mine) > 0
        @test count(q -> q.status === :max_iter && q.pending in RESTARTS, mine) > 0
    end
    @test count(q -> q.used.nonfinite > 0 && q.rule === :PRPplus, runs) > 0
    @test count(q -> q.used.cut > 0 && q.c < 1, runs) > 0
    @test count(q -> q.scaled > 0, runs) > 0
    @test count(q -> q.scaled_last, runs) > 0
end

end # module
