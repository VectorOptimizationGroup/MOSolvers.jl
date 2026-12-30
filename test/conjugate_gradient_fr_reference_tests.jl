# Independent references of ConjugateGradient with the β rule :FR (Fletcher–Reeves with a
# factor), βₖ = δ·f(xₖ, v(xₖ))/f(xₖ₋₁, v(xₖ₋₁)). They are written from the formula of Lucambio
# Pérez and Prudente (SIAM J. Optim. 28 (2018), §5.1), from the scheme of Algorithm 1 of
# Gonçalves and Prudente (Comput. Optim. Appl. 76 (2020)), which repeats the line search with an
# upper tolerance until the direction passes the sufficient descent test, and from the
# documented behaviour of the solver (first trial step, restarts, stopping test), not from its
# source: the Wolfe search with an upper tolerance is called directly, the Jacobian is evaluated
# again at every point that a search returns (no reuse), and the products
# f(x, u) = maxᵢ(JF(x)u)ᵢ are computed explicitly. With m = 1 a second reference uses only the
# scalar recurrence of Fletcher and Reeves (Comput. J. 7 (1964)), β = δ‖gₖ‖²/‖gₖ₋₁‖², with
# gradients and inner products and no subproblem.
#
# The runs of the solver and of a reference are compared bit by bit: iterates, values of F,
# every trial point of every line search, status, iterations, evaluations, restarts and repeated
# searches. The result has no trace of steps nor of β: the trial points xₖ + αdₖ, in the order
# in which F is evaluated, are what the comparison sees of them.
#
# The bookkeeping of the loop is that of the references of :PRPplus and :HSplus: the restart
# and the direction of the scaled objectives are counted when the direction is formed, also in
# an iteration whose search fails, and a Jacobian that is not finite at the point returned by a
# search ends the run before the iteration is recorded.
#
# The references were written and compared with the solver before its source was read. That
# comparison set one point that the formula leaves open, the order of the operations of β: the
# factor multiplies the numerator before the division, (δ·f(xₖ, v(xₖ)))/f(xₖ₋₁, v(xₖ₋₁)). With δ
# times the quotient the last bit of β differs in some iterations, and the two runs drift
# apart. The test sets of the long runs, of β on a grid of values, of the parameters and of the
# coverage were written after the definition of the rule in the source was read.
#
# The file has a module of its own, so that it shares no name with the other test files.
module ConjugateGradientFRReference

using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Random
using Test

const SEARCH = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10)
const SEARCH_03 = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.3, minstep=1e-15, maxstep=1e10)
const SEARCH_OUTER = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10, inner_upper=:outer)

# Factor δ of β, constant c of the sufficient descent test and factor ρ that relaxes it, in the
# type of the run. `nothing` is the default of the solver: δ = 0.98, c = 0.4 and ρ = 1.
constants(::Type{T}, δ, c, ρ) where {T} =
    (δ === nothing ? T(0.98) : T(δ), c === nothing ? T(0.4) : T(c), ρ === nothing ? one(T) : T(ρ))

fdir(J, u) = maximum(J * u)                                          # f(x, u), J = JF(x)
steepest(J) = -(J' * MOSolvers.steepest_descent_weights(J)[1])       # v(x)
descent(slopes) = all(isfinite, slopes) && maximum(slopes) < 0

# β of the article with the factor: δ·β^FR, β^FR = fxv/fpvp, where fxv = f(xₖ, v(xₖ)) and
# fpvp = f(xₖ₋₁, v(xₖ₋₁)), computed as (δ·fxv)/fpvp. `nothing` when the direction restarts: one
# of the two values is not negative, or the result is not finite. A result that underflows to
# zero is a valid β.
function article_beta(δ, fxv, fpvp)
    (fxv < 0 && fpvp < 0) || return nothing
    β = δ * fxv / fpvp
    isfinite(β) || return nothing
    return β
end

# Upper tolerance of the next search of the same iteration, after a direction that failed the
# test: min{-0.75(1 - c)·f(xₖ, v(xₖ))/β, f(xₖ, dₖ₋₁)/2}. The constant c enters without the
# factor ρ.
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

# Kinds of direction of an iteration. :first is d₀; :conjugate has β > 0 and :zero has a β that
# underflowed to zero, both accepted by the test; the others are restarts (d = v(xₖ)): after a
# search that ended with a warning, with a β that is not valid, with a direction whose slopes
# are not finite, and with a tolerance below eps(T)/2 (:cut).
const RESTARTS = (:warning, :invalid, :nonfinite, :cut)

# Multiobjective reference. One iteration goes from xₖ₋₁ along dₖ₋₁, in rounds: a search with
# the upper tolerance ε (none in the first round), the Jacobian and v at the point obtained, β
# and the direction there, and the test f(x, d) ≤ ρc·f(x, v). A direction that fails gives the
# tolerance of the next round, or a restart when that tolerance is below eps(T)/2. A point
# returned with a warning, or that meets the stopping test, is accepted without the test.
#
# Per iteration it keeps the step, β (NaN when the direction is not conjugate), θₖ = f(xₖ, dₖ),
# f(xₖ, v(xₖ)), ‖dₖ‖/‖v(xₖ)‖, the kind of the direction, whether the direction is that of the
# scaled objectives and whether the search ended with a warning; per round, the tolerance, the
# step, f at the point obtained along the direction of the search and the β tested there; per
# point, ‖v(x)‖²/2 and the change of x in the ∞-norm, relative to max(1, ‖x‖∞) of the previous
# point; and every point at which F is evaluated. The kind of a direction and the restart are
# recorded when the direction is formed, so they include an iteration whose search fails;
# `pending` is the kind of the direction that no iteration used.
function reference(f, Jf, x0::AbstractVector{T}; δ=nothing, c=nothing, ρ=nothing, search=SEARCH,
                   first_step=:inverse_norm, opt_tol=5sqrt(eps(T)), max_iter=1000) where {T}
    δ, c, ρ = constants(T, δ, c, ρ)
    σ, maxstep = T(search.c_2), T(search.maxstep)
    x, F, J = copy(x0), f(x0), Jf(x0)
    nf, nJ = 1, 1
    trials = [copy(x0)]
    trial!(Fy, Dy, y, d) = (nf += 1; nJ += 1; push!(trials, copy(y)); Fy .= f(y); Dy .= Jf(y) * d; nothing)
    ls = configure_linesearch(search, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = trial!)
    xs, Fs, alphas, betas, thetas, fxvs, ratios = [copy(x)], [copy(F)], T[], T[], T[], T[], T[]
    kinds, scaled, warned, rounds = Symbol[], Bool[], Bool[], NamedTuple[]
    nres, nrep = 0, 0
    v = steepest(J)
    measures, progress = [dot(v, v) / 2], [T(NaN)]
    d, β, kind = copy(v), T(NaN), :first
    θprev, αprev = zero(T), zero(T)
    finish(status; repeated=false) =
        (; status, x, iter=length(alphas), nf, nJ, nres, nrep, nscaled=count(scaled), δ, c, ρ, σ, pending=kind,
         failed_repeated=repeated, xs, Fs, trials, measures, progress, alphas, betas, thetas, fxvs, ratios, kinds,
         scaled, warned, rounds)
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
        safeguard = !(kind === :conjugate || kind === :zero) && !descent(slopes)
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
            dn, βn = vn, T(NaN)
            kindn = :warning
            stop = dot(vn, vn) / 2 < opt_tol || iszero(vn)
            # The denominator of β is f(xₖ₋₁, v(xₖ₋₁)), the product with v, also when the direction
            # of this iteration is that of the scaled objectives.
            fxvn = fdir(Jn, vn)
            b = warn || stop ? nothing : article_beta(δ, fxvn, fxv)
            push!(rounds, (; iter=k + 1, ε=ε === nothing ? T(Inf) : ε, α, fxd, θ, warn, β=b === nothing ? T(NaN) : b))
            warn && break
            kindn = :stop
            stop && break
            kindn = :invalid
            b === nothing && break
            candidate = vn + b * d
            kindn = :nonfinite
            all(isfinite, Jn * candidate) || break
            if fdir(Jn, candidate) <= (ρ * c) * fxvn
                dn, βn, kindn = candidate, b, b > 0 ? :conjugate : :zero
                break
            end
            εn = next_tolerance(c, fxvn, b, fxd)
            kindn = :cut
            εn >= eps(T) / 2 || break
            nrep += 1
            α0, ε = α, εn
        end
        push!(alphas, α); push!(betas, β); push!(thetas, θ); push!(fxvs, fxv); push!(warned, warn)
        push!(ratios, norm(d) / norm(v))
        push!(measures, dot(vn, vn) / 2); push!(progress, norm(xn - x, Inf) / max(1, norm(x, Inf)))
        θprev, αprev = θ, α
        x, F, J, v = xn, Fn, Jn, vn
        d, β, kind = copy(dn), βn, kindn
        push!(xs, copy(x)); push!(Fs, copy(F))
    end
end

# Scalar reference (m = 1), with g the gradient: v = -g, d = -g + β·dₖ₋₁ and
#   β = δ‖gₖ‖²/‖gₖ₋₁‖²
# with the test gₖᵀdₖ ≤ -ρc‖gₖ‖² and the tolerance min{0.75(1 - c)‖gₖ‖²/β, gₖᵀdₖ₋₁/2}. It has no
# descent safeguard. Inner products are taken as a row times a vector, the order of summation
# of a 1 × n Jacobian times a vector.
rowdot(a, b) = only(reshape(a, 1, :) * b)
function scalar_reference(f, g, x0::AbstractVector{T}; δ=nothing, c=nothing, ρ=nothing, search=SEARCH,
                          first_step=:inverse_norm, opt_tol=5sqrt(eps(T)), max_iter=1000) where {T}
    δ, c, ρ = constants(T, δ, c, ρ)
    σ, maxstep = T(search.c_2), T(search.maxstep)
    x, F, gx = copy(x0), [f(x0)], g(x0)
    nf, nJ = 1, 1
    trials = [copy(x0)]
    trial!(Fy, Dy, y, d) = (nf += 1; nJ += 1; push!(trials, copy(y)); Fy[1] = f(y); Dy[1] = rowdot(g(y), d); nothing)
    ls = configure_linesearch(search, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = trial!)
    xs, Fs, alphas, betas, thetas, fxvs, ratios = [copy(x)], [copy(F)], T[], T[], T[], T[], T[]
    kinds, scaled, warned, rounds = Symbol[], Bool[], Bool[], NamedTuple[]
    nres, nrep = 0, 0
    measures, progress = [dot(gx, gx) / 2], [T(NaN)]
    d, β, kind = -gx, T(NaN), :first
    θprev, αprev = zero(T), zero(T)
    finish(status; repeated=false) =
        (; status, x, iter=length(alphas), nf, nJ, nres, nrep, nscaled=0, δ, c, ρ, σ, pending=kind,
         failed_repeated=repeated, xs, Fs, trials, measures, progress, alphas, betas, thetas, fxvs, ratios, kinds,
         scaled, warned, rounds)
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
            ggn = rowdot(gn, gn)
            dn, βn = -gn, T(NaN)
            stop = dot(gn, gn) / 2 < opt_tol || iszero(gn)
            b = δ * ggn / gg
            valid = ggn > 0 && gg > 0 && isfinite(b)
            push!(rounds, (; iter=k + 1, ε=ε === nothing ? T(Inf) : ε, α, fxd=gd, θ, warn,
                           β=warn || stop || !valid ? T(NaN) : b))
            kindn = :warning
            warn && break
            kindn = :stop
            stop && break
            kindn = :invalid
            valid || break
            candidate = -gn + b * d
            θn = rowdot(gn, candidate)
            kindn = :nonfinite
            isfinite(θn) || break
            if θn <= (ρ * c) * (-ggn)
                dn, βn, kindn = candidate, b, b > 0 ? :conjugate : :zero
                break
            end
            εn = min(T(0.75) * (1 - c) * ggn / b, gd / 2)
            kindn = :cut
            εn >= eps(T) / 2 || break
            nrep += 1
            α0, ε = α, εn
        end
        push!(alphas, α); push!(betas, β); push!(thetas, θ); push!(fxvs, -gg); push!(warned, warn)
        push!(ratios, norm(d) / norm(gx))
        push!(measures, dot(gn, gn) / 2); push!(progress, norm(xn - x, Inf) / max(1, norm(x, Inf)))
        θprev, αprev = θ, α
        x, F, gx = xn, Fn, gn
        d, β, kind = dn, βn, kindn
        push!(xs, copy(x)); push!(Fs, copy(F))
    end
end

# The solver, with the calls of the user functions counted, the points at which F is evaluated
# and the trace of iterates.
function solve(f, Jf, x0; δ=nothing, c=nothing, ρ=nothing, search=SEARCH, first_step=:inverse_norm,
               opt_tol=nothing, max_iter=1000)
    nJ = Ref(0)
    trials = Vector{typeof(x0)}()
    opts = ConjugateGradient_options(; verbose=0, store_level=:medium, max_iter, opt_tol, beta=:FR, first_step,
                                     search_condition=:standard, beta_factor=δ, sufficient_descent=c, sufficient_descent_factor=ρ)
    r = ConjugateGradient(x -> (push!(trials, copy(x)); f(x)), x -> (nJ[] += 1; Jf(x)), x0, opts; linesearch=search)
    return r, (; calls=(length(trials), nJ[]), trials)
end

# Two lists of vectors with the same bits.
same_bits(A, B) = length(A) == length(B) &&
                  all(k -> length(A[k]) == length(B[k]) && all(A[k] .=== B[k]), eachindex(A))

# One line per comparison with a reference, for the counts of the last test set.
const LEDGER = NamedTuple[]

function compare(r, seen, ref; group, T, m)
    @test r.status === ref.status
    @test r.iter == ref.iter
    @test same_bits(r.x_trace, ref.xs)
    @test same_bits(r.Fval_trace, ref.Fs)
    @test same_bits(seen.trials, ref.trials)
    @test all(r.x .=== ref.x)
    @test length(r.abs_theta_trace) == length(ref.measures) &&
          all(isapprox.(r.abs_theta_trace, ref.measures; rtol=16eps(T)))
    @test isequal(r.norm_progress_trace, ref.progress)
    @test (r.n_f_evals, r.n_Jf_evals) == seen.calls
    # The solver reuses the Jacobian of the last trial step of a search, and the counts of the
    # reference leave out the Jacobians that it evaluates again.
    @test (r.n_f_evals, r.n_Jf_evals) == (ref.nf, ref.nJ)
    @test r.n_restarts == ref.nres
    @test r.n_repeated_searches == ref.nrep
    @test r.n_scaled_directions == ref.nscaled
    identical = r.status === ref.status && r.iter == ref.iter && same_bits(r.x_trace, ref.xs) &&
                same_bits(r.Fval_trace, ref.Fs) && same_bits(seen.trials, ref.trials) &&
                (r.n_f_evals, r.n_Jf_evals, r.n_restarts, r.n_repeated_searches, r.n_scaled_directions) ==
                (ref.nf, ref.nJ, ref.nres, ref.nrep, ref.nscaled)
    push!(LEDGER, (; group, T, m, δ=ref.δ, c=ref.c, ρ=ref.ρ, status=ref.status, iter=ref.iter, identical,
                   repeated=ref.nrep, restarts=ref.nres,
                   used=(; (kind => count(==(kind), ref.kinds[2:end]) for kind in RESTARTS)...),
                   zero=count(==(:zero), ref.kinds), conjugate=count(==(:conjugate), ref.kinds),
                   scaled=ref.nscaled, scaled_last=length(ref.scaled) > ref.iter && ref.scaled[end],
                   pending=ref.pending, failed_repeated=ref.failed_repeated,
                   repeated_last=count(q -> q.iter == ref.iter && isfinite(q.ε), ref.rounds),
                   repeated_warned=count(q -> isfinite(q.ε) && q.warn, ref.rounds),
                   warned=count(ref.warned)))
    return nothing
end

# Properties of a reference run, with no tolerance: they compare numbers that the reference
# computed.
#  - Every direction satisfies f(xₖ, dₖ) ≤ ρc·f(xₖ, v(xₖ)), the restarts trivially. The
#    direction of the scaled objectives is left out.
#  - In a conjugate iteration β is positive and is δ times the quotient of the values of
#    f(x, v(x)) at the two points; a restart by a β that is not valid has one of these values
#    not negative or a quotient that is not finite; and the restarts counted are the iterations
#    after the first whose direction is a restart.
#  - A repeated search that ends without a warning returns a step with
#    σ·f(xₖ₋₁, dₖ₋₁) ≤ f(x, dₖ₋₁) ≤ ε, and the tolerance of the next round is at most ε/2.
#  - With c = 1 no search is repeated.
function check_reference(ref)
    @test all(k -> ref.scaled[k] || ref.thetas[k] <= (ref.ρ * ref.c) * ref.fxvs[k], eachindex(ref.thetas))
    ok_beta = true
    for k in eachindex(ref.betas)
        kind, β = ref.kinds[k], ref.betas[k]
        if kind === :conjugate || kind === :zero
            ok_beta &= β === ref.δ * ref.fxvs[k] / ref.fxvs[k-1] && (kind === :conjugate ? β > 0 : iszero(β))
        else
            ok_beta &= isnan(β)
            kind === :invalid &&
                (ok_beta &= !(ref.fxvs[k] < 0 && ref.fxvs[k-1] < 0 && isfinite(ref.δ * ref.fxvs[k] / ref.fxvs[k-1])))
        end
    end
    @test ok_beta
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

# Cases (δ, c, ρ) of the comparisons: the defaults (δ = 0.98, c = 0.4, ρ = 1); the rule without
# the factor (δ = 1) and other factors; the factor ρ = 0.99 of the test; a smaller and a larger
# constant c; and c = 1, where a direction that fails the test always restarts.
const CASES = ((nothing, nothing, nothing), (1, nothing, nothing), (0.99, nothing, nothing), (0.5, nothing, nothing),
               (nothing, nothing, 0.99), (1, nothing, 0.99), (nothing, 0.1, nothing), (0.7, 0.9, nothing),
               (1, 0.9, 0.99), (0.05, 0.9, 0.99), (nothing, 1, nothing), (1, 1, nothing))
# The cases of the larger comparisons.
const SHORT_CASES = ((nothing, nothing, nothing), (1, nothing, nothing), (0.5, 0.9, 0.99), (1, 1, nothing))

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

# Multiobjective test problems: two objectives in ℝ⁴ (convex quadratics with opposite scalings
# and a quartic term); the Rosenbrock function and a convex quadratic in ℝ² (nonconvex); the
# three convex objectives of problem FDS of Fliege, Graña Drummond and Svaiter (SIAM J. Optim.
# 20 (2009)) in ℝ⁵; and seven objectives in ℝ³ (convex quadratics with a nonconvex term;
# subproblem by the minimum-norm-point algorithm).
const A4 = [1.0, 3.0, 9.0, 27.0]
const C7 = [[cos(2π * i / 7), sin(2π * i / 7), i / 7 - 0.5] for i in 1:7]
const W7 = [1.0, 2.5, 0.6, 3.0, 1.4, 0.8, 2.0]
two(x) = [dot(A4, (x .- 1) .^ 2) / 2, dot(reverse(A4), (x .+ 1) .^ 2) / 2 + x[1]^4 / 4]
two_J(x) = vcat((A4 .* (x .- 1))', (reverse(A4) .* (x .+ 1) .+ [x[1]^3, 0, 0, 0])')
valley(x) = [rosenbrock(x), (x[1] + 1)^2 + 3(x[2] - 2)^2]
valley_J(x) = vcat(rosenbrock_g(x)', [2(x[1] + 1), 6(x[2] - 2)]')
const K5 = collect(1.0:5.0)
fds(x) = [dot(K5, (x .- K5) .^ 4) / 25, exp(sum(x) / 5) + sum(abs2, x), dot(K5 .* (6 .- K5), exp.(-x)) / 30]
fds_J(x) = vcat((4 .* K5 .* (x .- K5) .^ 3 ./ 25)', (exp(sum(x) / 5) / 5 .+ 2 .* x)',
                (-(K5 .* (6 .- K5)) .* exp.(-x) ./ 30)')
seven(x) = [W7[i] * sum(abs2, x .- C7[i]) / 2 + sin(x[2] + i) / 4 for i in 1:7]
seven_J(x) = reduce(vcat, [(W7[i] .* (x .- C7[i]) .+ [0, cos(x[2] + i) / 4, 0])' for i in 1:7])
const VECTOR_PROBLEMS = (("two", two, two_J, [2.0, -1.5, 0.7, -2.5]),
                         ("valley", valley, valley_J, [-1.2, 1.0]),
                         ("FDS", fds, fds_J, [-1.5, 0.5, 1.0, -0.5, 2.0]),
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

@testset "ConjugateGradient :FR with m = 1 against the scalar recurrence ($name)" for (name, f, g, x0) in SCALAR_PROBLEMS
    for T in (Float64, Float32), (δ, c, ρ) in CASES
        fT, gT, F, J = scalar_typed(T, f, g)
        r, seen = solve(F, J, T.(x0); δ, c, ρ)
        @test eltype(r.x) === T
        scalar = scalar_reference(fT, gT, T.(x0); δ, c, ρ)
        compare(r, seen, scalar; group=:scalar, T, m=1)
        check_reference(scalar)
        ref = reference(F, J, T.(x0); δ, c, ρ)
        compare(r, seen, ref; group=:fixed, T, m=1)
        check_reference(ref)
    end
end

@testset "ConjugateGradient :FR against the multiobjective reference ($name)" for (name, f, Jf, x0) in VECTOR_PROBLEMS
    for T in (Float64, Float32), (δ, c, ρ) in CASES
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(fT, JT, xT; δ, c, ρ)
        @test eltype(r.x) === T
        ref = reference(fT, JT, xT; δ, c, ρ)
        compare(r, seen, ref; group=:fixed, T, m=length(r.Fval))
        check_reference(ref)
    end
end

# The search given in the call is the one used: another c_2, the upper bound ε in the inner
# criterion of the search (`inner_upper = :outer`), and the first trial step of the first
# iteration that follows `first_step`.
@testset "ConjugateGradient :FR with another search and another first step ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), δ in (nothing, 1, 0.6),
            (search, first_step) in ((SEARCH_03, :inverse_norm), (SEARCH_OUTER, :inverse_norm), (SEARCH, :at_least_one),
                                     (SEARCH_03, :at_least_one))
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(fT, JT, xT; δ, search, first_step, max_iter=400)
        ref = reference(fT, JT, xT; δ, search, first_step, max_iter=400)
        compare(r, seen, ref; group=first_step === :at_least_one ? :first_step : :search, T, m=length(r.Fval))
        check_reference(ref)
    end
    # The two first steps differ exactly when ‖v(x⁰)‖ > 1.
    f64, J64, _ = typed(Float64, f, Jf, x0)
    a, _ = solve(f64, J64, x0; max_iter=2)
    b, _ = solve(f64, J64, x0; first_step=:at_least_one, max_iter=2)
    @test (a.x_trace[2] != b.x_trace[2]) == (norm(steepest(J64(x0))) > 1)
end

# Two runs of the solver with the same iterates, bit by bit, and the same counts.
same_run(a, b) = a.status === b.status && a.iter == b.iter && same_bits(a.x_trace, b.x_trace) &&
                 (a.n_f_evals, a.n_Jf_evals, a.n_restarts, a.n_repeated_searches) ==
                 (b.n_f_evals, b.n_Jf_evals, b.n_restarts, b.n_repeated_searches)

@testset "ConjugateGradient :FR: the defaults written out ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32)
        fT, JT, xT = typed(T, f, Jf, x0)
        go(; kw...) = solve(fT, JT, xT; max_iter=300, kw...)[1]
        base = go()
        @test same_run(base, go(; δ=0.98))
        @test same_run(base, go(; δ=T(0.98), c=T(0.4)))
        @test same_run(base, go(; δ=0.98, c=0.4, ρ=1))
        # The default search of this rule has the constants of SEARCH.
        @test same_run(base, go(; search=nothing))
        # With c = 1 a direction that fails the test restarts, and no search is repeated.
        @test go(; c=1).n_repeated_searches == 0
        @test go(; δ=1, c=1).n_repeated_searches == 0
    end
end

# Descent safeguard. Problem AP4 of Ansary and Panda (2014) near a point where f₃ ≈ 8.2e33 and
# ‖v(x)‖ ≈ 780: v(x⁰) fails the descent test by rounding, and the first direction is that of
# the scaled objectives. Then f(x⁰, v(x⁰)) ≥ 0, the β at x¹ is not valid, and the second
# direction is a restart.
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

@testset "ConjugateGradient :FR with the descent safeguard (AP4)" begin
    f, Jf, _ = typed(Float64, ap4, ap4_J, AP4_X0)
    x0 = ap4_start(Jf)
    for (δ, c, ρ) in CASES
        r, seen = solve(f, Jf, x0; δ, c, ρ, max_iter=300)
        ref = reference(f, Jf, x0; δ, c, ρ, max_iter=300)
        compare(r, seen, ref; group=:safeguard, T=Float64, m=3)
        check_reference(ref)
        @test ref.scaled[1]
        @test ref.fxvs[1] >= 0 && ref.kinds[2] === :invalid
    end
end

# Restarts by overflow, and a β that underflows. At x⁰ = 0 the gradient of every objective is
# (-a, 0) with a small, and the first trial step, 1/a, leads to a point where the gradients have
# norm 3S.
#  - :quotient. With S² finite and S²/a² not, the quotient of β is not finite: β is not valid.
#  - :slopes. With S²/a² finite and S³/a not, β ≈ 9δS²/a² is valid and the slopes of
#    v(x¹) + βd₀ are not finite.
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
big_maxstep(::Type{T}) where {T} =
    Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=T === Float64 ? 1e200 : 1e30)

const FLAT_STARTS = Tuple((T, m, variant) for T in (Float64, Float32) for m in (1, 2) for variant in (:quotient, :slopes))
@testset "ConjugateGradient :FR: restarts by overflow ($T, m = $m, $variant)" for (T, m, variant) in FLAT_STARTS
    f, Jf = flat_start(T, m, variant)
    x0 = zeros(T, 2)
    search = big_maxstep(T)
    opt_tol = nextfloat(zero(T))
    for (δ, c, ρ) in CASES
        r, seen = solve(f, Jf, x0; δ, c, ρ, search, opt_tol, max_iter=3)
        ref = reference(f, Jf, x0; δ, c, ρ, search, opt_tol, max_iter=3)
        compare(r, seen, ref; group=:overflow, T, m)
        check_reference(ref)
        @test ref.iter >= 2 && ref.kinds[2] === (variant === :quotient ? :invalid : :nonfinite)
        if m == 1
            scalar = scalar_reference(Erased{T}(x -> f(x)[1]), Erased{Vector{T}}(x -> vec(Jf(x))), x0;
                                      δ, c, ρ, search, opt_tol, max_iter=3)
            compare(r, seen, scalar; group=:scalar, T, m)
        end
    end
end

# The opposite case: at x⁰ = (1, 0) the gradients are (S, -a) and (2S, -a) with S a large power
# of two, and the first trial step, 1/S, leads to x₁ = 0 exactly, where every gradient is
# (0, -a). The quotient a²/S² underflows to zero: β = 0 is a valid parameter, the direction is
# v(x¹), it passes the test and it is not a restart. The `minstep` of the search is below 1/S.
steep_scales(::Type{Float64}) = (2.0^500, 1e-30)
steep_scales(::Type{Float32}) = (2f0^60, 1f-10)
small_minstep(::Type{T}) where {T} =
    Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=T === Float64 ? 1e-200 : 1e-30, maxstep=1e10)
function steep_start(::Type{T}, m) where {T}
    S, a = steep_scales(T)
    f1(x) = S * x[1]^2 / 2 - a * x[2]
    g1(x) = [S * x[1], -a]
    m == 1 && return Erased{Vector{T}}(x -> [f1(x)]), Erased{Matrix{T}}(x -> reshape(g1(x), 1, :))
    f2(x) = S * x[1]^2 - a * x[2]
    g2(x) = [2S * x[1], -a]
    return Erased{Vector{T}}(x -> [f1(x), f2(x)]), Erased{Matrix{T}}(x -> vcat(g1(x)', g2(x)'))
end

@testset "ConjugateGradient :FR: β that underflows to zero ($T, m = $m)" for T in (Float64, Float32), m in (1, 2)
    f, Jf = steep_start(T, m)
    x0 = T[1, 0]
    search = small_minstep(T)
    opt_tol = nextfloat(zero(T))
    for (δ, c, ρ) in CASES, max_iter in 1:3
        r, seen = solve(f, Jf, x0; δ, c, ρ, search, opt_tol, max_iter)
        ref = reference(f, Jf, x0; δ, c, ρ, search, opt_tol, max_iter)
        compare(r, seen, ref; group=:underflow, T, m)
        check_reference(ref)
        @test iszero(ref.xs[2][1])
        @test (max_iter == 1 ? ref.pending : ref.kinds[2]) === :zero
        max_iter <= 2 && @test r.n_restarts == 0
        if m == 1
            scalar = scalar_reference(Erased{T}(x -> f(x)[1]), Erased{Vector{T}}(x -> vec(Jf(x))), x0;
                                      δ, c, ρ, search, opt_tol, max_iter)
            compare(r, seen, scalar; group=:scalar, T, m)
        end
    end
end

# A stopping tolerance far below the default. Near a critical point f(x, v(x)) = -‖v(x)‖² is
# below eps(T), so the tolerance of a direction that fails the test is below eps(T)/2 also with
# c < 1: the search is not repeated and the direction restarts.
small_tolerance(::Type{Float64}) = 1e-28
small_tolerance(::Type{Float32}) = 1f-12
@testset "ConjugateGradient :FR with a small stopping tolerance ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), (δ, c, ρ) in ((nothing, nothing, nothing), (1, nothing, nothing), (nothing, 0.9, nothing),
                                                (1, 0.9, 0.99), (0.7, 0.1, nothing))
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(fT, JT, xT; δ, c, ρ, opt_tol=small_tolerance(T), max_iter=600)
        ref = reference(fT, JT, xT; δ, c, ρ, opt_tol=small_tolerance(T), max_iter=600)
        compare(r, seen, ref; group=:small_tolerance, T, m=length(ref.Fs[1]))
        check_reference(ref)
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

function check_properties(f, Jf, r, δ, c, ρ, ref, ::Type{T}) where {T}
    δ, c, ρ = constants(T, δ, c, ρ)
    tol = tol_of(T)
    xs = r.x_trace
    ok_dir = ok_step = ok_descent = ok_sufficient = ok_decrease = true
    dprev, fxvprev = nothing, zero(T)
    # The limit and the NaN are only met by a run that differs from the reference
    for k in 1:min(length(xs) - 1, ref.iter)
        x, s = xs[k], xs[k+1] - xs[k]
        J = Jf(x)
        v = steepest(J)
        fxv = fdir(J, v)
        d = v
        ref.kinds[k] in (:conjugate, :zero) && (d = v + something(article_beta(δ, fxv, fxvprev), T(NaN)) * dprev)
        if norm(s) >= eps(T) * norm(x) / sqrt(tol)
            ok_dir &= dot(s, d) / (norm(s) * norm(d)) > 1 - tol
            ok_step &= dot(s, d) > 0
        end
        θ = fdir(J, d)
        ok_descent &= θ < 0
        ok_sufficient &= θ <= ρ * c * fxv
        ok_decrease &= ref.warned[k] || all(f(xs[k+1]) .<= f(x))
        dprev, fxvprev = d, fxv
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

@testset "ConjugateGradient :FR: properties on a seeded net (m = $m)" for m in (1, 2, 3, 7)
    rng = MersenneTwister(20261227 + m)
    n = 5
    max_iter = m == 7 ? 200 : 600
    for convex in (true, false), _ in 1:2
        f, Jf = random_problem(rng, n, m, convex)
        x0 = 3randn(rng, n)
        for (δ, c, ρ) in CASES, T in (Float64, Float32)
            fT, JT, xT = typed(T, f, Jf, x0)
            r, seen = solve(fT, JT, xT; δ, c, ρ, max_iter)
            @test eltype(r.x) === T && r.status in STATUSES
            ref = reference(fT, JT, xT; δ, c, ρ, max_iter)
            compare(r, seen, ref; group=:net, T, m)
            check_reference(ref)
            check_properties(fT, JT, r, δ, c, ρ, ref, T)
            if m == 1
                scalar = scalar_reference(Erased{T}(x -> fT(x)[1]), Erased{Vector{T}}(x -> vec(JT(x))), xT;
                                          δ, c, ρ, max_iter)
                compare(r, seen, scalar; group=:scalar, T, m)
            end
        end
    end
end

# Runs stopped by `max_iter`. The direction is also tested at the last point: the searches
# repeated there count, and a restart decided there does not, since no iteration uses it.
@testset "ConjugateGradient :FR stopped by max_iter ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), (δ, c, ρ) in SHORT_CASES, max_iter in 1:6
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(fT, JT, xT; δ, c, ρ, max_iter)
        ref = reference(fT, JT, xT; δ, c, ρ, max_iter)
        compare(r, seen, ref; group=:max_iter, T, m=length(r.Fval))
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

@testset "ConjugateGradient :FR with evaluations that fail ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), (δ, c) in ((nothing, nothing), (1, nothing), (0.7, 0.9)), N in 2:20
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(failing(fT, N, T), JT, xT; δ, c)
        ref = reference(failing(fT, N, T), JT, xT; δ, c)
        compare(r, seen, ref; group=:failing, T, m=length(ref.Fs[1]))
        check_reference(ref)
    end
end

# Searches with small limits of iterations, which often end with a warning: the step is
# accepted and the next direction is a restart, also when the search is a repeated one.
@testset "ConjugateGradient :FR with searches that end with a warning ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), (δ, c, ρ) in SHORT_CASES, (outer, inner) in ((2, 1), (3, 2), (5, 3))
        search = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10,
                       max_iters=outer, max_inner_iters=inner)
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(fT, JT, xT; δ, c, ρ, search, max_iter=200)
        ref = reference(fT, JT, xT; δ, c, ρ, search, max_iter=200)
        compare(r, seen, ref; group=:warnings, T, m=length(ref.Fs[1]))
        check_reference(ref)
    end
end

# Long runs. With these problems and starting points the rule needs thousands of iterations, or
# does not reach the stopping tolerance in 3000: β stays close to δ and ‖dₖ‖/‖v(xₖ)‖ grows to
# about 1/(1 - δ), or without bound with δ = 1, while the steps shrink. The reference follows the
# solver through all of them.
const LONG_RUNS = (("Wood", 1, 0.4), ("two", 1, 0.4), ("FDS", 0.98, 0.4), ("FDS", 1, 0.4), ("FDS", 1, 0.9))
@testset "ConjugateGradient :FR: long runs ($name, δ = $δ, c = $c)" for (name, δ, c) in LONG_RUNS
    _, f, Jf, x0 = only(filter(q -> q[1] == name, ALL_PROBLEMS))
    fT, JT, xT = typed(Float64, f, Jf, x0)
    r, seen = solve(fT, JT, xT; δ, c, max_iter=3000)
    ref = reference(fT, JT, xT; δ, c, max_iter=3000)
    compare(r, seen, ref; group=:long, T=Float64, m=length(ref.Fs[1]))
    check_reference(ref)
end

# The β of the solver against the β of the article on a grid of values, the restart cases
# included (zero, subnormal, infinite and NaN arguments). This is the only test of the file
# that calls an internal function of the rule of the solver, and it was written after the
# comparisons above. The factor multiplies the numerator before the division, so a quotient
# f(xₖ, v(xₖ))/f(xₖ₋₁, v(xₖ₋₁)) that overflows gives a valid β when δ brings it back to the
# range of the type; away from overflow and underflow the two orders agree to rounding.
@testset "ConjugateGradient :FR: β on a grid of values ($T)" for T in (Float64, Float32)
    values = T[-Inf, -floatmax(T), -1e3, -1, -0.75, -1e-3, -floatmin(T), -nextfloat(zero(T)), 0,
               nextfloat(zero(T)), floatmin(T), 1e-3, 1, 1e3, Inf, NaN]
    ok = ok_order = true
    valid_cases = invalid_cases = zeros_seen = rescued = 0
    for δ in T[0.98, 1, 0.99, 0.5, 0.05, 1e-3]
        rule = MOSolvers._FRRule{T}(δ, T(0.4), one(T))
        for fxv in values, fpvp in values
            expected = article_beta(δ, fxv, fpvp)
            β, valid = MOSolvers._conjugate_beta(rule, fxv, fpvp)
            ok &= expected === nothing ? (!valid && iszero(β)) : (valid && β === expected)
            if expected === nothing
                invalid_cases += 1
                continue
            end
            valid_cases += 1
            zeros_seen += iszero(expected)
            q = fxv / fpvp
            rescued += !isfinite(q)
            isfinite(q) && floatmin(T) < δ * q && abs(fxv) > 4floatmin(T) / δ &&
                (ok_order &= isapprox(expected, δ * q; rtol=4eps(T)))
        end
    end
    @test ok
    @test ok_order
    @test valid_cases > 0 && invalid_cases > 0 && zeros_seen > 0 && rescued > 0
end

# Ranges of the parameters: δ, c and ρ in (0, 1]; the rule has no parameter τ, and its search has
# the condition with the upper tolerance. A factor δ that rounds to zero in the type of x⁰ is
# rejected.
@testset "ConjugateGradient :FR: accepted and rejected parameters" begin
    f, Jf, x0 = typed(Float64, two, two_J, [2.0, -1.5, 0.7, -2.5])
    f32, J32, x32 = typed(Float32, two, two_J, [2.0, -1.5, 0.7, -2.5])
    attempt(; search=nothing, kw...) =
        ConjugateGradient(f, Jf, x0, ConjugateGradient_options(; verbose=0, max_iter=3, beta=:FR,
                                                               search_condition=:standard, kw...); linesearch=search)
    attempt32(; kw...) =
        ConjugateGradient(f32, J32, x32, ConjugateGradient_options(; verbose=0, max_iter=3, beta=:FR,
                                                                   search_condition=:standard, kw...))
    for bad in (0, -0.1, 1.01, Inf, NaN)
        @test_throws ArgumentError attempt(; beta_factor=bad)
        @test_throws ArgumentError attempt(; sufficient_descent=bad)
        @test_throws ArgumentError attempt(; sufficient_descent_factor=bad)
    end
    @test_throws ArgumentError attempt(; tau=1.02)
    @test_throws ArgumentError attempt(; search=Wolfe(condition=:strong, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10))
    @test_throws ArgumentError attempt(; search=Wolfe(condition=:standard, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10))
    @test_throws ArgumentError attempt32(; beta_factor=1e-50)
    for kw in ((;), (beta_factor=1e-3,), (beta_factor=1,), (beta_factor=0.98f0,), (sufficient_descent=1e-3,),
               (sufficient_descent=1,), (sufficient_descent_factor=1e-3,),
               (beta_factor=0.7, sufficient_descent=0.9, sufficient_descent_factor=0.99), (search=SEARCH_03,))
        @test attempt(; kw...).status in STATUSES
    end
    @test attempt32(; beta_factor=1e-30).status in STATUSES
end

# What the comparisons above cover, by the counts of the reference runs: every run identical to
# its reference; searches repeated; restarts by the tolerance below eps(T)/2 (also with c < 1),
# by a β that is not valid, by slopes that are not finite and after a warning of the search; a β
# that underflows to zero; repeated searches that end with a warning or that fail; runs stopped
# by `max_iter` with a search repeated in the last iteration or with a restart that no iteration
# used; the direction of the scaled objectives; and every factor δ, the factor ρ = 0.99, the two
# first steps and one objective.
@testset "ConjugateGradient :FR: coverage of the comparisons" begin
    @test all(q -> q.identical, LEDGER)
    runs = filter(q -> q.group !== :scalar, LEDGER)
    for T in (Float64, Float32)
        mine = filter(q -> q.T === T, runs)
        net = filter(q -> q.group === :net, mine)
        @test count(q -> q.repeated > 0, net) > 0
        @test count(q -> q.used.cut > 0, net) > 0
        @test count(q -> q.used.invalid > 0, mine) > 0
        @test count(q -> q.used.nonfinite > 0, mine) > 0
        @test count(q -> q.used.warning > 0, mine) > 0
        @test count(q -> q.zero > 0, mine) > 0
        @test count(q -> q.repeated_warned > 0, mine) > 0
        @test count(q -> q.failed_repeated, mine) > 0
        @test count(q -> q.status === :max_iter && q.repeated_last > 0, mine) > 0
        @test count(q -> q.status === :max_iter && q.pending in RESTARTS, mine) > 0
        @test count(q -> q.ρ < 1 && q.repeated > 0, mine) > 0
        @test count(q -> q.m == 1 && q.repeated > 0, mine) > 0
        @test count(q -> q.group === :first_step && q.conjugate > 0, mine) > 0
        for (δ, _, _) in CASES
            @test count(q -> q.δ == constants(T, δ, nothing, nothing)[1] && q.conjugate > 0, mine) > 0
        end
    end
    @test count(q -> q.used.cut > 0 && q.c < 1, runs) > 0
    @test count(q -> q.scaled > 0, runs) > 0
    @test count(q -> q.group === :long && q.iter >= 1000, runs) > 0
    @test count(q -> q.used.invalid + q.used.nonfinite + q.zero > 0, filter(q -> q.group === :scalar, LEDGER)) > 0
end

end # module
