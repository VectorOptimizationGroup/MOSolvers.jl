# Independent references of ConjugateGradient with the β rules :HZ and :HZplus (Hager–Zhang).
# They are written from the formulas of Gonçalves and Prudente (Comput. Optim. Appl. 76 (2020)):
# the parameter β^HZ, its truncation at a negative bound (:HZ) or at zero (:HZplus), and
# Algorithm 1, which repeats the line search with an upper tolerance until the direction passes
# the sufficient descent test and replaces a negative β at the same point; and from the
# documented behaviour of the solver (first trial step, restarts, stopping test), not from its
# source: the Wolfe search with an upper tolerance is called directly, the Jacobian is evaluated
# again at every point that a search returns (no reuse), and the products
# f(x, u) = maxᵢ(JF(x)u)ᵢ are computed explicitly. With m = 1 a second reference uses only the
# scalar recurrence of Hager and Zhang (SIAM J. Optim. 16 (2005)), with gradients and inner
# products and no subproblem.
#
# The runs of the solver and of a reference are compared bit by bit: iterates, values of F,
# every trial point of every line search, status, iterations, evaluations, restarts and repeated
# searches. The result has no trace of steps nor of β: the trial points xₖ + αdₖ, in the order
# in which F is evaluated, are what the comparison sees of them.
#
# The bookkeeping of the loop is that of the references of :PRPplus, :HSplus and :FR: the
# restart and the direction of the scaled objectives are counted when the direction is formed,
# also in an iteration whose search fails, and a Jacobian that is not finite at the point
# returned by a search ends the run before the iteration is recorded.
#
# The references were written and compared with the solver before its source was read. The test
# sets of β on a grid of values, of the parameters and of the coverage were written after the
# definition of the rules in the source was read.
#
# The file has a module of its own, so that it shares no name with the other test files.
module ConjugateGradientHZReference

using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Random
using Test

const SEARCH = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10)
const SEARCH_03 = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.3, minstep=1e-15, maxstep=1e10)
const SEARCH_OUTER = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10, inner_upper=:outer)

# A case is the rule and its parameters: μ of β^HZ, η̄ of the truncation of :HZ, the constant c
# of the sufficient descent test and the factor ρ that relaxes it. `nothing` is the default of
# the solver: μ = 1, η̄ = 0.01, c = 0.4 and ρ = 1.
hz(; μ=nothing, η=nothing, c=nothing, ρ=nothing) = (; beta=:HZ, μ, η, c, ρ)
hzplus(; μ=nothing, c=nothing, ρ=nothing) = (; beta=:HZplus, μ, η=nothing, c, ρ)
or(::Type{T}, value, default) where {T} = value === nothing ? T(default) : T(value)
constants(::Type{T}, p) where {T} =
    (; p.beta, μ=or(T, p.μ, 1), η=or(T, p.η, 0.01), c=or(T, p.c, 0.4), ρ=or(T, p.ρ, 1))

fdir(J, u) = maximum(J * u)                                          # f(x, u), J = JF(x)
steepest(J) = -(J' * MOSolvers.steepest_descent_weights(J)[1])       # v(x)
descent(slopes) = all(isfinite, slopes) && maximum(slopes) < 0
# Bound of the rounding in f(x, v + βd) ≤ f(x, v) + |β|f(x, -d), β < 0, all products computed.
rounding(J, v, β, d) = (length(d) + 4) * eps(eltype(d)) * maximum(abs.(J) * (abs.(v) + abs(β) * abs.(d)))

# β^HZ from the six values of f: fxv = f(xₖ, vₖ), fpv = f(xₖ₋₁, vₖ), fxd = f(xₖ, dₖ₋₁),
# fpd = f(xₖ₋₁, dₖ₋₁), fxvp = f(xₖ, vₖ₋₁) and fpvp = f(xₖ₋₁, vₖ₋₁).
function hager_zhang(μ, fxv, fpv, fxd, fpd, fxvp, fpvp)
    Δ = fxd - fpd
    τ1 = -fxv + fpv
    τ3 = fxvp - fpvp
    return (τ1 - μ * fxd * (τ1 + τ3) / Δ) / Δ
end

# The lower bound of β: -1/(‖dₖ₋₁‖·min{η̄, ‖vₖ₋₁‖}) with :HZ and zero with :HZplus.
lower_bound(q, nd::T, nvp::T) where {T} = q.beta === :HZ ? -1 / (nd * min(q.η, nvp)) : zero(T)

# β of the rule, or `nothing` when the direction restarts: Δ ≤ 0, f(xₖ, vₖ) ≥ 0 or a value of
# β^HZ that is not finite.
function article_beta(q, fxv, fpv, fxd, fpd, fxvp, fpvp, nd, nvp)
    (fxd - fpd > 0 && fxv < 0) || return nothing
    β = hager_zhang(q.μ, fxv, fpv, fxd, fpd, fxvp, fpvp)
    isfinite(β) || return nothing
    return max(β, lower_bound(q, nd, nvp))
end

# Upper tolerance of the next search of the same iteration, after a direction with β ≥ 0 that
# failed the test: min{-0.75(1 - c)·f(xₖ, vₖ)/β, f(xₖ, dₖ₋₁)/2}. The constant c enters without
# the factor ρ, here and in the replacement of a negative β.
next_tolerance(c::T, fxv::T, β::T, fxd::T) where {T} = min(-T(0.75) * (1 - c) * fxv / β, fxd / 2)

# The β that replaces a negative one: (1 - c)·f(xₖ, vₖ)/f(xₖ, -dₖ₋₁), with fxmd = f(xₖ, -dₖ₋₁).
# `nothing` when fxmd ≤ 0 or the quotient is not finite.
function replaced_beta(c, fxv, fxmd)
    fxmd > 0 || return nothing
    β = (1 - c) * fxv / fxmd
    return isfinite(β) ? β : nothing
end

# First trial step of the search: 1/‖d₀‖, or max(1/‖d₀‖, 1), in the first iteration, within the
# limits of the search; then αₖ₋₁·f(xₖ₋₁, dₖ₋₁)/f(xₖ, dₖ) truncated to [1e-2, 1e2], and not above
# `maxstep`. A repeated search starts at the step that the test rejected.
function first_trial(::Type{T}, rule, nd, search) where {T}
    α = rule === :at_least_one ? max(inv(nd), one(T)) : inv(nd)
    return clamp(α, T(search.minstep), T(search.maxstep))
end
next_trial(::Type{T}, αprev, θprev, θ, search) where {T} =
    min(max(αprev * θprev / θ, T(1e-2)), min(T(1e2), T(search.maxstep)))

# Kinds of direction of an iteration. :first is d₀; :conjugate has β ≠ 0 and :zero has β = 0,
# both accepted by the test; :corrected has the β that replaces a negative one. The others are
# restarts (d = v(xₖ)): after a search that ended with a warning, with a β that is not valid,
# with a direction whose slopes are not finite, with a tolerance below eps(T)/2 (:cut), and when
# the replacement of a negative β is refused, because f(xₖ, -dₖ₋₁) ≤ 0 or the quotient is not
# finite (:refused_beta) or because the new direction is not a descent direction
# (:refused_direction).
const RESTARTS = (:warning, :invalid, :nonfinite, :cut, :refused_beta, :refused_direction)

# Multiobjective reference. One iteration goes from xₖ₋₁ along dₖ₋₁, in rounds: a search with
# the upper tolerance ε (none in the first round), the Jacobian and v at the point obtained, β
# and the direction there, and the test f(x, d) ≤ ρc·f(x, v). A direction that fails with β < 0
# keeps the point and has its β replaced; one that fails with β ≥ 0 gives the tolerance of the
# next round, or a restart when that tolerance is below eps(T)/2. A point returned with a
# warning, or that meets the stopping test, is accepted without the test.
#
# Per iteration it keeps the step, β (NaN when the direction is a restart or the first one),
# θₖ = f(xₖ, dₖ), f(xₖ, v(xₖ)), the kind of the direction, whether the direction is that of the
# scaled objectives and whether the search ended with a warning; per round, the tolerance, the
# step, f at the point obtained along the direction of the search, the β tested there, its lower
# bound, the β that replaces it and the rounding of their comparison; per point, ‖v(x)‖²/2 and
# the change of x in the ∞-norm, relative to max(1, ‖x‖∞) of the previous point; and every point at which F is evaluated. The
# kind of a direction and the restart are recorded when the direction is formed, so they include
# an iteration whose search fails; `pending` is the kind of the direction that no iteration used.
function reference(f, Jf, x0::AbstractVector{T}, p; search=SEARCH, first_step=:inverse_norm,
                   opt_tol=5sqrt(eps(T)), max_iter=1000) where {T}
    q = constants(T, p)
    c, ρ = q.c, q.ρ
    x, F, J = copy(x0), f(x0), Jf(x0)
    nf, nJ = 1, 1
    trials = [copy(x0)]
    trial!(Fy, Dy, y, d) = (nf += 1; nJ += 1; push!(trials, copy(y)); Fy .= f(y); Dy .= Jf(y) * d; nothing)
    ls = configure_linesearch(search, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = trial!)
    xs, Fs, alphas, betas, thetas, fxvs = [copy(x)], [copy(F)], T[], T[], T[], T[]
    kinds, scaled, warned, rounds = Symbol[], Bool[], Bool[], NamedTuple[]
    nres, nrep = 0, 0
    v = steepest(J)
    measures, progress = [dot(v, v) / 2], [T(NaN)]
    d, β, kind = copy(v), T(NaN), :first
    θprev, αprev = zero(T), zero(T)
    finish(status; repeated=false) =
        (; status, x, iter=length(alphas), nf, nJ, nres, nrep, nscaled=count(scaled), q, σ=T(search.c_2), pending=kind,
         failed_repeated=repeated, xs, Fs, trials, measures, progress, alphas, betas, thetas, fxvs, kinds, scaled,
         warned, rounds)
    all(isfinite, v) || return finish(:subproblem_failure)
    while true
        (dot(v, v) / 2 < opt_tol || iszero(v)) && return finish(:optimality_tolerance)
        k = length(alphas)
        k >= max_iter && return finish(:max_iter)
        fxv = fdir(J, v)
        slopes = J * d
        # Descent safeguard: when v(xₖ) fails the descent test, the direction is that of the
        # objectives scaled by 1/max(1, ‖∇fᵢ(xₖ)‖∞).
        safeguard = (kind === :first || kind in RESTARTS) && !descent(slopes)
        safeguard && !MOSolvers._scaled_descent_direction!(d, slopes, J) && return finish(:numerical_failure)
        push!(kinds, kind); push!(scaled, safeguard)
        k > 0 && kind in RESTARTS && (nres += 1)
        θ = maximum(slopes)
        α0 = k == 0 ? first_trial(T, first_step, norm(d), search) : next_trial(T, αprev, θprev, θ, search)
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
            fxvn = fdir(Jn, vn)
            dn, βn = vn, T(NaN)
            stop = dot(vn, vn) / 2 < opt_tol || iszero(vn)
            # vₖ₋₁ is v(xₖ₋₁), also when the direction of this iteration is that of the scaled
            # objectives.
            b = warn || stop ? nothing :
                article_beta(q, fxvn, fdir(J, vn), fxd, θ, fdir(Jn, v), fxv, norm(d), norm(v))
            kindn, εn, new = direction_test(q, Jn, vn, d, b, fxvn, fxd)
            warn ? (kindn = :warning) : stop && (kindn = :stop)
            push!(rounds, (; iter=k + 1, ε=ε === nothing ? T(Inf) : ε, α, fxd, θ, warn, kind=kindn,
                           β=b === nothing ? T(NaN) : b, bound=lower_bound(q, norm(d), norm(v)),
                           new=kindn === :corrected ? new[2] : T(NaN),
                           slack=kindn === :corrected ? rounding(Jn, vn, b, d) / fdir(Jn, -d) : zero(T)))
            kindn === :repeat || (new === nothing || ((dn, βn) = new); break)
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

# The direction at a point: its kind, the tolerance of the next search when the kind is :repeat,
# and the direction with its β when it is not v(x). J, v, dprev and b are JF(xₖ), v(xₖ), dₖ₋₁ and
# the β of the rule (`nothing` when it is not valid).
function direction_test(q, J, v::Vector{T}, dprev, b, fxv, fxd) where {T}
    b === nothing && return :invalid, zero(T), nothing
    d = v + b * dprev
    slopes = J * d
    all(isfinite, slopes) || return :nonfinite, zero(T), nothing
    maximum(slopes) <= (q.ρ * q.c) * fxv && return iszero(b) ? :zero : :conjugate, zero(T), (d, b)
    if b < 0
        b = replaced_beta(q.c, fxv, fdir(J, -dprev))
        b === nothing && return :refused_beta, zero(T), nothing
        d = v + b * dprev
        return descent(J * d) ? (:corrected, zero(T), (d, b)) : (:refused_direction, zero(T), nothing)
    end
    ε = next_tolerance(q.c, fxv, b, fxd)
    return ε >= eps(T) / 2 ? :repeat : :cut, ε, nothing
end

# Scalar reference (m = 1), with gₖ the gradient, v = -g, d = -g + β·dₖ₋₁, y = gₖ - gₖ₋₁ and
#   β = (yᵀgₖ - μ·‖y‖²·gₖᵀdₖ₋₁/(dₖ₋₁ᵀy))/(dₖ₋₁ᵀy),
# truncated at -1/(‖dₖ₋₁‖·min{η̄, ‖gₖ₋₁‖}) or at zero. With μ = 2 it is the β of Hager and Zhang.
# The products with y are expanded in products of gₖ and gₖ₋₁, and `ok_y` records that the form
# with y agrees to the rounding of the terms: the rounding of gₖ₋₁ᵀgₖ is relative to
# |gₖ₋₁|ᵀ|gₖ|, not to |gₖ₋₁ᵀgₖ|, which is much smaller after a nearly exact search, and the errors
# of the two forms add to less than (n + 12)eps times `size_b`. The test is gₖᵀdₖ ≤ -ρc‖gₖ‖²,
# a negative β that fails it is replaced by (1 - c)‖gₖ‖²/(gₖᵀdₖ₋₁), and the tolerance of the next
# search is min{0.75(1 - c)‖gₖ‖²/β, gₖᵀdₖ₋₁/2}. It has no descent safeguard. Inner products are taken as a
# row times a vector, the order of summation of a 1 × n Jacobian times a vector.
rowdot(a, b) = only(reshape(a, 1, :) * b)
function scalar_reference(f, g, x0::AbstractVector{T}, p; search=SEARCH, first_step=:inverse_norm,
                          opt_tol=5sqrt(eps(T)), max_iter=1000) where {T}
    q = constants(T, p)
    μ, c, ρ = q.μ, q.c, q.ρ
    x, F, gx = copy(x0), [f(x0)], g(x0)
    nf, nJ = 1, 1
    trials = [copy(x0)]
    trial!(Fy, Dy, y, d) = (nf += 1; nJ += 1; push!(trials, copy(y)); Fy[1] = f(y); Dy[1] = rowdot(g(y), d); nothing)
    ls = configure_linesearch(search, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = trial!)
    xs, Fs, alphas, betas, thetas, fxvs = [copy(x)], [copy(F)], T[], T[], T[], T[]
    kinds, scaled, warned, rounds = Symbol[], Bool[], Bool[], NamedTuple[]
    nres, nrep = 0, 0
    ok_y = true
    measures, progress = [dot(gx, gx) / 2], [T(NaN)]
    d, β, kind = -gx, T(NaN), :first
    θprev, αprev = zero(T), zero(T)
    finish(status; repeated=false) =
        (; status, x, iter=length(alphas), nf, nJ, nres, nrep, nscaled=0, q, σ=T(search.c_2), pending=kind,
         failed_repeated=repeated, xs, Fs, trials, measures, progress, alphas, betas, thetas, fxvs, kinds, scaled,
         warned, rounds, ok_y)
    all(isfinite, gx) || return finish(:subproblem_failure)
    while true
        (dot(gx, gx) / 2 < opt_tol || iszero(gx)) && return finish(:optimality_tolerance)
        k = length(alphas)
        k >= max_iter && return finish(:max_iter)
        pp = rowdot(gx, gx)
        θ = rowdot(gx, d)
        (isfinite(θ) && θ < 0) || return finish(:numerical_failure)
        push!(kinds, kind); push!(scaled, false)
        k > 0 && kind in RESTARTS && (nres += 1)
        α0 = k == 0 ? first_trial(T, first_step, norm(d), search) : next_trial(T, αprev, θprev, θ, search)
        bound = q.beta === :HZ ? -1 / (norm(d) * min(q.η, norm(gx))) : zero(T)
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
            gd, gg, gp = rowdot(gn, d), rowdot(gn, gn), rowdot(gx, gn)
            dy = gd - θ                                       # dₖ₋₁ᵀy
            yg, yy = gg - gp, (gg - gp) + (pp - gp)           # yᵀgₖ and ‖y‖²
            b = (yg - μ * gd * yy / dy) / dy
            dn, βn, kindn, εn, bn = -gn, T(NaN), :repeat, zero(T), T(NaN)
            if warn
                kindn = :warning
            elseif dot(gn, gn) / 2 < opt_tol || iszero(gn)
                kindn = :stop
            elseif !(dy > 0 && gg > 0 && isfinite(b))
                kindn = :invalid
            else
                y = gn - gx
                by = (dot(y, gn) - μ * dot(y, y) * gd / dy) / dy
                ag = dot(abs.(gx), abs.(gn))
                size_b = (gg + ag + μ * abs(gd) * (gg + pp + 2ag) / dy) / dy
                ok_y &= !isfinite(size_b) || !isfinite(by) || abs(b - by) <= 64eps(T) * size_b + floatmin(T)
                bn = max(b, bound)
                candidate = -gn + bn * d
                θn = rowdot(gn, candidate)
                if !isfinite(θn)
                    kindn = :nonfinite
                elseif θn <= (ρ * c) * (-gg)
                    dn, βn, kindn = candidate, bn, iszero(bn) ? :zero : :conjugate
                elseif bn < 0
                    β2 = (1 - c) * (-gg) / (-gd)
                    candidate = -gn + β2 * d
                    if !(gd < 0 && isfinite(β2))
                        kindn = :refused_beta
                    elseif !descent([rowdot(gn, candidate)])
                        kindn = :refused_direction
                    else
                        dn, βn, kindn = candidate, β2, :corrected
                    end
                else
                    εn = min(T(0.75) * (1 - c) * gg / bn, gd / 2)
                    εn >= eps(T) / 2 || (kindn = :cut)
                end
            end
            push!(rounds, (; iter=k + 1, ε=ε === nothing ? T(Inf) : ε, α, fxd=gd, θ, warn, kind=kindn, β=bn, bound,
                           new=kindn === :corrected ? βn : T(NaN),
                           slack=kindn === :corrected ? rounding(reshape(gn, 1, :), -gn, bn, d) / -gd : zero(T)))
            kindn === :repeat || break
            nrep += 1
            α0, ε = α, εn
        end
        push!(alphas, α); push!(betas, β); push!(thetas, θ); push!(fxvs, -pp); push!(warned, warn)
        push!(measures, dot(gn, gn) / 2); push!(progress, norm(xn - x, Inf) / max(1, norm(x, Inf)))
        θprev, αprev = θ, α
        x, F, gx = xn, Fn, gn
        d, β, kind = dn, βn, kindn
        push!(xs, copy(x)); push!(Fs, copy(F))
    end
end

# The solver, with the calls of the user functions counted, the points at which F is evaluated
# and the trace of iterates.
function solve(f, Jf, x0, p; search=SEARCH, first_step=:inverse_norm, opt_tol=nothing, max_iter=1000)
    nJ = Ref(0)
    trials = Vector{typeof(x0)}()
    opts = ConjugateGradient_options(; verbose=0, store_level=:medium, max_iter, opt_tol, first_step, p.beta,
                                     hz_mu=p.μ, hz_eta=p.η, sufficient_descent=p.c, sufficient_descent_factor=p.ρ)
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
    used = ref.kinds[2:end]
    push!(LEDGER, (; group, T, m, ref.q..., ref.status, ref.iter, identical, repeated=ref.nrep, restarts=ref.nres,
                   used=(; (kind => count(==(kind), used) for kind in (:conjugate, :zero, :corrected, RESTARTS...))...),
                   negative=count(k -> ref.kinds[k] === :conjugate && ref.betas[k] < 0, eachindex(ref.betas)),
                   bounded=count(s -> s.β < 0 && s.β == s.bound, ref.rounds),
                   corrected_repeated=count(s -> s.kind === :corrected && isfinite(s.ε), ref.rounds),
                   scaled=ref.nscaled, ref.pending, ref.failed_repeated,
                   repeated_last=count(s -> s.iter == ref.iter && isfinite(s.ε), ref.rounds),
                   repeated_warned=count(s -> isfinite(s.ε) && s.warn, ref.rounds)))
    return nothing
end

# Properties of a reference run.
#  - Every direction accepted by the test satisfies f(xₖ, dₖ) ≤ ρc·f(xₖ, v(xₖ)), with no
#    tolerance, the restarts trivially. The direction of the scaled objectives is left out.
#  - The β of a conjugate iteration is not below its bound, and with :HZplus no β is negative,
#    replaced or refused. A β that replaces another is not positive nor below the one that it
#    replaces, up to rounding.
#  - The restarts counted are the iterations after the first whose direction is a restart: a
#    replaced β is not one of them.
#  - A repeated search follows a round with β > 0. When it ends without a warning, it returns a
#    step with σ·f(xₖ₋₁, dₖ₋₁) ≤ f(x, dₖ₋₁) ≤ ε, and the tolerance of the next round is at most
#    ε/2.
#  - With c = 1 no search is repeated.
function check_reference(ref)
    q = ref.q
    T = typeof(q.c)
    @test all(k -> ref.scaled[k] || ref.kinds[k] === :corrected || ref.thetas[k] <= (q.ρ * q.c) * ref.fxvs[k],
              eachindex(ref.thetas))
    @test all(k -> ref.kinds[k] in (:conjugate, :zero, :corrected) ? isfinite(ref.betas[k]) : isnan(ref.betas[k]),
              eachindex(ref.betas))
    @test all(s -> isnan(s.β) || s.β >= s.bound, ref.rounds)
    @test all(s -> isnan(s.new) || s.β - s.slack <= s.new <= 0, ref.rounds)
    q.beta === :HZplus && @test !any(s -> s.β < 0 || s.kind in (:corrected, :refused_beta, :refused_direction), ref.rounds)
    @test ref.nres == count(in(RESTARTS), ref.kinds[2:end])
    @test ref.nrep == count(s -> isfinite(s.ε), ref.rounds) + ref.failed_repeated
    ok_bounds = ok_halved = true
    for (j, s) in enumerate(ref.rounds)
        isfinite(s.ε) || continue
        s.warn || (ok_bounds &= ref.σ * s.θ <= s.fxd <= s.ε)
        previous = ref.rounds[j-1]
        ok_halved &= previous.iter == s.iter && previous.β > 0 && s.ε <= previous.fxd / 2 &&
                     (isinf(previous.ε) || s.ε <= previous.ε / 2)
    end
    @test ok_bounds
    @test ok_halved
    isone(q.c) && @test ref.nrep == 0
end

# Cases of the comparisons: the defaults; other values of μ, among them the μ = 2 of Hager and
# Zhang and one near the limit 1/4; other bounds η̄; the factor ρ = 0.99 of the test; smaller and
# larger constants c; and c = 1, where the β that replaces a negative one is zero and a direction
# that fails the test with β > 0 always restarts.
const CASES = (hz(), hz(ρ=0.99), hz(μ=2), hz(μ=0.3), hz(η=10), hz(η=1e-4), hz(c=0.1), hz(c=0.9),
               hz(μ=2, η=1, c=0.9, ρ=0.99), hz(c=1), hz(μ=0.5, c=1, ρ=0.99),
               hzplus(), hzplus(ρ=0.99), hzplus(μ=2), hzplus(μ=0.3), hzplus(c=0.1),
               hzplus(μ=0.5, c=0.9, ρ=0.99), hzplus(c=1))
# The cases of the larger comparisons.
const SHORT_CASES = (hz(), hz(μ=2, η=1, c=0.9, ρ=0.99), hz(c=1), hzplus(), hzplus(c=0.9))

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

# With one objective and c ≤ 1 - 1/(4μ), every direction passes the test in exact arithmetic,
# and the method is the one of Hager and Zhang with the standard Wolfe conditions: no search is
# repeated and no β is replaced.
@testset "ConjugateGradient $(p.beta) with m = 1 against the scalar recurrence ($name)" for (name, f, g, x0) in SCALAR_PROBLEMS,
                                                                                            p in CASES
    for T in (Float64, Float32)
        fT, gT, F, J = scalar_typed(T, f, g)
        r, seen = solve(F, J, T.(x0), p)
        @test eltype(r.x) === T
        scalar = scalar_reference(fT, gT, T.(x0), p)
        compare(r, seen, scalar; group=:scalar, T, m=1)
        check_reference(scalar)
        @test scalar.ok_y
        ref = reference(F, J, T.(x0), p)
        compare(r, seen, ref; group=:fixed, T, m=1)
        check_reference(ref)
        if scalar.q.c < 1 - 1 / (4scalar.q.μ)
            @test r.n_repeated_searches == 0
            @test !any(s -> s.kind in (:corrected, :refused_beta, :refused_direction, :cut), scalar.rounds)
        end
    end
end

@testset "ConjugateGradient :HZ, :HZplus against the multiobjective reference ($name)" for (name, f, Jf, x0) in VECTOR_PROBLEMS
    for T in (Float64, Float32), p in CASES
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(fT, JT, xT, p)
        @test eltype(r.x) === T
        ref = reference(fT, JT, xT, p)
        compare(r, seen, ref; group=:fixed, T, m=length(r.Fval))
        check_reference(ref)
    end
end

# The search given in the call is the one used: another c_2, the upper bound ε in the inner
# criterion of the search (`inner_upper = :outer`), and the first trial step of the first
# iteration that follows `first_step`.
@testset "ConjugateGradient :HZ, :HZplus with another search and another first step ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), p in (hz(), hz(μ=0.5, c=0.9), hzplus()),
            (search, first_step) in ((SEARCH_03, :inverse_norm), (SEARCH_OUTER, :inverse_norm), (SEARCH, :at_least_one),
                                     (SEARCH_03, :at_least_one))
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(fT, JT, xT, p; search, first_step, max_iter=400)
        ref = reference(fT, JT, xT, p; search, first_step, max_iter=400)
        compare(r, seen, ref; group=first_step === :at_least_one ? :first_step : :search, T, m=length(r.Fval))
        check_reference(ref)
    end
end

# Two runs of the solver with the same iterates, bit by bit, and the same counts.
same_run(a, b) = a.status === b.status && a.iter == b.iter && same_bits(a.x_trace, b.x_trace) &&
                 (a.n_f_evals, a.n_Jf_evals, a.n_restarts, a.n_repeated_searches) ==
                 (b.n_f_evals, b.n_Jf_evals, b.n_restarts, b.n_repeated_searches)

@testset "ConjugateGradient :HZ, :HZplus: the defaults written out ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32)
        fT, JT, xT = typed(T, f, Jf, x0)
        go(p; kw...) = solve(fT, JT, xT, p; max_iter=300, kw...)[1]
        @test same_run(go(hz()), go(hz(μ=1, η=0.01, c=0.4, ρ=1)))
        @test same_run(go(hzplus()), go(hzplus(μ=1, c=0.4, ρ=1)))
        # The default search of these rules has the constants of SEARCH.
        @test same_run(go(hz()), go(hz(); search=nothing))
        @test same_run(go(hzplus()), go(hzplus(); search=nothing))
    end
end

# Example 1 of Gonçalves and Prudente (2020): F₁ = (x₁² + x₂²)/2, F₂ = ((x₁ - 1)² - (x₂ + 1)²)/2,
# x⁰ = (1, 1) and η̄ = 0.1. The exact step is α₀ = 1, then β^HZ = -46/785 for every μ and
# f(x¹, v(x¹) + β^HZ·d⁰) = 52/19625 > 0: the direct extension of the method is not a descent
# method. The values are computed here in rational arithmetic, with v from the closed form of
# the point of least norm of a segment. In the run, the bound `maxstep = 1` of the search gives
# α₀ = 1; :HZ replaces β and keeps x¹, and :HZplus truncates it.
example(x) = [(x[1]^2 + x[2]^2) / 2, ((x[1] - 1)^2 - (x[2] + 1)^2) / 2]
example_J(x) = [x[1] x[2]; x[1]-1 -(x[2]+1)]
function segment_steepest(J)
    a, b = J[1, :], J[2, :]
    t = clamp(dot(a, a - b) // dot(a - b, a - b), 0, 1)
    return -(a + t * (b - a))
end
@testset "ConjugateGradient :HZ, :HZplus: Example 1 of Gonçalves and Prudente" begin
    x0 = Rational{BigInt}[1, 1]
    J0 = example_J(x0)
    v0 = segment_steepest(J0)
    x1 = x0 + v0
    J1 = example_J(x1)
    v1 = segment_steepest(J1)
    values = (fdir(J1, v1), fdir(J0, v1), fdir(J1, v0), fdir(J0, v0), fdir(J1, v0), fdir(J0, v0))
    @test iszero(fdir(J1, v0))
    for μ in (1 // 1, 2 // 1, 3 // 10)
        @test hager_zhang(μ, values...) == -46 // 785
    end
    β = big(-46) // 785
    @test fdir(J1, v1 + β * v0) == 52 // 19625
    for T in (Float64, Float32), p in (hz(η=0.1), hz(μ=2, η=0.1), hz(η=0.1, c=0.9, ρ=0.99), hz(η=0.1, c=1), hzplus())
        f, Jf, xT = typed(T, example, example_J, [1.0, 1.0])
        search = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1.0)
        r, seen = solve(f, Jf, xT, p; search, opt_tol=1e-6, max_iter=2)
        ref = reference(f, Jf, xT, p; search, opt_tol=1e-6, max_iter=2)
        compare(r, seen, ref; group=:example, T, m=2)
        check_reference(ref)
        @test r.x_trace[2] ≈ T.(x1)
        # The second step is parallel to v(x¹) + β₀d⁰ with the exact β₀: the replaced one, or zero.
        c = rationalize(BigInt, p.c === nothing ? 0.4 : Float64(p.c))
        β0 = p.beta === :HZplus ? big(0) // 1 : (1 - c) * fdir(J1, v1) / fdir(J1, -v0)
        d1 = v1 + β0 * v0
        @test fdir(J1, d1) <= c * fdir(J1, v1)
        @test ref.kinds[2] === (p.beta === :HZplus ? :zero : :corrected)
        p.beta === :HZplus || @test ref.rounds[1].β ≈ T(β)
        s = r.x_trace[3] - r.x_trace[2]
        @test s / norm(s) ≈ T.(d1) / norm(T.(d1)) rtol=100eps(T)
        @test r.n_restarts == 0 && r.n_repeated_searches == 0
    end
end

# Descent safeguard. Problem AP4 of Ansary and Panda (2014) at a point where f₃ ≈ 8.2e33 and
# ‖v(x)‖ ≈ 780: v(x⁰) fails the descent test by rounding, and the first direction is that of
# the scaled objectives. Then f(x⁰, v(x⁰)) ≥ 0, the β at x¹ is not valid, and the second
# direction is a restart. Whether v(x⁰) fails at a given point depends on the last bits of JF(x⁰),
# so each case starts a few units of rounding away from the others, and the safeguard is asked of
# the set of cases.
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

@testset "ConjugateGradient :HZ, :HZplus with the descent safeguard (AP4)" begin
    f, Jf, x0 = typed(Float64, ap4, ap4_J, AP4_X0)
    scaled = 0
    for (i, p) in enumerate(CASES)
        x = x0 .* (1 .+ (i - 1) * eps() .* [1, -1, 2])
        r, seen = solve(f, Jf, x, p; max_iter=300)
        ref = reference(f, Jf, x, p; max_iter=300)
        compare(r, seen, ref; group=:safeguard, T=Float64, m=3)
        check_reference(ref)
        scaled += ref.scaled[1]
    end
    @test scaled > 0
end

# Restarts by overflow. At x⁰ = 0 the gradient of every objective is (-a, 0) with a small, and
# the first trial step, 1/a, leads to x¹ = (1, 0).
#  - :quotient. The gradients at x¹ have norm 3S, and β^HZ ≈ 3(1 - μ)S/a is not finite when
#    μ ≠ 1: β is not valid.
#  - :slopes (m = 2). The gradients at x¹ are (3S, b) and (-2MS, b), so β^HZ ≈ (1 - μ)b²/(3Sa) is
#    finite and its product with the slope -2MSa of the second objective is not.
# The second direction is a restart, in the first case with μ ≠ 1 and in the second with μ < 1
# (with μ > 1 the negative β^HZ is truncated). The stopping tolerance is the
# smallest positive number of the type, so that the run does not stop at x⁰.
function flat_start(::Type{T}, m) where {T}
    S, a = T === Float64 ? (1e150, 1e-160) : (1f18, 1f-22)
    f1(x) = S * cos(4x[1]) - a * x[1] + S * x[2]^2 / 2
    g1(x) = [-4S * sin(4x[1]) - a, S * x[2]]
    m == 1 && return Erased{Vector{T}}(x -> [f1(x)]), Erased{Matrix{T}}(x -> reshape(g1(x), 1, :))
    f2(x) = S * cos(4x[1]) - a * x[1] + S * x[2]^2
    g2(x) = [-4S * sin(4x[1]) - a, 2S * x[2]]
    return Erased{Vector{T}}(x -> [f1(x), f2(x)]), Erased{Matrix{T}}(x -> vcat(g1(x)', g2(x)'))
end
function steep_descent_start(::Type{T}) where {T}
    S, a, M, b = T === Float64 ? (1e10, 1e-10, 1e10, 1e150) : (1f5, 1f-5, 1f10, 3f18)
    f1(x) = S * cos(4x[1]) - a * x[1] + b * x[1]^2 * x[2]
    f2(x) = -M * S * x[1]^2 - a * x[1] + b * x[1]^2 * x[2]
    J(x) = [-4S*sin(4x[1])-a+2b*x[1]*x[2] b*x[1]^2; -2M*S*x[1]-a+2b*x[1]*x[2] b*x[1]^2]
    return Erased{Vector{T}}(x -> [f1(x), f2(x)]), Erased{Matrix{T}}(J)
end
big_maxstep(::Type{T}) where {T} =
    Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=T === Float64 ? 1e200 : 1e30)

@testset "ConjugateGradient :HZ, :HZplus: restarts by overflow ($T, $variant)" for T in (Float64, Float32),
                                                                                    variant in (:quotient1, :quotient2, :slopes)
    f, Jf = variant === :slopes ? steep_descent_start(T) : flat_start(T, variant === :quotient1 ? 1 : 2)
    m = variant === :quotient1 ? 1 : 2
    search, opt_tol, x0 = big_maxstep(T), nextfloat(zero(T)), zeros(T, 2)
    for p in CASES
        r, seen = solve(f, Jf, x0, p; search, opt_tol, max_iter=3)
        ref = reference(f, Jf, x0, p; search, opt_tol, max_iter=3)
        compare(r, seen, ref; group=:overflow, T, m)
        check_reference(ref)
        variant !== :slopes && ref.q.μ != 1 && @test ref.rounds[1].kind === :invalid
        variant === :slopes && ref.q.μ < 1 && @test ref.rounds[1].kind === :nonfinite
        if m == 1
            scalar = scalar_reference(Erased{T}(x -> f(x)[1]), Erased{Vector{T}}(x -> vec(Jf(x))), x0, p;
                                      search, opt_tol, max_iter=3)
            compare(r, seen, scalar; group=:scalar, T, m)
        end
    end
end

# A first direction with 1/‖d₀‖ below the `minstep` of the search: the first trial step is
# `minstep`.
@testset "ConjugateGradient :HZ, :HZplus with a first trial step below minstep ($T)" for T in (Float64, Float32)
    f, Jf, x0 = typed(T, x -> [1e16 * x[1]^2 / 2 + x[2]^2 / 2], x -> [1e16 * x[1] x[2]], [1.0, 1.0])
    @test inv(norm(steepest(Jf(x0)))) < T(SEARCH.minstep)
    for p in SHORT_CASES
        r, seen = solve(f, Jf, x0, p; max_iter=50)
        ref = reference(f, Jf, x0, p; max_iter=50)
        compare(r, seen, ref; group=:minstep, T, m=1)
        check_reference(ref)
    end
end

# A stopping tolerance far below the default. Near a critical point f(x, v(x)) = -‖v(x)‖² is
# below eps(T), so the tolerance of a direction that fails the test is below eps(T)/2 also with
# c < 1: the search is not repeated and the direction restarts.
small_tolerance(::Type{Float64}) = 1e-28
small_tolerance(::Type{Float32}) = 1f-12
@testset "ConjugateGradient :HZ, :HZplus with a small stopping tolerance ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), p in (hz(), hz(c=0.9), hz(μ=0.3, c=0.9), hzplus(c=0.9), hzplus(μ=0.3, c=0.9, ρ=0.99))
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(fT, JT, xT, p; opt_tol=small_tolerance(T), max_iter=600)
        ref = reference(fT, JT, xT, p; opt_tol=small_tolerance(T), max_iter=600)
        compare(r, seen, ref; group=:small_tolerance, T, m=length(ref.Fs[1]))
        check_reference(ref)
    end
end

# Properties on a seeded net of problems, besides the comparison with the reference. The
# direction of each iteration is rebuilt from the iterates of the solver: dₖ is v(xₖ), or
# v(xₖ) + βdₖ₋₁ with the β of the article or with the one that replaces it, according to the kind
# of the direction in the reference, whose iterates are those of the solver. The step does not
# tell them apart when βdₖ₋₁ is small: their angle can be below the rounding of xₖ₊₁ - xₖ while
# only one of them passes the test. Then dₖ is parallel to xₖ₊₁ - xₖ, f(xₖ, dₖ) < 0, no objective
# increases in a step of a search that ends without a warning, and the sufficient descent test
# holds with the constant ρc. After a replacement f(xₖ, dₖ) can be equal to c·f(xₖ, v(xₖ)) in
# exact arithmetic, and the test holds up to the bound `rounding`. The limits of the rebuilt
# direction are those of the net of :FR: a step of the size of the rounding of xₖ has no direction
# to compare, the decrease of the objectives is tested with ≤, and the steps of the searches that
# end with a warning are left out of it.
tol_of(::Type{Float64}) = 1e-8
tol_of(::Type{Float32}) = 1f-3
function random_problem(rng, n, m, convex)
    As = [(Q = randn(rng, n, n); Q' * Q / n + I / 10) for _ in 1:m]
    as = [randn(rng, n) for _ in 1:m]
    ps = [randn(rng, n) for _ in 1:m]
    c = convex ? 0.0 : 1.0
    f(x) = [dot(x - as[i], As[i] * (x - as[i])) / 2 + c * sum(cos.(x .+ ps[i])) for i in 1:m]
    Jf(x) = reduce(vcat, [(As[i] * (x - as[i]) - c * sin.(x .+ ps[i]))' for i in 1:m])
    return f, Jf
end

function check_properties(f, Jf, r, p, ref, ::Type{T}) where {T}
    q = constants(T, p)
    tol = tol_of(T)
    xs = r.x_trace
    ok_dir = ok_step = ok_descent = ok_sufficient = ok_decrease = true
    dprev, vprev, Jprev = nothing, nothing, nothing
    # The limit and the NaN are only met by a run that differs from the reference
    for k in 1:min(length(xs) - 1, ref.iter)
        x, s = xs[k], xs[k+1] - xs[k]
        J = Jf(x)
        v = steepest(J)
        fxv = fdir(J, v)
        kind = ref.kinds[k]
        d, slack = v, zero(T)
        if kind in (:conjugate, :zero, :corrected)
            β = article_beta(q, fxv, fdir(Jprev, v), fdir(J, dprev), fdir(Jprev, dprev), fdir(J, vprev), fdir(Jprev, vprev),
                             norm(dprev), norm(vprev))
            if kind === :corrected
                ok_dir &= β !== nothing && β < 0
                β = replaced_beta(q.c, fxv, fdir(J, -dprev))
            end
            β = something(β, T(NaN))
            d = v + β * dprev
            kind === :corrected && (slack = rounding(J, v, β, dprev))
        end
        if norm(s) >= eps(T) * norm(x) / sqrt(tol)
            ok_dir &= dot(s, d) / (norm(s) * norm(d)) > 1 - tol
            ok_step &= dot(s, d) > 0
        end
        θ = fdir(J, d)
        ok_descent &= θ < 0
        ok_sufficient &= θ <= q.ρ * q.c * fxv + slack
        ok_decrease &= ref.warned[k] || all(f(xs[k+1]) .<= f(x))
        dprev, vprev, Jprev = d, v, J
    end
    @test ok_dir
    @test ok_step
    @test ok_descent
    @test ok_sufficient
    @test ok_decrease
    if converged(r)
        v = steepest(Jf(r.x))
        @test r.abs_theta < 5sqrt(eps(T)) && (dot(v, v) / 2 < 5sqrt(eps(T)) || iszero(v))
    end
end

const STATUSES = (:optimality_tolerance, :max_iter, :max_time, :callback, :evaluation_failure,
                  :subproblem_failure, :line_search_failure, :numerical_failure)

@testset "ConjugateGradient :HZ, :HZplus: properties on a seeded net (m = $m)" for m in (1, 2, 3, 7)
    rng = MersenneTwister(20261228 + m)
    n = 5
    max_iter = m == 7 ? 200 : 600
    for convex in (true, false), _ in 1:2
        f, Jf = random_problem(rng, n, m, convex)
        x0 = 3randn(rng, n)
        for p in CASES, T in (Float64, Float32)
            fT, JT, xT = typed(T, f, Jf, x0)
            r, seen = solve(fT, JT, xT, p; max_iter)
            @test eltype(r.x) === T && r.status in STATUSES
            ref = reference(fT, JT, xT, p; max_iter)
            compare(r, seen, ref; group=:net, T, m)
            check_reference(ref)
            check_properties(fT, JT, r, p, ref, T)
            if m == 1
                scalar = scalar_reference(Erased{T}(x -> fT(x)[1]), Erased{Vector{T}}(x -> vec(JT(x))), xT, p; max_iter)
                compare(r, seen, scalar; group=:scalar, T, m)
                @test scalar.ok_y
            end
        end
    end
end

# The replacement of a negative β refused by rounding. In exact arithmetic it never is: a
# direction that fails the test with β < 0 has f(xₖ, -dₖ₋₁) > 0, and the new direction satisfies
# the test. Two families of runs meet the refusal, both on the problems of `random_problem`.
#  - c = 1e-17. The new slope of an objective that attains both f(xₖ, v(xₖ)) and f(xₖ, -dₖ₋₁) is
#    c·f(xₖ, v(xₖ)), zero up to rounding, and it is often not negative: the new direction is not
#    a descent direction.
#  - c = 1, η̄ = 1e30 and objectives multiplied by a large constant. The bound of β is then so
#    close to zero that βdₖ₋₁ is of the size of the rounding of v(xₖ): a direction can fail the
#    test when f(xₖ, -dₖ₋₁) ≤ 0.
function refusal_runs(::Type{T}, m, S, p) where {T}
    rng = MersenneTwister(20261228 + 10m)
    return [(q = random_problem(rng, 5, m, isodd(i)); (q[1], q[2], 3randn(rng, 5), T(S), p)) for i in 1:12]
end
large_scales(::Type{Float64}) = (1e7, 1e9, 1e11)
large_scales(::Type{Float32}) = (1e4, 1e6)
@testset "ConjugateGradient :HZ: replacement of β refused ($T)" for T in (Float64, Float32)
    refused = Dict(:refused_beta => 0, :refused_direction => 0)
    for μ in (1, 2), (m, S, p) in ((2, 1, hz(; μ, c=1e-17)), (3, 1, hz(; μ, c=1e-17)),
                                   ((2, S, hz(; μ, η=1e30, c=1)) for S in large_scales(T))...)
        for (f, Jf, x0, S, p) in refusal_runs(T, m, S, p)
            fT, JT, xT = typed(T, x -> S * f(x), x -> S * Jf(x), x0)
            r, seen = solve(fT, JT, xT, p; max_iter=200)
            ref = reference(fT, JT, xT, p; max_iter=200)
            compare(r, seen, ref; group=:refused, T, m)
            check_reference(ref)
            for kind in keys(refused)
                refused[kind] += count(==(kind), ref.kinds)
            end
        end
    end
    @test refused[:refused_beta] > 0
    @test refused[:refused_direction] > 0
end

# Runs stopped by `max_iter`. The direction is also tested at the last point: the searches
# repeated there count, and a restart decided there does not, since no iteration uses it.
@testset "ConjugateGradient :HZ, :HZplus stopped by max_iter ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), p in SHORT_CASES, max_iter in 1:6
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(fT, JT, xT, p; max_iter)
        ref = reference(fT, JT, xT, p; max_iter)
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

@testset "ConjugateGradient :HZ, :HZplus with evaluations that fail ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), p in (hz(), hz(μ=0.5, c=0.9), hzplus(c=0.9)), N in 2:20
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(failing(fT, N, T), JT, xT, p)
        ref = reference(failing(fT, N, T), JT, xT, p)
        compare(r, seen, ref; group=:failing, T, m=length(ref.Fs[1]))
        check_reference(ref)
    end
end

# Searches with small limits of iterations, which often end with a warning: the step is
# accepted and the next direction is a restart, also when the search is a repeated one.
@testset "ConjugateGradient :HZ, :HZplus with searches that end with a warning ($name)" for (name, f, Jf, x0) in ALL_PROBLEMS
    for T in (Float64, Float32), p in SHORT_CASES, (outer, inner) in ((2, 1), (3, 2), (5, 3))
        search = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10,
                       max_iters=outer, max_inner_iters=inner)
        fT, JT, xT = typed(T, f, Jf, x0)
        r, seen = solve(fT, JT, xT, p; search, max_iter=200)
        ref = reference(fT, JT, xT, p; search, max_iter=200)
        compare(r, seen, ref; group=:warnings, T, m=length(ref.Fs[1]))
        check_reference(ref)
    end
end

# The β of the solver against the β of the article on a grid of values, the restart cases
# included (zero, subnormal, infinite and NaN arguments). This is the only test of the file
# that calls internal functions of the rules of the solver, and it was written after the
# comparisons above.
function beta_grid(::Type{T}) where {T}
    values = T[-floatmax(T), -1e3, -0.75, -nextfloat(zero(T)), 0, 1e-3, 2, Inf, NaN]
    norms = T[1e-3, 1, 1e3, floatmax(T)]
    ok = true
    counts = Dict(:invalid => 0, :negative => 0, :bounded => 0, :zero => 0, :positive => 0)
    for p in (hz(), hz(μ=0.3, η=10), hz(μ=2), hzplus(), hzplus(μ=0.3))
        q = constants(T, p)
        rule = p.beta === :HZ ? MOSolvers._HZRule{T}(q.μ, q.η, q.c, q.ρ) : MOSolvers._HZplusRule{T}(q.μ, q.c, q.ρ)
        for fxv in values, fpv in values, fxvp in values, fpvp in values, fxd in values, fpd in values
            nd, nvp = p.beta === :HZ ? (norms[mod1(counts[:negative], 4)], norms[mod1(counts[:positive], 4)]) : (one(T), one(T))
            expected = article_beta(q, fxv, fpv, fxd, fpd, fxvp, fpvp, nd, nvp)
            extra = p.beta === :HZ ? (nd, nvp) : ()
            β, valid = MOSolvers._conjugate_beta(rule, fxv, fpv, fxvp, fpvp, fxd, fpd, extra...)
            ok &= expected === nothing ? (!valid && iszero(β)) : (valid && β === expected)
            kind = expected === nothing ? :invalid : expected > 0 ? :positive : iszero(expected) ? :zero :
                   expected == lower_bound(q, nd, nvp) ? :bounded : :negative
            counts[kind] += 1
        end
    end
    return ok, counts
end
@testset "ConjugateGradient :HZ, :HZplus: β on a grid of values ($T)" for T in (Float64, Float32)
    ok, counts = beta_grid(T)
    @test ok
    @test all(>(0), values(counts))
end

# Ranges of the parameters: μ > 1/4 and η̄ > 0, finite, also after the conversion to the type of
# x⁰, and c and ρ in (0, 1]; the rules have no factor and no parameter τ, only :HZ has η̄, their
# search has the condition with the upper tolerance, and no other rule takes μ or η̄.
@testset "ConjugateGradient :HZ, :HZplus: accepted and rejected parameters" begin
    f, Jf, x0 = typed(Float64, two, two_J, [2.0, -1.5, 0.7, -2.5])
    f32, J32, x32 = typed(Float32, two, two_J, [2.0, -1.5, 0.7, -2.5])
    attempt(beta; search=nothing, kw...) =
        ConjugateGradient(f, Jf, x0, ConjugateGradient_options(; verbose=0, max_iter=3, beta, kw...); linesearch=search)
    attempt32(beta; kw...) = ConjugateGradient(f32, J32, x32, ConjugateGradient_options(; verbose=0, max_iter=3, beta, kw...))
    for beta in (:HZ, :HZplus)
        for bad in (0.25, 0, -1, Inf, NaN)
            @test_throws ArgumentError attempt(beta; hz_mu=bad)
        end
        for bad in (0, -0.1, 1.01, Inf, NaN)
            @test_throws ArgumentError attempt(beta; sufficient_descent=bad)
            @test_throws ArgumentError attempt(beta; sufficient_descent_factor=bad)
        end
        @test_throws ArgumentError attempt(beta; beta_factor=0.98)
        @test_throws ArgumentError attempt(beta; tau=1.02)
        for condition in (:strong, :standard)
            @test_throws ArgumentError attempt(beta; search=Wolfe(; condition, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10))
        end
        @test_throws ArgumentError attempt32(beta; hz_mu=0.25 + 1e-12)
        for kw in ((;), (hz_mu=0.25 + 1e-12,), (hz_mu=1 // 2,), (hz_mu=1e3,), (sufficient_descent=1e-3,), (sufficient_descent=1,),
                   (sufficient_descent_factor=1e-3,), (hz_mu=2, sufficient_descent=0.9, sufficient_descent_factor=0.99),
                   (search=SEARCH_03,))
            @test attempt(beta; kw...).status in STATUSES
        end
    end
    for bad in (0, -0.01, Inf, NaN)
        @test_throws ArgumentError attempt(:HZ; hz_eta=bad)
    end
    @test_throws ArgumentError attempt32(:HZ; hz_eta=1e-50)
    @test attempt(:HZ; hz_eta=1e-50).status in STATUSES
    @test_throws ArgumentError attempt(:HZplus; hz_eta=0.01)
    for beta in (:DY, :CD, :mDY, :PRPplus, :HSplus, :FR)
        @test_throws ArgumentError attempt(beta; hz_mu=1)
        @test_throws ArgumentError attempt(beta; hz_eta=0.01)
    end
end

# What the comparisons above cover, by the counts of the reference runs: every run identical to
# its reference; negative β accepted by the test, at the bound and replaced, also at a point of
# a repeated search; searches repeated, also in the last iteration, ended with a warning or
# failed; restarts by the tolerance below eps(T)/2 (also with c < 1), by a β that is not valid,
# by slopes that are not finite, after a warning and by the refused replacement; a restart that
# no iteration used; and the direction of the scaled objectives.
@testset "ConjugateGradient :HZ, :HZplus: coverage of the comparisons" begin
    @test all(q -> q.identical, LEDGER)
    runs = filter(q -> q.group !== :scalar, LEDGER)
    for T in (Float64, Float32)
        mine = filter(q -> q.T === T, runs)
        net = filter(q -> q.group === :net, mine)
        for beta in (:HZ, :HZplus)
            here = filter(q -> q.beta === beta, mine)
            @test count(q -> q.repeated > 0, here) > 0
            @test count(q -> q.used.cut > 0, here) > 0
            @test count(q -> q.used.invalid > 0, here) > 0
            @test count(q -> q.used.nonfinite > 0, here) > 0
            @test count(q -> q.used.warning > 0, here) > 0
            @test count(q -> q.ρ < 1 && q.used.conjugate > 0, here) > 0
        end
        @test count(q -> q.negative > 0, net) > 0
        @test count(q -> q.bounded > 0, net) > 0
        @test count(q -> q.used.corrected > 0, net) > 0
        @test count(q -> q.used.cut > 0, net) > 0
        @test count(q -> q.beta === :HZplus && q.used.zero > 0, net) > 0
        @test count(q -> q.used.cut > 0 && q.c < 1, mine) > 0
        @test count(q -> q.corrected_repeated > 0, mine) > 0
        @test count(q -> q.used.refused_beta > 0, mine) > 0
        @test count(q -> q.used.refused_direction > 0, mine) > 0
        @test count(q -> q.repeated_warned > 0, mine) > 0
        @test count(q -> q.failed_repeated, mine) > 0
        @test count(q -> q.status === :max_iter && q.repeated_last > 0, mine) > 0
        @test count(q -> q.status === :max_iter && q.pending in RESTARTS, mine) > 0
        @test count(q -> q.scaled > 0, mine) > 0
    end
end

end # module
