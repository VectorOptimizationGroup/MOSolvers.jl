using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Random
using Test

# Independent references of ConjugateGradient with the Dai–Yuan β (phase G2 of FEAT-002 in the
# internal memory). They are written from the plan, not from the solver: the strong Wolfe search
# is called directly, the Jacobian is evaluated again at every accepted point (no reuse), and the
# products f(x, u) = maxᵢ(JF(x)u)ᵢ are computed explicitly (no `D_trial`).

const REF_WOLFE = Wolfe(condition=:strong, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10)

ref_eta(::Type{T}, eta) where {T} = eta === nothing ? T(0.99) * (1 - T(REF_WOLFE.c_2)) / (1 + T(REF_WOLFE.c_2)) : T(eta)

steepest(J) = -(J' * MOSolvers.steepest_descent_weights(J)[1])
# Bound of the rounding in f(x, v + βd) ≤ f(x, v) + βf(x, d), β ≥ 0, all products computed.
rounding(J, v, β, d) = (length(d) + 8) * eps(eltype(d)) * maximum(abs.(J) * (abs.(v) + β * abs.(d)))

# First trial step: min(1/‖v₀‖, maxstep) at k = 0, then αₖ₋₁Θₖ₋₁/Θₖ truncated to
# [1e-2, min(1e2, maxstep)], the upper bound prevailing.
function ref_alpha0(::Type{T}, k, nv, alpha_prev, theta_prev, theta) where {T}
    maxstep = T(REF_WOLFE.maxstep)
    k == 0 && return min(inv(nv), maxstep)
    return min(max(alpha_prev * theta_prev / theta, T(1e-2)), min(T(1e2), maxstep))
end

# Multiobjective reference. `jac(x)` is evaluated once per accepted point, `vd!` once per trial.
# Per iteration, `conjugate` tells whether the direction is conjugate or v(xₖ), and `warned` whether
# the search ended with a warning.
function cg_dy_reference(f, Jf, x0::AbstractVector{T}; eta=nothing, opt_tol=5sqrt(eps(T)), max_iter=5000) where {T}
    η = ref_eta(T, eta)
    x, F = copy(x0), f(x0)
    nf, nJ = 1, 1
    J = Jf(x)
    vd!(Fy, Dy, y, d) = (nf += 1; nJ += 1; Fy .= f(y); Dy .= Jf(y) * d; nothing)
    ls = configure_linesearch(REF_WOLFE, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = vd!)
    xs, alphas, conjugate, warned = [copy(x)], T[], Bool[], Bool[]
    out(status) = (; x, iter=length(alphas), nf, nJ, status, nres, xs, alphas, conjugate, warned)
    nres, restart = 0, true
    dprev, theta_prev, alpha_prev = similar(x0), zero(T), zero(T)
    v = steepest(J)
    while true
        all(isfinite, v) || return out(:subproblem_failure)
        (dot(v, v) / 2 < opt_tol || iszero(v)) && return out(:optimality_tolerance)
        length(alphas) >= max_iter && return out(:max_iter)
        k = length(alphas)
        isv = true
        if k == 0
            d = copy(v)
        elseif restart
            d = copy(v); nres += 1
        else
            den = maximum(J * dprev) - theta_prev      # f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁)
            β = η * (-maximum(J * v)) / den
            if !(den > 0) || !isfinite(β) || β < 0
                d = copy(v); nres += 1
            else
                d = v + β * dprev; isv = false
            end
        end
        slopes = J * d
        if !isv && (!all(isfinite, slopes) || maximum(slopes) >= 0)
            d = copy(v); slopes = J * d; nres += 1; isv = true
        end
        theta = maximum(slopes)
        (all(isfinite, slopes) && theta < 0) || return out(:numerical_failure)
        a0 = ref_alpha0(T, k, norm(v), alpha_prev, theta_prev, theta)
        r = perform_linesearch!(ls, x, d, F; slopes, alpha0=a0)
        r.status === :failure && return out(r.reason === :evaluation_failure ? :evaluation_failure : :line_search_failure)
        r.status === :warning && r.x_trial == x && return out(:line_search_failure)
        restart = r.status === :warning
        dprev, theta_prev, alpha_prev = d, theta, r.alpha
        x, F = copy(r.x_trial), copy(r.F_trial)
        push!(xs, copy(x)); push!(alphas, r.alpha); push!(conjugate, !isv); push!(warned, restart)
        J = Jf(x); nJ += 1
        v = steepest(J)
    end
end

# Scalar Dai–Yuan (m = 1): d = -g + βdₖ₋₁, β = η‖gₖ‖²/(gₖᵀdₖ₋₁ - gₖ₋₁ᵀdₖ₋₁), with the same search.
# Inner products are taken as a row times a vector, the order of summation of a 1 × n Jacobian
# times a vector: with `dot`, the last bits differ, and the ill-conditioned quadratic amplifies
# them to a relative difference of about 6e-8 in the last iterate (same iterations and counts).
rowdot(a, b) = only(reshape(a, 1, :) * b)
function dy_scalar_reference(f, g, x0::AbstractVector{T}; eta=1, opt_tol=5sqrt(eps(T)), max_iter=5000) where {T}
    η = T(eta)
    x, F = copy(x0), [f(x0)]
    nf, nJ = 1, 1
    gx = g(x)
    vd!(Fy, Dy, y, d) = (nf += 1; nJ += 1; Fy[1] = f(y); Dy[1] = rowdot(g(y), d); nothing)
    ls = configure_linesearch(REF_WOLFE, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = vd!)
    xs, alphas = [copy(x)], T[]
    out(status) = (; x, iter=length(alphas), nf, nJ, status, nres, xs, alphas)
    nres, restart = 0, true
    dprev, gprev, alpha_prev, theta_prev = similar(x0), similar(x0), zero(T), zero(T)
    while true
        dot(gx, gx) / 2 < opt_tol && return out(:optimality_tolerance)
        length(alphas) >= max_iter && return out(:max_iter)
        k = length(alphas)
        if k == 0 || restart
            d = -gx; k > 0 && (nres += 1)
        else
            den = rowdot(gx, dprev) - rowdot(gprev, dprev)
            β = η * rowdot(gx, gx) / den
            if !(den > 0) || !isfinite(β)
                d = -gx; nres += 1
            else
                d = -gx + β * dprev
                rowdot(gx, d) < 0 || (d = -gx; nres += 1)
            end
        end
        theta = rowdot(gx, d)
        a0 = ref_alpha0(T, k, norm(gx), alpha_prev, theta_prev, theta)
        r = perform_linesearch!(ls, x, d, F; slopes=[theta], alpha0=a0)
        r.status === :failure && return out(:line_search_failure)
        r.status === :warning && r.x_trial == x && return out(:line_search_failure)
        restart = r.status === :warning
        dprev, gprev, theta_prev, alpha_prev = d, gx, theta, r.alpha
        x, F = copy(r.x_trial), copy(r.F_trial)
        push!(xs, copy(x)); push!(alphas, r.alpha)
        gx = g(x); nJ += 1
    end
end

# Counts the calls of the user functions and runs the solver with the trace of iterates.
function counted_cg(f, Jf, x0; kw...)
    nf, nJ = Ref(0), Ref(0)
    r = ConjugateGradient(x -> (nf[] += 1; f(x)), x -> (nJ[] += 1; Jf(x)), x0,
                          ConjugateGradient_options(; verbose=0, store_level=:medium, max_iter=5000, kw...))
    return r, nf[], nJ[]
end

function compare_with_reference(r, nf, nJ, ref; rtol)
    @test r.status === ref.status
    @test r.iter == ref.iter
    @test length(r.x_trace) == ref.iter + 1
    @test all(k -> isapprox(r.x_trace[k], ref.xs[k]; rtol), eachindex(ref.xs))
    @test isapprox(r.x, ref.x; rtol)
    # Steps xₖ₊₁ - xₖ, relative to the size of the iterate.
    @test all(k -> isapprox(r.x_trace[k+1] - r.x_trace[k], ref.xs[k+1] - ref.xs[k];
                            atol=rtol * max(norm(ref.xs[k]), 1)), 1:ref.iter)
    @test (r.n_f_evals, r.n_Jf_evals) == (nf, nJ)
    # The accepted step reuses the Jacobian of its last trial: one evaluation less per iteration.
    @test r.n_f_evals == ref.nf && r.n_Jf_evals == ref.nJ - ref.iter
    @test r.n_restarts == ref.nres
end

# Scalar test functions: Rosenbrock (n = 2), an ill-conditioned convex quadratic (n = 10,
# condition number 1e4) and the Wood function (n = 4).
rosen(x) = 100(x[2] - x[1]^2)^2 + (1 - x[1])^2
rosen_g(x) = [-400x[1] * (x[2] - x[1]^2) - 2(1 - x[1]), 200(x[2] - x[1]^2)]
const QD = exp10.(range(0, 4; length=10))
const QB = collect(1.0:10.0)
quad(x) = dot(x, QD .* x) / 2 - dot(QB, x)
quad_g(x) = QD .* x .- QB
wood(x) = 100(x[1]^2 - x[2])^2 + (x[1] - 1)^2 + (x[3] - 1)^2 + 90(x[3]^2 - x[4])^2 +
          10.1((x[2] - 1)^2 + (x[4] - 1)^2) + 19.8(x[2] - 1) * (x[4] - 1)
wood_g(x) = [400x[1] * (x[1]^2 - x[2]) + 2(x[1] - 1),
             -200(x[1]^2 - x[2]) + 20.2(x[2] - 1) + 19.8(x[4] - 1),
             2(x[3] - 1) + 360x[3] * (x[3]^2 - x[4]),
             -180(x[3]^2 - x[4]) + 20.2(x[4] - 1) + 19.8(x[2] - 1)]

@testset "ConjugateGradient with m = 1 against the scalar Dai–Yuan ($name)" for (name, f, g, x0) in
        (("Rosenbrock", rosen, rosen_g, [-1.2, 1.0]),
         ("quadratic", quad, quad_g, fill(1.0, 10)),
         ("Wood", wood, wood_g, [-3.0, -1.0, -3.0, -1.0]))
    r, nf, nJ = counted_cg(x -> [f(x)], x -> reshape(g(x), 1, :), x0; beta_factor=1)
    ref = dy_scalar_reference(f, g, x0; eta=1)
    compare_with_reference(r, nf, nJ, ref; rtol=1e-12)
    @test converged(r)
end

# Multiobjective problems: JOS1 (m = 2) and the three-objective problem of the SteepestDescent
# tests, and seven convex objectives with a nonconvex term (m = 7, subproblem by Wolfe's
# minimum-norm-point algorithm).
const D3 = [1.0, 10.0, 100.0]
const A7 = [[cos(2π * i / 7), sin(2π * i / 7), i / 7] for i in 1:7]
const W7 = [1.0, 2.0, 0.5, 3.0, 1.5, 0.8, 2.5]
mo_problems = (
    "JOS1" => (x -> [sum(abs2, x) / length(x), sum(abs2, x .- 2) / length(x)],
               x -> vcat(2x' / length(x), 2(x .- 2)' / length(x)), [3.0, -1.0, 0.5, 2.5, -2.0]),
    "three" => (x -> [dot(D3, (x .- 1) .^ 2), dot(reverse(D3), x .^ 2), sum(abs2, x .+ 1) + x[1]^4],
                x -> vcat((2D3 .* (x .- 1))', (2reverse(D3) .* x)', (2(x .+ 1) .+ [4x[1]^3, 0, 0])'),
                [2.0, -1.5, 0.7]),
    "seven" => (x -> [W7[i] * sum(abs2, x .- A7[i]) / 2 + cos(x[1] + i) / 4 for i in 1:7],
                x -> reduce(vcat, [(W7[i] .* (x .- A7[i]) .- [sin(x[1] + i) / 4, 0, 0])' for i in 1:7]),
                [2.0, -2.0, 1.5]),
)

@testset "ConjugateGradient against the multiobjective reference ($name)" for (name, (f, Jf, x0)) in mo_problems
    for eta in (nothing, 1)
        r, nf, nJ = counted_cg(f, Jf, x0; beta_factor=eta)
        ref = cg_dy_reference(f, Jf, x0; eta)
        compare_with_reference(r, nf, nJ, ref; rtol=1e-10)
        # The default factor converges; the pure Dai–Yuan β (η = 1) reaches max_iter on "three",
        # with |θ| ≈ 3.36 after 5000 iterations and no restart, in the solver and the reference.
        eta === nothing && @test converged(r)
    end
end

# Properties on a seeded net of problems. The direction of each iteration is rebuilt from the
# iterates of the solver: dₖ is v(xₖ) (restart) or v(xₖ) + βdₖ₋₁, according to the kind of the
# direction in the reference, whose iterates are those of the solver. The step does not tell them
# apart when their angle is below the rounding of xₖ₊₁ - xₖ: with a small βdₖ₋₁, or with a step of
# the size of the rounding of xₖ. Then dₖ is parallel to xₖ₊₁ - xₖ, f(xₖ, dₖ) < 0 and, by
# Lemma 5.5 of Lucambio Pérez and Prudente (2018) for the Dai–Yuan β with η ≤ 1,
# f(xₖ, dₖ) ≤ c·f(xₖ, v(xₖ)) with c = 1/(1 + σ), up to the bound `rounding` (trivial on a restart).
#
# A step of the size of the rounding of xₖ (‖xₖ₊₁ - xₖ‖ below eps·‖xₖ‖/√tol) has no direction to
# compare. The Armijo condition holds in floating point with an equality when c_1·α·f(xₖ, dₖ) is
# below the rounding of fᵢ(xₖ), so the decrease of the objectives is tested with ≤; the steps of
# the searches that end with a warning, which have not verified it, are left out.
function random_problem(rng, n, m, convex)
    As = [(Q = randn(rng, n, n); Q' * Q / n + I / 10) for _ in 1:m]
    as = [randn(rng, n) for _ in 1:m]
    ps = [randn(rng, n) for _ in 1:m]
    c = convex ? 0.0 : 1.0
    f(x) = [dot(x - as[i], As[i] * (x - as[i])) / 2 + c * sum(cos.(x .+ ps[i])) for i in 1:m]
    Jf(x) = reduce(vcat, [(As[i] * (x - as[i]) - c * sin.(x .+ ps[i]))' for i in 1:m])
    return f, Jf
end

function check_properties(f, Jf, r, eta, ref, ::Type{T}) where {T}
    σ = T(REF_WOLFE.c_2)
    η = ref_eta(T, eta)
    c = 1 / (1 + σ)
    tol = T === Float64 ? 1e-8 : 1e-3
    xs = r.x_trace
    ok_dir = ok_descent = ok_lemma = ok_decrease = ok_step = true
    dprev, theta_prev = nothing, zero(T)
    # The limit is only met by a run that differs from the reference
    for k in 1:min(length(xs) - 1, ref.iter)
        x, s = xs[k], xs[k+1] - xs[k]
        J = Jf(x)
        v = steepest(J)
        d, slack = v, zero(T)
        if ref.conjugate[k]
            den = maximum(J * dprev) - theta_prev
            β = η * (-maximum(J * v)) / den
            ok_dir &= den > 0 && isfinite(β) && β >= 0
            d, slack = v + β * dprev, rounding(J, v, β, dprev)
        end
        if norm(s) >= eps(T) * norm(x) / sqrt(tol)
            ok_dir &= dot(s, d) / (norm(s) * norm(d)) > 1 - tol
            ok_step &= dot(s, d) > 0
        end
        theta, fv = maximum(J * d), maximum(J * v)
        ok_descent &= theta < 0
        ok_lemma &= theta <= c * fv + slack
        ok_decrease &= ref.warned[k] || all(f(xs[k+1]) .<= f(x))
        dprev, theta_prev = d, theta
    end
    @test ok_dir
    @test ok_step
    @test ok_descent
    @test ok_lemma
    @test ok_decrease
    @test r.n_restarts <= r.iter
    if converged(r)
        @test r.abs_theta < 5sqrt(eps(T))
        v = steepest(Jf(r.x))
        @test dot(v, v) / 2 < 5sqrt(eps(T)) || iszero(v)
    end
end

const CG_STATUSES = (:optimality_tolerance, :max_iter, :max_time, :callback, :evaluation_failure,
                     :subproblem_failure, :line_search_failure, :numerical_failure)

@testset "ConjugateGradient: properties on a seeded net (m = $m)" for m in (1, 2, 3, 7)
    rng = MersenneTwister(20261217 + m)
    n = 5
    max_iter = m == 7 ? 200 : 2000   # m = 7: the limit of the former HiGHS subproblem, kept
    for convex in (true, false), _ in 1:2
        f, Jf = random_problem(rng, n, m, convex)
        x0 = 3randn(rng, n)
        for eta in (nothing, 1)
            # The pure Dai–Yuan β can be slow (thousands of iterations without restart on some
            # problems); a cap keeps the net short, and only the default factor must converge.
            opts = ConjugateGradient_options(verbose=0, store_level=:medium, beta_factor=eta, max_iter=max_iter)
            r = ConjugateGradient(f, Jf, x0, opts)
            @test r.status in CG_STATUSES
            eta === nothing && @test converged(r)
            ref = cg_dy_reference(f, Jf, x0; eta, max_iter)
            @test r.x_trace == ref.xs && r.n_restarts == ref.nres
            check_properties(f, Jf, r, eta, ref, Float64)
            # Float32: properties and termination without an exception.
            f32(x) = Float32.(f(Float64.(x)))
            Jf32(x) = Float32.(Jf(Float64.(x)))
            r32 = ConjugateGradient(f32, Jf32, Float32.(x0), opts)
            @test eltype(r32.x) === Float32 && r32.status in CG_STATUSES
            ref32 = cg_dy_reference(f32, Jf32, Float32.(x0); eta, max_iter)
            @test r32.x_trace == ref32.xs && r32.n_restarts == ref32.nres
            check_properties(f32, Jf32, r32, eta, ref32, Float32)
        end
    end
end
