using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Test

# Unit tests of the conjugate descent (CD) and modified Dai–Yuan (mDY) β rules of
# ConjugateGradient: validation, defaults, β by hand, restart, runs and the scalar case m = 1.

jos1_p2 = (x -> [sum(abs2, x) / length(x), sum(abs2, x .- 2) / length(x)],
           x -> vcat(2x' / length(x), 2(x .- 2)' / length(x)), [3.0, -1.0, 0.5, 2.5, -2.0])
Dp2 = [1.0, 10.0, 100.0]
three_p2 = (x -> [dot(Dp2, (x .- 1) .^ 2), dot(reverse(Dp2), x .^ 2), sum(abs2, x .+ 1) + x[1]^4],
            x -> vcat((2Dp2 .* (x .- 1))', (2reverse(Dp2) .* x)', (2(x .+ 1) .+ [4x[1]^3, 0, 0])'),
            [2.0, -1.5, 0.7])
rosenbrock_p2 = (x -> [100(x[2] - x[1]^2)^2 + (1 - x[1])^2],
                 x -> [-400x[1] * (x[2] - x[1]^2) - 2(1 - x[1]) 200(x[2] - x[1]^2)], [-1.2, 1.0])
quiet_p2(; kw...) = ConjugateGradient_options(; verbose=0, kw...)

@testset "ConjugateGradient CD and mDY: options are validated before any evaluation" begin
    for kw in ((; beta=:CD, beta_factor=1.5), (; beta=:CD, beta_factor=-0.1), (; beta=:CD, beta_factor=NaN),
               (; beta=:CD, tau=1.02), (; beta=:DY, tau=1.02), (; tau=2),
               (; beta=:mDY, beta_factor=0.5), (; beta=:mDY, beta_factor=1, tau=1.02),
               (; beta=:mDY, tau=0.99), (; beta=:mDY, tau=0), (; beta=:mDY, tau=-2.0),
               (; beta=:mDY, tau=NaN), (; beta=:mDY, tau=Inf), (; beta=:cd), (; beta=:MDY), (; beta=:FR))
        @test_throws ArgumentError ConjugateGradient_options(; kw...)
    end
    for kw in ((; beta=:CD), (; beta=:CD, beta_factor=0), (; beta=:CD, beta_factor=1), (; beta=:mDY),
               (; beta=:mDY, tau=1), (; beta=:mDY, tau=1.02), (; beta=:mDY, tau=50))
        @test ConjugateGradient_options(; kw...) isa MOSolvers.ConjugateGradientOptions
    end
    calls = Ref(0)
    evalf(x) = (calls[] += 1; [x[1]^2 / 2])
    evalJf(x) = (calls[] += 1; reshape([x[1]], 1, 1))
    # τ = 1e39 is finite in Float64 and infinite in Float32
    @test ConjugateGradient_options(beta=:mDY, tau=1e39).tau == 1e39
    @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0f0], quiet_p2(beta=:mDY, tau=1e39))
    for beta in (:CD, :mDY)
        @test_throws "`beta = :$beta` requires the strong Wolfe conditions" ConjugateGradient(
            evalf, evalJf, [2.0], quiet_p2(; beta); linesearch=Wolfe(condition=:standard))
        @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0], quiet_p2(; beta); linesearch=BackTracking())
    end
    @test calls[] == 0
    for beta in (:CD, :mDY), T in (Float64, Float32)
        @test converged(ConjugateGradient(evalf, evalJf, T[2], quiet_p2(; beta)))
    end
end

@testset "ConjugateGradient CD and mDY: defaults of η and τ in the element type" begin
    rule(T, ls; kw...) = MOSolvers._conjugate_gradient_rule(
        MOSolvers._convert_conjugate_gradient_options(T, ConjugateGradient_options(; kw...)), ls)
    for T in (Float64, Float32)
        cd = rule(T, Wolfe(); beta=:CD)
        @test cd isa MOSolvers._CDRule{T} && isapprox(cd.eta, T(0.891); rtol=4eps(T))
        @test isapprox(rule(T, Wolfe(c_2=0.5); beta=:CD).eta, T(0.495); rtol=4eps(T))
        @test rule(T, Wolfe(); beta=:CD, beta_factor=1).eta === one(T)
        @test rule(T, Wolfe(); beta=:CD, beta_factor=0.9).eta === T(0.9)
        mdy = rule(T, Wolfe(); beta=:mDY)
        @test mdy isa MOSolvers._mDYRule{T} && mdy.tau === T(1.02)
        @test rule(T, Wolfe(c_2=0.5); beta=:mDY).tau === T(1.02)
        @test rule(T, Wolfe(); beta=:mDY, tau=1).tau === one(T)
        @test rule(T, Wolfe(); beta=:mDY, tau=1.5).tau === T(1.5)
        @test rule(T, Wolfe()) isa MOSolvers._DYRule{T}
    end
end

@testset "ConjugateGradient: β of conjugate descent and of modified Dai–Yuan" begin
    beta = MOSolvers._conjugate_beta
    for T in (Float64, Float32)
        # CD: β = η·f(x, v)/f(x_prev, d_prev)
        cd = MOSolvers._CDRule(T(0.75))
        @test beta(cd, T(-2), T(-1.5)) == (one(T), true)
        @test beta(MOSolvers._CDRule(one(T)), T(-3), T(-2)) == (T(1.5), true)
        @test beta(MOSolvers._CDRule(T(0.891)), T(-0.3), T(-0.7)) == (T(0.891) * T(-0.3) / T(-0.7), true)
        @test beta(MOSolvers._CDRule(zero(T)), T(-3), T(-2)) == (zero(T), true)
        # f(x_prev, d_prev) not negative, negative or nonfinite β: restart
        @test beta(cd, T(-2), zero(T)) == (zero(T), false)
        @test beta(cd, T(-2), T(1.5)) == (zero(T), false)
        @test beta(cd, T(-2), T(NaN)) == (zero(T), false)
        @test beta(cd, T(1), T(-1.5)) == (zero(T), false)
        @test beta(cd, T(-Inf), T(-1.5)) == (zero(T), false)
        @test beta(cd, T(NaN), T(-1.5)) == (zero(T), false)
        @test beta(cd, -floatmax(T), -floatmin(T)) == (zero(T), false)

        # mDY: β = -f(x, v)/(f(x, d_prev) - τ·f(x_prev, d_prev))
        mdy = MOSolvers._mDYRule(T(2))
        @test beta(mdy, T(-2), T(0.5), T(-1.5)) == (T(2) / T(3.5), true)
        @test beta(mdy, T(-3), T(-0.5), T(-2)) == (T(3) / T(3.5), true)
        @test beta(MOSolvers._mDYRule(T(1.02)), T(-2), T(0.5), T(-1.5)) == (T(2) / (T(0.5) - T(1.02) * T(-1.5)), true)
        # Denominator not positive, negative or nonfinite β: restart
        @test beta(mdy, T(-2), T(-3), T(-1.5)) == (zero(T), false)
        @test beta(mdy, T(-2), T(-4), T(-1.5)) == (zero(T), false)
        @test beta(mdy, T(-2), T(NaN), T(-1.5)) == (zero(T), false)
        @test beta(mdy, T(1), T(0.5), T(-1.5)) == (zero(T), false)
        @test beta(mdy, T(-Inf), T(0.5), T(-1.5)) == (zero(T), false)
        @test beta(mdy, -floatmax(T), floatmin(T), -floatmin(T)) == (zero(T), false)
        # τ = 1 is the Dai–Yuan β with η = 1, and τ > 1 does not exceed it
        dy, mdy1 = MOSolvers._DYRule(one(T)), MOSolvers._mDYRule(one(T))
        for args in ((T(-2), T(0.5), T(-1.5)), (T(-0.3), T(-0.05), T(-0.7)), (T(-2), T(-1.5), T(-1.5)))
            @test beta(mdy1, args...) == beta(dy, args...)
            beta(dy, args...)[2] && @test beta(mdy, args...)[1] < beta(dy, args...)[1]
        end
    end
end

@testset "ConjugateGradient CD and mDY: direction, restart and descent test" begin
    direction! = MOSolvers._conjugate_direction!
    function state_with(::Type{T}; v=[-0.5, -0.5], d_prev=[-1.0, -1.0], fdprev, theta_prev) where {T}
        s = MOSolvers.ConjugateGradientState(zeros(T, 2), zeros(T, 2))
        s.JF .= Matrix{T}(I, 2, 2)
        s.v .= v; s.d_prev .= d_prev
        s.fdprev, s.theta_dir_prev, s.restart = fdprev, theta_prev, false
        return s
    end
    for T in (Float64, Float32)
        cd, mdy = MOSolvers._CDRule(one(T)), MOSolvers._mDYRule(T(2))
        # Conjugate direction. CD: β = -0.5/-1. mDY: β = 0.5/(-0.5 + 2·1).
        for (rule, β) in ((cd, T(0.5)), (mdy, T(0.5) / T(1.5)))
            s = state_with(T; fdprev=-0.5, theta_prev=-1.0)
            @test direction!(s, rule, false) === :conjugate && !s.restart
            @test s.beta == β && s.d == T[-0.5, -0.5] .+ β .* T[-1, -1] && s.slopes == s.d
            @test MOSolvers._direction_test(rule, s) === :accept
            s = state_with(T; fdprev=-0.5, theta_prev=-1.0)
            @test direction!(s, rule, true) === :first && s.d == s.v
            # Restart flagged by the previous iteration: d = v, β not computed
            s = state_with(T; fdprev=NaN, theta_prev=NaN)
            s.restart = true
            @test direction!(s, rule, false) === :restart && s.d == s.v && s.restart
        end
        # L2, CD: f(x_prev, d_prev) is not negative; β overflows with a subnormal f(x_prev, d_prev)
        for theta_prev in (zero(T), -nextfloat(zero(T)))
            s = state_with(T; fdprev=-0.5, theta_prev)
            @test direction!(s, cd, false) === :restart && s.d == s.v && s.restart
        end
        # L2, mDY: the denominator -3 + 2·1 is negative
        s = state_with(T; fdprev=-3.0, theta_prev=-1.0)
        @test direction!(s, mdy, false) === :restart && s.d == s.v && s.restart
        # L1: with a Jacobian that does not match the stored values, β = 1 gives d = (0.5, -3.5),
        # with a positive slope; the direction is reset to v.
        for rule in (cd, mdy)   # CD: -0.5/-0.5; mDY: 0.5/(-0.5 + 2·0.5)
            s = state_with(T; d_prev=[1.0, -3.0], fdprev=-0.5, theta_prev=-0.5)
            @test direction!(s, rule, false) === :restart && s.restart
            @test s.beta == one(T) && s.d == T[-0.5, -0.5] && s.slopes == T[-0.5, -0.5]
        end
        # L1: a huge β overflows d and its slopes
        s = state_with(T; d_prev=[floatmax(T), 0.0], fdprev=-0.5, theta_prev=-sqrt(floatmin(T)))
        @test direction!(s, cd, false) === :restart && s.d == s.v
    end
end

@testset "ConjugateGradient $beta: runs, contract and counters ($name)" for beta in (:CD, :mDY),
        (name, (f, Jf, x0)) in ("JOS1" => jos1_p2, "three" => three_p2, "Rosenbrock" => rosenbrock_p2)
    for T in (Float64, Float32)
        nf, nJ = Ref(0), Ref(0)
        cf(x) = (nf[] += 1; f(x))
        cJ(x) = (nJ[] += 1; Jf(x))
        r = ConjugateGradient(cf, cJ, T.(x0), quiet_p2(; beta, store_level=:low))
        if name == "three" && beta === :mDY && T === Float32
            # τ = 1.02 is close to the pure Dai–Yuan β, which is slow on this problem (about 4000
            # iterations in Float64); in Float32 the run ends as the pure β does, at a trial
            # point that the line search cannot distinguish from x.
            @test r.status === :line_search_failure && eltype(r.x) === T
            @test r.message == "Line search failed: The trial point is indistinguishable from x"
        elseif name == "three" && beta === :CD && T === Float32
            # The run reaches the resolution of the objectives before the tolerance: from |θ| ≈ 1e-2
            # on, a step lowers the first objective (about 37) by one unit in the last place or
            # less. The rounding of that value decides whether a search ends with a warning (the
            # step is accepted and the run converges) or finds no step to accept.
            @test eltype(r.x) === T
            if converged(r)
                @test r.abs_theta < 5sqrt(eps(T))
            else
                @test r.status === :line_search_failure
                @test startswith(r.message, "Line search failed: The trial point is indistinguishable from x")
            end
        else
            @test converged(r) && r.abs_theta < 5sqrt(eps(T)) && eltype(r.x) === T
        end
        # One evaluation of F and JF per line-search trial plus the initial one
        @test (r.n_f_evals, r.n_Jf_evals) == (nf[], nJ[])
        @test r.n_f_evals == r.n_Jf_evals
        @test 0 <= r.n_restarts < max(r.iter, 1)
        @test r.Fval == T.(f(r.x)) && r.F_init == T.(f(T.(x0))) && r.x_init == T.(x0)
        @test length(r.abs_theta_trace) == r.iter + 1
    end
end

@testset "ConjugateGradient: mDY with τ = 1 is DY with η = 1; CD and DY coincide with η = 0" begin
    for (f, Jf, x0) in (jos1_p2, three_p2, rosenbrock_p2), T in (Float64, Float32)
        run(; kw...) = ConjugateGradient(f, Jf, T.(x0), quiet_p2(; store_level=:medium, max_iter=300, kw...))
        same(a, b) = a.x_trace == b.x_trace && a.Fval == b.Fval &&
                     (a.status, a.iter, a.n_f_evals, a.n_restarts) == (b.status, b.iter, b.n_f_evals, b.n_restarts)
        @test same(run(beta=:mDY, tau=1), run(beta=:DY, beta_factor=1))
        @test same(run(beta=:CD, beta_factor=0), run(beta=:DY, beta_factor=0))
        # The rules differ once β is used (JOS1 is solved by the first iteration)
        f === jos1_p2[1] && continue
        @test run(beta=:CD, max_iter=3).x != run(beta=:DY, max_iter=3).x
        @test run(beta=:mDY, max_iter=3).x != run(beta=:DY, max_iter=3).x
    end
end

# Scalar conjugate gradient method (m = 1): d = -g + βdₖ₋₁, with the strong Wolfe search called
# directly and the trial steps of the solver. `beta(gg, gd, gd_prev)` receives ‖gₖ‖², gₖᵀdₖ₋₁ and
# gₖ₋₁ᵀdₖ₋₁. Inner products are a row times a vector, as a 1 × n Jacobian times a vector.
rowdot_p2(a, b) = only(reshape(a, 1, :) * b)
function scalar_cg_p2(f, g, x0::AbstractVector{T}, beta; max_iter) where {T}
    spec = MOSolvers.CONJUGATE_GRADIENT_LINESEARCH
    maxstep, opt_tol = T(spec.maxstep), 5sqrt(eps(T))
    x, F, gx = copy(x0), [f(x0)], g(x0)
    vd!(Fy, Dy, y, d) = (Fy[1] = f(y); Dy[1] = rowdot_p2(g(y), d); nothing)
    ls = configure_linesearch(spec, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = vd!)
    xs, nres, restart, k = [copy(x)], 0, false, 0
    d_prev, gd_prev, alpha_prev = -gx, zero(T), zero(T)
    while true
        dot(gx, gx) / 2 < opt_tol && return (; status=:optimality_tolerance, xs, nres)
        k >= max_iter && return (; status=:max_iter, xs, nres)
        β = (k == 0 || restart) ? T(NaN) : beta(rowdot_p2(gx, gx), rowdot_p2(gx, d_prev), gd_prev)
        d = -gx + β * d_prev
        if !(isfinite(β) && β >= 0 && rowdot_p2(gx, d) < 0)
            d = -gx
            k > 0 && (nres += 1)
        end
        gd = rowdot_p2(gx, d)
        alpha0 = k == 0 ? min(inv(norm(d)), maxstep) :
                 min(max(alpha_prev * gd_prev / gd, T(1e-2)), T(1e2), maxstep)
        r = perform_linesearch!(ls, x, d, F; slopes=[gd], alpha0)
        (r.status === :failure || (r.status === :warning && r.x_trial == x)) &&
            return (; status=:line_search_failure, xs, nres)
        restart = r.status === :warning
        d_prev, gd_prev, alpha_prev = d, gd, r.alpha
        x, F, gx = copy(r.x_trial), copy(r.F_trial), g(r.x_trial)
        push!(xs, copy(x))
        k += 1
    end
end

@testset "ConjugateGradient $beta with m = 1 against the scalar recurrence ($name)" for beta in (:CD, :mDY),
        (name, f, g, x0) in (("Rosenbrock", x -> 100(x[2] - x[1]^2)^2 + (1 - x[1])^2,
                              x -> [-400x[1] * (x[2] - x[1]^2) - 2(1 - x[1]), 200(x[2] - x[1]^2)], [-1.2, 1.0]),
                             ("quadratic", x -> dot(x, exp10.(range(0, 3; length=8)) .* x) / 2 - sum(x),
                              x -> exp10.(range(0, 3; length=8)) .* x .- 1, fill(1.0, 8)))
    for T in (Float64, Float32)
        fT(x) = T(f(x))
        gT(x) = T.(g(x))
        scalar_beta = beta === :CD ?
            (gg, gd, gd_prev) -> T(0.99) * (1 - T(0.1)) * gg / -gd_prev :   # η‖gₖ‖²/(-gₖ₋₁ᵀdₖ₋₁)
            (gg, gd, gd_prev) -> gg / (gd - T(1.02) * gd_prev)              # ‖gₖ‖²/(gₖᵀdₖ₋₁ - τgₖ₋₁ᵀdₖ₋₁)
        ref = scalar_cg_p2(fT, gT, T.(x0), scalar_beta; max_iter=2000)
        r = ConjugateGradient(x -> [fT(x)], x -> reshape(gT(x), 1, :), T.(x0),
                              quiet_p2(; beta, store_level=:medium, max_iter=2000))
        @test r.status === ref.status && r.iter == length(ref.xs) - 1 && r.n_restarts == ref.nres
        @test length(r.x_trace) == length(ref.xs)
        @test all(k -> isapprox(r.x_trace[k], ref.xs[k]; rtol=T === Float64 ? 1e-12 : 1f-5), eachindex(ref.xs))
        T === Float64 && @test converged(r)
    end
end
