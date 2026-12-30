using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Test

# Unit tests of the Fletcher–Reeves (FR) β rule of ConjugateGradient: validation, defaults, β by
# hand and on a grid, the sufficient descent test, the line search repeated with an upper
# tolerance, runs and the scalar case m = 1.

rosen_p4(x) = 100(x[2] - x[1]^2)^2 + (1 - x[1])^2
grosen_p4(x) = [-400x[1] * (x[2] - x[1]^2) - 2(1 - x[1]), 200(x[2] - x[1]^2)]
Dp4 = [1.0, 10.0, 100.0]
jos1_p4 = (x -> [sum(abs2, x) / length(x), sum(abs2, x .- 2) / length(x)],
           x -> vcat(2x' / length(x), 2(x .- 2)' / length(x)), [3.0, -1.0, 0.5, 2.5, -2.0])
three_p4 = (x -> [dot(Dp4, (x .- 1) .^ 2), dot(reverse(Dp4), x .^ 2), sum(abs2, x .+ 1) + x[1]^4],
            x -> vcat((2Dp4 .* (x .- 1))', (2reverse(Dp4) .* x)', (2(x .+ 1) .+ [4x[1]^3, 0, 0])'),
            [2.0, -1.5, 0.7])
rosenbrock_p4 = (x -> [rosen_p4(x)], x -> reshape(grosen_p4(x), 1, :), [-1.2, 1.0])
# Rosenbrock's function against a convex quadratic
pair_p4 = (x -> [rosen_p4(x), sum(abs2, x .- 2)], x -> vcat(grosen_p4(x)', 2(x .- 2)'), [-1.2, 1.0])
# A quartic against a chain of products, both nonquadratic
function chain_jacobian_p4(x)
    g = x ./ 5
    for i in 1:length(x)-1
        r = 2(x[i] * x[i+1] - 1)
        g[i] += r * x[i+1]
        g[i+1] += r * x[i]
    end
    return vcat((4(x .- 1) .^ 3 .+ 2x)', g')
end
chain_p4 = (x -> [sum((x .- 1) .^ 4 .+ x .^ 2),
                  sum(i -> (x[i] * x[i+1] - 1)^2, 1:length(x)-1) + sum(abs2, x) / 10],
            chain_jacobian_p4, [2.0, -1.0, 1.5, 0.5, -0.5])
quiet_p4(; kw...) = ConjugateGradient_options(; verbose=0, beta=:FR, search_condition=:standard, kw...)
fr_rule_p4(::Type{T}; delta=0.98, c=0.4, factor=1) where {T} = MOSolvers._FRRule(T(delta), T(c), T(factor))

# Observation of a run: `SpyRule_p4` records every sufficient descent test, with the products
# recomputed here, and `SpySearch_p4` every line search. `spy_run_p4` is `ConjugateGradient`
# with the two observers.
struct SpyRule_p4{R}
    rule::R
    events::Vector{Any}
end
MOSolvers._conjugate_direction!(state::MOSolvers.ConjugateGradientState, spy::SpyRule_p4, first::Bool) =
    MOSolvers._conjugate_direction!(state, spy.rule, first)
function MOSolvers._prepare_direction!(state, spy::SpyRule_p4)
    verdict = MOSolvers._prepare_direction!(state, spy.rule)
    d = state.v .+ state.beta .* state.d_prev
    push!(spy.events, (; kind=:test, verdict, beta=state.beta, fxv=maximum(state.JF * state.v),
                       fprev=maximum(state.JF_prev * state.v_prev), fxd=maximum(state.JF * d),
                       fdprev=state.fdprev, upper_tol=state.upper_tol, alpha=state.alpha_prev,
                       x_prev=copy(state.x_prev), prepared=state.prepared, restart=state.restart))
    return verdict
end
struct SpySpec_p4{W}
    spec::W
    events::Vector{Any}
    minstep::Float64
    maxstep::Float64
end
struct SpySearch_p4{S}
    search::S
    events::Vector{Any}
end
MOSolvers.configure_conjugate_gradient_linesearch(spy::SpySpec_p4, F!, evaluator, ::Type{T}, n::Integer,
                                                  m::Integer) where {T<:AbstractFloat} =
    SpySearch_p4(MOSolvers.configure_conjugate_gradient_linesearch(spy.spec, F!, evaluator, T, n, m), spy.events)
function MOSolvers._cg_linesearch!(state::MOSolvers.ConjugateGradientState, spy::SpySearch_p4, alpha0; upper_tol=nothing)
    r = MOSolvers._cg_linesearch!(state, spy.search, alpha0; upper_tol)
    push!(spy.events, (; kind=:search, upper_tol, alpha0, status=r.status, alpha=r.alpha, nfev=r.nfev,
                       fd=maximum(r.D_trial), theta=maximum(state.slopes), x=copy(state.x)))
    return r
end
function spy_run_p4(f, Jf, x0::Vector{T}, options; linesearch=nothing) where {T}
    params = MOSolvers._convert_conjugate_gradient_options(T, options)
    spec = MOSolvers._conjugate_gradient_linesearch(linesearch, params)
    MOSolvers.check_conjugate_gradient_linesearch(spec, params)
    events = Any[]
    rule = SpyRule_p4(MOSolvers._conjugate_gradient_rule(params, spec), events)
    F0 = T.(f(x0))
    result = MOSolvers.OptimResult(copy(x0), fill(T(NaN), length(F0)))
    result.n_f_evals = 1
    f!(F, y) = (result.n_f_evals += 1; F .= f(y); F)
    Jf!(J, y) = (result.n_Jf_evals += 1; J .= Jf(y); J)
    MOSolvers._ConjugateGradient_optimize!(result, f!, Jf!, F0, params, rule, MOSolvers.noop_callback;
                                           linesearch=SpySpec_p4(spec, events, Float64(spec.minstep), Float64(spec.maxstep)))
    return result, events
end

@testset "ConjugateGradient FR: options are validated before any evaluation" begin
    for kw in ((; beta_factor=0), (; beta_factor=0.0), (; beta_factor=-0.1), (; beta_factor=1.01), (; beta_factor=NaN),
               (; beta_factor=Inf), (; tau=1.02), (; tau=1), (; beta_factor=0.98, tau=2), (; sufficient_descent=0),
               (; sufficient_descent=-0.1), (; sufficient_descent=1.5), (; sufficient_descent=NaN),
               (; sufficient_descent_factor=0), (; sufficient_descent_factor=1.01), (; sufficient_descent_factor=NaN),
               (; beta=:fr), (; beta=:FRplus), (; beta=Symbol("FR+")), (; beta=:FletcherReeves))
        @test_throws ArgumentError ConjugateGradient_options(; beta=:FR, kw...)
    end
    @test_throws "in (0, 1] with `beta = :FR`" ConjugateGradient_options(beta=:FR, beta_factor=0)
    @test_throws "`beta = :FR` takes only `beta_factor`" ConjugateGradient_options(beta=:FR, tau=1.02)
    for kw in ((;), (; beta_factor=1), (; beta_factor=0.98), (; beta_factor=1 // 2), (; beta_factor=1e-3),
               (; sufficient_descent=1), (; sufficient_descent=0.1), (; sufficient_descent_factor=0.99),
               (; beta_factor=1, sufficient_descent=0.1, sufficient_descent_factor=1 // 2))
        @test ConjugateGradient_options(; beta=:FR, kw...) isa MOSolvers.ConjugateGradientOptions
    end
    # The rules with the factor η still take η = 0
    for beta in (:DY, :CD)
        @test ConjugateGradient_options(; beta, beta_factor=0).beta_factor == 0
    end
    calls = Ref(0)
    evalf(x) = (calls[] += 1; [x[1]^2 / 2])
    evalJf(x) = (calls[] += 1; reshape([x[1]], 1, 1))
    # 1e-50 is positive in Float64 and zero in Float32
    @test ConjugateGradient_options(beta=:FR, beta_factor=1e-50).beta_factor == 1e-50
    @test_throws "in (0, 1] with `beta = :FR`" ConjugateGradient(evalf, evalJf, [2.0f0], quiet_p4(beta_factor=1e-50))
    @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0f0], quiet_p4(sufficient_descent=1e-50))
    @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0f0], quiet_p4(sufficient_descent_factor=1e-50))
    tolerance = Wolfe(condition=:tolerance)
    for linesearch in (Wolfe(), Wolfe(condition=:strong), Wolfe(condition=:standard))
        @test_throws "`beta = :FR` requires the Wolfe conditions with an upper tolerance" ConjugateGradient(
            evalf, evalJf, [2.0], quiet_p4(); linesearch)
    end
    @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0], quiet_p4(); linesearch=BackTracking())
    @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0], quiet_p4();
                                                 linesearch=Wolfe(condition=:tolerance, minstep=0.5))
    @test calls[] == 0
    for T in (Float64, Float32), delta in (nothing, 1)
        @test converged(ConjugateGradient(evalf, evalJf, T[2], quiet_p4(beta_factor=delta)))
        @test converged(ConjugateGradient(evalf, evalJf, T[2], quiet_p4(beta_factor=delta); linesearch=tolerance))
        @test converged(ConjugateGradient(evalf, evalJf, T[2], quiet_p4(beta_factor=delta);
                                          linesearch=Wolfe(condition=:tolerance, inner_upper=:outer)))
    end
end

@testset "ConjugateGradient FR: defaults of δ, of c, of its factor and of the line search" begin
    params(T; kw...) = MOSolvers._convert_conjugate_gradient_options(
        T, ConjugateGradient_options(; beta=:FR, search_condition=:standard, kw...))
    rule(T, ls; kw...) = MOSolvers._conjugate_gradient_rule(params(T; kw...), ls)
    strong, tolerance = MOSolvers.CONJUGATE_GRADIENT_LINESEARCH, MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH
    @test :FR in MOSolvers.CONJUGATE_GRADIENT_BETAS && :FR in MOSolvers.CONJUGATE_GRADIENT_TESTED_BETAS
    for T in (Float64, Float32)
        r = rule(T, tolerance)
        @test r isa MOSolvers._FRRule{T} && r isa MOSolvers._TestedRule
        @test (r.delta, r.c, r.factor) === (T(0.98), T(0.4), one(T))
        # δ does not depend on the c_2 of the line search
        @test rule(T, Wolfe(condition=:tolerance, c_2=0.5)).delta === T(0.98)
        @test rule(T, tolerance; beta_factor=1).delta === one(T)
        @test rule(T, tolerance; beta_factor=0.5).delta === T(0.5)
        r = rule(T, tolerance; beta_factor=1, sufficient_descent=0.25, sufficient_descent_factor=0.99)
        @test (r.delta, r.c, r.factor) === (one(T), T(0.25), T(0.99))
        @test MOSolvers._conjugate_gradient_linesearch(nothing, params(T)) === tolerance
        @test MOSolvers._conjugate_gradient_linesearch(strong, params(T)) === strong
        # Header of the run (`verbose > 0`): δ and c, and no parameter of the other rules
        header = MOSolvers._solver_header_pairs(params(T))
        @test ("Beta (β)" => "FR") in header && ("Suff. Descent (c)" => "0.4") in header
        @test ("Beta Factor (δ)" => "0.98") in header
        @test !any(p -> first(p) in ("Beta Factor (η)", "Beta Parameter (τ)", "Descent Factor"), header)
        header = MOSolvers._solver_header_pairs(params(T; beta_factor=1, sufficient_descent_factor=0.99))
        @test ("Beta Factor (δ)" => "1.00e+00") in header && ("Descent Factor" => "9.90e-01") in header
        # The other rules do not show δ
        for beta in (:DY, :CD, :mDY, :PRPplus, :HSplus)
            other = MOSolvers._convert_conjugate_gradient_options(T, ConjugateGradient_options(; beta))
            @test !any(p -> first(p) == "Beta Factor (δ)", MOSolvers._solver_header_pairs(other))
        end
    end
end

@testset "ConjugateGradient: β of Fletcher–Reeves" begin
    beta = MOSolvers._conjugate_beta
    for T in (Float64, Float32)
        # β = δ·f(x, v)/f(x_prev, v_prev); c and its factor do not enter
        fr = fr_rule_p4(T; delta=1)
        @test beta(fr, T(-2), T(-4)) === (T(0.5), true)
        @test beta(fr, T(-3), T(-2)) === (T(1.5), true)
        @test beta(fr_rule_p4(T; delta=0.5), T(-3), T(-2)) === (T(0.75), true)
        @test beta(fr_rule_p4(T; delta=0.5, c=1, factor=0.99), T(-3), T(-2)) === (T(0.75), true)
        @test beta(fr_rule_p4(T), T(-0.3), T(-0.7)) == (T(0.98) * T(-0.3) / T(-0.7), true)
        # Grid: β is positive, proportional to δ, and equal to the conjugate descent parameter with
        # f(x_prev, d_prev) in the place of f(x_prev, v_prev)
        for delta in T[1, 0.98, 0.5, 0.01], fxv in T[-1e-3, -0.3, -1, -7, -1e4], fprev in T[-1e-3, -0.7, -1, -13, -1e4]
            b, valid = beta(fr_rule_p4(T; delta), fxv, fprev)
            @test valid && b > 0 && b === delta * fxv / fprev
            @test b ≈ delta * (abs(fxv) / abs(fprev))
            @test b ≈ delta * first(beta(fr_rule_p4(T; delta=1), fxv, fprev))
            @test (b, valid) === beta(MOSolvers._CDRule(delta), fxv, fprev)
        end
        # With δ = 1 the product of consecutive parameters telescopes
        values = T[-8, -2, -0.5, -4, -1]
        product = prod(first(beta(fr, values[k+1], values[k])) for k in 1:4)
        @test product ≈ values[end] / values[1]
        # f(x, v) or f(x_prev, v_prev) not negative, or nonfinite quotient: restart
        for args in ((0, -3), (1, -3), (NaN, -3), (-2, 0), (-2, 3), (-2, NaN), (-Inf, -3), (0, 0), (2, 3))
            @test beta(fr, T.(args)...) === (zero(T), false)
            @test beta(fr_rule_p4(T), T.(args)...) === (zero(T), false)
        end
        @test beta(fr, -floatmax(T), -floatmin(T)) === (zero(T), false)
        # A quotient that underflows is a valid β = 0
        @test beta(fr, -floatmin(T), -floatmax(T)) === (zero(T), true)
    end
end

# A state at x with JF = I, so that f(x, u) = maximum(u): v = (-1, -2) gives f(x, v) = -1. With
# JF_prev = diag(1/2, 1/4) and v_prev = (-4, -8), f(x_prev, v_prev) = -2.
function state_p4(::Type{T}; d_prev, fdprev, v_prev=[-4, -8]) where {T}
    s = MOSolvers.ConjugateGradientState(zeros(T, 2), zeros(T, 2))
    s.JF .= Matrix{T}(I, 2, 2)
    s.JF_prev .= [0.5 0; 0 0.25]
    s.v .= [-1, -2]; s.v_prev .= v_prev; s.d_prev .= d_prev
    s.fdprev, s.theta_dir_prev, s.alpha_prev, s.restart = fdprev, -one(T), T(0.5), false
    return s
end

@testset "ConjugateGradient FR: sufficient descent test and upper tolerance" begin
    test = MOSolvers._direction_test
    for T in (Float64, Float32), factor in (one(T), T(0.99))
        rule = fr_rule_p4(T; c=0.5, factor)
        threshold = factor * T(0.5) * T(-1)   # ρc·f(x, v), with the factor ρ of the test
        function tested(slopes; beta=0.75, fdprev=0.5, rule=rule)
            s = state_p4(T; d_prev=[0, 0], fdprev)
            s.work .= [-1, -2]; s.slopes .= slopes; s.beta = beta
            return test(rule, s), s.upper_tol
        end
        # The test: f(x, d) ≤ ρc·f(x, v); with ρ = 1 the threshold is c·f(x, v) itself
        factor == 1 && @test threshold === T(-0.5)
        @test tested([-0.5, -3])[1] === :accept
        @test tested([threshold, -3])[1] === :accept
        @test tested([nextfloat(threshold), -3])[1] === :redo
        @test isnan(tested([-0.5, -3])[2])   # the tolerance is written only for :redo
        # ε = min(-0.75(1 - c)·f(x, v)/β, f(x, d_prev)/2), with c and not ρc, and without δ
        @test tested([-0.49, -3]) === (:redo, T(0.25))                  # min(0.5, 0.25)
        @test tested([-0.49, -3]; fdprev=2) === (:redo, T(0.5))         # min(0.5, 1)
        @test tested([-0.49, -3]; beta=0.25, fdprev=8) === (:redo, T(1.5))
        @test tested([-0.2, -3]; rule=fr_rule_p4(T; c=0.25, factor), fdprev=8) === (:redo, T(0.75))
        @test tested([-0.49, -3]; rule=fr_rule_p4(T; delta=1, c=0.5, factor), fdprev=2) === (:redo, T(0.5))
        # A direction that is not a descent direction is tested like any other
        @test tested([0.25, -3]) === (:redo, T(0.25))
        @test tested([3, -3]; fdprev=2) === (:redo, T(0.5))
        # ε below eps(T)/2, or not a number: restart
        @test tested([-0.49, -3]; fdprev=eps(T)) === (:redo, eps(T) / 2)
        for fdprev in (prevfloat(eps(T)), eps(T) / 4, 0, -1, NaN)
            @test tested([-0.49, -3]; fdprev)[1] === :restart
        end
        @test tested([-0.49, -3]; beta=1 / eps(T)^2)[1] === :restart
        # c = 1: the first term of ε is zero
        @test tested([-0.98, -3]; rule=fr_rule_p4(T; c=1, factor))[1] === :restart
        @test tested([-factor, -3]; rule=fr_rule_p4(T; c=1, factor))[1] === :accept
        @test tested([nextfloat(-factor), -3]; rule=fr_rule_p4(T; c=1, factor))[1] === :restart
        # Slopes that are not finite: restart
        for slopes in ([NaN, -3], [-3, Inf], [-Inf, -3])
            @test tested(slopes)[1] === :restart
        end
    end
end

@testset "ConjugateGradient FR: the next direction from the buffers" begin
    prepare! = MOSolvers._prepare_direction!
    for T in (Float64, Float32), factor in (one(T), T(0.99))
        # δ = 1/2: β = (1/2)·(-1)/(-2) = 1/4
        rule = fr_rule_p4(T; delta=0.5, c=0.5, factor)
        s = state_p4(T; d_prev=[-1, 1], fdprev=1)
        @test prepare!(s, rule) === :accept && s.prepared && !s.restart
        @test s.beta === T(0.25) && s.d == T[-1.25, -1.75] && s.slopes == s.d && s.work == T[-1, -2]
        # δ = 1: β = 1/2
        s = state_p4(T; d_prev=[-1, 1], fdprev=1)
        @test prepare!(s, fr_rule_p4(T; delta=1, c=0.5, factor)) === :accept && s.prepared
        @test s.beta === T(0.5) && s.d == T[-1.5, -1.5]
        # d = (0, -2) fails the test: ε = min(0.75·0.5/0.25, 1/2)
        s = state_p4(T; d_prev=[4, 0], fdprev=1)
        @test prepare!(s, rule) === :redo && !s.prepared && !s.restart
        @test s.beta === T(0.25) && s.d == T[0, -2] && s.upper_tol === T(0.5)
        # The same direction with f(x, d_prev) below the threshold of ε: restart
        s = state_p4(T; d_prev=[4, 0], fdprev=eps(T) / 4)
        @test prepare!(s, rule) === :restart && !s.prepared && s.restart && s.beta === T(0.25)
        # With c = 1 the same direction restarts with any f(x, d_prev)
        s = state_p4(T; d_prev=[4, 0], fdprev=1)
        @test prepare!(s, fr_rule_p4(T; delta=0.5, c=1, factor)) === :restart && s.restart && !s.prepared
        # Invalid β: f(x_prev, v_prev) = 2
        s = state_p4(T; d_prev=[-1, 1], fdprev=1, v_prev=[4, -8])
        @test prepare!(s, rule) === :restart && !s.prepared && s.restart && s.beta === zero(T)
        # f(x, v) not negative: restart
        s = state_p4(T; d_prev=[-1, 1], fdprev=1)
        s.v .= [1, -2]
        @test prepare!(s, rule) === :restart && s.restart && s.beta === zero(T)
        # A huge β overflows the direction and its slopes: restart. With t = 2√floatmin(T),
        # f(x_prev, v_prev) = -t, so β = 1/(2t).
        t = 2sqrt(floatmin(T))
        s = state_p4(T; d_prev=[floatmax(T), floatmax(T)], fdprev=0, v_prev=[-2t, -4t])
        @test prepare!(s, rule) === :restart && s.restart && !s.prepared
        @test s.beta === 1 / (2t) && !any(isfinite, s.slopes)
    end
end

@testset "ConjugateGradient FR: no allocation and inferred types in the test of the direction" begin
    function allocations(s, rule)
        MOSolvers._prepare_direction!(s, rule); MOSolvers._revert_step!(s); MOSolvers._revert_step!(s)
        return @allocated(MOSolvers._prepare_direction!(s, rule)) + @allocated(MOSolvers._direction_test(rule, s)) +
               @allocated(MOSolvers._conjugate_beta(rule, s)) + @allocated(MOSolvers._revert_step!(s))
    end
    for T in (Float64, Float32)
        rule = fr_rule_p4(T; c=0.5, factor=0.99)
        s = state_p4(T; d_prev=[4, 0], fdprev=1)
        @test allocations(s, rule) == 0
        @test (@inferred MOSolvers._prepare_direction!(s, rule)) isa Symbol
        @test (@inferred MOSolvers._direction_test(rule, s)) isa Symbol
        @test (@inferred MOSolvers._conjugate_beta(rule, s)) isa Tuple{T,Bool}
        @test (@inferred MOSolvers._conjugate_beta(rule, T(-1), T(-2))) isa Tuple{T,Bool}
        params = MOSolvers._convert_conjugate_gradient_options(T, ConjugateGradient_options(beta=:FR))
        @test MOSolvers._conjugate_gradient_rule(params, MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH) isa
              MOSolvers._FRRule{T}
    end
end

# `solved`: the run converges in Float64 with the default options; the others are stopped by
# `max_iter` and checked only for the contract.
@testset "ConjugateGradient FR: runs, contract and counters ($name, δ = $delta)" for
        (name, (f, Jf, x0), solved) in (("JOS1", jos1_p4, true), ("Rosenbrock", rosenbrock_p4, true),
                                        ("chain", chain_p4, true), ("three", three_p4, false), ("pair", pair_p4, false)),
        delta in (nothing, 1)
    for T in (Float64, Float32)
        nf, nJ = Ref(0), Ref(0)
        cf(x) = (nf[] += 1; f(x))
        cJ(x) = (nJ[] += 1; Jf(x))
        max_iter = solved ? 10000 : 300
        r = ConjugateGradient(cf, cJ, T.(x0), quiet_p4(; beta_factor=delta, store_level=:low, max_iter))
        @test eltype(r.x) === T
        if T === Float64 && solved
            @test converged(r) && r.abs_theta < 5sqrt(eps(T))
        elseif converged(r)
            @test r.abs_theta < 5sqrt(eps(T))
        else
            # In Float32 a run may reach the resolution of the objectives before the tolerance
            @test r.status in (:line_search_failure, :max_iter)
        end
        # One evaluation of F and JF per line-search trial plus the initial one, repeated searches included
        @test (r.n_f_evals, r.n_Jf_evals) == (nf[], nJ[])
        @test r.n_f_evals == r.n_Jf_evals
        @test 0 <= r.n_restarts < max(r.iter, 1)
        @test r.n_repeated_searches >= 0 && r.n_scaled_directions >= 0
        @test r.Fval == T.(f(r.x)) && r.F_init == T.(f(T.(x0))) && r.x_init == T.(x0)
        # A repeated search is not an iteration: one trace entry per iteration plus the initial point
        @test length(r.abs_theta_trace) == r.iter + 1
    end
end

# Properties of the events of a run: β is the Fletcher–Reeves quotient, every accepted direction
# passes the test, every failed test is followed by a search from the same point with the
# tolerance of the test, and the counters of the result agree with the events.
function check_events_p4(r, events, delta::T, c::T, c_2::T, factor::T=one(T)) where {T}
    tests = filter(e -> e.kind === :test, events)
    searches = filter(e -> e.kind === :search, events)
    ok = true
    for e in tests
        slack = 16eps(T) * abs(e.fxv)
        if e.fxv < 0 && e.fprev < 0 && isfinite(delta * e.fxv / e.fprev)
            ok &= isapprox(e.beta, delta * e.fxv / e.fprev; rtol=4eps(T))
        else
            ok &= e.verdict === :restart && e.beta == 0
        end
        e.verdict === :accept && (ok &= e.prepared && !e.restart && e.fxd <= factor * c * e.fxv + slack && e.fxd < 0)
        e.verdict === :restart && (ok &= e.restart && !e.prepared)
        if e.verdict === :redo
            ok &= !e.prepared && !e.restart && e.fxd > factor * c * e.fxv - slack
            ok &= eps(T) / 2 <= e.upper_tol <= e.fdprev / 2 && e.beta > 0
        end
    end
    for (k, e) in enumerate(events)
        if e.kind === :test && e.verdict === :redo
            # The next event is the repeated search: same point, tolerance of the test, rejected step first
            s = events[k+1]
            ok &= s.kind === :search && s.upper_tol === e.upper_tol && s.alpha0 === e.alpha && s.x == e.x_prev
        elseif e.kind === :search && e.upper_tol !== nothing
            ok &= events[k-1].kind === :test && events[k-1].verdict === :redo
            # A successful search satisfies c_2·f(x, d) ≤ f(x⁺, d) ≤ ε and shortens the step
            e.status === :success && (ok &= c_2 * e.theta <= e.fd <= e.upper_tol && e.alpha < e.alpha0)
        end
    end
    repeated = count(e -> e.upper_tol !== nothing, searches)
    ok &= r.n_repeated_searches == repeated == count(e -> e.verdict === :redo, tests)
    ok &= r.n_f_evals == r.n_Jf_evals == 1 + sum(e -> e.nfev, searches; init=0)
    # The run ends inside an iteration when a search fails or its trial point is x
    ok &= r.iter <= length(searches) - repeated <= r.iter + 1
    return ok
end

@testset "ConjugateGradient FR: the line search is repeated until the direction passes the test (δ = $delta)" for
        delta in (0.98, 1.0)
    f, Jf, x0 = chain_p4
    options = quiet_p4(; beta_factor=delta, store_level=:medium)
    r, events = spy_run_p4(f, Jf, x0, options)
    # The observers do not change the run
    plain = ConjugateGradient(f, Jf, x0, options)
    @test r.x_trace == plain.x_trace && r.Fval == plain.Fval && r.status === plain.status
    @test (r.iter, r.n_f_evals, r.n_restarts, r.n_repeated_searches) ==
          (plain.iter, plain.n_f_evals, plain.n_restarts, plain.n_repeated_searches)
    @test converged(r) && check_events_p4(r, events, delta, 0.4, 0.1)
    # In this run some first search fails the test and its repetition passes it
    tests = filter(e -> e.kind === :test, events)
    @test r.n_repeated_searches > 0
    @test any(k -> tests[k].verdict === :redo && tests[k+1].verdict === :accept, 1:length(tests)-1)
    # With c = 1 the tolerance is zero: a direction that fails the test restarts, with no repetition
    r1, events1 = spy_run_p4(f, Jf, x0, quiet_p4(; beta_factor=delta, sufficient_descent=1))
    restarts = count(e -> e.kind === :test && e.verdict === :restart, events1)
    @test converged(r1) && check_events_p4(r1, events1, delta, 1.0, 0.1)
    @test r1.n_repeated_searches == 0 && restarts > 0 && r1.n_restarts >= restarts - 1
    # With the factor 0.99 the test is f(x, d) ≤ 0.99c·f(x, v)
    r99, events99 = spy_run_p4(f, Jf, x0, quiet_p4(; beta_factor=delta, sufficient_descent_factor=0.99))
    @test converged(r99) && check_events_p4(r99, events99, delta, 0.4, 0.1, 0.99)
end

@testset "ConjugateGradient FR: properties of the events ($name)" for
        (name, (f, Jf, x0)) in ("JOS1" => jos1_p4, "three" => three_p4, "Rosenbrock" => rosenbrock_p4,
                                "pair" => pair_p4, "chain" => chain_p4)
    for T in (Float64, Float32), delta in (0.98, 1), c in (0.4, 0.1, 0.9), factor in (1, 0.99), inner_upper in (:inner, :outer)
        linesearch = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10, inner_upper=inner_upper)
        r, events = spy_run_p4(f, Jf, T.(x0), quiet_p4(; beta_factor=delta, sufficient_descent=c,
                                                       sufficient_descent_factor=factor, max_iter=300); linesearch)
        @test check_events_p4(r, events, T(delta), T(c), T(0.1), T(factor))
        @test r.status in (:optimality_tolerance, :line_search_failure, :max_iter)
    end
end

# Scalar Fletcher–Reeves method (m = 1) with the sufficient descent test: d = -g + βdₖ₋₁ and
# β = δ‖gₖ‖²/‖gₖ₋₁‖², with the Wolfe search with an upper tolerance called directly and the trial
# steps of the solver. Inner products are a row times a vector, as a 1 × n Jacobian times a vector.
rowdot_p4(a, b) = only(reshape(a, 1, :) * b)
function scalar_fr_p4(f, g, x0::AbstractVector{T}; delta, c, factor, max_iter) where {T}
    spec = MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH
    maxstep, opt_tol = T(spec.maxstep), 5sqrt(eps(T))
    x, F, gx = copy(x0), [f(x0)], g(x0)
    vd!(Fy, Dy, y, d) = (Fy[1] = f(y); Dy[1] = rowdot_p4(g(y), d); nothing)
    ls = configure_linesearch(spec, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = vd!)
    xs, nres, nrep, k = [copy(x)], 0, 0, 0
    d, restart, alpha_prev, gd_prev = -gx, false, zero(T), zero(T)
    while true
        dot(gx, gx) / 2 < opt_tol && return (; status=:optimality_tolerance, xs, nres, nrep)
        k >= max_iter && return (; status=:max_iter, xs, nres, nrep)
        if restart
            d = -gx
            nres += 1
        end
        gd = rowdot_p4(gx, d)
        alpha0 = k == 0 ? min(inv(norm(d)), maxstep) :
                 min(max(alpha_prev * gd_prev / gd, T(1e-2)), T(1e2), maxstep)
        upper_tol = nothing
        local r, x_new, F_new, g_new
        d_new = d   # replaced below unless the new point ends the run or restarts
        while true
            r = perform_linesearch!(ls, x, d, F; slopes=[gd], alpha0, upper_tol)
            (r.status === :failure || (r.status === :warning && r.x_trial == x)) &&
                return (; status=:line_search_failure, xs, nres, nrep)
            x_new, F_new, g_new = copy(r.x_trial), copy(r.F_trial), g(r.x_trial)
            restart = r.status === :warning
            (restart || dot(g_new, g_new) / 2 < opt_tol) && break
            gg, gpgp = rowdot_p4(g_new, g_new), rowdot_p4(gx, gx)
            β = delta * gg / gpgp
            restart = !(gg > 0 && gpgp > 0 && isfinite(β))
            restart && break
            d_new = -g_new + β * d
            slope = rowdot_p4(g_new, d_new)
            restart = !isfinite(slope)
            (restart || slope <= factor * c * -gg) && break
            upper_tol = min(T(0.75) * (1 - c) * gg / β, rowdot_p4(g_new, d) / 2)
            restart = !(upper_tol >= eps(T) / 2)
            restart && break
            alpha0 = r.alpha
            nrep += 1
        end
        restart || (d = d_new)
        alpha_prev, gd_prev = r.alpha, gd
        x, F, gx = x_new, F_new, g_new
        push!(xs, copy(x))
        k += 1
    end
end

@testset "ConjugateGradient FR with m = 1 against the scalar recurrence ($name, δ = $delta, c = $c, factor = $factor)" for
        (name, f, g, x0) in (("Rosenbrock", rosen_p4, grosen_p4, [-1.2, 1.0]),
                             ("quadratic", x -> dot(x, exp10.(range(0, 3; length=8)) .* x) / 2 - sum(x),
                              x -> exp10.(range(0, 3; length=8)) .* x .- 1, fill(1.0, 8))),
        delta in (0.98, 1.0), c in (0.4, 1.0), factor in (1.0, 0.99)
    for T in (Float64, Float32)
        fT(x) = T(f(x))
        gT(x) = T.(g(x))
        ref = scalar_fr_p4(fT, gT, T.(x0); delta=T(delta), c=T(c), factor=T(factor), max_iter=2000)
        r = ConjugateGradient(x -> [fT(x)], x -> reshape(gT(x), 1, :), T.(x0),
                              quiet_p4(; beta_factor=delta, sufficient_descent=c, sufficient_descent_factor=factor,
                                       store_level=:medium, max_iter=2000))
        @test r.status === ref.status && r.iter == length(ref.xs) - 1
        @test (r.n_restarts, r.n_repeated_searches) == (ref.nres, ref.nrep)
        @test length(r.x_trace) == length(ref.xs)
        @test all(k -> isapprox(r.x_trace[k], ref.xs[k]; rtol=T === Float64 ? 1e-12 : 1f-5), eachindex(ref.xs))
        T === Float64 && @test converged(r)
    end
end
