using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Test

# Unit tests of the Polak–Ribière–Polyak (PRP+) and Hestenes–Stiefel (HS+) β rules of
# ConjugateGradient: validation, defaults, β by hand, the sufficient descent test and its factor, the line
# search repeated with an upper tolerance, runs and the scalar case m = 1.

rosen_p3(x) = 100(x[2] - x[1]^2)^2 + (1 - x[1])^2
grosen_p3(x) = [-400x[1] * (x[2] - x[1]^2) - 2(1 - x[1]), 200(x[2] - x[1]^2)]
Dp3 = [1.0, 10.0, 100.0]
jos1_p3 = (x -> [sum(abs2, x) / length(x), sum(abs2, x .- 2) / length(x)],
           x -> vcat(2x' / length(x), 2(x .- 2)' / length(x)), [3.0, -1.0, 0.5, 2.5, -2.0])
three_p3 = (x -> [dot(Dp3, (x .- 1) .^ 2), dot(reverse(Dp3), x .^ 2), sum(abs2, x .+ 1) + x[1]^4],
            x -> vcat((2Dp3 .* (x .- 1))', (2reverse(Dp3) .* x)', (2(x .+ 1) .+ [4x[1]^3, 0, 0])'),
            [2.0, -1.5, 0.7])
rosenbrock_p3 = (x -> [rosen_p3(x)], x -> reshape(grosen_p3(x), 1, :), [-1.2, 1.0])
# Rosenbrock's function against a convex quadratic
pair_p3 = (x -> [rosen_p3(x), sum(abs2, x .- 2)], x -> vcat(grosen_p3(x)', 2(x .- 2)'), [-1.2, 1.0])
tested_p3 = (:PRPplus, :HSplus)
# These tests are those of the scheme with `search_condition = :standard`, an option of the two rules.
condition_p3(beta) = beta in tested_p3 ? :standard : nothing
quiet_p3(; beta, kw...) = ConjugateGradient_options(; verbose=0, beta, search_condition=condition_p3(beta), kw...)

# Observation of a run: `SpyRule_p3` records every sufficient descent test, with the products
# recomputed here, and `SpySearch_p3` every line search. `spy_run_p3` is `ConjugateGradient`
# with the two observers.
struct SpyRule_p3{R}
    rule::R
    events::Vector{Any}
end
MOSolvers._conjugate_direction!(state::MOSolvers.ConjugateGradientState, spy::SpyRule_p3, first::Bool) =
    MOSolvers._conjugate_direction!(state, spy.rule, first)
function MOSolvers._prepare_direction!(state, spy::SpyRule_p3)
    verdict = MOSolvers._prepare_direction!(state, spy.rule)
    d = state.v .+ state.beta .* state.d_prev
    push!(spy.events, (; kind=:test, verdict, beta=state.beta, fxv=maximum(state.JF * state.v),
                       fxd=maximum(state.JF * d), fdprev=state.fdprev, upper_tol=state.upper_tol,
                       alpha=state.alpha_prev, x_prev=copy(state.x_prev), prepared=state.prepared,
                       restart=state.restart))
    return verdict
end
struct SpySpec_p3{W}
    spec::W
    events::Vector{Any}
    minstep::Float64
    maxstep::Float64
end
struct SpySearch_p3{S}
    search::S
    events::Vector{Any}
end
MOSolvers.configure_conjugate_gradient_linesearch(spy::SpySpec_p3, F!, evaluator, ::Type{T}, n::Integer,
                                                  m::Integer) where {T<:AbstractFloat} =
    SpySearch_p3(MOSolvers.configure_conjugate_gradient_linesearch(spy.spec, F!, evaluator, T, n, m), spy.events)
function MOSolvers._cg_linesearch!(state::MOSolvers.ConjugateGradientState, spy::SpySearch_p3, alpha0; upper_tol=nothing)
    r = MOSolvers._cg_linesearch!(state, spy.search, alpha0; upper_tol)
    push!(spy.events, (; kind=:search, upper_tol, alpha0, status=r.status, alpha=r.alpha, nfev=r.nfev,
                       fd=maximum(r.D_trial), theta=maximum(state.slopes), x=copy(state.x)))
    return r
end
function spy_run_p3(f, Jf, x0::Vector{T}, options; linesearch=nothing) where {T}
    params = MOSolvers._convert_conjugate_gradient_options(T, options)
    spec = MOSolvers._conjugate_gradient_linesearch(linesearch, params)
    MOSolvers.check_conjugate_gradient_linesearch(spec, params)
    events = Any[]
    rule = SpyRule_p3(MOSolvers._conjugate_gradient_rule(params, spec), events)
    F0 = T.(f(x0))
    result = MOSolvers.OptimResult(copy(x0), fill(T(NaN), length(F0)))
    result.n_f_evals = 1
    f!(F, y) = (result.n_f_evals += 1; F .= f(y); F)
    Jf!(J, y) = (result.n_Jf_evals += 1; J .= Jf(y); J)
    MOSolvers._ConjugateGradient_optimize!(result, f!, Jf!, F0, params, rule, MOSolvers.noop_callback;
                                           linesearch=SpySpec_p3(spec, events, Float64(spec.minstep), Float64(spec.maxstep)))
    return result, events
end

@testset "ConjugateGradient PRP+ and HS+: options are validated before any evaluation" begin
    for kw in ((; beta=:PRPplus, beta_factor=0.5), (; beta=:HSplus, beta_factor=1), (; beta=:PRPplus, tau=1.02),
               (; beta=:HSplus, tau=2), (; beta=:PRPplus, sufficient_descent=0), (; beta=:PRPplus, sufficient_descent=-0.1),
               (; beta=:HSplus, sufficient_descent=1.5), (; beta=:HSplus, sufficient_descent=NaN),
               (; beta=:PRPplus, sufficient_descent=Inf), (; sufficient_descent=0.4), (; beta=:DY, sufficient_descent=0.4),
               (; beta=:CD, sufficient_descent=0.4), (; beta=:mDY, sufficient_descent=0.4),
               (; beta=:PRPplus, sufficient_descent_factor=0), (; beta=:HSplus, sufficient_descent_factor=-0.5),
               (; beta=:PRPplus, sufficient_descent_factor=1.01), (; beta=:HSplus, sufficient_descent_factor=NaN),
               (; beta=:PRPplus, sufficient_descent_factor=Inf), (; sufficient_descent_factor=0.99),
               (; beta=:DY, sufficient_descent_factor=0.99), (; beta=:CD, sufficient_descent_factor=1),
               (; beta=:mDY, sufficient_descent_factor=0.99),
               (; beta=:PRP), (; beta=:HS), (; beta=:prpplus), (; beta=Symbol("PRP+")), (; beta=:hz))
        @test_throws ArgumentError ConjugateGradient_options(; kw...)
    end
    for kw in ((; beta=:PRPplus), (; beta=:HSplus), (; beta=:PRPplus, sufficient_descent=1),
               (; beta=:HSplus, sufficient_descent=0.1), (; beta=:HSplus, sufficient_descent=1 // 4),
               (; beta=:PRPplus, sufficient_descent_factor=0.99), (; beta=:HSplus, sufficient_descent_factor=1),
               (; beta=:HSplus, sufficient_descent=0.1, sufficient_descent_factor=1 // 2))
        @test ConjugateGradient_options(; kw...) isa MOSolvers.ConjugateGradientOptions
    end
    calls = Ref(0)
    evalf(x) = (calls[] += 1; [x[1]^2 / 2])
    evalJf(x) = (calls[] += 1; reshape([x[1]], 1, 1))
    # c = 1e-50 is positive in Float64 and zero in Float32
    @test ConjugateGradient_options(beta=:PRPplus, sufficient_descent=1e-50).sufficient_descent == 1e-50
    @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0f0], quiet_p3(beta=:PRPplus, sufficient_descent=1e-50))
    @test ConjugateGradient_options(beta=:HSplus, sufficient_descent_factor=1e-50).sufficient_descent_factor == 1e-50
    @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0f0],
                                                 quiet_p3(beta=:HSplus, sufficient_descent_factor=1e-50))
    tolerance = Wolfe(condition=:tolerance)
    for beta in tested_p3
        for linesearch in (Wolfe(), Wolfe(condition=:strong), Wolfe(condition=:standard))
            @test_throws "`beta = :$beta` requires the Wolfe conditions with an upper tolerance" ConjugateGradient(
                evalf, evalJf, [2.0], quiet_p3(; beta); linesearch)
        end
        @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0], quiet_p3(; beta); linesearch=BackTracking())
        @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0], quiet_p3(; beta);
                                                     linesearch=Wolfe(condition=:tolerance, minstep=0.5))
    end
    for beta in (:DY, :CD, :mDY)
        @test_throws "`beta = :$beta` requires the strong Wolfe conditions" ConjugateGradient(
            evalf, evalJf, [2.0], quiet_p3(; beta); linesearch=tolerance)
    end
    @test calls[] == 0
    for beta in tested_p3, T in (Float64, Float32)
        @test converged(ConjugateGradient(evalf, evalJf, T[2], quiet_p3(; beta)))
        @test converged(ConjugateGradient(evalf, evalJf, T[2], quiet_p3(; beta); linesearch=tolerance))
        @test converged(ConjugateGradient(evalf, evalJf, T[2], quiet_p3(; beta);
                                          linesearch=Wolfe(condition=:tolerance, inner_upper=:outer)))
    end
end

@testset "ConjugateGradient PRP+ and HS+: defaults of c, of its factor and of the line search" begin
    params(T; beta, kw...) = MOSolvers._convert_conjugate_gradient_options(
        T, ConjugateGradient_options(; beta, search_condition=condition_p3(beta), kw...))
    rule(T, ls; kw...) = MOSolvers._conjugate_gradient_rule(params(T; kw...), ls)
    strong, tolerance = MOSolvers.CONJUGATE_GRADIENT_LINESEARCH, MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH
    @test tolerance isa Wolfe && tolerance.condition === :tolerance && tolerance.inner_upper === :inner
    @test (tolerance.c_1, tolerance.c_2, tolerance.minstep, tolerance.maxstep) ==
          (strong.c_1, strong.c_2, strong.minstep, strong.maxstep)
    for T in (Float64, Float32)
        for (beta, R) in ((:PRPplus, MOSolvers._PRPRule{T}), (:HSplus, MOSolvers._HSRule{T}))
            @test rule(T, tolerance; beta) isa R && rule(T, tolerance; beta).c === T(0.4)
            @test rule(T, Wolfe(condition=:tolerance, c_2=0.5); beta).c === T(0.4)
            @test rule(T, tolerance; beta, sufficient_descent=0.25).c === T(0.25)
            @test rule(T, tolerance; beta, sufficient_descent=1).c === one(T)
            # The factor of c in the test: 1 by default, so that the test is f(x, d) ≤ c·f(x, v)
            @test rule(T, tolerance; beta).factor === one(T)
            @test rule(T, tolerance; beta, sufficient_descent=0.25).factor === one(T)
            @test rule(T, tolerance; beta, sufficient_descent_factor=0.99).factor === T(0.99)
            @test rule(T, tolerance; beta, sufficient_descent_factor=0.99).c === T(0.4)
            @test MOSolvers._conjugate_gradient_linesearch(nothing, params(T; beta)) === tolerance
            # Header of the run (`verbose > 0`): c and no parameter of the other rules
            header = MOSolvers._solver_header_pairs(params(T; beta))
            @test ("Suff. Descent (c)" => "0.4") in header && ("Beta (β)" => string(beta)) in header
            @test ("Suff. Descent (c)" => "2.50e-01") in
                  MOSolvers._solver_header_pairs(params(T; beta, sufficient_descent=0.25))
            @test !any(p -> startswith(first(p), "Beta Factor") || startswith(first(p), "Beta Parameter"), header)
            @test !any(p -> first(p) == "Descent Factor", header)
            @test ("Descent Factor" => "9.90e-01") in
                  MOSolvers._solver_header_pairs(params(T; beta, sufficient_descent_factor=0.99))
            @test MOSolvers._conjugate_gradient_linesearch(strong, params(T; beta)) === strong
        end
        for beta in (:DY, :CD, :mDY)
            @test MOSolvers._conjugate_gradient_linesearch(nothing, params(T; beta)) === strong
        end
    end
end

@testset "ConjugateGradient: β of Polak–Ribière–Polyak and of Hestenes–Stiefel, truncated at zero" begin
    beta = MOSolvers._conjugate_beta
    for T in (Float64, Float32)
        # PRP+: β = max((-f(x, v) + f(x_prev, v))/(-f(x_prev, v_prev)), 0); c and its factor do not enter
        prp = MOSolvers._PRPRule(T(0.4), one(T))
        @test beta(prp, T(-2), T(-0.5), T(-3)) === (T(0.5), true)
        @test beta(prp, T(-2), T(1), T(-4)) === (T(0.75), true)
        @test beta(MOSolvers._PRPRule(one(T), T(0.99)), T(-2), T(1), T(-4)) === (T(0.75), true)
        @test beta(prp, T(-0.3), T(-0.1), T(-0.7)) == ((T(0.3) + T(-0.1)) / T(0.7), true)
        # Negative quotient: β = 0, and the rule stays valid
        @test beta(prp, T(-1), T(-3), T(-2)) === (zero(T), true)
        @test beta(prp, T(-1), T(-1), T(-2)) === (zero(T), true)
        # f(x, v) or f(x_prev, v_prev) not negative, or nonfinite quotient: restart
        for args in ((0, -0.5, -3), (1, -0.5, -3), (NaN, -0.5, -3), (-2, -0.5, 0), (-2, -0.5, 3), (-2, -0.5, NaN),
                     (-2, NaN, -3), (-2, Inf, -3), (-2, -Inf, -3))
            @test beta(prp, T.(args)...) === (zero(T), false)
        end
        @test beta(prp, -floatmax(T), floatmax(T), -one(T)) === (zero(T), false)
        @test beta(prp, -floatmax(T), zero(T), -floatmin(T)) === (zero(T), false)

        # HS+: β = max((-f(x, v) + f(x_prev, v))/(f(x, d_prev) - f(x_prev, d_prev)), 0)
        hs = MOSolvers._HSRule(T(0.4), one(T))
        @test beta(hs, T(-2), T(-0.5), T(0.5), T(-2.5)) === (T(0.5), true)
        @test beta(hs, T(-2), T(1), T(-1), T(-2)) === (T(3), true)
        @test beta(hs, T(-0.3), T(-0.1), T(-0.05), T(-0.7)) == ((T(0.3) + T(-0.1)) / (T(-0.05) - T(-0.7)), true)
        @test beta(hs, T(-1), T(-3), T(0.5), T(-1.5)) === (zero(T), true)
        @test beta(hs, T(-1), T(-1), T(0.5), T(-1.5)) === (zero(T), true)
        # f(x, v) not negative, denominator not positive, or nonfinite quotient: restart
        for args in ((0, -0.5, 0.5, -2.5), (1, -0.5, 0.5, -2.5), (NaN, -0.5, 0.5, -2.5), (-2, -0.5, -2.5, -2.5),
                     (-2, -0.5, -3, -2.5), (-2, -0.5, NaN, -2.5), (-2, -0.5, 0.5, NaN), (-2, NaN, 0.5, -2.5),
                     (-2, Inf, 0.5, -2.5))
            @test beta(hs, T.(args)...) === (zero(T), false)
        end
        @test beta(hs, -floatmax(T), floatmax(T), one(T), zero(T)) === (zero(T), false)
        @test beta(hs, -floatmax(T), zero(T), floatmin(T), zero(T)) === (zero(T), false)
        # The two rules share the numerator: they coincide when the denominators do, and the HS
        # quotient is the Dai–Yuan one plus f(x_prev, v)/denominator
        @test beta(hs, T(-2), T(1), T(1), T(-3)) === beta(prp, T(-2), T(1), T(-4))
        dy = MOSolvers._DYRule(one(T))
        @test beta(hs, T(-2), zero(T), T(0.5), T(-1.5)) === beta(dy, T(-2), T(0.5), T(-1.5))
    end
end

# A state at x with JF = I, so that f(x, u) = maximum(u): v = (-1, -2) gives f(x, v) = -1.
function state_p3(::Type{T}; d_prev, fdprev, theta_prev=-1, v_prev=[-4, -8], JF_prev=[0.5 0; 0 0.25]) where {T}
    s = MOSolvers.ConjugateGradientState(zeros(T, 2), zeros(T, 2))
    s.JF .= Matrix{T}(I, 2, 2)
    s.JF_prev .= JF_prev
    s.v .= [-1, -2]; s.v_prev .= v_prev; s.d_prev .= d_prev
    s.fdprev, s.theta_dir_prev, s.alpha_prev, s.restart = fdprev, theta_prev, T(0.5), false
    return s
end

@testset "ConjugateGradient PRP+ and HS+: sufficient descent test and upper tolerance" begin
    test = MOSolvers._direction_test
    for T in (Float64, Float32), Rule in (MOSolvers._PRPRule, MOSolvers._HSRule), factor in (one(T), T(0.99))
        rule = Rule(T(0.5), factor)
        threshold = factor * T(0.5) * T(-1)   # ρc·f(x, v), with the factor ρ of the test
        function tested(slopes; beta=0.75, fdprev=0.5, rule=rule)
            s = state_p3(T; d_prev=[0, 0], fdprev)
            s.work .= [-1, -2]; s.slopes .= slopes; s.beta = beta
            return test(rule, s), s.upper_tol
        end
        # The test: f(x, d) ≤ ρc·f(x, v); with ρ = 1 the threshold is c·f(x, v) itself
        factor == 1 && @test threshold === T(-0.5)
        @test tested([-0.5, -3])[1] === :accept
        @test tested([threshold, -3])[1] === :accept
        @test tested([nextfloat(threshold), -3])[1] === :redo
        @test isnan(tested([-0.5, -3])[2])   # the tolerance is written only for :redo
        # ε = min(-0.75(1 - c)·f(x, v)/β, f(x, d_prev)/2), with c and not ρc
        @test tested([-0.49, -3]) === (:redo, T(0.25))                  # min(0.5, 0.25)
        @test tested([-0.49, -3]; fdprev=2) === (:redo, T(0.5))         # min(0.5, 1)
        @test tested([-0.49, -3]; beta=0.25, fdprev=8) === (:redo, T(1.5))
        @test tested([-0.2, -3]; rule=Rule(T(0.25), factor), fdprev=8) === (:redo, T(0.75))   # 0.75·0.75/0.75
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
        @test tested([-0.98, -3]; rule=Rule(one(T), factor))[1] === :restart
        @test tested([-factor, -3]; rule=Rule(one(T), factor))[1] === :accept
        @test tested([nextfloat(-factor), -3]; rule=Rule(one(T), factor))[1] === :restart
        # Slopes that are not finite: restart
        for slopes in ([NaN, -3], [-3, Inf], [-Inf, -3])
            @test tested(slopes)[1] === :restart
        end
    end
end

@testset "ConjugateGradient PRP+ and HS+: the next direction from the buffers" begin
    prepare! = MOSolvers._prepare_direction!
    for T in (Float64, Float32), Rule in (MOSolvers._PRPRule, MOSolvers._HSRule), factor in (one(T), T(0.99))
        rule = Rule(T(0.5), factor)
        # With JF_prev = diag(1/2, 1/4): f(x_prev, v) = -1/2 and f(x_prev, v_prev) = -2, so
        # β^PRP = (1 - 1/2)/2; with f(x, d_prev) = 1 and f(x_prev, d_prev) = -1, β^HS = (1 - 1/2)/2.
        s = state_p3(T; d_prev=[-1, 1], fdprev=1)
        @test prepare!(s, rule) === :accept && s.prepared && !s.restart
        @test s.beta === T(0.25) && s.d == T[-1.25, -1.75] && s.slopes == s.d && s.work == T[-1, -2]
        # d = (0, -2) fails the test: ε = min(0.75·0.5/0.25, 1/2)
        s = state_p3(T; d_prev=[4, 0], fdprev=1)
        @test prepare!(s, rule) === :redo && !s.prepared && !s.restart
        @test s.beta === T(0.25) && s.d == T[0, -2] && s.upper_tol === T(0.5)
        # The same direction with f(x, d_prev) below the threshold of ε: restart
        s = state_p3(T; d_prev=[4, 0], fdprev=eps(T) / 4, theta_prev=Rule === MOSolvers._HSRule ? -2 : -1)
        @test prepare!(s, rule) === :restart && !s.prepared && s.restart && s.beta === T(0.25)
        # β truncated at zero gives d = v, which passes the test: no restart
        s = state_p3(T; d_prev=[4, 0], fdprev=1, JF_prev=[2 0; 0 2])
        @test prepare!(s, rule) === :accept && s.prepared && !s.restart
        @test s.beta === zero(T) && s.d == s.v && s.slopes == s.v
        # Invalid β: f(x_prev, v_prev) = 2 (PRP+), null denominator (HS+)
        s = Rule === MOSolvers._PRPRule ? state_p3(T; d_prev=[-1, 1], fdprev=1, v_prev=[4, -8]) :
            state_p3(T; d_prev=[-1, 1], fdprev=-1)
        @test prepare!(s, rule) === :restart && !s.prepared && s.restart && s.beta === zero(T)
        # f(x, v) not negative: restart
        s = state_p3(T; d_prev=[-1, 1], fdprev=1)
        s.v .= [1, -2]
        @test prepare!(s, rule) === :restart && s.restart
        # A huge β overflows the direction and its slopes: restart. With t = 2√floatmin(T),
        # f(x_prev, v_prev) = -t (PRP+) and the denominator is t (HS+), so β = 1/(2t).
        t = 2sqrt(floatmin(T))
        s = state_p3(T; d_prev=[floatmax(T), floatmax(T)], fdprev=0, theta_prev=-t, v_prev=[-2t, -4t])
        @test prepare!(s, rule) === :restart && s.restart && !s.prepared
        @test s.beta === 1 / (2t) && !any(isfinite, s.slopes)
    end
    # The rules without the test leave the state as it is
    for T in (Float64, Float32), rule in (MOSolvers._DYRule(one(T)), MOSolvers._CDRule(one(T)), MOSolvers._mDYRule(T(2)))
        s = state_p3(T; d_prev=[4, 0], fdprev=1)
        @test prepare!(s, rule) === :accept && !s.prepared && !s.restart && iszero(s.d) && iszero(s.work)
    end
end

@testset "ConjugateGradient PRP+ and HS+: a rejected step is undone by reference" begin
    for T in (Float64, Float32)
        s = MOSolvers.ConjugateGradientState(T[1, 2], T[3, 4])
        current = (s.x, s.Fx, s.JF, s.v, s.d, s.slopes)
        previous = (s.x_prev, s.Fx_prev, s.JF_prev, s.v_prev, s.d_prev, s.slopes_prev)
        MOSolvers._revert_step!(s)
        @test all(a === b for (a, b) in zip((s.x, s.Fx, s.JF, s.v, s.d, s.slopes), previous))
        @test all(a === b for (a, b) in zip((s.x_prev, s.Fx_prev, s.JF_prev, s.v_prev, s.d_prev, s.slopes_prev), current))
        MOSolvers._revert_step!(s)
        @test all(a === b for (a, b) in zip((s.x, s.Fx, s.JF, s.v, s.d, s.slopes), current))
    end
end

@testset "ConjugateGradient PRP+ and HS+: no allocation and inferred types in the test of the direction" begin
    function allocations(s, rule)
        MOSolvers._prepare_direction!(s, rule); MOSolvers._revert_step!(s); MOSolvers._revert_step!(s)
        return @allocated(MOSolvers._prepare_direction!(s, rule)) + @allocated(MOSolvers._direction_test(rule, s)) +
               @allocated(MOSolvers._revert_step!(s))
    end
    for T in (Float64, Float32), Rule in (MOSolvers._PRPRule, MOSolvers._HSRule)
        rule = Rule(T(0.5), T(0.99))
        s = state_p3(T; d_prev=[4, 0], fdprev=1)
        @test allocations(s, rule) == 0
        @test (@inferred MOSolvers._prepare_direction!(s, rule)) isa Symbol
        @test (@inferred MOSolvers._direction_test(rule, s)) isa Symbol
        @test (@inferred MOSolvers._conjugate_beta(rule, s)) isa Tuple{T,Bool}
    end
end

@testset "ConjugateGradient $beta: runs, contract and counters ($name)" for beta in tested_p3,
        (name, (f, Jf, x0)) in ("JOS1" => jos1_p3, "three" => three_p3, "Rosenbrock" => rosenbrock_p3,
                                "pair" => pair_p3)
    for T in (Float64, Float32)
        nf, nJ = Ref(0), Ref(0)
        cf(x) = (nf[] += 1; f(x))
        cJ(x) = (nJ[] += 1; Jf(x))
        r = ConjugateGradient(cf, cJ, T.(x0), quiet_p3(; beta, store_level=:low))
        @test eltype(r.x) === T
        if T === Float64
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
        @test r.n_repeated_searches >= 0 && r.n_scaled_directions == 0
        @test r.Fval == T.(f(r.x)) && r.F_init == T.(f(T.(x0))) && r.x_init == T.(x0)
        # A repeated search is not an iteration: one trace entry per iteration plus the initial point
        @test length(r.abs_theta_trace) == r.iter + 1
    end
end

@testset "ConjugateGradient: the rules without the test never repeat a search" begin
    for beta in (:DY, :CD, :mDY), (f, Jf, x0) in (jos1_p3, three_p3, rosenbrock_p3, pair_p3)
        @test ConjugateGradient(f, Jf, x0, quiet_p3(; beta, max_iter=200)).n_repeated_searches == 0
    end
end

# Properties of the events of a run: every accepted direction passes the test, every failed test
# is followed by a search from the same point with the tolerance of the test, and the counters
# of the result agree with the events.
function check_events_p3(r, events, c::T, c_2::T, factor::T=one(T)) where {T}
    tests = filter(e -> e.kind === :test, events)
    searches = filter(e -> e.kind === :search, events)
    ok = true
    for e in tests
        slack = 16eps(T) * abs(e.fxv)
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

@testset "ConjugateGradient $beta: the line search is repeated until the direction passes the test" for beta in tested_p3
    f, Jf, x0 = pair_p3
    options = quiet_p3(; beta, store_level=:medium)
    r, events = spy_run_p3(f, Jf, x0, options)
    # The observers do not change the run
    plain = ConjugateGradient(f, Jf, x0, options)
    @test r.x_trace == plain.x_trace && r.Fval == plain.Fval && r.status === plain.status
    @test (r.iter, r.n_f_evals, r.n_restarts, r.n_repeated_searches) ==
          (plain.iter, plain.n_f_evals, plain.n_restarts, plain.n_repeated_searches)
    @test converged(r) && check_events_p3(r, events, 0.4, 0.1)
    # In this run some first search fails the test and its repetition passes it
    tests = filter(e -> e.kind === :test, events)
    @test r.n_repeated_searches > 0
    @test any(k -> tests[k].verdict === :redo && tests[k+1].verdict === :accept, 1:length(tests)-1)
    # With c = 1 the tolerance is zero: a direction that fails the test restarts, with no repetition
    r1, events1 = spy_run_p3(f, Jf, x0, quiet_p3(; beta, sufficient_descent=1))
    restarts = count(e -> e.kind === :test && e.verdict === :restart, events1)
    @test converged(r1) && check_events_p3(r1, events1, 1.0, 0.1)
    @test r1.n_repeated_searches == 0 && restarts > 0 && r1.n_restarts >= restarts - 1
    # With the factor 0.99 the test is f(x, d) ≤ 0.99c·f(x, v)
    r99, events99 = spy_run_p3(f, Jf, x0, quiet_p3(; beta, sufficient_descent_factor=0.99))
    @test converged(r99) && check_events_p3(r99, events99, 0.4, 0.1, 0.99)
end

@testset "ConjugateGradient $beta: properties of the events ($name)" for beta in tested_p3,
        (name, (f, Jf, x0)) in ("JOS1" => jos1_p3, "three" => three_p3, "Rosenbrock" => rosenbrock_p3,
                                "pair" => pair_p3)
    for T in (Float64, Float32), c in (0.4, 0.1, 0.9), factor in (1, 0.99), inner_upper in (:inner, :outer)
        linesearch = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10, inner_upper=inner_upper)
        r, events = spy_run_p3(f, Jf, T.(x0), quiet_p3(; beta, sufficient_descent=c, sufficient_descent_factor=factor,
                                                       max_iter=500); linesearch)
        @test check_events_p3(r, events, T(c), T(0.1), T(factor))
        @test r.status in (:optimality_tolerance, :line_search_failure, :max_iter)
    end
end

# Scalar conjugate gradient method (m = 1) with the sufficient descent test: d = -g + βdₖ₋₁, with
# the Wolfe search with an upper tolerance called directly and the trial steps of the solver.
# `beta(gg, gpg, gpgp, gd, gd_prev)` receives ‖gₖ‖², gₖ₋₁ᵀgₖ, ‖gₖ₋₁‖², gₖᵀdₖ₋₁ and gₖ₋₁ᵀdₖ₋₁.
# Inner products are a row times a vector, as a 1 × n Jacobian times a vector.
rowdot_p3(a, b) = only(reshape(a, 1, :) * b)
function scalar_cg_p3(f, g, x0::AbstractVector{T}, beta; c, factor, max_iter) where {T}
    spec = MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH
    maxstep, opt_tol = T(spec.maxstep), 5sqrt(eps(T))
    x, F, gx = copy(x0), [f(x0)], g(x0)
    vd!(Fy, Dy, y, d) = (Fy[1] = f(y); Dy[1] = rowdot_p3(g(y), d); nothing)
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
        gd = rowdot_p3(gx, d)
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
            gg, gd_new = rowdot_p3(g_new, g_new), rowdot_p3(g_new, d)
            β = beta(gg, rowdot_p3(gx, g_new), rowdot_p3(gx, gx), gd_new, gd)
            restart = !(gg > 0 && isfinite(β))
            restart && break
            β = max(β, zero(T))
            d_new = -g_new + β * d
            slope = rowdot_p3(g_new, d_new)
            restart = !isfinite(slope)
            (restart || slope <= factor * c * -gg) && break
            upper_tol = min(T(0.75) * (1 - c) * gg / β, gd_new / 2)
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
# A denominator that is not positive gives NaN, which restarts
prp_p3(gg, gpg, gpgp, gd, gd_prev) = gpgp > 0 ? (gg - gpg) / gpgp : oftype(gg, NaN)
hs_p3(gg, gpg, gpgp, gd, gd_prev) = gd - gd_prev > 0 ? (gg - gpg) / (gd - gd_prev) : oftype(gg, NaN)

@testset "ConjugateGradient $beta with m = 1 against the scalar recurrence ($name, c = $c, factor = $factor)" for beta in tested_p3,
        (name, f, g, x0) in (("Rosenbrock", rosen_p3, grosen_p3, [-1.2, 1.0]),
                             ("quadratic", x -> dot(x, exp10.(range(0, 3; length=8)) .* x) / 2 - sum(x),
                              x -> exp10.(range(0, 3; length=8)) .* x .- 1, fill(1.0, 8))),
        c in (0.4, 0.9, 1.0), factor in (1.0, 0.99)
    for T in (Float64, Float32)
        fT(x) = T(f(x))
        gT(x) = T.(g(x))
        ref = scalar_cg_p3(fT, gT, T.(x0), beta === :PRPplus ? prp_p3 : hs_p3; c=T(c), factor=T(factor), max_iter=2000)
        r = ConjugateGradient(x -> [fT(x)], x -> reshape(gT(x), 1, :), T.(x0),
                              quiet_p3(; beta, sufficient_descent=c, sufficient_descent_factor=factor,
                                       store_level=:medium, max_iter=2000))
        @test r.status === ref.status && r.iter == length(ref.xs) - 1
        @test (r.n_restarts, r.n_repeated_searches) == (ref.nres, ref.nrep)
        @test length(r.x_trace) == length(ref.xs)
        @test all(k -> isapprox(r.x_trace[k], ref.xs[k]; rtol=T === Float64 ? 1e-12 : 1f-5), eachindex(ref.xs))
        T === Float64 && @test converged(r)
    end
end
