using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Test

# Unit tests of the Hager–Zhang β rules of ConjugateGradient, truncated at a negative bound (:HZ)
# and at zero (:HZplus): validation, defaults, β by hand and on a grid, the sufficient descent
# test, the correction of a negative β, the line search repeated with an upper tolerance, runs and
# the scalar case m = 1.

const rules_p5 = (:HZ, :HZplus)
rosen_p5(x) = 100(x[2] - x[1]^2)^2 + (1 - x[1])^2
grosen_p5(x) = [-400x[1] * (x[2] - x[1]^2) - 2(1 - x[1]), 200(x[2] - x[1]^2)]
Dp5 = [1.0, 10.0, 100.0]
jos1_p5 = (x -> [sum(abs2, x) / length(x), sum(abs2, x .- 2) / length(x)],
           x -> vcat(2x' / length(x), 2(x .- 2)' / length(x)), [3.0, -1.0, 0.5, 2.5, -2.0])
three_p5 = (x -> [dot(Dp5, (x .- 1) .^ 2), dot(reverse(Dp5), x .^ 2), sum(abs2, x .+ 1) + x[1]^4],
            x -> vcat((2Dp5 .* (x .- 1))', (2reverse(Dp5) .* x)', (2(x .+ 1) .+ [4x[1]^3, 0, 0])'),
            [2.0, -1.5, 0.7])
rosenbrock_p5 = (x -> [rosen_p5(x)], x -> reshape(grosen_p5(x), 1, :), [-1.2, 1.0])
# Rosenbrock's function against a convex quadratic
pair_p5 = (x -> [rosen_p5(x), sum(abs2, x .- 2)], x -> vcat(grosen_p5(x)', 2(x .- 2)'), [-1.2, 1.0])
# A quartic against a chain of products, both nonquadratic
function chain_jacobian_p5(x)
    g = x ./ 5
    for i in 1:length(x)-1
        r = 2(x[i] * x[i+1] - 1)
        g[i] += r * x[i+1]
        g[i+1] += r * x[i]
    end
    return vcat((4(x .- 1) .^ 3 .+ 2x)', g')
end
chain_p5 = (x -> [sum((x .- 1) .^ 4 .+ x .^ 2),
                  sum(i -> (x[i] * x[i+1] - 1)^2, 1:length(x)-1) + sum(abs2, x) / 10],
            chain_jacobian_p5, [2.0, -1.0, 1.5, 0.5, -0.5])
problems_p5 = ("JOS1" => jos1_p5, "three" => three_p5, "Rosenbrock" => rosenbrock_p5, "pair" => pair_p5,
               "chain" => chain_p5)
quiet_p5(; kw...) = ConjugateGradient_options(; verbose=0, kw...)
hz_rule_p5(::Type{T}; mu=1, eta=0.01, c=0.4, factor=1) where {T} = MOSolvers._HZRule(T(mu), T(eta), T(c), T(factor))
hzplus_rule_p5(::Type{T}; mu=1, c=0.4, factor=1) where {T} = MOSolvers._HZplusRule(T(mu), T(c), T(factor))

# Observation of a run: `SpyRule_p5` records every sufficient descent test, with the products
# recomputed here, and `SpySearch_p5` every line search. `spy_run_p5` is `ConjugateGradient`
# with the two observers.
struct SpyRule_p5{R}
    rule::R
    events::Vector{Any}
end
MOSolvers._conjugate_direction!(state::MOSolvers.ConjugateGradientState, spy::SpyRule_p5, first::Bool) =
    MOSolvers._conjugate_direction!(state, spy.rule, first)
function MOSolvers._prepare_direction!(state, spy::SpyRule_p5)
    verdict = MOSolvers._prepare_direction!(state, spy.rule)
    f(J, u) = maximum(J * u)
    push!(spy.events, (; kind=:test, verdict, beta=state.beta, JF=copy(state.JF), v=copy(state.v),
                       d_prev=copy(state.d_prev), d=copy(state.d), fxv=f(state.JF, state.v),
                       fxprevv=f(state.JF_prev, state.v), fxvprev=f(state.JF, state.v_prev),
                       fxprevvprev=f(state.JF_prev, state.v_prev), fdprev=state.fdprev,
                       theta_prev=state.theta_dir_prev, norm_dprev=norm(state.d_prev), norm_vprev=norm(state.v_prev),
                       upper_tol=state.upper_tol, alpha=state.alpha_prev, x_prev=copy(state.x_prev),
                       prepared=state.prepared, restart=state.restart))
    return verdict
end
struct SpySpec_p5{W}
    spec::W
    events::Vector{Any}
    minstep::Float64
    maxstep::Float64
end
struct SpySearch_p5{S}
    search::S
    events::Vector{Any}
end
MOSolvers.configure_conjugate_gradient_linesearch(spy::SpySpec_p5, F!, evaluator, ::Type{T}, n::Integer,
                                                  m::Integer) where {T<:AbstractFloat} =
    SpySearch_p5(MOSolvers.configure_conjugate_gradient_linesearch(spy.spec, F!, evaluator, T, n, m), spy.events)
function MOSolvers._cg_linesearch!(state::MOSolvers.ConjugateGradientState, spy::SpySearch_p5, alpha0; upper_tol=nothing)
    r = MOSolvers._cg_linesearch!(state, spy.search, alpha0; upper_tol)
    push!(spy.events, (; kind=:search, upper_tol, alpha0, status=r.status, alpha=r.alpha, nfev=r.nfev,
                       fd=maximum(r.D_trial), theta=maximum(state.slopes), x=copy(state.x)))
    return r
end
function spy_run_p5(f, Jf, x0::Vector{T}, options; linesearch=nothing) where {T}
    params = MOSolvers._convert_conjugate_gradient_options(T, options)
    spec = MOSolvers._conjugate_gradient_linesearch(linesearch, params)
    MOSolvers.check_conjugate_gradient_linesearch(spec, params)
    events = Any[]
    rule = SpyRule_p5(MOSolvers._conjugate_gradient_rule(params, spec), events)
    F0 = T.(f(x0))
    result = MOSolvers.OptimResult(copy(x0), fill(T(NaN), length(F0)))
    result.n_f_evals = 1
    f!(F, y) = (result.n_f_evals += 1; F .= f(y); F)
    Jf!(J, y) = (result.n_Jf_evals += 1; J .= Jf(y); J)
    MOSolvers._ConjugateGradient_optimize!(result, f!, Jf!, F0, params, rule, MOSolvers.noop_callback;
                                           linesearch=SpySpec_p5(spec, events, Float64(spec.minstep), Float64(spec.maxstep)))
    return result, events
end

@testset "ConjugateGradient HZ and HZ+: options are validated before any evaluation" begin
    for beta in rules_p5, kw in ((; hz_mu=0.25), (; hz_mu=1 // 4), (; hz_mu=0), (; hz_mu=-1), (; hz_mu=NaN), (; hz_mu=Inf),
                                 (; beta_factor=1), (; beta_factor=0.98), (; tau=1.02), (; sufficient_descent=0),
                                 (; sufficient_descent=1.5), (; sufficient_descent_factor=0),
                                 (; sufficient_descent_factor=1.01))
        @test_throws ArgumentError ConjugateGradient_options(; beta, kw...)
    end
    for hz_eta in (0, -0.01, NaN, Inf)
        @test_throws "`hz_eta` must be `nothing` or a finite positive" ConjugateGradient_options(; beta=:HZ, hz_eta)
    end
    @test_throws "greater than 1/4" ConjugateGradient_options(beta=:HZ, hz_mu=0.25)
    @test_throws "`beta = :HZplus` takes only `hz_mu`" ConjugateGradient_options(beta=:HZplus, hz_eta=0.01)
    @test_throws "`beta = :HZ` takes only `hz_mu`, `hz_eta`" ConjugateGradient_options(beta=:HZ, tau=2)
    for beta in (:DY, :CD, :mDY, :PRPplus, :HSplus, :FR), kw in ((; hz_mu=1), (; hz_eta=0.01))
        @test_throws "takes only `hz_mu`" ConjugateGradient_options(; beta, kw...)
    end
    for beta in (:hz, :HZPlus, :hzplus, Symbol("HZ+"), :HagerZhang)
        @test_throws "`beta` must be one of" ConjugateGradient_options(; beta)
    end
    for beta in rules_p5, kw in ((;), (; hz_mu=2), (; hz_mu=0.26), (; hz_mu=1 // 2), (; sufficient_descent=1),
                                 (; sufficient_descent_factor=0.99),
                                 (; hz_mu=2, sufficient_descent=0.1, sufficient_descent_factor=1 // 2))
        @test ConjugateGradient_options(; beta, kw...) isa MOSolvers.ConjugateGradientOptions
    end
    for hz_eta in (1, 0.4, 1 // 100, 1e10)
        @test ConjugateGradient_options(; beta=:HZ, hz_eta).hz_eta == hz_eta
    end
    calls = Ref(0)
    evalf(x) = (calls[] += 1; [x[1]^2 / 2])
    evalJf(x) = (calls[] += 1; reshape([x[1]], 1, 1))
    # Values accepted in Float64 whose conversion to Float32 is not
    for (T_only, message) in (((; hz_mu=0.25 + 1e-12), "greater than 1/4"), ((; hz_mu=1e50), "greater than 1/4"),
                              ((; hz_eta=1e-50), "finite positive"), ((; hz_eta=1e50), "finite positive"))
        @test ConjugateGradient_options(; beta=:HZ, T_only...) isa MOSolvers.ConjugateGradientOptions
        @test_throws message ConjugateGradient(evalf, evalJf, [2.0f0], quiet_p5(; beta=:HZ, T_only...))
    end
    for beta in rules_p5
        for linesearch in (Wolfe(), Wolfe(condition=:strong), Wolfe(condition=:standard))
            @test_throws "`beta = :$beta` requires the Wolfe conditions with an upper tolerance" ConjugateGradient(
                evalf, evalJf, [2.0], quiet_p5(; beta); linesearch)
        end
        @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0], quiet_p5(; beta); linesearch=BackTracking())
    end
    @test calls[] == 0
    for T in (Float64, Float32), beta in rules_p5, linesearch in (nothing, Wolfe(condition=:tolerance))
        @test converged(ConjugateGradient(evalf, evalJf, T[2], quiet_p5(; beta); linesearch))
    end
end

@testset "ConjugateGradient HZ and HZ+: defaults of the parameters and of the line search" begin
    params(T; kw...) = MOSolvers._convert_conjugate_gradient_options(T, ConjugateGradient_options(; kw...))
    tolerance = MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH
    rule(T; kw...) = MOSolvers._conjugate_gradient_rule(params(T; kw...), tolerance)
    for T in (Float64, Float32)
        @test rule(T; beta=:HZ) === MOSolvers._HZRule{T}(1, T(0.01), T(0.4), 1)
        @test rule(T; beta=:HZplus) === MOSolvers._HZplusRule{T}(1, T(0.4), 1)
        kw = (; hz_mu=2, sufficient_descent=0.25, sufficient_descent_factor=0.99)
        @test rule(T; beta=:HZ, hz_eta=0.4, kw...) === MOSolvers._HZRule{T}(2, T(0.4), T(0.25), T(0.99))
        @test rule(T; beta=:HZplus, kw...) === MOSolvers._HZplusRule{T}(2, T(0.25), T(0.99))
        for beta in rules_p5
            @test rule(T; beta) isa MOSolvers._TestedRule
            @test MOSolvers._conjugate_gradient_linesearch(nothing, params(T; beta)) === tolerance
            header = MOSolvers._solver_header_pairs(params(T; beta))
            @test ("Beta (β)" => string(beta)) in header && ("Suff. Descent (c)" => "0.4") in header
            @test ("Beta Parameter (μ)" => "1") in header
            @test (("Truncation (η)" => "0.01") in header) == (beta === :HZ)
            @test ("Beta Parameter (μ)" => "2.00e+00") in MOSolvers._solver_header_pairs(params(T; beta, hz_mu=2))
        end
        for beta in (:DY, :CD, :mDY, :PRPplus, :HSplus, :FR)
            header = MOSolvers._solver_header_pairs(params(T; beta))
            @test !any(p -> first(p) in ("Beta Parameter (μ)", "Truncation (η)"), header)
        end
    end
end

@testset "ConjugateGradient: β of Hager–Zhang" begin
    beta = MOSolvers._conjugate_beta
    quotient = MOSolvers._hager_zhang_beta
    for T in (Float64, Float32)
        # Arguments: f(x, v), f(x_prev, v), f(x, v_prev), f(x_prev, v_prev), f(x, d_prev), f(x_prev, d_prev).
        # τ₁ = 2 + 1 = 3, τ₃ = 1 + 4 = 5, Δ = 1 + 3 = 4: β = (3 - μ·1·8/4)/4
        args = T.((-2, 1, 1, -4, 1, -3))
        @test quotient(T(1), args...) === (T(0.25), true)
        @test quotient(T(2), args...) === (T(-0.25), true)
        @test quotient(T(0.5), args...) === (T(0.5), true)
        # τ₁ = 2 - 6 = -4, τ₃ = 5, Δ = 4: β = (-4 - 1/4)/4
        negative = T.((-2, -6, 1, -4, 1, -3))
        @test quotient(T(1), negative...) === (T(-1.0625), true)
        # Truncation of :HZ at -1/(‖d_prev‖·min(η, ‖v_prev‖)) and of :HZplus at zero
        hz, hzplus = hz_rule_p5(T; eta=0.5), hzplus_rule_p5(T)
        @test beta(hz, args..., T(4), T(8)) === (T(0.25), true)
        @test beta(hz, negative..., T(4), T(8)) === (T(-0.5), true)        # -1/(4·0.5)
        @test beta(hz, negative..., T(4), T(0.25)) === (T(-1), true)       # -1/(4·0.25)
        @test beta(hz, negative..., T(1), T(8)) === (T(-1.0625), true)     # bound -2
        @test beta(hz_rule_p5(T; eta=4), negative..., T(1), T(8)) === (T(-0.25), true)
        @test beta(hzplus, args...) === (T(0.25), true)
        @test beta(hzplus, negative...) === (zero(T), true)
        @test beta(hzplus_rule_p5(T; mu=2), args...) === (zero(T), true)
        # c and its factor do not enter
        @test beta(hz_rule_p5(T; eta=0.5, c=1, factor=0.5), negative..., T(4), T(8)) === (T(-0.5), true)
        # A bound that overflows does not truncate
        @test beta(hz, negative..., floatmin(T), floatmin(T)) === (T(-1.0625), true)
        # f(x, v) or the denominator without the right sign, or a nonfinite quotient: restart
        for bad in ((0, 1, 1, -4, 1, -3), (1, 1, 1, -4, 1, -3), (NaN, 1, 1, -4, 1, -3), (-2, 1, 1, -4, -3, -3),
                    (-2, 1, 1, -4, -4, -3), (-2, 1, 1, -4, NaN, -3), (-2, NaN, 1, -4, 1, -3), (-2, 1, Inf, -4, 1, -3),
                    (-Inf, 1, 1, -4, 1, -3))
            @test quotient(T(1), T.(bad)...) === (zero(T), false)
            @test beta(hz, T.(bad)..., T(4), T(8)) === (zero(T), false)
            @test beta(hzplus, T.(bad)...) === (zero(T), false)
        end
        @test quotient(T(1), -floatmax(T), T(0), T(0), T(-1), floatmin(T), -floatmin(T)) === (zero(T), false)
        # Grid, against the scalar form with one objective: with gradients g_prev and g and y = g - g_prev,
        # β = (y - μ·d_prev·‖y‖²/(d_prevᵀy))ᵀg/(d_prevᵀy)
        for mu in T[0.3, 1, 2], a in T[-2, 0.5, 3], b in T[-1, 0.25, 4], t in T[0.5, 1, 1.5]
            gp, g, d = T[1, 2, -1], T[a, b, 1], T[-1, -3, t]
            y = g - gp
            dot(d, y) > 0.1 || continue
            reference = dot(y - mu * d * (dot(y, y) / dot(d, y)), g) / dot(d, y)
            values = (-dot(g, g), -dot(gp, g), -dot(g, gp), -dot(gp, gp), dot(g, d), dot(gp, d))
            scale = (norm(y) + mu * norm(d) * dot(y, y) / dot(d, y)) * norm(g) / dot(d, y)
            b1, valid = quotient(mu, values...)
            @test valid && isapprox(b1, reference; atol=64eps(T) * scale)
            bound = -1 / (norm(d) * min(T(0.01), norm(gp)))
            @test first(beta(hz_rule_p5(T; mu), values..., norm(d), norm(gp))) === max(b1, bound)
            @test first(beta(hzplus_rule_p5(T; mu), values...)) === max(b1, zero(T))
        end
    end
end

# A state at x with JF = I, so that f(x, u) = maximum(u): v = (-1, -2) gives f(x, v) = -1. With
# JF_prev = diag(1/2, 1/4) and v_prev = (-4, -8): f(x_prev, v) = -1/2, f(x, v_prev) = -4 and
# f(x_prev, v_prev) = -2, so τ₁ = 1/2 and τ₃ = -2.
function state_p5(::Type{T}; d_prev, fdprev, theta_prev=-1, v=[-1, -2]) where {T}
    s = MOSolvers.ConjugateGradientState(zeros(T, 2), zeros(T, 2))
    s.JF .= Matrix{T}(I, 2, 2)
    s.JF_prev .= [0.5 0; 0 0.25]
    s.v .= v; s.v_prev .= [-4, -8]; s.d_prev .= d_prev
    s.fdprev, s.theta_dir_prev, s.alpha_prev, s.restart = fdprev, theta_prev, T(0.5), false
    return s
end

@testset "ConjugateGradient HZ and HZ+: sufficient descent test" begin
    test = MOSolvers._direction_test
    for T in (Float64, Float32), factor in (one(T), T(0.99))
        threshold = factor * T(0.5) * T(-1)
        hz, hzplus = hz_rule_p5(T; c=0.5, factor), hzplus_rule_p5(T; c=0.5, factor)
        function tested(rule, slopes; beta=0.75, fdprev=0.5)
            s = state_p5(T; d_prev=[0, 0], fdprev)
            s.work .= [-1, -2]; s.slopes .= slopes; s.beta = beta
            return test(rule, s), s.upper_tol
        end
        for rule in (hz, hzplus)
            @test tested(rule, [threshold, -3])[1] === :accept
            @test tested(rule, [nextfloat(threshold), -3])[1] === :redo
            # ε = min(-0.75(1 - c)·f(x, v)/β, f(x, d_prev)/2), with c and not ρc
            @test tested(rule, [-0.49, -3]) === (:redo, T(0.25))
            @test tested(rule, [3, -3]; fdprev=2) === (:redo, T(0.5))
            @test tested(rule, [-0.49, -3]; fdprev=eps(T)) === (:redo, eps(T) / 2)
            @test tested(rule, [-0.49, -3]; fdprev=prevfloat(eps(T)))[1] === :restart
            @test tested(rule, [NaN, -3])[1] === :restart
        end
        # A negative β: accepted when the direction passes the test, corrected when it fails
        @test tested(hz, [threshold, -3]; beta=-0.75)[1] === :accept
        verdict, upper_tol = tested(hz, [nextfloat(threshold), -3]; beta=-0.75)
        @test verdict === :correct && isnan(upper_tol)
        @test tested(hz, [NaN, -3]; beta=-0.75)[1] === :restart
    end
end

@testset "ConjugateGradient HZ and HZ+: the next direction from the buffers" begin
    prepare! = MOSolvers._prepare_direction!
    for T in (Float64, Float32), factor in (one(T), T(0.99))
        # Δ = 1/2 - (-1/2) = 1: β = 1/2 - μ·(1/2)·(-3/2)/1 = 5/4 with μ = 1
        s = state_p5(T; d_prev=[-1, 0.5], fdprev=0.5, theta_prev=-0.5)
        for rule in (hz_rule_p5(T; c=0.5, factor), hzplus_rule_p5(T; c=0.5, factor))
            @test prepare!(s, rule) === :accept && s.prepared && !s.restart
            @test s.beta === T(1.25) && s.d == T[-2.25, -1.375] && s.slopes == s.d && s.work == T[-1, -2]
        end
        # The same β with d_prev = (4, 0): d = (4, -2) fails, ε = min(0.375/1.25, 1/4)
        s = state_p5(T; d_prev=[4, 0], fdprev=0.5, theta_prev=-0.5)
        for rule in (hz_rule_p5(T; c=0.5, factor), hzplus_rule_p5(T; c=0.5, factor))
            @test prepare!(s, rule) === :redo && !s.prepared && !s.restart
            @test s.beta === T(1.25) && s.upper_tol === T(0.25)
        end
        # With f(x, d_prev) = -1/2, Δ = 1/2 and β = (1/2 + (1/2)(-3/2)/(1/2))/(1/2) = -2. For
        # d_prev = (-4, -1/2), d = (7, -1) fails the test, f(x, -d_prev) = 4 and the corrected
        # β = (1 - c)·(-1)/4 = -1/8 gives d = (-1/2, -31/16), with f(x, d) = c·f(x, v)
        s = state_p5(T; d_prev=[-4, -0.5], fdprev=-0.5)
        @test prepare!(s, hz_rule_p5(T; c=0.5, factor)) === :accept && s.prepared && !s.restart
        @test s.beta === T(-0.125) && s.d == T[-0.5, -1.9375] && s.slopes == s.d
        @test isnan(s.upper_tol)
        # The correction uses c, and not ρc
        s = state_p5(T; d_prev=[-4, -0.5], fdprev=-0.5)
        @test prepare!(s, hz_rule_p5(T; c=0.75, factor)) === :accept && s.beta === T(-0.0625)
        # The truncation comes before the test: with η = 1/2 and ‖d_prev‖ = 5, β = -1/(5/2)
        s = state_p5(T; d_prev=[-3, -4], fdprev=-0.5)
        @test first(MOSolvers._conjugate_beta(hz_rule_p5(T; eta=0.5), (s.work .= s.v; s))) === -inv(T(2.5))
        # With c = 1 the corrected β is zero and d = v, which is not a restart
        s = state_p5(T; d_prev=[-4, -0.5], fdprev=-0.5)
        @test prepare!(s, hz_rule_p5(T; c=1, factor)) === :accept && s.prepared && !s.restart
        @test s.beta == 0 && s.d == T[-1, -2]
        # :HZplus truncates the same β at zero: d = v, with no correction
        s = state_p5(T; d_prev=[-4, -0.5], fdprev=-0.5)
        @test prepare!(s, hzplus_rule_p5(T; c=0.5, factor)) === :accept && s.prepared
        @test s.beta === zero(T) && s.d == T[-1, -2]
        # Invalid β: f(x, v) not negative, or a denominator that is not positive
        for (v, theta_prev) in (([1, -2], -1), ([-1, -2], 0.5), ([-1, -2], 1)),
                rule in (hz_rule_p5(T; factor), hzplus_rule_p5(T; factor))
            s = state_p5(T; d_prev=[-1, 1], fdprev=0.5, v, theta_prev)
            @test prepare!(s, rule) === :restart && !s.prepared && s.restart && s.beta === zero(T)
        end
        # Correction refused: f(x, -d_prev) not positive, and a corrected β that overflows
        correct! = MOSolvers._correct_direction!
        for d_prev in ([4, 1], [0, 0], [NaN, 1])
            s = state_p5(T; d_prev, fdprev=-0.5)
            s.work .= s.v
            @test correct!(s, hz_rule_p5(T)) === :restart
        end
        s = state_p5(T; d_prev=[-nextfloat(zero(T)), 0], fdprev=-0.5)
        s.work .= s.v
        @test correct!(s, hz_rule_p5(T)) === :restart
    end
end

# Example 1 of Gonçalves and Prudente (2020): F₁ = (x₁² + x₂²)/2, F₂ = ((x₁ - 1)² - (x₂ + 1)²)/2,
# x⁰ = (1, 1) and the exact step α₀ = 1 give β₀ = -46/785 for every μ, with f(x¹, d¹) = 52/19625 > 0.
@testset "ConjugateGradient HZ: a negative β without descent is corrected" begin
    J(x) = [x[1] x[2]; x[1]-1 -(x[2]+1)]
    for T in (Float64, Float32), mu in (0.3, 1, 2), c in (0.1, 0.4, 0.9)
        x0 = T[1, 1]
        s = MOSolvers.ConjugateGradientState(copy(x0), zeros(T, 2))
        workspace = MOSolvers.SteepestDescentWorkspace{T}(2, 2)
        s.JF_prev .= J(x0)
        MOSolvers.steepest_descent_direction!(s.v_prev, s.JF_prev, workspace)
        s.d_prev .= s.v_prev
        s.x .= x0 .+ s.d_prev
        s.JF .= J(s.x)
        MOSolvers.steepest_descent_direction!(s.v, s.JF, workspace)
        s.fdprev, s.theta_dir_prev = maximum(s.JF * s.d_prev), maximum(s.JF_prev * s.d_prev)
        rule = hz_rule_p5(T; mu, eta=0.1, c)
        s.work .= s.JF * s.v
        raw, valid = MOSolvers._conjugate_beta(rule, s)
        @test valid && isapprox(raw, T(-46 / 785); rtol=1e3eps(T))
        @test isapprox(maximum(s.JF * (s.v + raw * s.d_prev)), T(52 / 19625); rtol=1e4eps(T))
        @test MOSolvers._prepare_direction!(s, rule) === :accept && s.prepared
        fxv = maximum(s.JF * s.v)
        @test s.beta ≈ (1 - T(c)) * fxv / maximum(s.JF * -s.d_prev)
        @test raw < s.beta < 0
        @test maximum(s.JF * s.d) <= T(c) * fxv * (1 - 1e3eps(T))
        # With β truncated at zero, d = v
        @test MOSolvers._prepare_direction!(s, hzplus_rule_p5(T; mu, c)) === :accept && s.d == s.v
    end
end

@testset "ConjugateGradient HZ and HZ+: no allocation and inferred types in the test of the direction" begin
    function allocations(s, rule)
        MOSolvers._prepare_direction!(s, rule); MOSolvers._correct_direction!(s, rule)
        return @allocated(MOSolvers._prepare_direction!(s, rule)) + @allocated(MOSolvers._direction_test(rule, s)) +
               @allocated(MOSolvers._conjugate_beta(rule, s)) + @allocated(MOSolvers._correct_direction!(s, rule))
    end
    for T in (Float64, Float32), rule in (hz_rule_p5(T; c=0.5), hzplus_rule_p5(T; c=0.5)),
            (d_prev, fdprev) in (([4, 0], 0.5), ([-4, -0.5], -0.5))
        s = state_p5(T; d_prev, fdprev)
        @test allocations(s, rule) == 0
        @test (@inferred MOSolvers._prepare_direction!(s, rule)) isa Symbol
        @test (@inferred MOSolvers._correct_direction!(s, rule)) isa Symbol
        @test (@inferred MOSolvers._direction_test(rule, s)) isa Symbol
        @test (@inferred MOSolvers._conjugate_beta(rule, s)) isa Tuple{T,Bool}
    end
end

@testset "ConjugateGradient HZ and HZ+: runs, contract and counters ($name, $beta)" for
        (name, (f, Jf, x0)) in problems_p5, beta in rules_p5
    for T in (Float64, Float32), hz_mu in (nothing, 2)
        nf, nJ = Ref(0), Ref(0)
        cf(x) = (nf[] += 1; f(x))
        cJ(x) = (nJ[] += 1; Jf(x))
        r = ConjugateGradient(cf, cJ, T.(x0), quiet_p5(; beta, hz_mu, store_level=:low))
        @test eltype(r.x) === T
        if T === Float64
            @test converged(r)
        else
            # In Float32 a run may reach the resolution of the objectives before the tolerance
            @test r.status in (:optimality_tolerance, :line_search_failure, :max_iter)
        end
        converged(r) && @test r.abs_theta < 5sqrt(eps(T))
        @test (r.n_f_evals, r.n_Jf_evals) == (nf[], nJ[]) && r.n_f_evals == r.n_Jf_evals
        @test 0 <= r.n_restarts < max(r.iter, 1)
        @test r.n_repeated_searches >= 0 && r.n_scaled_directions >= 0
        @test r.Fval == T.(f(r.x)) && r.F_init == T.(f(T.(x0))) && r.x_init == T.(x0)
        # A repeated search is not an iteration: one trace entry per iteration plus the initial point
        @test length(r.abs_theta_trace) == r.iter + 1
    end
end

# Properties of the events of a run: β is the truncated Hager–Zhang parameter, or its correction
# when it is negative and its direction fails the test; every accepted direction passes the test;
# every other failed test is followed by a search from the same point with the tolerance of the
# test; and the counters of the result agree with the events. Returns the outcome and the number
# of corrections.
function check_events_p5(r, events, beta::Symbol, mu::T, eta::T, c::T, c_2::T, factor::T=one(T)) where {T}
    tests = filter(e -> e.kind === :test, events)
    searches = filter(e -> e.kind === :search, events)
    ok, corrections = true, 0
    for e in tests
        delta = e.fdprev - e.theta_prev
        tau_1, tau_3 = e.fxprevv - e.fxv, e.fxvprev - e.fxprevvprev
        raw = (tau_1 - mu * e.fdprev * (tau_1 + tau_3) / delta) / delta
        if !(e.fxv < 0 && delta > 0 && isfinite(raw))
            ok &= e.verdict === :restart && e.beta == 0
            continue
        end
        raw = max(raw, beta === :HZ ? -1 / (e.norm_dprev * min(eta, e.norm_vprev)) : zero(T))
        beta === :HZplus && (ok &= e.beta >= 0)
        fxd = maximum(e.JF * (e.v .+ raw .* e.d_prev))
        slack = 64eps(T) * sum(abs, e.JF) * (norm(e.v) + abs(raw) * e.norm_dprev)
        if isapprox(e.beta, raw; rtol=8eps(T)) && !(e.verdict === :accept && fxd > factor * c * e.fxv + slack)
            e.verdict === :accept && (ok &= e.prepared && !e.restart && fxd <= factor * c * e.fxv + slack)
            e.verdict === :restart && (ok &= e.restart && !e.prepared && fxd > factor * c * e.fxv - slack)
            if e.verdict === :redo
                ok &= !e.prepared && !e.restart && fxd > factor * c * e.fxv - slack
                ok &= eps(T) / 2 <= e.upper_tol <= e.fdprev / 2 && e.beta > 0
            end
        else
            # Correction: same point, smaller |β| up to rounding, and a direction that satisfies the test with c
            corrections += 1
            ok &= beta === :HZ && raw < 0 && fxd > factor * c * e.fxv - slack
            fxmd = maximum(e.JF * -e.d_prev)
            ok &= isapprox(e.beta, (1 - c) * e.fxv / fxmd; rtol=8eps(T)) && raw * fxmd - slack <= e.beta * fxmd <= 0
            ok &= e.verdict === :accept && e.prepared && !e.restart
            ok &= maximum(e.JF * e.d) <= c * e.fxv + slack && maximum(e.JF * e.d) < 0
        end
    end
    for (k, e) in enumerate(events)
        if e.kind === :test && e.verdict === :redo
            # The next event is the repeated search: same point, tolerance of the test, rejected step first
            s = events[k+1]
            ok &= s.kind === :search && s.upper_tol === e.upper_tol && s.alpha0 === e.alpha && s.x == e.x_prev
        elseif e.kind === :test && e.verdict === :accept && k < length(events)
            # The next event is the search of the next iteration, without an upper tolerance
            ok &= events[k+1].kind === :search && events[k+1].upper_tol === nothing
        elseif e.kind === :search && e.upper_tol !== nothing
            ok &= events[k-1].kind === :test && events[k-1].verdict === :redo
            e.status === :success && (ok &= c_2 * e.theta <= e.fd <= e.upper_tol && e.alpha < e.alpha0)
        end
    end
    repeated = count(e -> e.upper_tol !== nothing, searches)
    ok &= r.n_repeated_searches == repeated == count(e -> e.verdict === :redo, tests)
    ok &= r.n_f_evals == r.n_Jf_evals == 1 + sum(e -> e.nfev, searches; init=0)
    # The run ends inside an iteration when a search fails or its trial point is x
    ok &= r.iter <= length(searches) - repeated <= r.iter + 1
    return ok, corrections
end

@testset "ConjugateGradient HZ and HZ+: properties of the events ($name, $beta)" for
        (name, (f, Jf, x0)) in problems_p5, beta in rules_p5
    for T in (Float64, Float32), mu in (1, 2), c in (0.4, 0.1, 0.9, 1), factor in (1, 0.99), inner_upper in (:inner, :outer)
        linesearch = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10, inner_upper=inner_upper)
        options = quiet_p5(; beta, hz_mu=mu, sufficient_descent=c, sufficient_descent_factor=factor, max_iter=300)
        r, events = spy_run_p5(f, Jf, T.(x0), options; linesearch)
        ok, corrections = check_events_p5(r, events, beta, T(mu), T(0.01), T(c), T(0.1), T(factor))
        @test ok
        beta === :HZplus && @test corrections == 0
        c == 1 && @test r.n_repeated_searches == 0
        @test r.status in (:optimality_tolerance, :line_search_failure, :max_iter)
    end
end

@testset "ConjugateGradient HZ and HZ+: the observers see the correction and the repeated search" begin
    # With the default options, some direction of this run is corrected
    f, Jf, x0 = three_p5
    r, events = spy_run_p5(f, Jf, x0, quiet_p5(beta=:HZ))
    ok, corrections = check_events_p5(r, events, :HZ, 1.0, 0.01, 0.4, 0.1)
    @test converged(r) && ok && corrections > 0
    # Whether one run repeats a search depends on its rounding, so this is asked of the set of runs
    for beta in rules_p5
        options = quiet_p5(; beta, sufficient_descent=0.9, store_level=:medium)
        repeated, accepted, corrected = 0, 0, 0
        for (f, Jf, x0) in (pair_p5, chain_p5, rosenbrock_p5)
            r, events = spy_run_p5(f, Jf, x0, options)
            # The observers do not change the run
            plain = ConjugateGradient(f, Jf, x0, options)
            @test r.x_trace == plain.x_trace && r.Fval == plain.Fval && r.status === plain.status
            @test (r.iter, r.n_f_evals, r.n_restarts, r.n_repeated_searches) ==
                  (plain.iter, plain.n_f_evals, plain.n_restarts, plain.n_repeated_searches)
            ok, corrections = check_events_p5(r, events, beta, 1.0, 0.01, 0.9, 0.1)
            tests = filter(e -> e.kind === :test, events)
            @test converged(r) && ok
            repeated += r.n_repeated_searches
            accepted += count(k -> tests[k].verdict === :redo && tests[k+1].verdict === :accept, 1:length(tests)-1)
            corrected += corrections
        end
        @test repeated > 0 && accepted > 0
        @test (corrected > 0) == (beta === :HZ)
    end
end

# Scalar Hager–Zhang method (m = 1): d = -g + βd_prev with y = g - g_prev and
# β = max((yᵀg - μ‖y‖²·d_prevᵀg/(d_prevᵀy))/(d_prevᵀy), bound), where the bound is
# -1/(‖d_prev‖·min(η, ‖g_prev‖)) or zero. The Wolfe search is called directly, with the trial steps of
# the solver. With `c === nothing` there is no test of the direction and every search has the
# standard Wolfe conditions; otherwise the test, the correction and the repeated search of the
# solver are written for one objective. Inner products are a row times a vector, as a 1 × n
# Jacobian times a vector, and yᵀg and ‖y‖² are expanded in them.
rowdot_p5(a, b) = only(reshape(a, 1, :) * b)
function scalar_hz_p5(f, g, x0::AbstractVector{T}; plus, mu, eta, c, max_iter) where {T}
    spec = MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH
    maxstep, opt_tol = T(spec.maxstep), 5sqrt(eps(T))
    x, F, gx = copy(x0), [f(x0)], g(x0)
    vd!(Fy, Dy, y, d) = (Fy[1] = f(y); Dy[1] = rowdot_p5(g(y), d); nothing)
    ls = configure_linesearch(spec, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = vd!)
    xs, nres, nrep, ncor, nneg, k = [copy(x)], 0, 0, 0, 0, 0
    finish(status) = (; status, xs, nres, nrep, ncor, nneg)
    d, restart, alpha_prev, gd_prev = -gx, false, zero(T), zero(T)
    while true
        dot(gx, gx) / 2 < opt_tol && return finish(:optimality_tolerance)
        k >= max_iter && return finish(:max_iter)
        if restart
            d = -gx
            nres += 1
        end
        gd = rowdot_p5(gx, d)
        alpha0 = k == 0 ? min(inv(norm(d)), maxstep) :
                 min(max(alpha_prev * gd_prev / gd, T(1e-2)), T(1e2), maxstep)
        upper_tol = nothing
        local r, x_new, F_new, g_new
        d_new = d   # replaced below unless the new point ends the run or restarts
        while true
            r = perform_linesearch!(ls, x, d, F; slopes=[gd], alpha0, upper_tol)
            (r.status === :failure || (r.status === :warning && r.x_trial == x)) && return finish(:line_search_failure)
            x_new, F_new, g_new = copy(r.x_trial), copy(r.F_trial), g(r.x_trial)
            restart = r.status === :warning
            (restart || dot(g_new, g_new) / 2 < opt_tol) && break
            gg, slope_prev = rowdot_p5(g_new, g_new), rowdot_p5(g_new, d)
            yd = slope_prev - gd
            yg = gg - rowdot_p5(gx, g_new)
            yy = yg + (rowdot_p5(gx, gx) - rowdot_p5(g_new, gx))
            β = (yg - mu * slope_prev * yy / yd) / yd
            restart = !(yd > 0 && isfinite(β))
            restart && break
            β = max(β, plus ? zero(T) : -1 / (norm(d) * min(eta, norm(gx))))
            nneg += β < 0
            d_new = -g_new + β * d
            c === nothing && break
            slope = rowdot_p5(g_new, d_new)
            slope <= c * -gg && break
            if β < 0
                d_new = -g_new + ((1 - c) * gg / slope_prev) * d
                ncor += 1
                break
            end
            upper_tol = min(T(0.75) * (1 - c) * gg / β, slope_prev / 2)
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

scalar_p5 = ("Rosenbrock" => (rosen_p5, grosen_p5, [-1.2, 1.0]),
             "quadratic" => (x -> dot(x, exp10.(range(0, 3; length=8)) .* x) / 2 - sum(x),
                             x -> exp10.(range(0, 3; length=8)) .* x .- 1, fill(1.0, 8)))

# With c ≤ 1 - 1/(4μ) the direction of one objective always satisfies the test (Gonçalves and Prudente,
# 2020, Remark 2), so the method is the scalar one with the standard Wolfe conditions.
@testset "ConjugateGradient HZ and HZ+ with m = 1 against the scalar method ($name, $beta, μ = $mu, c = $c)" for
        (name, (f, g, x0)) in scalar_p5, beta in rules_p5, (mu, c) in ((1.0, 0.4), (1.0, 0.7), (2.0, 0.4), (2.0, 0.85))
    for T in (Float64, Float32)
        fT(x) = T(f(x))
        gT(x) = T.(g(x))
        ref = scalar_hz_p5(fT, gT, T.(x0); plus=beta === :HZplus, mu=T(mu), eta=T(0.01), c=nothing, max_iter=2000)
        options = quiet_p5(; beta, hz_mu=mu, sufficient_descent=c, store_level=:medium, max_iter=2000)
        r = ConjugateGradient(x -> [fT(x)], x -> reshape(gT(x), 1, :), T.(x0), options)
        @test r.status === ref.status && r.iter == length(ref.xs) - 1
        @test r.n_repeated_searches == 0 && r.n_restarts == ref.nres
        @test length(r.x_trace) == length(ref.xs)
        @test all(k -> isapprox(r.x_trace[k], ref.xs[k]; rtol=T === Float64 ? 1e-12 : 1f-5), eachindex(ref.xs))
        T === Float64 && @test converged(r)
        T === Float64 && beta === :HZ && name == "Rosenbrock" && @test ref.nneg > 0
    end
end

# With c > 1 - 1/(4μ) the test may fail, and the correction and the repeated search are used.
@testset "ConjugateGradient HZ and HZ+ with m = 1 and c > 1 - 1/(4μ) ($name, $beta, c = $c)" for
        (name, (f, g, x0)) in scalar_p5, beta in rules_p5, c in (0.9, 0.99, 1.0)
    for T in (Float64, Float32)
        fT(x) = T(f(x))
        gT(x) = T.(g(x))
        ref = scalar_hz_p5(fT, gT, T.(x0); plus=beta === :HZplus, mu=one(T), eta=T(0.01), c=T(c), max_iter=2000)
        options = quiet_p5(; beta, sufficient_descent=c, store_level=:medium, max_iter=2000)
        r = ConjugateGradient(x -> [fT(x)], x -> reshape(gT(x), 1, :), T.(x0), options)
        @test r.status === ref.status && r.iter == length(ref.xs) - 1
        @test (r.n_restarts, r.n_repeated_searches) == (ref.nres, ref.nrep)
        @test length(r.x_trace) == length(ref.xs)
        @test all(k -> isapprox(r.x_trace[k], ref.xs[k]; rtol=T === Float64 ? 1e-12 : 1f-5), eachindex(ref.xs))
        T === Float64 && @test converged(r)
        T === Float64 && beta === :HZ && name == "Rosenbrock" && c == 0.99 && @test ref.ncor > 0 && ref.nrep > 0
    end
end
