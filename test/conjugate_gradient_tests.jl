using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Test

# Unit tests of ConjugateGradient (β of Dai–Yuan): validation, defaults, β, direction and restart,
# line-search outcomes, counters and the solver contract.

jos1_cg = (x -> [sum(abs2, x) / length(x), sum(abs2, x .- 2) / length(x)],
           x -> vcat(2x' / length(x), 2(x .- 2)' / length(x)), [3.0, -1.0, 0.5, 2.5, -2.0])
Dcg = [1.0, 10.0, 100.0]
three_cg = (x -> [dot(Dcg, (x .- 1) .^ 2), dot(reverse(Dcg), x .^ 2), sum(abs2, x .+ 1) + x[1]^4],
            x -> vcat((2Dcg .* (x .- 1))', (2reverse(Dcg) .* x)', (2(x .+ 1) .+ [4x[1]^3, 0, 0])'),
            [2.0, -1.5, 0.7])
rosenbrock_cg = (x -> [100(x[2] - x[1]^2)^2 + (1 - x[1])^2],
                 x -> [-400x[1] * (x[2] - x[1]^2) - 2(1 - x[1]) 200(x[2] - x[1]^2)], [-1.2, 1.0])
quiet_cg(; kw...) = ConjugateGradient_options(; verbose=0, kw...)
steepest(J) = -(J' * MOSolvers.steepest_descent_weights(J)[1])

# The first line search of a run, called directly: d = v(x0), α₀ = min(1/‖v‖, maxstep).
function first_search(f, Jf, x0::AbstractVector{T}, spec) where {T}
    J, F = T.(Jf(x0)), T.(f(x0))
    v = steepest(J)
    vd!(Fy, Dy, y, d) = (Fy .= f(y); Dy .= T.(Jf(y)) * d; nothing)
    ls = configure_linesearch(spec, (Fy, y) -> error("unused"), copy(x0), copy(F); value_derivative! = vd!)
    alpha0 = min(inv(norm(v)), T(spec.maxstep))
    return perform_linesearch!(ls, x0, v, F; slopes=J * v, alpha0)
end

@testset "ConjugateGradient: options and line search are validated before any evaluation" begin
    for kw in ((; beta=:fr), (; beta_factor=1.5), (; beta_factor=-0.1), (; beta_factor=NaN), (; max_iter=-1),
               (; opt_tol=-1.0), (; opt_tol=Inf), (; stationarity_norm=:l1), (; store_level=:all),
               (; print_interval=0), (; max_time=-1.0), (; initial_step_min=0.0), (; initial_step_min=1e2),
               (; initial_step_max=Inf), (; first_step=:one))
        @test_throws ArgumentError ConjugateGradient_options(; kw...)
    end
    calls = Ref(0)
    evalf(x) = (calls[] += 1; [x[1]^2 / 2])
    evalJf(x) = (calls[] += 1; reshape([x[1]], 1, 1))
    for linesearch in (BackTracking(), Wolfe(condition=:standard), Wolfe(minstep=0.05), :wolfe,
                       Wolfe(minstep=2, maxstep=3, initial_step=InitialStatic(alpha=2)))
        @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0], quiet_cg(); linesearch)
    end
    @test_throws ArgumentError ConjugateGradient(evalf, evalJf, [2.0],
                                                 quiet_cg(initial_step_min=2.5, initial_step_max=3.0);
                                                 linesearch=Wolfe(minstep=2, maxstep=3, initial_step=InitialStatic(alpha=2)))
    @test calls[] == 0
    @test converged(ConjugateGradient(evalf, evalJf, [2.0], quiet_cg()))
    for x0 in ([0.5], [2.0])  # ‖v(x₀)‖ ≤ 1: the two rules of the first step coincide; > 1: both converge
        a = ConjugateGradient(evalf, evalJf, x0, quiet_cg())
        b = ConjugateGradient(evalf, evalJf, x0, quiet_cg(first_step=:at_least_one))
        @test converged(a) && converged(b)
        x0[1] <= 1 && @test (a.x, a.iter) == (b.x, b.iter)
    end
    @test MOSolvers.CONJUGATE_GRADIENT_LINESEARCH isa Wolfe
    ls = MOSolvers.CONJUGATE_GRADIENT_LINESEARCH
    @test (ls.condition, ls.c_1, ls.c_2, ls.minstep, ls.maxstep) == (:strong, 1e-4, 0.1, 1e-15, 1e10)
end

@testset "ConjugateGradient: defaults of η and opt_tol in the element type" begin
    rule(T, ls; kw...) = MOSolvers._conjugate_gradient_rule(
        MOSolvers._convert_conjugate_gradient_options(T, ConjugateGradient_options(; kw...)), ls)
    for T in (Float64, Float32)
        eta = rule(T, Wolfe()).eta
        @test eta isa T && isapprox(eta, T(0.81); rtol=4eps(T))
        @test isapprox(rule(T, Wolfe(c_2=0.5)).eta, T(0.99 * 0.5 / 1.5); rtol=4eps(T))
        @test rule(T, Wolfe(); beta_factor=1).eta === one(T)
        @test rule(T, Wolfe(); beta_factor=0).eta === zero(T)
        params = MOSolvers._convert_conjugate_gradient_options(T, ConjugateGradient_options())
        @test params.opt_tol === 5 * sqrt(eps(T))
        @test MOSolvers._convert_conjugate_gradient_options(T, ConjugateGradient_options(opt_tol=1e-3)).opt_tol === T(1e-3)
        @test (params.max_iter, params.initial_step_min, params.initial_step_max) == (10000, T(1e-2), T(1e2))
    end
end

@testset "ConjugateGradient: β of Dai–Yuan" begin
    beta = MOSolvers._conjugate_beta
    rule = MOSolvers._DYRule(0.81)
    # β = η·(-f(x, v))/(f(x, d_prev) - f(x_prev, d_prev))
    @test beta(rule, -2.0, 0.5, -1.5) == (0.81 * 2.0 / 2.0, true)
    @test beta(MOSolvers._DYRule(1.0), -3.0, -0.5, -2.0) == (2.0, true)
    @test beta(MOSolvers._DYRule(0.0), -3.0, -0.5, -2.0) == (0.0, true)
    # Denominator not positive, negative or nonfinite β: restart
    @test beta(rule, -2.0, -1.5, -1.5) == (0.0, false)
    @test beta(rule, -2.0, -2.0, -1.5) == (0.0, false)
    @test beta(rule, -2.0, NaN, -1.5) == (0.0, false)
    @test beta(rule, 1.0, 0.5, -1.5) == (0.0, false)
    @test beta(rule, -Inf, 0.5, -1.5) == (0.0, false)
    @test beta(MOSolvers._DYRule(1.0), -1e10, 1e-308, -1e-308) == (0.0, false)
end

@testset "ConjugateGradient: direction, restart and descent test" begin
    direction! = MOSolvers._conjugate_direction!
    function state_with(; v, d_prev, fdprev, theta_prev, restart=false)
        s = MOSolvers.ConjugateGradientState(zeros(2), zeros(2))
        s.JF .= Matrix(1.0I, 2, 2)
        s.v .= v; s.d_prev .= d_prev
        s.fdprev, s.theta_dir_prev, s.restart = fdprev, theta_prev, restart
        return s
    end
    eta1 = MOSolvers._DYRule(1.0)
    # Conjugate direction: β = 0.5/0.9
    s = state_with(v=[-0.5, -0.5], d_prev=[-1.0, -1.0], fdprev=-0.1, theta_prev=-1.0)
    @test direction!(s, eta1, false) === :conjugate && !s.restart
    @test s.beta == 0.5 / 0.9 && s.d == [-0.5, -0.5] .+ s.beta .* [-1.0, -1.0] && s.slopes == s.d
    @test MOSolvers._direction_test(eta1, s) === :accept
    # First iteration: d = v
    s = state_with(v=[-0.5, -0.5], d_prev=[-1.0, -1.0], fdprev=-0.1, theta_prev=-1.0)
    @test direction!(s, eta1, true) === :first && s.d == s.v
    # Restart flagged by the previous iteration (line-search warning): d = v, β not computed
    s = state_with(v=[-0.5, -0.5], d_prev=[-1.0, -1.0], fdprev=NaN, theta_prev=NaN, restart=true)
    @test direction!(s, eta1, false) === :restart && s.d == s.v && s.restart
    # L2: denominator not positive
    s = state_with(v=[-0.5, -0.5], d_prev=[-1.0, -1.0], fdprev=-1.0, theta_prev=-0.5)
    @test direction!(s, eta1, false) === :restart && s.d == s.v && s.restart
    # L1: with a Jacobian that does not match f(x, d_prev) = -0.5, β = 1 gives d = (0.5, -3.5),
    # with a positive slope; the direction is reset to v.
    s = state_with(v=[-0.5, -0.5], d_prev=[1.0, -3.0], fdprev=-0.5, theta_prev=-1.0)
    @test direction!(s, eta1, false) === :restart && s.restart
    @test s.d == [-0.5, -0.5] && s.slopes == [-0.5, -0.5]
    # L1: β = 1e300 overflows d and its slopes
    s = state_with(v=[-0.5, -0.5], d_prev=[1e10, 0.0], fdprev=-5e-301, theta_prev=-1e-300)
    @test direction!(s, eta1, false) === :restart && s.d == s.v
    # v(x) itself is not a descent direction
    s = state_with(v=[1.0, 1.0], d_prev=[-1.0, -1.0], fdprev=-0.1, theta_prev=-1.0, restart=true)
    @test direction!(s, eta1, false) === :not_descent
    s = state_with(v=[0.0, 0.0], d_prev=[-1.0, -1.0], fdprev=-0.1, theta_prev=-1.0)
    @test direction!(s, eta1, false) === :not_descent
end

@testset "ConjugateGradient: runs, contract and counters ($name)" for (name, (f, Jf, x0)) in
        ("JOS1" => jos1_cg, "three" => three_cg, "Rosenbrock" => rosenbrock_cg)
    for T in (Float64, Float32), beta_factor in (nothing, 1.0), stationarity_norm in (:euclidean, :max)
        name == "three" && beta_factor == 1.0 && T === Float64 && continue  # slow by jamming
        nf, nJ = Ref(0), Ref(0)
        cf(x) = (nf[] += 1; f(x))
        cJ(x) = (nJ[] += 1; Jf(x))
        # The default opt_tol bounds ½‖v‖²; for the max-norm measure, a tolerance of the same scale.
        opt_tol = stationarity_norm === :euclidean ? 5sqrt(eps(T)) : sqrt(10sqrt(eps(T)))
        r = ConjugateGradient(cf, cJ, T.(x0), quiet_cg(; beta_factor, stationarity_norm, opt_tol, store_level=:low))
        if name == "three" && T === Float32
            # The run reaches the resolution of the objectives before the tolerance or close to it.
            # The rounding decides whether it converges (most runs with the default η) or a line
            # search ends at a trial point that it cannot distinguish from x (most runs with η = 1).
            @test eltype(r.x) === T
            if converged(r)
                @test r.abs_theta < opt_tol
            else
                @test r.status === :line_search_failure
                @test startswith(r.message, "Line search failed: The trial point is indistinguishable from x")
            end
        else
            @test converged(r) && r.abs_theta < opt_tol && eltype(r.x) === T
        end
        # One evaluation of F and JF per line-search trial plus the initial one; the accepted
        # step reuses the values and the Jacobian of its last trial.
        @test (r.n_f_evals, r.n_Jf_evals) == (nf[], nJ[])
        @test r.n_f_evals == r.n_Jf_evals
        @test 0 <= r.n_restarts < max(r.iter, 1)
        @test r.Fval == T.(f(r.x)) && r.F_init == T.(f(T.(x0))) && r.x_init == T.(x0)
        @test length(r.abs_theta_trace) == r.iter + 1
    end
end

@testset "ConjugateGradient: the first iteration and its counts" begin
    for (f, Jf, x0) in (jos1_cg, three_cg), T in (Float64, Float32)
        s = first_search(f, Jf, T.(x0), MOSolvers.CONJUGATE_GRADIENT_LINESEARCH)
        @test s.status === :success
        r = ConjugateGradient(f, Jf, T.(x0), quiet_cg(max_iter=1, opt_tol=0))
        @test r.iter == 1 && r.x == s.x_trial && r.Fval == s.F_trial
        @test r.n_f_evals == 1 + s.nfev && r.n_Jf_evals == 1 + s.ndev
    end
end

@testset "ConjugateGradient: the first trial step is not below the minstep of the line search" begin
    # ‖d₀‖ ≈ 1e16, so 1/‖d₀‖ is below the minstep of the default line searches, 1e-15.
    f(x) = [1e16 * x[1]^2 / 2 + x[2]^2 / 2]
    Jf(x) = [1e16 * x[1] x[2]]
    for beta in (:DY, :CD, :mDY, :PRPplus, :HSplus, :FR)
        search_condition = beta in (:PRPplus, :HSplus, :FR) ? :standard : nothing
        r = ConjugateGradient(f, Jf, [1.0, 1.0], quiet_cg(; beta, search_condition, max_iter=50))
        @test r.status === :max_iter
    end
end

@testset "ConjugateGradient: a line-search warning accepts the step and restarts" begin
    # maxstep = 1e-3 far from the solution: every search stops at :maximum_step, so the run is the
    # steepest descent method with the fixed step 1e-3 and every iteration after the first restarts.
    f, Jf, _ = jos1_cg
    x0 = [30.0, -10.0, 5.0, 25.0, -20.0]
    short = Wolfe(minstep=1e-15, maxstep=1e-3, initial_step=InitialStatic(alpha=1e-3))
    @test first_search(f, Jf, x0, short).reason === :maximum_step
    r = @test_logs (:warn, r"Line search warning") min_level=Base.CoreLogging.Warn match_mode=:any begin
        redirect_stdout(devnull) do
            ConjugateGradient(f, Jf, x0, ConjugateGradient_options(verbose=1, max_iter=10); linesearch=short)
        end
    end
    x = copy(x0)
    for _ in 1:10
        x = x .+ 1e-3 .* steepest(Jf(x))
    end
    @test r.status === :max_iter && r.iter == 10 && r.n_restarts == 9 && r.x == x
    @test r.n_f_evals == r.n_Jf_evals == 11
    # :max_iterations (Wolfe with max_iters = 0): the first trial does not satisfy the conditions
    f, Jf, x0 = rosenbrock_cg
    once = Wolfe(minstep=1e-15, max_iters=0)
    s = first_search(f, Jf, x0, once)
    @test s.status === :warning && s.reason === :max_iterations
    r = ConjugateGradient(f, Jf, x0, quiet_cg(max_iter=2, store_level=:medium); linesearch=once)
    @test r.iter == 2 && r.x_trace[2] == s.x_trial && r.n_restarts == 1
end

@testset "ConjugateGradient: a trial point indistinguishable from x stops the run" begin
    # cos at x = 1e17: the first trial x + α₀d equals x, and the search ends with :failure and
    # :indistinguishable_point without evaluation, as BackTracking; the status and the message
    # are those of the BackTracking path of SteepestDescent.
    f(x) = [cos(x[1])]
    Jf(x) = reshape([-sin(x[1])], 1, 1)
    x0 = [1e17]
    s = first_search(f, Jf, x0, MOSolvers.CONJUGATE_GRADIENT_LINESEARCH)
    @test s.status === :failure && s.reason === :indistinguishable_point && s.nfev == 0
    r = ConjugateGradient(f, Jf, x0, quiet_cg(opt_tol=0))
    rb = SteepestDescent(f, Jf, x0, SteepestDescent_options(verbose=0, opt_tol=0))
    @test r.status === rb.status === :line_search_failure && r.message == rb.message == "Line search failed: The trial point is indistinguishable from x"
    @test r.iter == 0 && r.x == x0 && r.Fval == f(x0)
    @test r.n_f_evals == r.n_Jf_evals == 1

    # A warning with alpha = 0 (Float32, functions (b) and (h) of Lucambio Pérez and Prudente,
    # 2019, at t = 0, with minstep = 0): the trial point is x, and the run stops with
    # :line_search_failure, the message of BackTracking and the reason of the warning.
    fb(t) = (t + 0.004f0)^5 - 2 * (t + 0.004f0)^4
    dfb(t) = 5 * (t + 0.004f0)^4 - 8 * (t + 0.004f0)^3
    fh(t) = iszero(t) ? zero(t) : -t + 1000 * t^3 * sin(1 / t)
    dfh(t) = iszero(t) ? -one(t) : -1 + 3000 * t^2 * sin(1 / t) - 1000 * t * cos(1 / t)
    bh_f(x) = [fb(x[1]), fh(x[1])]
    bh_J(x) = reshape([dfb(x[1]), dfh(x[1])], 2, 1)
    x0 = Float32[0]
    spec = Wolfe(minstep=0)
    s = first_search(bh_f, bh_J, x0, spec)
    @test s.status === :warning && iszero(s.alpha) && s.x_trial == x0
    r = ConjugateGradient(bh_f, bh_J, x0, quiet_cg(opt_tol=0); linesearch=spec)
    @test r.status === :line_search_failure
    @test r.message == "Line search failed: The trial point is indistinguishable from x ($(s.reason))"
    @test r.iter == 0 && r.x == x0 && r.n_f_evals == 1 + s.nfev && r.n_Jf_evals == 1 + s.ndev
end

@testset "ConjugateGradient: failures of the line search" begin
    # x0 = 0, v = 2, first trial x = 2 (first_step = :at_least_one: α₀ = max(1/2, 1)).
    Jf(x) = reshape([2(x[1] - 1)], 1, 1)
    throws(x) = x[1] > 1.5 ? error("outside the domain") : [(x[1] - 1)^2]
    r = ConjugateGradient(throws, Jf, [0.0], quiet_cg(first_step=:at_least_one))
    @test r.status === :evaluation_failure && occursin("Error evaluating F or its Jacobian", r.message)
    @test r.iter == 0 && r.x == [0.0] && r.n_f_evals == 2 && r.n_Jf_evals == 1
    jthrows(x) = x[1] > 1.5 ? error("outside the domain") : Jf(x)
    r = ConjugateGradient(x -> [(x[1] - 1)^2], jthrows, [0.0], quiet_cg(first_step=:at_least_one))
    @test r.status === :evaluation_failure && r.n_f_evals == 2 && r.n_Jf_evals == 2
    nonfinite(x) = x[1] > 1.5 ? [NaN] : [(x[1] - 1)^2]
    r = ConjugateGradient(nonfinite, Jf, [0.0], quiet_cg(first_step=:at_least_one))
    @test r.status === :optimality_tolerance && r.iter == 1 && r.x ≈ [1.0] && r.n_f_evals == 3
    r = ConjugateGradient(x -> x[1] > 0 ? [NaN] : [1.0], Jf, [0.0], quiet_cg())
    @test r.status === :line_search_failure && startswith(r.message, "Line search failed")
end

@testset "ConjugateGradient: store_level, callback, max_iter and critical x0" begin
    f, Jf, x0 = three_cg
    for (level, nx, nF) in ((:none, false, false), (:low, false, true), (:medium, true, true), (:high, true, true))
        r = ConjugateGradient(f, Jf, x0, quiet_cg(store_level=level))
        @test converged(r)
        @test length(r.x_trace) == (nx ? r.iter + 1 : 0)
        @test length(r.Fval_trace) == length(r.abs_theta_trace) == length(r.norm_progress_trace) ==
              (nF ? r.iter + 1 : 0)
        nx && @test r.x_trace[1] == x0 && r.x_trace[end] == r.x
    end
    seen = Int[]
    r = ConjugateGradient(f, Jf, x0, quiet_cg(); callback=(iter, res) -> (push!(seen, iter); iter == 2))
    @test r.status === :callback && r.iter == 2 && seen == [1, 2]
    r = ConjugateGradient(f, Jf, x0, quiet_cg(max_iter=3); callback=(iter, res) -> 1)
    @test r.status === :max_iter && r.iter == 3
    r = ConjugateGradient(f, Jf, x0, quiet_cg(max_iter=0))
    @test r.status === :max_iter && r.iter == 0 && r.n_f_evals == 1 && r.n_Jf_evals == 1
    # JOS1 is Pareto critical at x = 1: v(x) = 0
    f, Jf, _ = jos1_cg
    for opt_tol in (nothing, 0.0)
        r = ConjugateGradient(f, Jf, ones(5), quiet_cg(; opt_tol))
        @test r.status === :optimality_tolerance && r.iter == 0 && r.abs_theta == 0
        @test (r.n_f_evals, r.n_Jf_evals, r.n_restarts) == (1, 1, 0)
    end
    @test SteepestDescent(f, Jf, ones(5), SteepestDescent_options(verbose=0)).n_restarts == 0
end
