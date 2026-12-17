using MOSolvers
using MultiObjectiveLineSearches
using LinearAlgebra
using Test

# Independent reference of SteepestDescent with the Wolfe search: the search is called directly,
# and the Jacobian is evaluated again at each accepted point (no reuse). A warning accepts the
# step unless it is null.
function steepest_descent_wolfe_reference(f, Jf, x0::AbstractVector{T}; opt_tol, bb, condition) where {T}
    m = length(f(x0))
    x, F, nf, nJ, iter = copy(x0), f(x0), 1, 0, 0
    vd!(Fy, Dy, y, d) = (nf += 1; nJ += 1; Fy .= f(y); Dy .= Jf(y) * d; nothing)
    ls = configure_linesearch(Wolfe(; condition), (Fy, y) -> error("unused"), copy(x0), zeros(T, m);
                              value_derivative! = vd!)
    xp, Jp = nothing, nothing
    while true
        J = Jf(x); nJ += 1
        γ = MOSolvers.simplex_qp(Symmetric(J * J'))[1]
        d = -(J' * γ)
        dot(d, d) / 2 < opt_tol && return (; x, iter, nf, nJ, status=:converged)
        slopes, t = J * d, one(T)
        if bb && xp !== nothing
            s, y = x .- xp, (J .- Jp)' * γ
            sy = dot(s, y)
            t = sy > 0 ? clamp(dot(s, s) / sy, T(1e-10), T(1e10)) : one(T)
        end
        r = perform_linesearch!(ls, x, d, F; slopes, alpha0=t)
        r.status === :failure && return (; x, iter, nf, nJ, status=r.reason)
        iszero(r.alpha) && return (; x, iter, nf, nJ, status=:null_step)
        xp, Jp = x, J
        x, F = copy(r.x_trial), copy(r.F_trial)
        iter += 1
    end
end

jos1_w = (x -> [sum(abs2, x) / length(x), sum(abs2, x .- 2) / length(x)],
          x -> vcat(2x' / length(x), 2(x .- 2)' / length(x)), [3.0, -1.0, 0.5, 2.5, -2.0])
Dw = [1.0, 10.0, 100.0]
three_w = (x -> [dot(Dw, (x .- 1) .^ 2), dot(reverse(Dw), x .^ 2), sum(abs2, x .+ 1) + x[1]^4],
           x -> vcat((2Dw .* (x .- 1))', (2reverse(Dw) .* x)', (2(x .+ 1) .+ [4x[1]^3, 0, 0])'),
           [2.0, -1.5, 0.7])

@testset "SteepestDescent with Wolfe against the reference ($name)" for (name, (f, Jf, x0)) in
        ("JOS1" => jos1_w, "three" => three_w)
    for condition in (:strong, :standard), bb in (false, true)
        nf, nJ = Ref(0), Ref(0)
        cf(x) = (nf[] += 1; f(x))
        cJ(x) = (nJ[] += 1; Jf(x))
        opts = SteepestDescent_options(verbose=0, opt_tol=1e-8, max_iter=10_000, initial_step=bb ? :bb : :unit)
        r = SteepestDescent(cf, cJ, x0, opts; linesearch=Wolfe(; condition))
        ref = steepest_descent_wolfe_reference(f, Jf, x0; opt_tol=1e-8, bb, condition)
        @test converged(r) && ref.status === :converged
        @test r.iter == ref.iter && r.x == ref.x
        # Counts match the calls; the accepted step reuses the Jacobian of its last trial,
        # so the solver evaluates one Jacobian less per iteration than the reference.
        @test (r.n_f_evals, r.n_Jf_evals) == (nf[], nJ[])
        @test r.n_f_evals == ref.nf && r.n_Jf_evals == ref.nJ - ref.iter
        @test r.n_Jf_evals == r.n_f_evals
    end
end

@testset "SteepestDescent with Wolfe: Float32 and the BackTracking default" begin
    f, Jf, x0 = jos1_w
    quiet = SteepestDescent_options(verbose=0, store_level=:low)
    for condition in (:strong, :standard)
        r32 = SteepestDescent(f, Jf, Float32.(x0), quiet; linesearch=Wolfe(; condition))
        @test converged(r32) && eltype(r32.x) === Float32
        r = SteepestDescent(f, Jf, x0, quiet; linesearch=Wolfe(; condition))
        @test converged(r)
        @test all(k -> all(r.Fval_trace[k+1] .< r.Fval_trace[k]), 1:length(r.Fval_trace)-1)
    end
    # The default search is unchanged: one Jacobian per iteration plus the initial one.
    r = SteepestDescent(f, Jf, x0, quiet)
    @test converged(r) && r.n_Jf_evals == r.iter + 1
end

# Functions (b) and (h) of Lucambio Pérez and Prudente (2019), Section 5, at t = 0. In Float32 the
# largest slope is at the scale of the precision of the type, and the search ends with
# :rounding_errors at alpha = 0 (DEC-006 of MultiObjectiveLineSearches, L7).
fb(t) = (t + 0.004f0)^5 - 2 * (t + 0.004f0)^4
dfb(t) = 5 * (t + 0.004f0)^4 - 8 * (t + 0.004f0)^3
fh(t) = iszero(t) ? zero(t) : -t + 1000 * t^3 * sin(1 / t)
dfh(t) = iszero(t) ? -one(t) : -1 + 3000 * t^2 * sin(1 / t) - 1000 * t * cos(1 / t)
bh_f(x) = [fb(x[1]), fh(x[1])]
bh_J(x) = reshape([dfb(x[1]), dfh(x[1])], 2, 1)

@testset "SteepestDescent with Wolfe: a warning that returns x stops the run" begin
    x0 = Float32[0]
    for condition in (:strong, :standard)
        # The search alone: a warning with alpha = 0.
        J = bh_J(x0)
        d = -(J' * MOSolvers.simplex_qp(Symmetric(J * J'))[1])
        Fx = bh_f(x0)
        nfev = Ref(0)
        vd!(Fy, Dy, y, dir) = (nfev[] += 1; Fy .= bh_f(y); Dy .= bh_J(y) * dir; nothing)
        ls = configure_linesearch(Wolfe(; condition), (Fy, y) -> error("unused"), copy(x0), copy(Fx);
                                  value_derivative! = vd!)
        s = perform_linesearch!(ls, x0, d, Fx; slopes=J * d, alpha0=1.0f0)
        @test s.status === :warning && iszero(s.alpha)
        # The solver stops as BackTracking at a point indistinguishable from x, and does not
        # accept the null step.
        r = SteepestDescent(bh_f, bh_J, x0, SteepestDescent_options(verbose=0, opt_tol=0);
                            linesearch=Wolfe(; condition))
        @test r.status === :line_search_failure
        @test r.message == "Line search failed: The trial point is indistinguishable from x (rounding_errors)"
        @test r.iter == 0 && r.x == x0 && r.Fval == Fx
        @test r.n_f_evals == 1 + s.nfev && r.n_Jf_evals == 1 + s.ndev
    end
end

@testset "SteepestDescent with Wolfe: a warning with a positive step is accepted" begin
    # Functions (a) and (b) of the same paper in Float32: :rounding_errors near alpha = 0.4.
    fa(t) = -t / (t^2 + 0.16f0)
    dfa(t) = (t^2 - 0.16f0) / (t^2 + 0.16f0)^2
    f(x) = [fa(x[1]), fb(x[1])]
    Jf(x) = reshape([dfa(x[1]), dfb(x[1])], 2, 1)
    opts = SteepestDescent_options(verbose=1, opt_tol=0, max_iter=1)
    r = @test_logs (:warn, r"Line search warning") min_level=Base.CoreLogging.Warn match_mode=:any begin
        redirect_stdout(devnull) do
            SteepestDescent(f, Jf, Float32[0], opts; linesearch=Wolfe())
        end
    end
    @test r.status === :max_iter && r.iter == 1 && r.x[1] > 0
end

@testset "SteepestDescent: Wolfe and BackTracking stop alike at a point indistinguishable from x" begin
    # cos at x = 1e17: the first trial x + d equals x. Wolfe ends with :failure and the reason
    # :indistinguishable_point, as BackTracking, and the solver reports both alike.
    f(x) = [cos(x[1])]
    Jf(x) = reshape([-sin(x[1])], 1, 1)
    x0 = [1e17]
    quiet = SteepestDescent_options(verbose=0, opt_tol=0)
    rw = SteepestDescent(f, Jf, x0, quiet; linesearch=Wolfe())
    rb = SteepestDescent(f, Jf, x0, quiet)
    for r in (rw, rb)
        @test r.status === :line_search_failure
        @test r.message == "Line search failed: The trial point is indistinguishable from x"
        @test r.iter == 0 && r.x == x0 && (r.n_f_evals, r.n_Jf_evals) == (1, 1)
    end
end

@testset "Wolfe is rejected where it does not apply" begin
    @test MOSolvers.Wolfe === MultiObjectiveLineSearches.Wolfe
    calls = Ref(0)
    evalf(x) = (calls[] += 1; [x[1]^2 / 2])
    evalJf(x) = (calls[] += 1; reshape([x[1]], 1, 1))
    problem = (evalf, evalJf, [2.0])
    bounds = (; h=RobustTerm([ones(1, 1)], 0.0), lb=[-3.0], ub=[3.0])
    for solver in (CondG, ProxGrad)
        options = solver === CondG ? CondG_options(verbose=0) : ProxGrad_options(verbose=0)
        err = try
            solver(problem..., options; bounds..., linesearch=Wolfe())
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("only `BackTracking`", err.msg)
    end
    quiet = SteepestDescent_options(verbose=0)
    @test_throws ArgumentError SteepestDescent(problem..., quiet; linesearch=Wolfe(maxstep=0.5, initial_step=InitialStatic(alpha=0.5)))
    @test_throws ArgumentError SteepestDescent(problem..., quiet; linesearch=Wolfe(minstep=2, maxstep=3, initial_step=InitialStatic(alpha=2)))
    @test_throws ArgumentError SteepestDescent(problem..., SteepestDescent_options(verbose=0, initial_step=:bb);
                                               linesearch=Wolfe(maxstep=1e5))
    @test_throws ArgumentError SteepestDescent(problem..., SteepestDescent_options(verbose=0, memory=2);
                                               linesearch=Wolfe())
    @test calls[] == 0
    @test converged(SteepestDescent(problem..., SteepestDescent_options(verbose=0, initial_step=:bb);
                                    linesearch=Wolfe()))
end
