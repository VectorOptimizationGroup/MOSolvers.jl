using MOSolvers
using LinearAlgebra
using Test

# Independent reference of the method: Armijo by halving, max-type nonmonotone reference over the
# last M + 1 values (Mita, Fukuda and Yamashita, Alg. 3) and the Barzilai–Borwein initial step.
function steepest_descent_reference(f, Jf, x0; opt_tol, bb, M, norm_kind)
    x, F, nf, nJ, iter = copy(x0), f(x0), 1, 0, 0
    history, xp, Jp = [F], nothing, nothing
    while true
        J = Jf(x); nJ += 1
        γ = MOSolvers.simplex_qp(Symmetric(J * J'))[1]
        d = -(J' * γ)
        θ = norm_kind === :euclidean ? dot(d, d) / 2 : MOSolvers.max_norm_measure(J)[1]
        θ < opt_tol && return (; x, iter, nf, nJ)
        slopes, t = J * d, 1.0
        if bb && xp !== nothing
            s, y = x .- xp, (J .- Jp)' * γ
            sy = dot(s, y)
            t = sy > 0 ? clamp(dot(s, s) / sy, 1e-10, 1e10) : 1.0
        end
        R = reduce((a, b) -> max.(a, b), history)
        while true
            Ft = f(x .+ t .* d); nf += 1
            all(Ft .<= R .+ 1e-4 * t .* slopes) && break
            t /= 2
        end
        xp, Jp, x = x, J, x .+ t .* d
        push!(history, f(x)); length(history) > M + 1 && popfirst!(history)
        iter += 1
    end
end

# JOS1 (critical set: x = t·1, t ∈ [0, 2]) and three objectives with unequal curvatures.
jos1 = (x -> [sum(abs2, x) / length(x), sum(abs2, x .- 2) / length(x)],
        x -> vcat(2x' / length(x), 2(x .- 2)' / length(x)), [3.0, -1.0, 0.5, 2.5, -2.0])
D = [1.0, 10.0, 100.0]
three = (x -> [dot(D, (x .- 1) .^ 2), dot(reverse(D), x .^ 2), sum(abs2, x .+ 1) + x[1]^4],
         x -> vcat((2D .* (x .- 1))', (2reverse(D) .* x)', (2(x .+ 1) .+ [4x[1]^3, 0, 0])'), [2.0, -1.5, 0.7])

@testset "SteepestDescent against the reference ($name)" for (name, (f, Jf, x0)) in ("JOS1" => jos1, "three" => three)
    for norm_kind in (:euclidean, :max), (bb, M) in ((false, 0), (true, 0), (true, 4))
        opts = SteepestDescent_options(verbose=0, opt_tol=1e-6, max_iter=10_000, stationarity_norm=norm_kind,
                                       initial_step=bb ? :bb : :unit, memory=M)
        r = SteepestDescent(f, Jf, x0, opts)
        ref = steepest_descent_reference(f, Jf, x0; opt_tol=1e-6, bb, M, norm_kind)
        @test converged(r) && r.abs_theta < 1e-6
        @test (r.iter, r.n_f_evals, r.n_Jf_evals) == (ref.iter, ref.nf, ref.nJ)
        @test r.x == ref.x
    end
end

@testset "SteepestDescent: contract" begin
    f, Jf, x0 = jos1
    quiet = SteepestDescent_options(verbose=0, store_level=:low)
    r = SteepestDescent(f, Jf, x0, quiet)
    # In JOS1, G(x) = (2/n)·dist(x, {c·1 : c ∈ [0, 2]}) and |θ| = ½G².
    dist = minimum(c -> norm(r.x .- c), range(0, 2; length=2001))
    @test converged(r) && abs(r.abs_theta - (2dist / 5)^2 / 2) <= 1e-6
    # The monotone method decreases every objective at every iteration.
    @test all(k -> all(r.Fval_trace[k+1] .< r.Fval_trace[k]), 1:length(r.Fval_trace)-1)
    # One objective: gradient descent.
    @test converged(SteepestDescent(x -> [sum(abs2, x)], x -> 2x', [1.0, -2.0], quiet))
    # Float32 runs in Float32.
    r32 = SteepestDescent(f, Jf, Float32.(x0), quiet)
    @test converged(r32) && eltype(r32.x) === Float32
    # Other statuses.
    @test SteepestDescent(f, Jf, x0, SteepestDescent_options(verbose=0, max_iter=1)).status === :max_iter
    @test SteepestDescent(f, Jf, x0, quiet; callback=(k, res) -> true).status === :callback
    calls = Ref(0)
    failing(x) = (calls[] += 1) > 1 ? error("backend") : f(x)
    @test SteepestDescent(failing, Jf, x0, quiet).status === :evaluation_failure
    # Invalid options and line searches are rejected before any evaluation.
    @test_throws ArgumentError SteepestDescent_options(stationarity_norm=:l1)
    @test_throws ArgumentError SteepestDescent_options(initial_step=:cauchy)
    @test_throws ArgumentError SteepestDescent_options(memory=-1)
    calls[] = 0
    counted(x) = (calls[] += 1; f(x))
    @test_throws ArgumentError SteepestDescent(counted, Jf, x0, SteepestDescent_options(verbose=0, initial_step=:bb);
                                               linesearch=BackTracking(maxstep=1.0))
    @test calls[] == 0
end
