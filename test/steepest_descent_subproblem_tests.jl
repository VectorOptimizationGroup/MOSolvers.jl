using MOSolvers
using LinearAlgebra
using Random
using Test

@testset "Steepest descent: weights of the direction" begin
    # KKT of min ½γ'Mγ over the simplex: with g = Mγ and λ = γ'Mγ, g ≥ λ, with equality where γ_i > 0.
    # m = 2 uses the closed form, 3 ≤ m ≤ 6 the faces, m ≥ 7 Wolfe's minimum-norm point.
    rng = MersenneTwister(20261128)
    for m in 1:8, n in (1, 10)
        G = randn(rng, m, n)
        m > 1 && (G[2, :] .= G[1, :])  # repeated gradient: singular face systems
        M = Symmetric(G * G')
        γ, success, _ = MOSolvers.steepest_descent_weights(G)
        g, λ, tol = M * γ, dot(γ, M * γ), 1e-10 * (1 + norm(M))
        @test success && all(γ .>= 0) && sum(γ) ≈ 1
        @test all(g .>= λ - tol) && all(γ .* abs.(g .- λ) .<= tol)
    end
    γ, _, _ = MOSolvers.simplex_qp(Symmetric(Float32[2 1 0; 1 2 1; 0 1 2]))
    @test eltype(γ) === Float32
end

@testset "Steepest descent: direction and measures" begin
    rng = MersenneTwister(1)
    for m in (2, 3, 5), n in (1, 6)
        JF, d = randn(rng, m, n), zeros(n)
        MOSolvers.steepest_descent_direction!(d, JF)
        # Every objective decreases at least ‖d‖² along d (Fliege and Svaiter, Lemma 1).
        @test all(JF * d .<= -dot(d, d) + 1e-10)
        # ‖v‖_∞ ≤ ‖v‖₂ ≤ √n‖v‖_∞ carries over to the two measures.
        G∞ = MOSolvers.max_norm_measure(JF)[1]
        @test G∞ <= norm(d) + 1e-9 && norm(d) <= sqrt(n) * G∞ + 1e-9
    end
    # Opposite gradients: Pareto critical, so both measures vanish.
    JF, d = [1.0 2.0; -1.0 -2.0], ones(2)
    MOSolvers.steepest_descent_direction!(d, JF)
    @test norm(d) <= 1e-14 && MOSolvers.max_norm_measure(JF)[1] <= 1e-12
    # One objective: d = -∇f and the maximum-norm measure is ‖∇f‖_∞.
    MOSolvers.steepest_descent_direction!(d, [3.0 -4.0])
    @test d == [-3.0, 4.0] && MOSolvers.max_norm_measure([3.0 -4.0])[1] == 4.0
    # Two objectives: the linear program against a fine grid of the segment.
    JF = [1.0 -2.0 0.5; -0.5 1.0 1.5]
    grid = minimum(t -> norm(JF' * [t, 1 - t], Inf), range(0, 1; length=100_001))
    @test MOSolvers.max_norm_measure(JF)[1] ≈ grid atol = 1e-4
end

# Exact solution of min ½‖JF'γ‖² over the simplex, in BigFloat and from the data alone: the
# least value among the faces whose stationary point has nonnegative weights.
function exact_theta(JF)
    setprecision(BigFloat, 1024) do
        P, best = big.(JF), big(Inf)
        m = size(P, 1)
        M = P * P'
        for mask in 1:(2^m - 1)
            S = [i for i in 1:m if isodd(mask >> (i - 1))]
            k = length(S)
            F = lu([M[S, S] ones(k); ones(1, k) 0]; check=false)
            issuccess(F) || continue
            γ = (F \ [zeros(BigFloat, k); 1])[1:k]
            all(>=(0), γ) && (best = min(best, sum(abs2, P[S, :]' * γ) / 2))
        end
        best
    end
end

# The weights are on the simplex, |θ| is the exact one and ∇f_i'v ≤ -‖v‖² for every i, up to the
# rounding of a point of the size of the shortest gradient. Everything is evaluated in BigFloat.
function solves_subproblem(JF::AbstractMatrix{T}, γ) where {T}
    setprecision(BigFloat, 1024) do
        P = big.(JF)
        v = -(P' * big.(γ))
        vv = dot(v, v)
        norms = [norm(P[i, :]) for i in axes(P, 1)]
        ρ = 100 * eps(T) * minimum(norms)
        all(>=(0), γ) && abs(sum(γ) - 1) <= 10 * eps(T) &&
            abs(vv / 2 - exact_theta(JF)) <= 10 * sqrt(eps(T)) * vv + ρ^2 &&
            all(P * v .<= -vv .+ 10 * sqrt(eps(T)) * vv .+ ρ .* norms)
    end
end

@testset "Steepest descent: two gradients of very different norms" begin
    for (T, exponents) in ((Float64, (4, 8, 10, 12, 14, 15, 16, 18, 30)), (Float32, (2, 4, 5, 6, 7, 8, 12))),
        e in exponents, JF in (T[1 0; -exp10(e) 120], T[-exp10(e) 120; 1 0], T[1 1; -exp10(e) exp10(e)/2])

        γ, success, _ = MOSolvers.steepest_descent_weights(JF)
        @test success && solves_subproblem(JF, γ)
    end
    # Both weights keep their digits, however small: ⟨g₁, g₂⟩ ≤ 0, so that no difference cancels.
    for (T, exponents) in ((Float64, (2, 3, 4, 6, 9, 12, 15)), (Float32, (1, 2, 3, 4, 6))),
        e in exponents, c in (1.0, 1.7, 3.1), JF in (T[1 0.3; -c*exp10(e) 1], T[-c*exp10(e) 1; 1 0.3])

        γ, success, _ = MOSolvers.steepest_descent_weights(JF)
        g1, g2 = big.(JF[1, :]), big.(JF[2, :])
        exact = [dot(g2, g2 - g1), dot(g1, g1 - g2)] / sum(abs2, g1 - g2)
        @test success && all(abs.(γ .- exact) .<= 20 * eps(T) .* exact)
    end
end

@testset "Steepest descent: optimality test of the weights" begin
    correct_theta(JF, γ) = abs(sum(abs2, big.(JF)' * big.(γ)) / 2 - exact_theta(JF)) <= 1e-6 * exact_theta(JF)
    # Orthonormal gradients: with γ = (½ + δ, ½ - δ), ‖x‖² = ½ + 2δ² and the gap is δ + 2δ².
    # Accepted for a gap below max(1e-6, √eps)·‖x‖², and rejected above.
    for (T, accepted, rejected) in ((Float64, 2e-7, 2e-6), (Float32, 5f-5, 5f-4))
        JF = T[1 0; 0 1]
        @test MOSolvers._is_min_norm(JF, T[0.5 + accepted, 0.5 - accepted])
        @test !MOSolvers._is_min_norm(JF, T[0.5 + rejected, 0.5 - rejected])
        @test !MOSolvers._is_min_norm(JF, T[0, 1])  # the gap is in the first row only
    end
    # Near a Pareto critical point (‖x‖ = δ), with norms in a ratio K from 20 to 1000: the
    # weights computed from M are correct and accepted, although rounding perturbs the slopes.
    K_δ = ((21, 2e-3), (30, 2e-3), (70, 1e-2), (100, 1e-2), (210, 2e-2), (300, 2e-2), (700, 5e-2), (1000, 5e-2))
    for (K, δ) in K_δ
        JF = [0.6 0.8 0.0; K δ 0.0; -1.3K δ 0.0]
        γ = MOSolvers.simplex_qp(Symmetric(JF * JF'))[1]
        @test MOSolvers._is_min_norm(JF, γ) && MOSolvers.steepest_descent_weights(JF)[1] == γ
        @test correct_theta(JF, γ)
        # Closer to the critical point the slopes are lost in rounding: the test rejects the
        # weights, and the result is still the solution.
        JF[2:3, 2] .= δ / 100
        γ = MOSolvers.simplex_qp(Symmetric(JF * JF'))[1]
        @test !MOSolvers._is_min_norm(JF, γ)
        @test correct_theta(JF, MOSolvers.steepest_descent_weights(JF)[1])
    end
    # A workspace reused by calls that fall back to min_norm_point! and calls that do not.
    ws = MOSolvers.SteepestDescentWorkspace{Float64}(3, 3)
    rejected(δ) = [0.6 0.8 0.0; 100 δ 0.0; -130 δ 0.0]
    for JF in (rejected(1e-4), rejected(2e-4), Matrix(1.0I, 3, 3), rejected(1e-4), rejected(3e-4))
        γ, success, _ = MOSolvers.steepest_descent_weights(JF, ws)
        @test success && γ == MOSolvers.steepest_descent_weights(JF)[1] && correct_theta(JF, γ)
        @test (γ === ws.γ) == (JF != I)
    end
end

@testset "Steepest descent: faces with nearly equal values" begin
    # ∇f₁ and ∇f₂ are almost opposite: on their segment v = (0, …, 0, -δ). The other gradients
    # have positive slopes along it, so they enter with weights of about 1e-10, which change the
    # value by less than the rounding of M = JF·JF' and the slopes by more than ‖v‖².
    for m in 3:6, δ in (0.02, 0.03, 0.05), c in (0.04, 0.09), s in (1.0, 1.7, 3.1, 4.3)
        JF = zeros(m, m)
        JF[1, 1], JF[2, 1], JF[1, m], JF[2, m] = 893s, -608s, δ, δ
        for i in 3:m
            JF[i, 1], JF[i, i - 1], JF[i, m] = 100i * s, 5210s / (i - 2), -c / (i - 2)
        end
        γ, success, _ = MOSolvers.steepest_descent_weights(JF)
        d = zeros(m)
        MOSolvers.steepest_descent_direction!(d, JF)
        @test success && solves_subproblem(JF, γ) && maximum(JF * d) < 0
    end
    # The same in Float32, with larger differences between the slopes; and faces with k active
    # gradients, x + wᵢ with Σwᵢ = 0 and wᵢ ⟂ x, and m - k inactive ones, of slope 3‖x‖².
    for m in 3:6, δ in (0.2f0, 0.3f0, 0.5f0), c in (0.2f0, 0.4f0), s in (1.0f0, 1.7f0, 3.1f0, 4.3f0)
        JF = zeros(Float32, m, m)
        JF[1, 1], JF[2, 1], JF[1, m], JF[2, m] = 8.93f0s, -6.08f0s, δ, δ
        for i in 3:m
            JF[i, 1], JF[i, i - 1], JF[i, m] = i * s, 52.1f0s / (i - 2), -c / (i - 2)
        end
        γ, success, _ = MOSolvers.steepest_descent_weights(JF)
        @test success && solves_subproblem(JF, γ) && maximum(JF * -(JF' * γ)) < 0
    end
    for m in 3:6, k in 2:m
        JF = zeros(Float32, m, m)
        JF[:, m] .= [i <= k ? 0.5f0 : 1.5f0 for i in 1:m]
        for i in 1:k, j in 1:(k - 1)
            JF[i, j] = i == j ? 3 : i == k ? -3 : 0
        end
        for i in (k + 1):m
            JF[i, i - 1] = 2
        end
        γ, success, _ = MOSolvers.steepest_descent_weights(JF)
        @test success && maximum(abs.(γ .- [i <= k ? 1 / k : 0 for i in 1:m])) <= 1e-5
    end
    # The origin is in the hull of the large gradients and near the short one: v = 0 up to the
    # rounding of the short one, not of the large ones.
    for e in 5:12, c in (1.0, 1.7, 3.1, 4.3, 7.9)
        s = c * exp10(e)
        JF = [1.0 0.0; s s; -s 0.3s; 0.1s -s]
        γ, success, _ = MOSolvers.steepest_descent_weights(JF)
        @test success && solves_subproblem(JF, γ)
    end
end

@testset "Steepest descent: the better of the two sets of weights" begin
    exact_norm(JF, γ) = setprecision(() -> norm(big.(JF)' * big.(γ)), BigFloat, 1024)
    function wolfe(JF::Matrix{T}) where {T}
        weights = zeros(T, size(JF, 1))
        MOSolvers.min_norm_point!(weights, MOSolvers.MinNormPointWorkspace{T}(size(JF)...), JF)
        return weights
    end
    # Of the weights of M and those of Wolfe's algorithm, never the set with the longer JF'γ, up to
    # the comparison in twice the working precision (eps²·max‖∇fᵢ‖). The weights of M depend on
    # the rounding of JF·JF', which changes with the BLAS kernel; those of Wolfe's algorithm do not.
    function never_longer(JF::Matrix{T}, γ, candidate) where {T}
        rounding = 50 * eps(T)^2 * maximum(norm, eachrow(JF))
        return exact_norm(JF, γ) <= (1 + 4 * eps(T)) * min(exact_norm(JF, candidate), exact_norm(JF, wolfe(JF))) + rounding
    end
    # ‖JF'γ‖ in twice the working precision, against BigFloat: JF'γ much shorter than the gradients
    # (the last one is nearly minus the combination of the others), also with squares that underflow.
    rng = MersenneTwister(20270102)
    for T in (Float64, Float32), scale in (one(T), T === Float64 ? 1e-160 : 1f-22), _ in 1:100
        m, n = rand(rng, 2:6), rand(rng, 1:6)
        weights = rand(rng, T, m) .+ T(0.01)
        weights ./= sum(weights)
        JF = randn(rng, T, m, n) .* T(exp10(rand(rng, 0:6)))
        JF[m, :] .= (randn(rng, T, n) .* T(exp10(-rand(rng, 0:8))) .- JF[1:(m - 1), :]' * weights[1:(m - 1)]) ./ weights[m]
        JF .*= scale
        reference = exact_norm(JF, weights)
        @test abs(MOSolvers._combination_norm(JF, weights) - reference) <=
              8 * eps(T) * reference + 50 * eps(T)^2 * maximum(norm, eachrow(JF))
    end
    # Two opposite gradients and a shorter one: v = 0 exactly, with the weights (½, ½, 0), which M
    # gives in nearly every case. They fail the test on the rows, and the stop of Wolfe's algorithm
    # accepts a longer point.
    exact = 0
    for T in (Float64, Float32), L in T[1e3, 1e5, 1e8, 1e13, 1e15], JF in (T[L L/1000; -L -L/1000; 0.5 2], T[0.5 2; L L/1000; -L -L/1000])
        ws = MOSolvers.SteepestDescentWorkspace{T}(3, 2)
        candidate = MOSolvers.simplex_qp(Symmetric(JF * JF'))[1]
        γ, success, _ = MOSolvers.steepest_descent_weights(JF, ws)
        @test success && γ == MOSolvers.steepest_descent_weights(JF)[1]
        MOSolvers._is_min_norm(JF, candidate) && continue
        @test γ === ws.γ && never_longer(JF, γ, candidate)
        if iszero(JF' * candidate)
            exact += 1
            @test iszero(JF' * γ)
        end
    end
    @test exact >= 10
    @test any(L -> !iszero([L L/1000; -L -L/1000; 0.5 2]' * wolfe([L L/1000; -L -L/1000; 0.5 2])), [1e3, 1e5, 1e8, 1e13, 1e15])
    # Wolfe's algorithm without a solution is a failure, also when M gave weights.
    γ, success, message = MOSolvers.steepest_descent_weights([1e8 1e5; -1e8 -1e5; 0.5 2]; max_iter=0)
    @test !success && all(isnan, γ) && occursin("no solution in 0 major cycles", message)
    # The same in the solvers: every point is Pareto critical, whatever the size of the gradients.
    # Where M gives the weights (½, ½, 0), the solvers stop at x⁰.
    exact = 0
    for L in (1e3, 1e8, 1e13, 1e15)
        f(x) = [L * (x[1] + x[2] / 1000), -L * (x[1] + x[2] / 1000), 0.5x[1] + 2x[2]]
        J(x) = [L L/1000; -L -L/1000; 0.5 2]
        iszero(J(0)' * MOSolvers.simplex_qp(Symmetric(J(0) * J(0)'))[1]) || continue
        exact += 1
        sd = SteepestDescent(f, J, zeros(2), SteepestDescent_options(; verbose=0))
        cg = ConjugateGradient(f, J, zeros(2), ConjugateGradient_options(; verbose=0))
        @test converged(sd) && sd.iter == 0 && converged(cg) && cg.iter == 0
    end
    @test exact >= 2
    # Near a Pareto critical point, with ‖v‖ = 1e-3 against gradients of norm 1e6 (three gradients
    # whose mean is v, and a fourth one that is inactive): Wolfe's algorithm stops 1% above θ. And
    # a Jacobian of nearly rank one on which it stops without progress.
    near_critical = [752443.9147675814 703126.0726682947 -285436.09170076594
                     -722065.1278662086 -1.7625697250774442e6 132745.92239084747
                     -30378.785567378185 1.0594436520633495e6 152690.17197466627
                     -19767.973788238985 -22420.974652030094 6986.478103010252]
    @test exact_norm(near_critical, wolfe(near_critical))^2 / 2 > 1.01 * exact_theta(near_critical)
    stalled = Float32[-142.99991 79.29907 141.69975; 68.30904 -37.8811 -67.68807; -0.0002119 0.00029469 0.00016461]
    for JF in (near_critical, stalled)
        candidate = MOSolvers.simplex_qp(Symmetric(JF * JF'))[1]
        γ, success, _ = MOSolvers.steepest_descent_weights(JF)
        @test success
        MOSolvers._is_min_norm(JF, candidate) || @test never_longer(JF, γ, candidate)
    end
    # Whenever the weights of M fail the test, the result is one of the two sets, and never the
    # longer one: gradients that nearly add up to zero, and a pair of opposite ones among others.
    rng = MersenneTwister(20270101)
    fallbacks = kept = 0
    for T in (Float64, Float32), _ in 1:1500
        m, n = rand(rng, 2:6), rand(rng, 1:6)
        G = randn(rng, m, n) .* exp10(rand(rng, 0:6))
        if rand(rng, Bool)
            G[m, :] .= randn(rng, n) .* exp10(-rand(rng, 0:6)) .- vec(sum(G[1:(m - 1), :]; dims=1))
        else
            G[2, :] .= -G[1, :]
            G[3:m, :] .*= exp10(-rand(rng, 2:8))
        end
        JF = T.(G)
        candidate = MOSolvers.simplex_qp(Symmetric(JF * JF'))[1]
        MOSolvers._is_min_norm(JF, candidate) && continue
        γ, success, _ = MOSolvers.steepest_descent_weights(JF)
        other = wolfe(JF)
        fallbacks += 1
        kept += γ == candidate != other
        @test success && (γ == candidate || γ == other)
        @test never_longer(JF, γ, candidate)
    end
    @test fallbacks >= 300 && kept >= 50 && fallbacks - kept >= 50
end

@testset "Steepest descent: overflow, underflow and nonfinite Jacobians" begin
    G = [1 2 0; -1 1 0; 0.5 0 1; 0.3 -1 2; 2 2 1; 1 -1 3]
    for (T, scale) in ((Float64, 2.0^600), (Float32, 2.0f0^80)), m in 1:6
        JF = T.(G[1:m, :])
        γ, success, _ = MOSolvers.steepest_descent_weights(scale .* JF)  # JF·JF' overflows
        @test success && solves_subproblem(JF, γ)
        # JF·JF' is finite, but not ‖g₁ - g₂‖²
        if m == 2
            JFfar = sqrt(floatmax(T)) * T[0.7 0; -0.3 0.64]
            γ, success, _ = MOSolvers.steepest_descent_weights(JFfar)
            @test all(isfinite, JFfar * JFfar') && success && solves_subproblem(JFfar, γ)
        end
        # The squares underflow, for every gradient or for one of them, and with them θ = -½‖v‖².
        tiny = T === Float64 ? 1e-160 : 1f-25
        for rows in (1:m, 1:1, m:m)
            JFtiny = copy(JF); JFtiny[rows, :] .*= tiny
            γ, success, _ = MOSolvers.steepest_descent_weights(JFtiny)
            @test success && all(>=(0), γ) && abs(sum(γ) - 1) <= 10 * eps(T)
            @test sum(abs2, JFtiny' * γ) <= sqrt(floatmin(T)) * eps(T)
        end
        for bad in (NaN, Inf, -Inf), i in 1:m
            JFbad = copy(JF); JFbad[i, 2] = bad
            γ, success, message = MOSolvers.steepest_descent_weights(JFbad)
            @test !success && all(isnan, γ) && !isempty(message)
            @test !MOSolvers.steepest_descent_direction!(zeros(T, 3), JFbad)[2]
        end
    end
end
