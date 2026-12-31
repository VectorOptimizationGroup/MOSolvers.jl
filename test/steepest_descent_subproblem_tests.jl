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
    # The origin is in the hull of the large gradients and near the short one: v = 0 up to the
    # rounding of the short one, not of the large ones.
    for e in 5:12, c in (1.0, 1.7, 3.1, 4.3, 7.9)
        s = c * exp10(e)
        JF = [1.0 0.0; s s; -s 0.3s; 0.1s -s]
        γ, success, _ = MOSolvers.steepest_descent_weights(JF)
        @test success && solves_subproblem(JF, γ)
    end
end

@testset "Steepest descent: overflow and nonfinite Jacobians" begin
    G = [1 2 0; -1 1 0; 0.5 0 1; 0.3 -1 2; 2 2 1; 1 -1 3]
    for (T, scale) in ((Float64, 2.0^600), (Float32, 2.0f0^80)), m in 1:6
        JF = T.(G[1:m, :])
        γ, success, _ = MOSolvers.steepest_descent_weights(scale .* JF)  # JF·JF' overflows
        @test success && solves_subproblem(JF, γ)
        for bad in (NaN, Inf, -Inf), i in 1:m
            JFbad = copy(JF); JFbad[i, 2] = bad
            γ, success, message = MOSolvers.steepest_descent_weights(JFbad)
            @test !success && all(isnan, γ) && !isempty(message)
            @test !MOSolvers.steepest_descent_direction!(zeros(T, 3), JFbad)[2]
        end
    end
end
