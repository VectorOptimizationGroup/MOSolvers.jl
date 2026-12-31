using MOSolvers
using MOSolvers: JuMP, HiGHS, AbstractConvexTerm
using LinearAlgebra
using Random
using Test

# Minimum-norm point in the convex hull of the rows of JF (Wolfe, 1976), the steepest descent
# weights for m ≥ 7, and the protections of the HiGHS and Ipopt subproblems.
#
# Independent checks of a weight vector γ, in BigFloat:
# - Wolfe's backward error e_d = max(0, xᵀx - min_j p_jᵀx)/(B‖x‖), with x = JF'γ and
#   B = max_j‖p_j‖ (Wolfe 1976, (8.3) and Theorem 8.2: x is the exact answer for points moved by
#   about B·e_d; by Theorem 2.1, e_d = 0 exactly at the answer), or ‖x‖/B when smaller (moving
#   every point by -x puts the origin in the hull: the case of an x at the rounding level of 0);
# - the faces of the simplex (m ≤ 6) and the former HiGHS subproblem (m ≥ 7);
# - closed forms of constructed instances.

const MNP_DATA = joinpath(@__DIR__, "data", "min_norm_point")

function wolfe(JF::AbstractMatrix{T}; kw...) where {T}
    γ = Vector{T}(undef, size(JF, 1))
    status, iterations = MOSolvers.min_norm_point!(γ, MOSolvers.MinNormPointWorkspace{T}(size(JF)...), JF; kw...)
    return γ, status, iterations
end
solved(status) = status in (:optimal, :stalled)

bigθ(JF, γ) = setprecision(BigFloat, 256) do
    x = big.(JF)' * big.(γ)
    -dot(x, x) / 2
end

function certificate(JF::AbstractMatrix{T}, γ) where {T}
    setprecision(BigFloat, 256) do
        P = big.(JF)
        x = P' * big.(γ)
        xx = dot(x, x)
        iszero(xx) && return 0.0
        B = sqrt(maximum(sum(abs2, P; dims=2)))
        Float64(min(max(xx - minimum(P * x), 0) / (B * sqrt(xx)), sqrt(xx) / B))
    end
end

# |θ - θref| relative to max(|θref|, eps·max‖p_j‖²)
function θerror(JF::AbstractMatrix{T}, γ, θref) where {T}
    B2 = Float64(maximum(sum(abs2, big.(JF); dims=2)))
    Float64(abs(bigθ(JF, γ) - θref)) / max(abs(Float64(θref)), eps(T) * B2)
end

on_simplex(γ) = all(>=(0), γ) && abs(sum(γ) - 1) <= 10 * length(γ) * eps(eltype(γ))

# The subproblem of SteepestDescent for m ≥ 7 before Wolfe: HiGHS QP on M = JF·JF', here with
# limits and the exception caught. Returns nothing when HiGHS gives no optimal point.
function highs_reference(JF)
    m = size(JF, 1)
    M = JF * JF'
    model = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_time_limit_sec(model, 10.0)
    JuMP.set_attribute(model, "qp_iteration_limit", 10_000)
    γ = JuMP.@variable(model, [1:m], lower_bound = 0)
    JuMP.@constraint(model, sum(γ) == 1)
    JuMP.@objective(model, Min, 0.5 * sum(M[i, l] * γ[i] * γ[l] for i in 1:m, l in 1:m))
    try
        JuMP.optimize!(model)
    catch
        return nothing
    end
    JuMP.termination_status(model) == JuMP.MOI.OPTIMAL || return nothing
    v = max.(JuMP.value.(γ), 0.0)
    return v ./ sum(v)
end

function instance(rng, m, n, regime)
    regime === :normal && return randn(rng, m, n)
    regime === :colinear && return repeat(randn(rng, 1, n), m) .+ 1e-6 .* randn(rng, m, n)
    regime === :rank1 && return (2 .* randn(rng, m) .- 0.3) * randn(rng, 1, n)
    regime === :scales && return randn(rng, m, n) .* exp10.(4 .* randn(rng, m))
    regime === :repeated && return randn(rng, 3, n)[rand(rng, 1:3, m), :]
    error("unknown regime $regime")
end
const REGIMES = (:normal, :colinear, :rank1, :scales, :repeated)

# A term whose epigraph has a nonlinear operator that throws when Ipopt evaluates it: the
# exception comes out of optimize!.
struct FailingEvaluation <: AbstractConvexTerm end
MOSolvers.ncomponents(::FailingEvaluation) = 2
MOSolvers.term_value!(hx, ::FailingEvaluation, x) = (hx .= 0; (true, ""))
function MOSolvers.term_epigraph!(model, ::FailingEvaluation, j, u)
    op = JuMP.add_nonlinear_operator(model, 1, z -> error("evaluation failed"); name=Symbol("failing_", j))
    t = JuMP.@variable(model)
    JuMP.@constraint(model, t >= op(u[1]))
    return t
end

function read_case(name)
    lines = readlines(joinpath(MNP_DATA, name * ".txt"))
    ref = [parse.(Float64, split(l)[5:end]) for l in lines if startswith(l, "# Reference weights")]
    rows = [parse.(Float64, split(l)) for l in lines if !startswith(l, "#")]
    return permutedims(reduce(hcat, rows)), isempty(ref) ? nothing : only(ref)
end

@testset "Minimum-norm point: Wolfe against the faces (m ≤ 6)" begin
    rng = MersenneTwister(20261219)
    worst = 0.0
    for m in 2:6, n in (1, 3, 10), regime in REGIMES, _ in 1:2
        JF = instance(rng, m, n, regime)
        γ, status, _ = wolfe(JF)
        γf, = MOSolvers.simplex_qp(Symmetric(JF * JF'))
        @test solved(status) && on_simplex(γ)
        e = θerror(JF, γ, bigθ(JF, γf))
        worst = max(worst, e)
        @test e <= 1e-10
        @test certificate(JF, γ) <= 1e-13
    end
    @test worst <= 1e-10
end

@testset "Minimum-norm point: Wolfe against HiGHS (7 ≤ m ≤ 50)" begin
    rng = MersenneTwister(20261220)
    compared = 0
    for m in (7, 8, 10, 15, 20, 30, 50), n in (3, 10, 50), regime in REGIMES
        JF = instance(rng, m, n, regime)
        γ, status, _ = wolfe(JF)
        @test solved(status) && on_simplex(γ)
        @test certificate(JF, γ) <= 1e-13
        γh = highs_reference(JF)
        regime === :normal && @test γh !== nothing
        γh === nothing && continue
        compared += 1
        θw, θh = bigθ(JF, γ), bigθ(JF, γh)
        B2 = maximum(sum(abs2, JF; dims=2))
        # Wolfe is never worse than HiGHS (θ is the largest value of -½‖JF'γ‖²) and agrees with it
        # to the accuracy of HiGHS in the well-conditioned instances.
        @test θw >= θh - 1e-12 * max(abs(θh), B2)
        regime === :normal && @test abs(θw - θh) <= 1e-7 * abs(θh) + 1e-12 * B2
    end
    @test compared >= 21
end

@testset "Minimum-norm point: constructed degenerate instances" begin
    # Points on the coordinate axes: λᵢ ∝ 1/sᵢ², ‖x‖² = 1/Σ 1/sᵢ². Norms from 1e-3 to 1e3 (Float64)
    # or 1e-1 to 1e1 (Float32): exact weights. Norms from 1e-8 to 1e8: ‖x‖ ≈ 1e-16·max‖p‖ is at the
    # rounding level of zero, where only θ to that level is defined (Wolfe 1976, Theorem 8.1).
    for (T, s, exact_weights) in ((Float64, exp10.(range(-3, 3; length=13)), true),
                                  (Float32, exp10.(range(-1, 1; length=9)), true),
                                  (Float64, exp10.(range(-8, 8; length=17)), false))
        JF = Matrix{T}(Diagonal(T.(s)))
        γ, status, _ = wolfe(JF)
        @test solved(status) && on_simplex(γ)
        exact = big.(1 ./ s .^ 2) ./ sum(big.(1 ./ s .^ 2))
        θstar = -1 / (2 * sum(big.(1 ./ s .^ 2)))
        if exact_weights
            @test maximum(abs.(big.(γ) .- exact)) <= 100 * eps(T)
            @test abs(bigθ(JF, γ) - θstar) <= 100 * eps(T) * abs(θstar)
        else
            @test θerror(JF, γ, θstar) <= 1
        end
        @test certificate(JF, γ) <= 10 * sqrt(length(s)) * eps(T)
    end
    # Vertices of the standard simplex in ℝ⁵⁰: x = 1/m, θ = -1/(2m).
    JF = Matrix(1.0I, 50, 50)
    γ, status, _ = wolfe(JF)
    @test solved(status) && maximum(abs.(γ .- 1 / 50)) <= 1e-14 && abs(bigθ(JF, γ) + 1 / 100) <= 1e-16
    # Exactly repeated rows, and the repeated rows with tiny perturbations.
    rng = MersenneTwister(5)
    base = randn(rng, 4, 6)
    for JF in (base[repeat(1:4, 5), :], base[repeat(1:4, 5), :] .+ 1e-12 .* randn(rng, 20, 6))
        γ, status, _ = wolfe(JF)
        γf, = MOSolvers.simplex_qp(Symmetric(base * base'))
        @test solved(status) && on_simplex(γ)
        @test θerror(JF, γ, bigθ(base, γf)) <= 1e-9
        @test certificate(JF, γ) <= 1e-13
    end
    # Rank one with gradients of both signs: Pareto critical, θ* = 0.
    v = randn(rng, 8)
    JF = [2.0, -1.0, 0.5, 3.0, -4.0, 1e-3, 7.0, -0.25] * v'
    γ, status, _ = wolfe(JF)
    @test solved(status) && abs(bigθ(JF, γ)) <= eps() * maximum(sum(abs2, JF; dims=2))
    # Rank one with gradients of one sign: the shortest gradient.
    JF = abs.([2.0, 1.0, 0.5, 3.0, 4.0, 1e-3, 7.0, 0.25, 9.0]) * v'
    γ, status, _ = wolfe(JF)
    @test solved(status) && γ[6] ≈ 1 && θerror(JF, γ, -big(1e-3)^2 * sum(abs2, big.(v)) / 2) <= 1e-12
    # Collinear points on a line that misses the origin: the foot of the perpendicular.
    a, b = [1.0, 2.0, -1.0], [1.0, -1.0, 0.5]
    t = [-3.0, -2.0, -1.5, 0.0, 0.7, 1.0, 2.5, 4.0]
    JF = permutedims(reduce(hcat, [a .+ tᵢ .* b for tᵢ in t]))
    γ, status, _ = wolfe(JF)
    tstar = -dot(a, b) / dot(b, b)
    @test solved(status) && θerror(JF, γ, -sum(abs2, big.(a) .+ big(tstar) .* big.(b)) / 2) <= 1e-12
    # Norms spread beyond 1/eps with the answer off the shortest point: on the segment from
    # p₁ = ε(1, 1) to p₂ = (-1, 1/2) the weight of p₂ is about 0.4ε and moves x by a third of ‖x‖.
    for (T, ε) in ((Float64, 1e-16), (Float64, 1e-25), (Float32, 1f-8))
        JF = T[ε ε; -1 0.5]
        γ, status, iterations = wolfe(JF)
        xerror = setprecision(BigFloat, 256) do
            p1, p2 = big.(JF[1, :]), big.(JF[2, :])
            xstar = p1 - dot(p1, p2 - p1) / dot(p2 - p1, p2 - p1) * (p2 - p1)
            Float64(norm(big.(JF)' * big.(γ) - xstar) / norm(xstar))
        end
        @test solved(status) && on_simplex(γ) && iterations >= 1
        @test xerror <= 100 * eps(T)
    end
    # A zero gradient, and all gradients equal.
    JF = randn(rng, 9, 4); JF[5, :] .= 0
    γ, status, iterations = wolfe(JF)
    @test status === :optimal && γ[5] == 1 && iterations == 0
    JF = repeat(randn(rng, 1, 4), 9)
    γ, status, _ = wolfe(JF)
    @test solved(status) && on_simplex(γ) && θerror(JF, γ, -sum(abs2, big.(JF[1, :])) / 2) <= 1e-14
    # The origin inside the hull (m > n + 1): θ* = 0.
    JF = randn(rng, 40, 5)
    γ, status, _ = wolfe(JF)
    @test solved(status) && abs(bigθ(JF, γ)) <= 100 * eps() * maximum(sum(abs2, JF; dims=2))
end

@testset "Minimum-norm point: saved Jacobians of SteepestDescent runs" begin
    # A1: MGH33, JF of rank 1 at a Pareto critical point; HiGHS cycled on this QP.
    JF, _ = read_case("A1_mgh33_x1")
    B2 = maximum(sum(abs2, JF; dims=2))
    for T in (Float64, Float32)
        γ, status, _ = wolfe(T.(JF))
        @test solved(status) && on_simplex(γ) && abs(bigθ(JF, γ)) <= eps(T) * B2
    end
    d = zeros(10)
    @test MOSolvers.steepest_descent_direction!(d, JF)[2] && dot(d, d) / 2 <= eps() * B2
    # A2: MGH9 (m = 15). At the saved initial points HiGHS solved the QP.
    for name in ("A2_mgh9_x01", "A2_mgh9_x04")
        JF, _ = read_case(name)
        γ, status, _ = wolfe(JF)
        γh = highs_reference(JF)
        @test solved(status) && certificate(JF, γ) <= 1e-13
        @test γh !== nothing && θerror(JF, γ, bigθ(JF, γh)) <= 1e-8
        γ32, status32, _ = wolfe(Float32.(JF))
        @test solved(status32) && θerror(Float32.(JF), γ32, bigθ(Float32.(JF), γ)) <= 1e-4
    end
    # A2: MGH9 with x₂ < 0, where the gradients grow like exp(|x₂|(tᵢ - x₃)²/2) and M = JF·JF' has
    # entries above 1e15, which HiGHS refuses. Rows: ∇fᵢ = eᵢ·(1, -x₁(tᵢ - x₃)²/2, x₁x₂(tᵢ - x₃)).
    x = [0.4, -2.5, 0.2]
    t = [(8 - i) / 2 for i in 1:15]
    e = exp.(-x[2] .* (t .- x[3]) .^ 2 ./ 2)
    JF = hcat(e, -x[1] .* (t .- x[3]) .^ 2 ./ 2 .* e, x[1] * x[2] .* (t .- x[3]) .* e)
    @test maximum(abs, JF * JF') > 1e15 && highs_reference(JF) === nothing
    γ, status, _ = wolfe(JF)
    @test solved(status) && certificate(JF, γ) <= 1e-13
    d = zeros(3)
    @test MOSolvers.steepest_descent_direction!(d, JF)[2]
    @test all(JF * d .<= -dot(d, d) * (1 - 1e-10))
    # A3: DTLZ2/3/5 far outside the box (m = 3, 5; in the solvers, faces). Wolfe gives the
    # reference weights computed in BigFloat, as the faces do.
    for name in ("A3_dtlz2_x02", "A3_dtlz2_x03", "A3_dtlz3_x01", "A3_dtlz3_x02", "A3_dtlz5_x02", "A3_dtlz5_x04")
        JF, γref = read_case(name)
        γ, status, _ = wolfe(JF)
        γf, = MOSolvers.simplex_qp(Symmetric(JF * JF'))
        @test solved(status) && on_simplex(γ)
        @test θerror(JF, γ, bigθ(JF, γref)) <= 1e-12
        @test θerror(JF, γ, bigθ(JF, γf)) <= 1e-12
        # In Float32 the data themselves change θ by far more than eps(Float32): only validity.
        γ32, status32, _ = wolfe(Float32.(JF))
        @test solved(status32) && on_simplex(γ32)
    end
end

@testset "Minimum-norm point: Float32 and other element types" begin
    rng = MersenneTwister(32)
    for m in (7, 12, 30), n in (3, 20), regime in REGIMES
        JF = Float32.(instance(rng, m, n, regime))
        γ, status, _ = wolfe(JF)
        @test eltype(γ) === Float32 && solved(status) && on_simplex(γ)
        γ64, = wolfe(Float64.(JF))
        # Same (Float32) data in Float64: θ agrees to the accuracy of Float32.
        @test θerror(JF, γ, bigθ(JF, γ64)) <= 1e-3
    end
    JF = randn(rng, 9, 4)
    γb, status, _ = wolfe(big.(JF))
    γ, = wolfe(JF)
    @test eltype(γb) === BigFloat && solved(status) && maximum(abs.(γb .- γ)) <= 1e-12
    γh, status, _ = wolfe(Float16.(JF))
    @test eltype(γh) === Float16 && solved(status) && on_simplex(γh)
end

@testset "Minimum-norm point: inference and allocations" begin
    rng = MersenneTwister(11)
    for T in (Float64, Float32, BigFloat)
        JF = T.(randn(rng, 9, 4))
        γ, ws = zeros(T, 9), MOSolvers.MinNormPointWorkspace{T}(9, 4)
        @test (@inferred MOSolvers.min_norm_point!(γ, ws, JF)) isa Tuple{Symbol, Int}
        for m in (3, 9)
            @test (@inferred MOSolvers.steepest_descent_weights(JF[1:m, :])) isa Tuple{Vector{T}, Bool, String}
        end
    end
    @test (@inferred MOSolvers.max_norm_measure(randn(rng, 3, 4))) isa Tuple{Float64, Bool, String}
    # No allocation in a call with a workspace (warm), including the reductions of a dependent
    # corral (repeated and rank-one rows) and an origin inside the hull.
    allocations(γ, ws, JF) = @allocated MOSolvers.min_norm_point!(γ, ws, JF)
    for T in (Float64, Float32), regime in REGIMES, (m, n) in ((7, 3), (20, 30), (40, 5))
        JF = T.(instance(rng, m, n, regime))
        γ, ws = zeros(T, m), MOSolvers.MinNormPointWorkspace{T}(m, n)
        MOSolvers.min_norm_point!(γ, ws, JF)
        @test allocations(γ, ws, JF) == 0
    end
end

@testset "Minimum-norm point: limits and invalid data" begin
    rng = MersenneTwister(3)
    JF = randn(rng, 30, 10)
    γ, status, iterations = wolfe(JF; max_iter=1)
    @test status === :max_iter && iterations == 1 && all(isnan, γ)
    γ, success, message = MOSolvers.steepest_descent_weights(JF; max_iter=1)
    @test !success && all(isnan, γ) && message == "minimum-norm point (Wolfe): no solution in 1 major cycles"
    d = zeros(10)
    for bad in (NaN, Inf, -Inf)
        JFbad = copy(JF); JFbad[4, 2] = bad
        γ, status, _ = wolfe(JFbad)
        @test status === :nonfinite && all(isnan, γ)
        γ, success, message = MOSolvers.steepest_descent_weights(JFbad)
        @test !success && message == "minimum-norm point (Wolfe): nonfinite Jacobian or weights"
        @test !MOSolvers.steepest_descent_direction!(d, JFbad)[2]
    end
    @test_throws DimensionMismatch MOSolvers.min_norm_point!(zeros(30), MOSolvers.MinNormPointWorkspace{Float64}(30, 9), JF)
    @test_throws DimensionMismatch MOSolvers.min_norm_point!(zeros(29), MOSolvers.MinNormPointWorkspace{Float64}(30, 10), JF)
    @test_throws ArgumentError MOSolvers.MinNormPointWorkspace{Float64}(0, 3)
    @test_throws ArgumentError MOSolvers.simplex_qp(Symmetric(JF * JF'))
    # m ≤ 6: the former subproblem, bit for bit; for m = 2, whose second weight was 1 - t, up to
    # the rounding of a quotient of numbers of order one.
    for m in 1:6
        J = randn(rng, m, 5)
        γ, M = MOSolvers.steepest_descent_weights(J)[1], Symmetric(J * J')
        if m == 2
            t = clamp((M[2, 2] - M[1, 2]) / (M[1, 1] - 2M[1, 2] + M[2, 2]), 0, 1)
            @test maximum(abs.(γ .- [t, 1 - t])) <= 4eps()
        else
            @test γ == MOSolvers.simplex_qp(M)[1]
        end
    end
end

@testset "Subproblem protections: HiGHS (max_norm_measure, CondG)" begin
    JF = [1.0 -2.0 0.5; -0.5 1.0 1.5; 0.3 0.2 -1.0]
    value, success, _ = MOSolvers.max_norm_measure(JF)
    @test success && value > 0
    @test MOSolvers.max_norm_measure(JF; max_time=10.0)[1] == value
    @test MOSolvers.max_norm_measure(JF; max_time=0.0) === (NaN, false, "HiGHS: TIME_LIMIT")
    @test MOSolvers.max_norm_measure(JF; max_iter=0) === (NaN, false, "HiGHS: ITERATION_LIMIT")
    for bad in (NaN, Inf, -Inf)
        JFbad = copy(JF); JFbad[1, 3] = bad
        @test MOSolvers.max_norm_measure(JFbad) === (NaN, false, "Invalid input: nonfinite Jacobian")
        @test MOSolvers.max_norm_measure(JFbad[1:1, :]) === (NaN, false, "Invalid input: nonfinite Jacobian")
    end
    # Coefficients above 1e15, which HiGHS refuses with an exception.
    value, success, message = MOSolvers.max_norm_measure([1e16 1.0; -1.0 2.0; 3.0 -1e17])
    @test isnan(value) && !success && startswith(message, "HiGHS: exception ")
    # Time limit of a subproblem: the time left, at most the cap; the cap when none is left.
    @test MOSolvers._subproblem_time_limit(3600.0, time(), 5.0) == 5.0
    @test 0 < MOSolvers._subproblem_time_limit(1.0, time()) <= 1.0
    @test MOSolvers._subproblem_time_limit(1.0, time() - 2.0, 5.0) == 5.0
    @test MOSolvers._subproblem_time_limit(0.0, time()) == Inf
    # SteepestDescent with the max-norm measure and max_time = 0 still tests the initial point.
    f(x) = [sum(abs2, x .- 1), sum(abs2, x .+ 1)]
    Jf(x) = permutedims(hcat(2 .* (x .- 1), 2 .* (x .+ 1)))
    r = SteepestDescent(f, Jf, [3.0, -2.0], SteepestDescent_options(verbose=0, max_time=0.0, stationarity_norm=:max))
    @test r.status === :max_time && isfinite(r.abs_theta)
    # CondG subproblem: no time, and a gradient above 1e15, which HiGHS refuses with an exception.
    x, J, h = [0.5, 0.5], [1.0 2.0; -1.0 0.5], zeros(2)
    lb, ub = [-1.0, -1.0], [1.0, 1.0]
    θ, u, success, message = MOSolvers.subproblem_condg(x, J, h, nothing, lb, ub; max_time=0.0)
    @test isnan(θ) && all(isnan, u) && !success && message == "TIME_LIMIT"
    θ, u, success, message = MOSolvers.subproblem_condg(x, [1e16 2.0; -1.0 0.5], h, nothing, lb, ub)
    @test isnan(θ) && all(isnan, u) && !success && startswith(message, "HiGHS: exception ")
    r = CondG(y -> [1e16 * y[1], sum(abs2, y)], y -> [1e16 0.0; 2y[1] 2y[2]], [0.5, 0.5], CondG_options(verbose=0); lb, ub)
    @test r.status === :subproblem_failure && startswith(r.message, "The subproblem of CondG failed: HiGHS: exception ")
end

@testset "Subproblem protections: Ipopt (ProxGrad, PDFPM)" begin
    x, J, h = [0.5, 0.5], [1.0 2.0; -1.0 0.5], zeros(2)
    lb, ub = [-1.0, -1.0], [1.0, 1.0]
    for sub in (MOSolvers.subproblem_proxgrad, MOSolvers.subproblem_pdfpm)
        θ, u, success, message = sub(x, J, h, FailingEvaluation(), lb, ub)
        @test isnan(θ) && all(isnan, u) && !success && message == "Ipopt: exception ErrorException: evaluation failed"
    end
    f(y) = [sum(abs2, y), sum(abs2, y .- 1)]
    Jf(y) = permutedims(hcat(2y, 2(y .- 1)))
    r = ProxGrad(f, Jf, [0.5, 0.5], ProxGrad_options(verbose=0); h=FailingEvaluation(), lb, ub)
    @test r.status === :subproblem_failure && occursin("Ipopt: exception ", r.message)
    r = PDFPM(f, [0.5, 0.5], PDFPM_options(verbose=0); evalJf=Jf, h=FailingEvaluation(), lb, ub)
    @test r.status === :subproblem_failure && occursin("Ipopt: exception ", r.message)
end
