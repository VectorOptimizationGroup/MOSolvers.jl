# Subproblems of the multiobjective steepest descent method (Fliege and Svaiter, 2000).
#
# With the Jacobian JF (m × n, row i = ∇f_i(x)'), the steepest descent direction is
# d = -JF'γ, where γ minimizes ½‖JF'γ‖² over the unit simplex (the dual of problem (2)
# of Fliege and Svaiter). The optimal value of (2) is θ = -½‖d‖².
#
# m ≤ 6: closed form (m = 2) or enumeration of the faces of the simplex, from M = JF·JF'. The
# weights are checked on the rows of JF; if they fail, the algorithm for m ≥ 7 is run, and of the
# two sets of weights the one with the shorter JF'γ is kept.
# m ≥ 7: Wolfe's minimum-norm-point algorithm on the rows of JF (min_norm_point.jl), which
# does not form M.

"""
    simplex_qp(M::AbstractMatrix{T}) -> (γ, success, message)

Minimize `½ γ'Mγ` over the unit simplex for a symmetric positive semidefinite `M`
of order `m ≤ 6`: closed form for `m = 2`, enumeration of the faces otherwise. For
`m ≥ 7`, use [`steepest_descent_weights`](@ref), which works on the Jacobian; here it
throws an `ArgumentError`.
"""
function simplex_qp(M::AbstractMatrix{T}) where {T<:AbstractFloat}
    m = size(M, 1)
    size(M, 2) == m || throw(DimensionMismatch("M must be square"))
    m == 1 && return [one(T)], true, ""
    m == 2 && return _simplex_qp_two(M), true, ""
    m <= 6 && return _simplex_qp_faces(M), true, ""
    throw(ArgumentError("simplex_qp takes m ≤ 6; for m = $m use steepest_descent_weights(JF)"))
end

# Minimizer of q(t) = ½‖t g₁ + (1 - t) g₂‖² on [0, 1], with M = Gram matrix of g₁, g₂. The weight
# of g₂ is not computed as 1 - t, which loses its digits when it is small.
function _simplex_qp_two(M::AbstractMatrix{T}) where {T}
    a = M[1, 1] - 2 * M[1, 2] + M[2, 2]  # ‖g₁ - g₂‖² ≥ 0
    if zero(T) < a < T(Inf)
        return clamp.(T[(M[2, 2] - M[1, 2]) / a, (M[1, 1] - M[1, 2]) / a], zero(T), one(T))
    end
    # g₁ = g₂ up to rounding (q is constant), or a overflows: the endpoint with the smaller value
    return M[1, 1] <= M[2, 2] ? T[1, 0] : T[0, 1]
end

# Every minimizer of a convex quadratic over the simplex solves the KKT system on the face
# spanned by its support: [M_SS 1; 1' 0] [γ_S; -μ] = [0; 1] with γ_S ≥ 0. Solving that
# system on each of the 2^m - 1 faces and keeping the feasible solution with the least value
# gives a global minimizer.
function _simplex_qp_faces(M::AbstractMatrix{T}) where {T}
    m = size(M, 1)
    best_value = T(Inf)
    best = zeros(T, m)
    for mask in 1:(2^m - 1)
        S = [i for i in 1:m if (mask >> (i - 1)) & 1 == 1]
        k = length(S)
        K = zeros(T, k + 1, k + 1)
        K[1:k, 1:k] .= view(M, S, S)
        K[1:k, k + 1] .= one(T)
        K[k + 1, 1:k] .= one(T)
        rhs = zeros(T, k + 1)
        rhs[k + 1] = one(T)
        sol = try
            K \ rhs
        catch e
            e isa LinearAlgebra.SingularException || rethrow()
            pinv(K) * rhs
        end
        all(isfinite, sol) || continue
        norm(K * sol - rhs) <= sqrt(eps(T)) * (1 + norm(K)) || continue
        γS = view(sol, 1:k)
        minimum(γS) >= -sqrt(eps(T)) || continue
        γ = zeros(T, m)
        γ[S] .= max.(γS, zero(T))
        γ ./= sum(γ)
        value = dot(γ, M * γ) / 2
        if value < best_value
            best_value = value
            best = γ
        end
    end
    return best
end

"""
    SteepestDescentWorkspace{T}(m, n)

Storage that [`steepest_descent_direction!`](@ref) reuses along a run with `m` objectives and
`n` variables: the weights `γ` and the workspace of [`min_norm_point!`](@ref).
"""
struct SteepestDescentWorkspace{T<:AbstractFloat}
    γ::Vector{T}
    min_norm::MinNormPointWorkspace{T}
    SteepestDescentWorkspace{T}(m::Integer, n::Integer) where {T<:AbstractFloat} =
        new{T}(Vector{T}(undef, m), MinNormPointWorkspace{T}(m, n))
end

"""
    steepest_descent_weights(JF, workspace=nothing; max_iter=50m + 100) -> (γ, success, message)

Weights `γ` of the steepest descent direction `d = -JF'γ`: a minimizer of `½‖JF'γ‖²` over the
unit simplex. For `m ≤ 6`, [`simplex_qp`](@ref) on `JF·JF'`, when its weights pass the optimality
test on the rows of `JF`; otherwise, and for `m ≥ 7`, Wolfe's minimum-norm-point algorithm
([`min_norm_point!`](@ref)) on the rows of `JF`, with at most `max_iter` major cycles. When the
weights of `simplex_qp` fail the test, they are still returned if their `JF'γ` is shorter than
that of the weights of the algorithm. On
failure (`success == false`), `γ` is filled with `NaN` and `message` gives the cause. With a
[`SteepestDescentWorkspace`](@ref), the minimum-norm-point algorithm does not allocate and the `γ`
returned is `workspace.γ`, overwritten by the next call.
"""
function steepest_descent_weights(JF::AbstractMatrix{T},
                                  workspace::Union{Nothing, SteepestDescentWorkspace{T}} = nothing;
                                  max_iter::Integer = 50 * size(JF, 1) + 100) where {T<:AbstractFloat}
    m, n = size(JF)
    candidate = nothing
    if m <= 6
        M = JF * JF'
        if all(isfinite, M)  # not when JF has a nonfinite value or M overflows
            candidate, = simplex_qp(Symmetric(M))
            _is_min_norm(JF, candidate) && return candidate, true, ""
        end
    end
    γ, ws = workspace === nothing ? (Vector{T}(undef, m), MinNormPointWorkspace{T}(m, n)) :
                                    (workspace.γ, workspace.min_norm)
    status, iterations = min_norm_point!(γ, ws, JF; max_iter)
    if status in (:optimal, :stalled)
        # Both sets of weights are on the simplex, and ‖x - x*‖² ≤ ‖x‖² - ‖x*‖² for x = JF'γ and
        # the minimum-norm point x*: the shorter x is the one with the better bound. The stop of
        # Wolfe's algorithm allows for the rounding of the slopes, which near a Pareto critical
        # point can exceed ‖x‖²; the weights from M can then be the better ones.
        candidate !== nothing && _combination_norm(JF, candidate) < _combination_norm(JF, γ) &&
            copyto!(γ, candidate)
        return γ, true, ""
    end
    status === :max_iter &&
        return γ, false, "minimum-norm point (Wolfe): no solution in $iterations major cycles"
    return γ, false, "minimum-norm point (Wolfe): nonfinite Jacobian or weights"
end

# Optimality test of x = JF'γ on the rows p_j of JF: xᵀp_j ≥ ‖x‖² for every j. A gap
# δ = max_j(‖x‖² - xᵀp_j) bounds the error, ‖x - x*‖² ≤ δ, with x* the minimum-norm point. The
# allowance is max(1e-6, √eps)·‖x‖² (a relative error of θ of at most twice that factor) plus the
# rounding of an x of the size of the shortest p_j; the rounding of the computed x,
# eps·Σγ_i‖p_i‖, counts in the gap. Weights that fail the test come from rounding errors of M that
# are not small against ‖x‖²: gradients of very different norms, a small ‖x‖, or two faces with
# nearly equal values. Correct weights can also fail, when the slopes xᵀp_j are lost in rounding.
function _is_min_norm(JF::AbstractMatrix{T}, γ::Vector{T}) where {T}
    m, n = size(JF)
    x = JF' * γ
    xx = dot(x, x)
    nrm = [norm(view(JF, i, :)) for i in 1:m]
    tol = eps(T) * (10 * sqrt(T(max(m, n))) * (sqrt(xx) + minimum(nrm)) - dot(γ, nrm))
    slack = max(T(1e-6), sqrt(eps(T)))
    return all(i -> xx - dot(view(JF, i, :), x) <= slack * xx + tol * nrm[i], 1:m)
end

# ‖JF'γ‖, each component of JF'γ accumulated in twice the working precision: the products with
# `fma` and the sums with the error-free transformation of Knuth (Ogita, Rump and Oishi, SIAM J.
# Sci. Comput. 26, 2005, algorithm Dot2). In the working precision the error of JF'γ is of the order
# of eps·Σγ_i‖p_i‖, which hides the difference between two sets of weights when JF'γ is much
# shorter than the gradients. The components are scaled by a power of two before the norm, whose
# digits would be lost when their squares underflow.
function _combination_norm(JF::AbstractMatrix{T}, γ::AbstractVector{T}) where {T}
    m, n = size(JF)
    x = Vector{T}(undef, n)
    @inbounds for j in 1:n
        s = c = zero(T)
        for i in 1:m
            p = γ[i] * JF[i, j]
            e = fma(γ[i], JF[i, j], -p)
            t = s + p
            z = t - s
            c += ((s - (t - z)) + (p - z)) + e
            s = t
        end
        x[j] = s + c
    end
    a = maximum(abs, x)
    (iszero(a) || !isfinite(a)) && return a
    e = exponent(a)
    x .= ldexp.(x, -e)
    return ldexp(norm(x), e)
end

"""
    steepest_descent_direction!(d, JF, workspace=nothing) -> (γ, success, message)

Write the steepest descent direction `d = -JF'γ` and return the weights `γ` (see
[`steepest_descent_weights`](@ref) for `workspace`).
`abs(θ) = ½‖d‖²` is the optimal value of problem (2) of Fliege and Svaiter in absolute value.
"""
function steepest_descent_direction!(d::AbstractVector{T}, JF::AbstractMatrix{T},
                                     workspace::Union{Nothing, SteepestDescentWorkspace{T}} = nothing) where {T<:AbstractFloat}
    γ, success, message = steepest_descent_weights(JF, workspace)
    success || return γ, false, message
    mul!(d, JF', γ)
    d .*= -one(T)
    return γ, true, ""
end

# Descent safeguard for badly scaled Jacobians.
#
# In exact arithmetic v = -JF'γ satisfies ∇f_i'v ≤ -‖v‖² for every i. The computed v carries
# an error of order eps·Σ_j γ_j‖∇f_j‖, so the computed slope ∇f_i'v is uncertain by about
# eps·‖∇f_i‖·Σ_j γ_j‖∇f_j‖. When some ‖∇f_i‖ is many orders of magnitude above ‖v‖ (for
# example F(x) ~ 1e30 next to objectives of order one), that uncertainty exceeds ‖v‖² and the
# sign of the slope is decided by rounding, although the weights γ are exact.
#
# Fallback: the steepest descent direction w of the scaled objectives f_i/s_i, with
# s_i = max(1, ‖∇f_i(x)‖_∞). In exact arithmetic ∇f_i'w = s_i·(∇f_i/s_i)'w ≤ -s_i‖w‖² < 0,
# so w is a descent direction for every objective, and the scaled gradients have entries of
# magnitude at most one, which keeps the rounding error of the slopes below that margin unless
# w itself is negligible. The factors are computed at the current point and only replace a
# direction that fails the descent test, so every run in which v(x) passes the test is
# unchanged.

"""
    _scaled_descent_direction!(d, slopes, JF) -> Bool

Overwrite `d` with the steepest descent direction of the objectives scaled by
`1/max(1, ‖∇fᵢ(x)‖∞)` and `slopes` with `JF·d`. Return `true` when every slope is finite and
negative. Used only when `v(x)` fails that test (see the comment above).
"""
function _scaled_descent_direction!(d::AbstractVector{T}, slopes::AbstractVector{T},
                                    JF::AbstractMatrix{T}) where {T<:AbstractFloat}
    all(isfinite, JF) || return false
    scaled = similar(JF)
    for i in axes(JF, 1)
        scaled[i, :] .= view(JF, i, :) ./ max(one(T), norm(view(JF, i, :), Inf))
    end
    _, success, _ = steepest_descent_direction!(d, scaled)
    success || return false
    mul!(slopes, JF, d)
    return all(isfinite, slopes) && maximum(slopes) < zero(T)
end

"""
    max_norm_measure(JF; max_time=Inf, max_iter=10_000) -> (value, success, message)

`min ‖JF'γ‖_∞` over the unit simplex, by a linear program (HiGHS); for one objective,
`‖∇f(x)‖_∞`. It is zero exactly at Pareto critical points and equals `-β(x)`, the optimal
value of problem (5) of Fliege and Svaiter with the constraint `‖v‖₁ ≤ 1`.

HiGHS runs with a time limit of `max_time` seconds (none when `Inf`) and at most `max_iter`
simplex or interior-point iterations. A `JF` with a value that is not finite, an exception
thrown by HiGHS or JuMP, and any status other than optimal give `success == false`, with
`value = NaN` and the cause in `message`.
"""
function max_norm_measure(JF::AbstractMatrix{T}; max_time::Real = Inf, max_iter::Integer = 10_000) where {T<:AbstractFloat}
    m, n = size(JF)
    all(isfinite, JF) || return T(NaN), false, "Invalid input: nonfinite Jacobian"
    m == 1 && return norm(view(JF, 1, :), Inf), true, ""
    try
        model = Model(HiGHS.Optimizer)
        set_silent(model)
        isfinite(max_time) && set_time_limit_sec(model, max(Float64(max_time), 0.0))
        set_attribute(model, "simplex_iteration_limit", Int(max_iter))
        set_attribute(model, "ipm_iteration_limit", Int(max_iter))
        @variable(model, γ[1:m] >= 0)
        @variable(model, t)
        @constraint(model, sum(γ) == 1)
        J = Float64.(JF)
        for j in 1:n
            e = sum(J[i, j] * γ[i] for i in 1:m)
            @constraint(model, e <= t)
            @constraint(model, -e <= t)
        end
        @objective(model, Min, t)
        optimize!(model)
        if !is_solved_and_feasible(model)
            return T(NaN), false, "HiGHS: $(termination_status(model))"
        end
        γv = max.(T.(value.(γ)), zero(T))
        γv ./= sum(γv)
        return norm(JF' * γv, Inf), true, ""
    catch e
        e isa InterruptException && rethrow()
        return T(NaN), false, "HiGHS: exception " * _exception_summary(e)
    end
end
