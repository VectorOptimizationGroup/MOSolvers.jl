# Minimum-norm point of a polytope: Wolfe's algorithm (Wolfe, 1976).
#
# Given the rows p_1, …, p_m of JF (m × n), find the weights γ of the point of least Euclidean norm
# in conv{p_1, …, p_m}, that is, a minimizer of ½‖JF'γ‖² over the unit simplex. For JF = Jacobian,
# this is the dual of the steepest descent subproblem of Fliege and Svaiter (2000).
#
# Reimplementation of the algorithm of P. Wolfe, "Finding the nearest point in a polytope",
# Math. Program. 11 (1976) 128–149, Sections 3 and 4 (major and minor cycles, the rule 1(b) that
# adjoins the point minimizing xᵀp_j, and the stop 1(d) when that point is already in the corral).
# Modified to meet the degenerate Jacobians of multiobjective problems (points repeated or nearly
# affinely dependent, rank one, norms spread over many orders of magnitude):
#
# - the affine minimizer of the corral S is computed from the columns p_i/‖p_i‖ (scale
#   invariant), as a least-squares problem with the equality constraint Σλ_i = 1 eliminated by a
#   Householder reflection, and a QR factorization with column pivoting of the rest, instead of
#   the seminormal equations of Wolfe's Method D (Section 5); a prototype with those equations
#   lost accuracy in degenerate cases (MOSolvers ResearchMemory, INV-008);
# - a corral found affinely dependent in floating point (numerical rank of that QR) is reduced
#   along a vector of its null space, as in the proof of Carathéodory's theorem: x is unchanged
#   and one point leaves; theory excludes this case, rounding does not;
# - the data are scaled by a power of two (exact) so that max|JF_ij| < 2, which avoids overflow
#   in ‖p_i‖² (the weights do not depend on the scale);
# - the optimality test 1(c) allows tol·‖p_j‖(‖x‖ + Σ_S λ_i‖p_i‖) for rounding, tol = 10√max(m, n)·eps(T):
#   relative to ‖x‖‖p_j‖ and, like Wolfe's allowance Z₁·max(‖p_j‖², max_S‖p_i‖²), absolute in
#   the size of the corral points (the error of forming x = Σλ_i p_i), so that an x at the
#   rounding level of zero stops;
# - a major cycle that does not decrease ‖x‖ (Wolfe, Section 3: it always does in exact
#   arithmetic) stops the method as stalled, instead of repeating the same cycle;
# - the number of major cycles is limited, with an explicit status (De Loera, Haddock and
#   Rademacher, SIAM J. Comput. 49(1), 2020, show that the number of cycles of Wolfe's method can
#   be exponential, for the "minnorm" insertion rule).
#
# Open-source implementations consulted (no code copied; ideas credited where used):
# - `sfo_min_norm_point.m`, SFO toolbox of A. Krause (BSD license, version 2.0, 2010): affine
#   minimizer from the differences of the corral points, and tolerances on the weights;
# - `minnormpoint.m` in the SteinDiscrepancy.jl repository of J. Gorham and L. Mackey (MIT):
#   balancing the constraint row eeᵀ by max‖p_i‖² (the scale-invariance idea used here takes
#   it further), a limit on the inner cycles, and an exit when the factorization fails;
# - `fujishige_wolfe.py` in the product-mix repository of E. Lock (AGPL-3.0): Wolfe's test 1(c)
#   with the allowance Z₁·max(‖p_j‖², max_S‖p_i‖²) and a test of a repeated point before it is
#   adjoined (here, the stop 1(d));
# - `min_norm_point.py` in the discrete-modulus repository of N. Albin (BSD-3-Clause): separate
#   limits on major and minor cycles with an explicit failure (here, the minor cycles are bounded
#   by the corral size, so only the major cycles are limited).

"""
    MinNormPointWorkspace{T}(m, n)

Preallocated storage for [`min_norm_point!`](@ref) with `m` points in `T^n`. One workspace
serves any number of calls with the same `m` and `n`; `min_norm_point!` does not allocate for
`T = Float64` or `Float32`.
"""
struct MinNormPointWorkspace{T<:AbstractFloat}
    P::Matrix{T}       # n × m: the points, scaled by a power of two, as columns
    nrm::Vector{T}     # m: ‖p_i‖ of the scaled points
    g::Vector{T}       # m: p_iᵀx
    x::Vector{T}       # n: current point
    S::Vector{Int}     # corral (indices of points)
    λ::Vector{T}       # barycentric weights of x in the corral
    α::Vector{T}       # affine minimizer of the corral, or a null direction
    B::Matrix{T}       # n × kmax: unit columns, then the QR factors
    v::Vector{T}       # Householder vector of the constraint row
    u::Vector{T}       # n: B·v
    rhs::Vector{T}     # n: right-hand side of the least-squares problem
    beta::Vector{T}    # scalars of the reflections of the pivoted QR
    rdiag::Vector{T}   # diagonal of R
    jpvt::Vector{Int}  # column permutation of the pivoted QR
    y::Vector{T}       # solution in pivoted order
    function MinNormPointWorkspace{T}(m::Integer, n::Integer) where {T<:AbstractFloat}
        m >= 1 && n >= 1 || throw(ArgumentError("m and n must be positive"))
        kmax = min(m, n + 2)
        new{T}(Matrix{T}(undef, n, m), Vector{T}(undef, m), Vector{T}(undef, m), Vector{T}(undef, n),
               Vector{Int}(undef, kmax), Vector{T}(undef, kmax), Vector{T}(undef, kmax),
               Matrix{T}(undef, n, kmax), Vector{T}(undef, kmax), Vector{T}(undef, n),
               Vector{T}(undef, n), Vector{T}(undef, kmax), Vector{T}(undef, kmax),
               Vector{Int}(undef, kmax), Vector{T}(undef, kmax))
    end
end

"""
    min_norm_point!(γ, ws, JF; max_iter=50m + 100, tol=10√max(m, n)·eps(T)) -> (status, iterations)

Weights `γ` (length `m`, on the unit simplex) of the point of least Euclidean norm in the convex
hull of the rows of `JF` (`m × n`), that is, a minimizer of `½‖JF'γ‖²` over the unit simplex, by
Wolfe's algorithm (Math. Program. 11, 1976). `ws` is a [`MinNormPointWorkspace`](@ref) of the
same element type and size.

`status` is
- `:optimal`: Wolfe's optimality test holds, `xᵀp_j ≥ xᵀx − τ‖p_j‖(‖x‖ + Σᵢγᵢ‖p_i‖)` for every
  row `p_j`, with `x = JF'γ` and `τ = tol`;
- `:stalled`: the row chosen to enter is already in the corral (Wolfe's stop 1(d)), or a major
  cycle did not decrease `‖x‖`: `x` is the minimizer to rounding, the test above failing only by
  rounding error;
- `:max_iter`: `max_iter` major cycles without a stop; `γ` is filled with `NaN`;
- `:nonfinite`: `JF` has a value that is not finite, or the weights became nonfinite; `γ` is
  filled with `NaN`.

`iterations` is the number of major cycles.
"""
function min_norm_point!(γ::AbstractVector{T}, ws::MinNormPointWorkspace{T}, JF::AbstractMatrix{T};
                         max_iter::Integer = 50 * size(JF, 1) + 100,
                         tol::Real = 10 * sqrt(max(size(JF)...)) * eps(T)) where {T<:AbstractFloat}
    m, n = size(JF)
    size(ws.P) == (n, m) || throw(DimensionMismatch("workspace for $(size(ws.P, 2)) points in dimension $(size(ws.P, 1)), JF is $m × $n"))
    length(γ) == m || throw(DimensionMismatch("γ must have length $m"))
    P, nrm, g, x, S, λ = ws.P, ws.nrm, ws.g, ws.x, ws.S, ws.λ

    # Scale by a power of two, exactly, so that max|P_ij| < 2.
    s = zero(T)
    @inbounds for j in 1:n, i in 1:m
        a = abs(JF[i, j])
        isfinite(a) || (fill!(γ, T(NaN)); return :nonfinite, 0)
        s = max(s, a)
    end
    fill!(γ, zero(T))
    if iszero(s)                                  # every point is the origin
        γ[1] = one(T)
        return :optimal, 0
    end
    e = exponent(s)
    @inbounds for i in 1:m, j in 1:n
        P[j, i] = ldexp(JF[i, j], -e)
    end
    nmax = zero(T)
    @inbounds for i in 1:m
        t = zero(T)
        for j in 1:n
            t += P[j, i]^2
        end
        nrm[i] = sqrt(t)
        nmax = max(nmax, nrm[i])
    end
    tol = T(tol)

    # Step 0: the point of least norm. A point whose norm underflows against the largest one
    # (‖p_i‖ < √floatmin·max‖p‖) is taken as the origin, which is the answer; excluding it also
    # keeps 1/‖p_i‖ finite below. A point that is only small is not the answer: the larger points
    # can enter with weights of the order of ‖p_i‖/‖p_j‖ and change x by a fraction of ‖x‖.
    i0 = 1
    @inbounds for i in 2:m
        nrm[i] < nrm[i0] && (i0 = i)
    end
    if nrm[i0] < sqrt(floatmin(T)) * nmax
        γ[i0] = one(T)
        return :optimal, 0
    end
    k = 1
    S[1], λ[1] = i0, one(T)
    @inbounds for j in 1:n
        x[j] = P[j, i0]
    end

    status, iterations = :max_iter, 0
    while iterations < max_iter
        iterations += 1
        # Step 1: the point with least p_jᵀx; stop if no point is on the near side of H(x).
        xx = zero(T)
        @inbounds for j in 1:n
            xx += x[j]^2
        end
        jmin, gmin = 0, T(Inf)
        @inbounds for i in 1:m
            t = zero(T)
            for j in 1:n
                t += P[j, i] * x[j]
            end
            g[i] = t
            t < gmin && ((jmin, gmin) = (i, t))
        end
        if jmin == 0                              # nonfinite x
            status = :nonfinite
            break
        end
        # Allowance for rounding: relative to ‖x‖‖p_j‖, plus ‖p_j‖ times the error of forming
        # x = Σλ_i p_i (≈ tol·Σλ_i‖p_i‖), which dominates when x is at the rounding level of zero.
        nS = zero(T)
        @inbounds for l in 1:k
            nS += λ[l] * nrm[S[l]]
        end
        if xx - gmin <= tol * nrm[jmin] * (sqrt(xx) + nS)
            status = :optimal
            break
        end
        if _in_corral(S, k, jmin)
            status = :stalled
            break
        end
        k += 1
        S[k], λ[k] = jmin, zero(T)

        # Steps 2 and 3: minor cycles until the corral holds its affine minimizer.
        while true
            kind = _affine_minimizer!(ws, k)
            if kind === :nonfinite
                status = :nonfinite
                break
            elseif kind === :dependent
                # Affinely dependent in floating point: move λ along the null direction α until a
                # weight vanishes (x does not change) and drop that point.
                _orient_null_direction!(ws.α, k)
                t = T(Inf)
                @inbounds for i in 1:k
                    ws.α[i] < 0 && (t = min(t, λ[i] / -ws.α[i]))
                end
                isfinite(t) || (t = zero(T))      # α ≈ 0: drop the point of least weight
                @inbounds for i in 1:k
                    λ[i] += t * ws.α[i]
                end
                k = _drop_and_normalize!(S, λ, k)
                k == 1 && break
                continue
            end
            α = ws.α
            positive = true
            @inbounds for i in 1:k
                α[i] > 0 || (positive = false)
            end
            if positive
                @inbounds for i in 1:k
                    λ[i] = α[i]
                end
                break
            end
            # Step 3: the point of conv(S) nearest to the affine minimizer on the segment from x.
            θ = one(T)
            @inbounds for i in 1:k
                δ = λ[i] - α[i]
                α[i] <= 0 && δ > 0 && (θ = min(θ, λ[i] / δ))
            end
            @inbounds for i in 1:k
                λ[i] += θ * (α[i] - λ[i])
            end
            k = _drop_and_normalize!(S, λ, k)
            k == 1 && break
        end

        status === :nonfinite && break
        # x = P_S λ
        fill!(x, zero(T))
        @inbounds for l in 1:k
            c, w = S[l], λ[l]
            for j in 1:n
                x[j] += w * P[j, c]
            end
        end
        # ‖x‖ decreases strictly in every major cycle (Wolfe, Section 3); without decrease the
        # cycle only moved x by rounding, and the next one would repeat it.
        xnew = zero(T)
        @inbounds for j in 1:n
            xnew += x[j]^2
        end
        if !(xnew < xx)
            status = :stalled
            break
        end
    end

    if status === :max_iter || status === :nonfinite
        fill!(γ, T(NaN))
        return status, iterations
    end
    @inbounds for l in 1:k
        isfinite(λ[l]) || (fill!(γ, T(NaN)); return :nonfinite, iterations)
        γ[S[l]] = λ[l]
    end
    return status, iterations
end

function _in_corral(S::Vector{Int}, k::Int, j::Int)
    @inbounds for l in 1:k
        S[l] == j && return true
    end
    return false
end

# Drop the point of least weight and every point of nonpositive weight (at least one leaves),
# then put the weights back on the simplex. Returns the new corral size.
function _drop_and_normalize!(S::Vector{Int}, λ::Vector{T}, k::Int) where {T}
    imin = 1
    @inbounds for i in 2:k
        λ[i] < λ[imin] && (imin = i)
    end
    kk = 0
    total = zero(T)
    @inbounds for i in 1:k
        if i != imin && λ[i] > 0
            kk += 1
            S[kk], λ[kk] = S[i], λ[i]
            total += λ[i]
        end
    end
    if kk == 0                                    # only with nonfinite weights: keep the largest
        imax = 1
        @inbounds for i in 2:k
            λ[i] > λ[imax] && (imax = i)
        end
        S[1], λ[1] = S[imax], one(T)
        return 1
    end
    if kk == 1
        λ[1] = one(T)
        return 1
    end
    @inbounds for i in 1:kk
        λ[i] /= total
    end
    return kk
end

# A null direction of the corral has Σα_i = 0, so it has a negative component; its sign is
# arbitrary. Choose the sign with a negative component (both have one unless α ≈ 0).
function _orient_null_direction!(α::Vector{T}, k::Int) where {T}
    @inbounds for i in 1:k
        α[i] < 0 && return α
    end
    @inbounds for i in 1:k
        α[i] = -α[i]
    end
    return α
end

# Affine minimizer of the corral S[1:k]: λ minimizing ‖Σ λ_i p_i‖ subject to Σ λ_i = 1.
# With μ_i = ‖p_i‖λ_i, b_i = p_i/‖p_i‖ and c_i = 1/‖p_i‖, minimize ‖Bμ‖ subject to cᵀμ = 1.
# A Householder reflection H with Hc = r₁₁e₁ gives μ = H[1/r₁₁; w], with w minimizing
# ‖b₀/r₁₁ + B₂w‖ for [b₀ B₂] = BH, solved by a QR factorization of B₂ with column pivoting.
# Writes α[1:k] (normalized to Σα = 1) and returns :independent, or, if the numerical rank of B₂
# is below k − 1 (affine dependence), writes a null direction (P_Sα ≈ 0, Σα = 0) and returns
# :dependent; :nonfinite if a nonfinite value appeared.
function _affine_minimizer!(ws::MinNormPointWorkspace{T}, k::Int) where {T}
    P, nrm, S, α, B, v, u, rhs = ws.P, ws.nrm, ws.S, ws.α, ws.B, ws.v, ws.u, ws.rhs
    beta, rdiag, jpvt, y = ws.beta, ws.rdiag, ws.jpvt, ws.y
    n = size(P, 1)
    if k == 1
        α[1] = one(T)
        return :independent
    end

    # B = [p_i/‖p_i‖] and the reflection of c = (1/‖p_i‖).
    σ2 = zero(T)
    @inbounds for l in 1:k
        c, d = S[l], nrm[S[l]]
        for j in 1:n
            B[j, l] = P[j, c] / d
        end
        v[l] = inv(d)
        σ2 += v[l]^2
    end
    σ = sqrt(σ2)
    r11 = -σ                                      # c₁ > 0
    v[1] += σ                                     # v = c - r₁₁e₁
    hβ = inv(σ * v[1])                            # 2/(vᵀv)
    # B ← BH = B - hβ(Bv)vᵀ
    fill!(u, zero(T))
    @inbounds for l in 1:k
        vl = v[l]
        for j in 1:n
            u[j] += B[j, l] * vl
        end
    end
    @inbounds for l in 1:k
        f = hβ * v[l]
        for j in 1:n
            B[j, l] -= f * u[j]
        end
    end
    @inbounds for j in 1:n
        rhs[j] = -B[j, 1] / r11
    end

    # QR with column pivoting of B₂ = B[:, 2:k], stopped at the numerical rank.
    ncol = k - 1
    @inbounds for i in 1:ncol
        jpvt[i] = i
    end
    rank = 0
    threshold = zero(T)
    @inbounds for step in 1:min(n, ncol)
        # Pivot: the remaining column of largest norm (norms recomputed, O(n) each).
        p, pnorm2 = step, -one(T)
        for i in step:ncol
            t = zero(T)
            col = i + 1
            for j in step:n
                t += B[j, col]^2
            end
            t > pnorm2 && ((p, pnorm2) = (i, t))
        end
        pnorm2 >= 0 || return :nonfinite         # every remaining norm is NaN
        pnorm = sqrt(pnorm2)
        step == 1 && (threshold = 100 * k * eps(T) * max(pnorm, floatmin(T)))
        pnorm <= threshold && break
        if p != step
            cs, cp = step + 1, p + 1
            for j in 1:n
                B[j, cs], B[j, cp] = B[j, cp], B[j, cs]
            end
            jpvt[step], jpvt[p] = jpvt[p], jpvt[step]
        end
        # Householder reflection of B[step:n, col], stored in place; R[step, step] in rdiag.
        col = step + 1
        x1 = B[step, col]
        rkk = x1 >= 0 ? -pnorm : pnorm
        B[step, col] = x1 - rkk
        β = inv(pnorm * abs(B[step, col]))
        beta[step], rdiag[step] = β, rkk
        for i in (step + 1):ncol
            c2 = i + 1
            t = zero(T)
            for j in step:n
                t += B[j, col] * B[j, c2]
            end
            t *= β
            for j in step:n
                B[j, c2] -= t * B[j, col]
            end
        end
        t = zero(T)
        for j in step:n
            t += B[j, col] * rhs[j]
        end
        t *= β
        for j in step:n
            rhs[j] -= t * B[j, col]
        end
        rank = step
    end

    if rank < ncol
        # Null vector of B₂ in pivoted order: [-R₁₁⁻¹R₁₂e₁; 1; 0; …].
        @inbounds for i in 1:ncol
            y[i] = zero(T)
        end
        @inbounds y[rank + 1] = one(T)
        @inbounds for i in rank:-1:1
            t = B[i, rank + 2]                    # R[i, rank + 1]
            for l in (i + 1):rank
                t += B[i, l + 1] * y[l]
            end
            y[i] = -t / rdiag[i]
        end
        # α = H[0; z] ./ ‖p‖, z[jpvt] = y
        @inbounds begin
            α[1] = zero(T)
            for i in 1:ncol
                α[jpvt[i] + 1] = y[i]
            end
        end
        _reflect_and_unscale!(α, v, hβ, nrm, S, k)
        return :dependent
    end

    # Solve R w = (Qᵀrhs)[1:ncol] in pivoted order.
    @inbounds for i in ncol:-1:1
        t = rhs[i]
        for l in (i + 1):ncol
            t -= B[i, l + 1] * y[l]
        end
        y[i] = t / rdiag[i]
    end
    # α = H[1/r₁₁; w] ./ ‖p‖, normalized
    @inbounds begin
        α[1] = inv(r11)
        for i in 1:ncol
            α[jpvt[i] + 1] = y[i]
        end
    end
    _reflect_and_unscale!(α, v, hβ, nrm, S, k)
    total = zero(T)
    @inbounds for i in 1:k
        total += α[i]
    end
    isfinite(total) && total != 0 || return :nonfinite
    @inbounds for i in 1:k
        α[i] /= total
    end
    return :independent
end

# α ← (Hα) ./ ‖p_S‖ with H = I - hβ·vvᵀ
function _reflect_and_unscale!(α::Vector{T}, v::Vector{T}, hβ::T, nrm::Vector{T}, S::Vector{Int}, k::Int) where {T}
    t = zero(T)
    @inbounds for i in 1:k
        t += v[i] * α[i]
    end
    t *= hβ
    @inbounds for i in 1:k
        α[i] = (α[i] - t * v[i]) / nrm[S[i]]
    end
    return α
end
