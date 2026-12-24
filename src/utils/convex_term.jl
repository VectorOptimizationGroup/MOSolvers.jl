# -----------------------------------------------------------------------------
# Convex terms h: Rⁿ → Rᵐ of the composite objective F = f + h
# -----------------------------------------------------------------------------

"""
    AbstractConvexTerm

Supertype of the convex terms `h = (h₁, …, hₘ)` of the composite objective `F(x) = f(x) + h(x)`
minimized by [`CondG`](@ref), [`ProxGrad`](@ref) and [`PDFPM`](@ref) (keyword `h`). Each `hⱼ` must
be convex and finite on the whole space; the box `lb ≤ x ≤ ub` is not part of `h`.

[`RobustTerm`](@ref) is the built-in term. A user-defined term is a subtype `MyTerm <: AbstractConvexTerm`
with methods of the three functions of the protocol:

- [`ncomponents(term)`](@ref ncomponents): the number `m` of components; the solvers require it to equal
  `length(evalf(x0))`.
- [`term_value!(hx, term, x)`](@ref term_value!): fill `hx[j] = hⱼ(x)` for every `j` and return
  `(success::Bool, message::String)`.
- [`term_epigraph!(model, term, j, u)`](@ref term_epigraph!): add to the JuMP `model` variables and
  constraints whose optimal value of `t` is `hⱼ(u)`, and return `t`.

The subproblems solve, for each `j`, a model with the constraint `∇fⱼ(x)ᵀ(u - x) + tⱼ - hⱼ(x) ≤ τ`
(plus `½(u - x)ᵀBⱼ(u - x)` in PDFPM) and minimize `τ`, so `tⱼ` only has to be bounded below by `hⱼ(u)`,
with equality attainable. CondG solves its subproblem with HiGHS, a linear-programming solver: there the
epigraph must be polyhedral (linear constraints only). ProxGrad and PDFPM use Ipopt, which also accepts
smooth nonlinear constraints.

Pass `h = nothing` (the default) for `h = 0`: the subproblems then have no epigraph variables at all.
"""
abstract type AbstractConvexTerm end

"""
    ncomponents(term::AbstractConvexTerm) -> Int

Return the number `m` of components `h₁, …, hₘ` of `term`. Part of the protocol of
[`AbstractConvexTerm`](@ref): every subtype must define it. The solvers throw `ArgumentError` when
it differs from `length(evalf(x0))`.
"""
function ncomponents end

"""
    term_value!(hx, term::AbstractConvexTerm, x) -> (success::Bool, message::String)

Fill `hx[j] = hⱼ(x)` for `j = 1, …, m` and return `(true, message)`, or `(false, message)` when `h(x)`
cannot be evaluated; the solvers then stop with status `:evaluation_failure` and that message. Part of
the protocol of [`AbstractConvexTerm`](@ref): every subtype must define it.

`hx` and `x` have the element type `T` of the solver's `x0`. A method should report a nonfinite `x` or
result as a failure; the solvers also stop with `:numerical_failure` on a nonfinite `h(x)` at an
accepted iterate. It is called at the initial point and at every trial point of the line search, so it
should not allocate more than needed.

For [`RobustTerm`](@ref), `hⱼ(x) = δ‖Ãⱼ⁻ᵀx‖₁` from the factorizations stored by the constructor, and
`h = 0` when `δ = 0`.
"""
function term_value! end

"""
    term_epigraph!(model::JuMP.Model, term::AbstractConvexTerm, j::Integer, u) -> t

Add to `model` the variables and constraints of an epigraph formulation of `hⱼ` at the point `u` (a
vector of JuMP variables, `u = x + d`, already constrained to the box) and return `t`: a JuMP variable or
affine (or, for ProxGrad and PDFPM, nonlinear) expression such that, over the added variables,
`t ≥ hⱼ(u)` always holds and `t = hⱼ(u)` is attainable. Part of the protocol of
[`AbstractConvexTerm`](@ref): every subtype must define it.

The subproblems call it once per component, `j = 1, …, m`, while building each model, and minimize `τ`
subject to `∇fⱼ(x)ᵀ(u - x) + t - hⱼ(x) ≤ τ`; at the optimum `t = hⱼ(u)`. Create variables anonymously
(`@variable(model, [1:k])`) so that the names of different components do not clash. CondG's model is a
linear program (HiGHS): there the formulation must be polyhedral.

For [`RobustTerm`](@ref), `hⱼ(u) = max{uᵀz : -δe ≤ Ãⱼz ≤ δe}` is written in its dual form:
`wⱼ ≥ 0`, `[Ãⱼ; -Ãⱼ]ᵀwⱼ = u` and `t = δeᵀwⱼ`.
"""
function term_epigraph! end

"""
    RobustTerm(A, delta; max_cond_A=1e8)

The convex term of the robust counterpart of the solvers: `hⱼ(x) = max{xᵀz : z ∈ Zⱼ}` with
`Zⱼ = {z : -δe ≤ Ãⱼz ≤ δe}`, `A[j] = Ãⱼ` square and nonsingular, so that `hⱼ(x) = δ‖Ãⱼ⁻ᵀx‖₁`.
Pass it to [`CondG`](@ref), [`ProxGrad`](@ref) or [`PDFPM`](@ref) with the keyword `h`.

# Arguments
- `A::AbstractVector{<:AbstractMatrix}`: the `m` matrices `Ãⱼ`, square, of the same size `n × n`; `n`
  must be the length of `x0` and `m` the length of `evalf(x0)`.
- `delta::Real`: the radius `δ`, finite and nonnegative.

# Keywords
- `max_cond_A::Real = 1e8`: largest accepted condition number `κ₂(Ãⱼ)` when `δ > 0`. With `κ₂ ≈ 1e8` the
  relative error of the solve with `Ãⱼᵀ` (`~κ₂u`) reaches the order of the error of a linear program,
  which is why this is the default.

For `δ > 0`, each `Ãⱼ` is validated once, by its singular values (see [`h_matrix_diagnostics`](@ref)),
and factorized once (LU); [`term_value!`](@ref) then uses the closed form `δ‖Ãⱼ⁻ᵀx‖₁`, without solving a
linear program. For `δ = 0` nothing is validated or factorized and `h = 0`, the package's convention
(it equals the definition only when `Ãⱼ` is invertible); the solvers then build the subproblems without
the term, as with `h = nothing`.

The element type of the term is the floating-point promotion of the entries of `A` and of `delta`. A
solver whose `x0` has another element type `T` rebuilds the term in `T` (and validates it again).

# Throws
- `ArgumentError`: `A` empty, a matrix not square or of a different size, `delta` negative or not
  finite, `max_cond_A` not positive; for `δ > 0`, a matrix with nonfinite entries, singular or with
  `κ₂ > max_cond_A` (the message gives `j`, `κ₂` and the limit).

# Examples
```julia
A = [[1.0 0.2; 0.1 1.0], [0.9 0.3; 0.2 1.1]]
result = ProxGrad(evalf, evalJf, x0; h=RobustTerm(A, 0.1))
```
"""
struct RobustTerm{T<:AbstractFloat} <: AbstractConvexTerm
    A::Vector{Matrix{T}}          # Ãⱼ
    delta::T                      # δ
    max_cond_A::Float64           # limit on κ₂(Ãⱼ) used in the validation
    A2n::Vector{Matrix{T}}        # [Ãⱼ; -Ãⱼ], so that Zⱼ = {z : A2nⱼ z ≤ bⱼ}
    b::Vector{Vector{T}}          # bⱼ = δe
    factors::Union{Nothing, Vector{LU{T, Matrix{T}, Vector{Int}}}}  # LU of Ãⱼ; nothing when δ = 0

    function RobustTerm{T}(A::AbstractVector{<:AbstractMatrix}, delta::Real;
                           max_cond_A::Real=1e8) where {T<:AbstractFloat}
        isempty(A) && throw(ArgumentError("`A` must contain at least one matrix."))
        delta_T = T(delta)
        isfinite(delta_T) && delta_T >= zero(T) || throw(ArgumentError("`delta` must be finite and nonnegative."))
        _check_max_cond_A(max_cond_A)
        A_T = [Matrix{T}(T.(Aj)) for Aj in A]
        n = size(A_T[1], 1)
        for (j, Aj) in enumerate(A_T)
            size(Aj, 1) == size(Aj, 2) || throw(ArgumentError("A[$j] must be square; its size is $(size(Aj))."))
            size(Aj, 1) == n || throw(ArgumentError("A[$j] has size $(size(Aj)); A[1] has size $(size(A_T[1]))."))
        end
        A2n = [[Aj; -Aj] for Aj in A_T]
        b = [delta_T * ones(T, 2 * size(Aj, 1)) for Aj in A_T]
        factors = iszero(delta_T) ? nothing : [_validated_h_factor(A_T[j], j, max_cond_A) for j in eachindex(A_T)]
        return new{T}(A_T, delta_T, Float64(max_cond_A), A2n, b, factors)
    end
end

function RobustTerm(A::AbstractVector{<:AbstractMatrix}, delta::Real; max_cond_A::Real=1e8)
    T = float(reduce(promote_type, (eltype(Aj) for Aj in A); init=typeof(delta)))
    return RobustTerm{T}(A, delta; max_cond_A)
end

ncomponents(term::RobustTerm) = length(term.A)

function Base.show(io::IO, term::RobustTerm{T}) where {T}
    n = size(term.A[1], 1)
    print(io, "RobustTerm{$T}(m = $(length(term.A)), n = $n, δ = $(term.delta))")
end

function term_value!(hx::AbstractVector{T}, term::RobustTerm, x::AbstractVector{T}) where {T<:AbstractFloat}
    factors = term.factors
    if factors === nothing
        fill!(hx, zero(T))
        return true, "delta = 0: h = 0"
    end
    return _evalh_closed_form!(hx, x, term.delta, factors)
end

# hⱼ(x) = δ‖Ãⱼ⁻ᵀx‖₁ from the stored factorizations of Ãⱼ.
function _evalh_closed_form!(h::AbstractVector{T}, x::AbstractVector{T}, delta, h_factors) where {T<:AbstractFloat}
    all(isfinite, x) || return false, "Failed evaluating h_1(x^k): x has nonfinite entries."
    c = Vector{T}(undef, length(x))
    for (j, F) in enumerate(h_factors)
        c .= x
        ldiv!(transpose(F), c)
        h[j] = delta * norm(c, 1)
        isfinite(h[j]) || return false, "Failed evaluating h_$j(x^k): the closed form is not finite."
    end
    return true, "All components evaluated by the closed form"
end

# Dual form of hⱼ(u) = max{uᵀz : A2nⱼ z ≤ bⱼ} = min{bⱼᵀw : w ≥ 0, A2nⱼᵀw = u}.
function term_epigraph!(model::JuMP.Model, term::RobustTerm, j::Integer, u)
    Aj = term.A2n[j]
    axes(Aj, 2) == eachindex(u) || throw(ArgumentError("A[$j] has incompatible column axes with u"))
    rset = axes(Aj, 1)

    # w_j ≥ 0
    wj = @variable(model, [r in rset], lower_bound = 0.0)

    # A_j' w_j = u
    for i in axes(Aj, 2)
        @constraint(model, sum(Aj[r, i] * wj[r] for r in rset) == u[i])
    end

    return dot(term.b[j], wj)
end

# -----------------------------------------------------------------------------
# Internal helpers used by the solvers and the subproblems
# -----------------------------------------------------------------------------

# A term absent from the subproblems: no term, or one that vanishes identically
# (RobustTerm with δ = 0, the package's convention h = 0).
_without_term(::Nothing) = true
_without_term(::AbstractConvexTerm) = false
_without_term(term::RobustTerm) = iszero(term.delta)

# h(x) for the solvers: zero without a term.
function _evaluate_term!(hx::AbstractVector{T}, ::Nothing, x) where {T}
    fill!(hx, zero(T))
    return true, "No convex term: h = 0"
end
_evaluate_term!(hx, term::AbstractConvexTerm, x) = term_value!(hx, term, x)

# The term in the element type T of x0: RobustTerm is rebuilt (and validated) in T, like the
# former robust_subproblem_params did; other terms are used as given.
_convert_term(::Type{T}, term) where {T<:AbstractFloat} = term
_convert_term(::Type{T}, term::RobustTerm{T}) where {T<:AbstractFloat} = term
_convert_term(::Type{T}, term::RobustTerm) where {T<:AbstractFloat} =
    RobustTerm{T}(term.A, term.delta; max_cond_A=term.max_cond_A)

# Dimension of the variables expected by the term, when it is known.
_check_term_dimension(term, n::Int) = nothing
function _check_term_dimension(term::RobustTerm, n::Int)
    k = size(term.A[1], 1)
    k == n || throw(ArgumentError("The matrices of the RobustTerm are $k×$k, but x0 has length $n."))
    return nothing
end

"""
    _prepare_convex_term(T, term, n, m)

Check the keyword `h` of a solver against `n = length(x0)` and `m = length(evalf(x0))` and return it
in the element type `T` (`nothing` stays `nothing`).
"""
_prepare_convex_term(::Type{T}, ::Nothing, n::Int, m::Int) where {T<:AbstractFloat} = nothing
function _prepare_convex_term(::Type{T}, term::AbstractConvexTerm, n::Int, m::Int) where {T<:AbstractFloat}
    k = ncomponents(term)
    k == m || throw(ArgumentError("The convex term `h` has $k components, but evalf(x0) has $m."))
    _check_term_dimension(term, n)
    return _convert_term(T, term)
end
_prepare_convex_term(::Type{T}, term, n::Int, m::Int) where {T<:AbstractFloat} =
    throw(ArgumentError("`h` must be `nothing` or an AbstractConvexTerm; got $(typeof(term))."))

# -----------------------------------------------------------------------------
# Validation of the matrices Ãⱼ
# -----------------------------------------------------------------------------

function _check_max_cond_A(max_cond_A::Real)
    !isnan(max_cond_A) && max_cond_A > 0 || throw(ArgumentError("`max_cond_A` must be positive."))
    return nothing
end

function _validated_h_factor(Aj::AbstractMatrix{T}, j::Int, max_cond_A::Real) where {T<:AbstractFloat}
    size(Aj, 1) == size(Aj, 2) || throw(ArgumentError("A[$j] must be square; its size is $(size(Aj))."))
    (; kappa, sigma_min) = _h_matrix_diagnostics(Aj)
    limit = "limit `max_cond_A` = $max_cond_A"
    isnan(kappa) && throw(ArgumentError("A[$j] has nonfinite entries: κ₂ = $kappa; $limit."))
    isinf(kappa) && throw(ArgumentError("A[$j] is singular: κ₂ = $kappa; $limit."))
    kappa > max_cond_A && throw(ArgumentError("A[$j] is ill conditioned: κ₂ = $kappa; $limit."))
    F = lu(Matrix{T}(Aj); check=false)
    issuccess(F) || throw(ArgumentError("A[$j] is singular: its LU factorization has a zero pivot; κ₂ = $kappa; $limit."))
    return F
end

function _h_matrix_diagnostics(Aj::AbstractMatrix)
    T = float(eltype(Aj))
    all(isfinite, Aj) || return (; kappa=T(NaN), sigma_min=T(NaN))
    sigma = svdvals(Matrix{T}(Aj))
    sigma_min = sigma[end]
    # Singular to working precision (the threshold of `rank`): κ₂ is infinite. An exact zero in
    # σ_min depends on the platform, and a zero matrix would give 0/0.
    singular = sigma_min <= length(sigma) * eps(T) * sigma[1]
    return (; kappa=singular ? T(Inf) : sigma[1] / sigma_min, sigma_min)
end

"""
    h_matrix_diagnostics(A)

Return, for each matrix in `A`, the named tuple `(; kappa, sigma_min)` with its 2-norm condition
number and smallest singular value, as validated by [`RobustTerm`](@ref). Both are `NaN` for nonfinite
entries; a singular matrix has `kappa = Inf`. Nothing is rejected here.
"""
h_matrix_diagnostics(A::AbstractVector{<:AbstractMatrix}) = [_h_matrix_diagnostics(Aj) for Aj in A]
