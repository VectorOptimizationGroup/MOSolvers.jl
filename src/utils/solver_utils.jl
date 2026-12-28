# Values of the `store_level` option, from no trace to the most detailed one.
const STORE_LEVELS = (:none, :low, :medium, :high)

"""
    mutable struct OptimResult{T<:AbstractFloat}

Container structure holding the results produced by an optimization solver.

# Fields
- `x::Vector{T}`: Final iterate returned by the solver.
- `Fval::Vector{T}`: Value of the composite objective `F(x)` at `x`.
- `x_init::Vector{T}`: Initial point provided to the solver.
- `F_init::Vector{T}`: Value of the composite objective at `x_init`.
- `iter::Int`: Number of iterations performed.
- `abs_theta::T`: Absolute value of the model measure θ at the returned iterate;
  `NaN` when it has not been computed there (PDFPM's proximal-step exit).
- `norm_progress::T`: Normalised ∞-norm progress between consecutive iterates.
- `n_f_evals::Int`: Number of objective evaluations (`f!`).
- `n_Jf_evals::Int`: Number of Jacobian evaluations (`Jf!`).
- `total_time::Float64`: Total wall-clock time spent by the solver (seconds).
- `subproblem_time::Float64`: Cumulative time spent solving sub-problems (seconds).
- `x_trace::Vector{Vector{T}}`: History of iterates (`store_level` `:medium` or `:high`).
- `Fval_trace::Vector{Vector{T}}`: History of `Fval` values (`store_level` other than `:none`).
- `abs_theta_trace::Vector{T}`: History of `abs_theta` values (`store_level` other than `:none`).
- `norm_progress_trace::Vector{T}`: History of `norm_progress` values (`store_level` other than `:none`).
- `sigma_trace::Vector{T}`: PDFPM only, `store_level` other than `:none`: per recorded point, the
  regularization σ of the tests that produced it; `NaN` at the initial point. Empty for
  CondG and ProxGrad.
- `max_tr_B_trace::Vector{T}`: PDFPM only, `store_level` other than `:none`: per recorded point,
  `maxⱼ tr(Bⱼ)` of the curvature matrices of the subproblem that produced it; `NaN` at the
  initial point. Empty for CondG and ProxGrad.
- `sigma`, `max_tr_B`, `step_measure`, `step_threshold`, `required_decrease`, `actual_decrease`: PDFPM
  only, at any `store_level`: data of the last step test, namely σ, `T = maxⱼ tr(Bⱼ)`, `σ‖p-x‖`, the
  threshold of Step 3, the decrease required by Step 4 and `minⱼ[Fⱼ(x) - Fⱼ(p)]`. `NaN` before any
  test and for CondG and ProxGrad; `actual_decrease` is `NaN` if that test stopped at Step 3.
- `n_sigma_doublings::Int`: PDFPM only: total doublings of σ in the run.
- `n_restarts::Int`: ConjugateGradient only: iterations after the first whose direction was
  reset to the steepest descent direction `v(x)` (restarts); 0 for the other solvers.
- `n_scaled_directions::Int`: SteepestDescent and ConjugateGradient only: iterations whose direction
  was that of the scaled objectives, used when `v(x)` fails the descent test; 0 for the other solvers.
- `n_repeated_searches::Int`: ConjugateGradient with `beta = :PRPplus`, `:HSplus`, `:FR`, `:HZ` or `:HZplus` only: line
  searches repeated with an upper tolerance after a failed sufficient descent test; 0 otherwise.
- `status::Symbol`: Termination cause; see [`converged`](@ref).
- `message::String`: Human-readable termination or error message.
"""
mutable struct OptimResult{T<:AbstractFloat}
    x::Vector{T}                 # current point
    Fval::Vector{T}              # current F(x)
    x_init::Vector{T}            # initial point
    F_init::Vector{T}            # F(x_init)
    iter::Int
    abs_theta::T
    norm_progress::T
    n_f_evals::Int
    n_Jf_evals::Int
    total_time::Float64
    subproblem_time::Float64
    x_trace::Vector{Vector{T}}
    Fval_trace::Vector{Vector{T}}
    abs_theta_trace::Vector{T}
    norm_progress_trace::Vector{T}
    sigma_trace::Vector{T}
    max_tr_B_trace::Vector{T}
    sigma::T
    max_tr_B::T
    step_measure::T
    step_threshold::T
    required_decrease::T
    actual_decrease::T
    n_sigma_doublings::Int
    n_restarts::Int
    n_scaled_directions::Int
    n_repeated_searches::Int
    status::Symbol
    message::String
end

"""
    OptimResult(x0, Fval)

Construct an initial `OptimResult` with starting values.
"""
function OptimResult(x0::AbstractVector{T}, Fval::AbstractVector{T}) where {T<:AbstractFloat}
    return OptimResult{T}(
        copy(x0),               # x
        copy(Fval),             # Fval
        copy(x0),               # x_init
        copy(Fval),             # F_init
        0,                      # iter
        T(NaN),                 # abs_theta (not yet computed)
        T(NaN),                 # norm_progress
        0,                      # n_f_evals
        0,                      # n_Jf_evals
        0.0,                    # total_time
        0.0,                    # subproblem_time
        Vector{Vector{T}}(),    # x_trace
        Vector{Vector{T}}(),    # Fval_trace
        T[],                    # abs_theta_trace
        T[],                    # norm_progress_trace
        T[],                    # sigma_trace
        T[],                    # max_tr_B_trace
        T(NaN),                 # sigma
        T(NaN),                 # max_tr_B
        T(NaN),                 # step_measure
        T(NaN),                 # step_threshold
        T(NaN),                 # required_decrease
        T(NaN),                 # actual_decrease
        0,                      # n_sigma_doublings
        0,                      # n_restarts
        0,                      # n_scaled_directions
        0,                      # n_repeated_searches
        :not_started,           # status
        "Optimization not started")  # message
end

"""
    update!(result; kw...)

Update the `OptimResult` fields in-place.

# Keywords
- `x`: New iterate.
- `Fval`: New objective value.
- `abs_theta`: New optimality measure.
- `norm_progress`: New progress measure.
- `iter`: New iteration count.
- `sigma`, `max_tr_B`: PDFPM's σ and `maxⱼ tr(Bⱼ)` for the recorded point; they are only
  appended to `sigma_trace` and `max_tr_B_trace`. The scalar fields of the same names hold the
  last step test instead and are not set here.
- `store_level`: Trace level, one of `STORE_LEVELS`. Any level but `:none` appends `Fval`,
  `abs_theta`, `norm_progress`, `sigma` and `max_tr_B` to their traces; `:medium` and `:high`
  also append `x`.
"""
function update!(result::OptimResult{T}; x=nothing, Fval=nothing, abs_theta=nothing, norm_progress=nothing, iter=nothing, sigma=nothing, max_tr_B=nothing, store_level=:none) where {T<:AbstractFloat}
    store_low = store_level !== :none
    store_x = store_level === :medium || store_level === :high

    if x !== nothing
        result.x .= x
        if store_x
            push!(result.x_trace, copy(result.x))
        end
    end

    if Fval !== nothing
        result.Fval .= Fval
        if store_low
            push!(result.Fval_trace, copy(result.Fval))
        end
    end

    if abs_theta !== nothing
        result.abs_theta = abs_theta
        if store_low
            push!(result.abs_theta_trace, abs_theta)
        end
    end

    if norm_progress !== nothing
        result.norm_progress = norm_progress
        if store_low
            push!(result.norm_progress_trace, norm_progress)
        end
    end

    if store_low
        sigma !== nothing && push!(result.sigma_trace, sigma)
        max_tr_B !== nothing && push!(result.max_tr_B_trace, max_tr_B)
    end

    if iter !== nothing
        result.iter = iter
    end
end

function _check_subproblem_tol(subproblem_tol)
    subproblem_tol === nothing && return nothing
    isfinite(subproblem_tol) && subproblem_tol > 0 || throw(ArgumentError("`subproblem_tol` must be finite and positive."))
    return nothing
end

"""
    _initial_f!(f!, Fx, x, F0, result)

First evaluation of `f` in a run, at `x = x0`. The solvers evaluate `F0 = evalf(x0)` once to learn
`m`; that value is reused here and counted as the evaluation it replaces, so `n_f_evals` is the same
as if `f!` were called. With `F0 === nothing`, call `f!`.
"""
function _initial_f!(f!, Fx, x, F0, result::OptimResult)
    if F0 === nothing
        f!(Fx, x)
    else
        result.n_f_evals += 1
        Fx .= F0
    end
    return Fx
end

"""
    _prepare_composite_problem(evalf, x0_vec, h, lb, ub)

Common input processing of CondG, ProxGrad and PDFPM: bounds converted to the element type `T` of
`x0_vec` and checked (`lb ≤ ub`, warning when `x0` is outside), `F0 = evalf(x0)` and
`m = length(F0)`, and the convex term `h` checked against `n` and `m` and converted to `T`.
"""
function _prepare_composite_problem(evalf, x0_vec::Vector{T}, h, lb, ub) where {T<:AbstractFloat}
    n = length(x0_vec)

    # Process bounds
    lb_vec = _convert_solver_bounds(T, lb, n, T(-Inf), :lb)
    ub_vec = _convert_solver_bounds(T, ub, n, T(Inf), :ub)

    # Check if lb <= ub
    for i in 1:n
        @assert lb_vec[i] <= ub_vec[i] "Lower bound lb[$i] = $(lb_vec[i]) must be less than or equal to upper bound ub[$i] = $(ub_vec[i])"
    end

    # Check if x0 is within bounds
    for i in 1:n
        if !(lb_vec[i] <= x0_vec[i] <= ub_vec[i])
            @warn "x0[$i] = $(x0_vec[i]) is out of bounds [$(lb_vec[i]), $(ub_vec[i])]"
        end
    end

    # The number of objectives comes from f itself; F0 is reused as the first evaluation.
    F0 = evalf(x0_vec)
    m = length(F0)
    m > 0 || throw(ArgumentError("evalf(x0) must return at least one value."))

    term = _prepare_convex_term(T, h, n, m)
    return (; n, m, lb_vec, ub_vec, F0, term)
end

"""
    process_bounds(bound, n, default_value)

Helper function to expand scalar or `nothing` bounds into a vector of length `n`.
"""
function process_bounds(bound, n::Int, default_value)
    if bound === nothing
        return fill(default_value, n)
    elseif isa(bound, Number)
        T = typeof(default_value)
        return fill(convert(T, bound), n)
    else
        return bound
    end
end


"""
    bfgsupdate!(B, x, xprev, JF, JFprev, theta)

Perform a BFGS-like update in-place for a stack of matrices `B` (one for each objective).

Updates `B[j]` using the variation in `x` and the Jacobian `JF`.
The update is safeguarded to maintain positive definiteness where applicable.

# Arguments
- `B`: Vector of matrices `B_j`.
- `x`: Current point.
- `xprev`: Previous point.
- `JF`: Current Jacobian.
- `JFprev`: Previous Jacobian.
- `theta`: Optimality measure (used for scaling/safeguards).
"""
function bfgsupdate!(B::Vector{<:AbstractMatrix{T}}, x::AbstractVector{T},
                     xprev::AbstractVector{T},
                     JF::AbstractMatrix{T},
                     JFprev::AbstractMatrix{T},
                     theta::T) where {T<:Real}

    n = length(x)
    m, nJ = size(JF)
    @assert length(xprev) == n
    @assert size(JFprev) == (m, nJ)
    @assert nJ == n
    @assert length(B) == m
    @assert all(size(Bi) == (n, n) for Bi in B)

    s   = x .- xprev
    Dxs = maximum(JF * s)
    eps = T(1e-6) * min(abs(theta), one(theta))

    Bs = similar(s)
    y  = similar(s)

    @views for ind in 1:m
        yi  = view(JF,     ind, :)
        ypi = view(JFprev, ind, :)
        y .= yi .- ypi

        Bi = B[ind]
        mul!(Bs, Bi, s)

        sTy  = dot(s, y)
        sTBs = dot(s, Bs)

        # rho = Dxs - dot( row, s )  -- ensure Vector:
        rho = Dxs - dot(vec(ypi), s)

        if sTy > eps
            Bi .-= (Bs * transpose(Bs)) ./ sTBs
            Bi .+= (y  * transpose(y )) ./ sTy
        elseif rho > eps
            den = (rho - sTy)^2 + rho * sTBs
            BssT =  Bs * transpose(Bs)
            yyT  =  y  * transpose(y)
            ysTB =  y  * transpose(Bs)
            BsyT =  Bs * transpose(y)
            Bi .-= (rho/den)         .* BssT
            Bi .+= (sTBs/den)        .* yyT
            Bi .+= ((rho-sTy)/den)   .* (ysTB .+ BsyT)
        end
    end

    return B
end

"""
    jacobian_finite_diff!(J, f!, x; method=:central, λ=sqrt(eps(T)))

Fill the Jacobian `J` in-place using finite differences.

# Arguments
- `J::AbstractMatrix{T}`: Preallocated output Jacobian (m × n).
- `f!::Function`: Function to evaluate the objective `f(x) -> y`.
- `x::AbstractVector{T}`: Point where the Jacobian will be evaluated.
- `method::Symbol`: Finite difference method (`:forward`, `:backward`, `:central`).
- `λ::T`: Step size for finite differences.

# Returns
- `J`: The same matrix, filled in place. A column whose perturbed point rounds to `x`
  (`x[i] ± λ == x[i]`) is filled with `NaN` instead of a zero derivative.
"""
function jacobian_finite_diff!(J::AbstractMatrix{T}, f!::Function, x::AbstractVector{T}; method::Symbol=:central, λ::T=sqrt(eps(T))) where {T<:AbstractFloat}
    # Dimensions
    m, n = size(J)

    # Work buffers
    f_base  = zeros(T, m)
    f_plus  = similar(f_base)
    f_minus = similar(f_base)
    x_plus  = copy(x)
    x_minus = copy(x)

    # f(x) only for the one-sided differences; the central one does not use it
    method == :central || f!(f_base, x)

    if method == :forward
        for i in 1:n
            x_plus[i] += λ
            if x_plus[i] == x[i]
                J[:, i] .= T(NaN)
                continue
            end
            f!(f_plus, x_plus)
            @inbounds for j in 1:m
                J[j, i] = (f_plus[j] - f_base[j]) / λ
            end
            x_plus[i] = x[i]
        end

    elseif method == :backward
        for i in 1:n
            x_minus[i] -= λ
            if x_minus[i] == x[i]
                J[:, i] .= T(NaN)
                continue
            end
            f!(f_minus, x_minus)
            @inbounds for j in 1:m
                J[j, i] = (f_base[j] - f_minus[j]) / λ
            end
            x_minus[i] = x[i]
        end

    elseif method == :central
        half_inv = inv(T(2) * λ)
        for i in 1:n
            x_plus[i]  += λ
            x_minus[i] -= λ
            if x_plus[i] == x[i] || x_minus[i] == x[i]
                J[:, i] .= T(NaN)
                x_plus[i]  = x[i]
                x_minus[i] = x[i]
                continue
            end
            f!(f_plus,  x_plus)
            f!(f_minus, x_minus)
            @inbounds for j in 1:m
                J[j, i] = (f_plus[j] - f_minus[j]) * half_inv
            end
            x_plus[i]  = x[i]
            x_minus[i] = x[i]
        end
    else
        error("Invalid finite-difference method: $method. Choose :forward, :backward or :central.")
    end

    return J
end

"""
    noop_callback(args...)

Default callback that does nothing.
Returns `nothing`.
"""
function noop_callback(args...)
    # Does nothing
    return nothing
end

# Type and first line of an exception, for the message of a failed subproblem.
function _exception_summary(e)
    text = sprint(showerror, e)
    line = first(split(text, '\n'))
    return string(nameof(typeof(e)), ": ", length(line) > 200 ? first(line, 200) * "…" : line)
end

# Time limit of a subproblem solver: the time left of the outer `max_time`, measured from
# `start_time`, and at most `cap`. When no time is left, `cap`: the subproblem keeps its own
# limits (iterations, and `cap` if finite), the initial test still runs, and the solver reports
# `:max_time` at its next check.
function _subproblem_time_limit(max_time::Real, start_time::Real, cap::Real = Inf)
    left = max_time - (time() - start_time)
    return left > 0 ? min(cap, left) : cap
end
