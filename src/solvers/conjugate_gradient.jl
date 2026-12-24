"""
    ConjugateGradientOptions

Public configuration object for the multiobjective nonlinear conjugate gradient solver.

`ConjugateGradientOptions` does not choose the solver's floating-point type. Numeric solver
options are converted once at the solver boundary to match the element type of `x0`; the
defaults of `beta_factor` and `opt_tol` (`nothing`) are resolved there. The execution-time
limit is measured in seconds and converted separately to `Float64`.
"""
Base.@kwdef struct ConjugateGradientOptions
    verbose::Int = 1
    max_iter::Int = 10000
    opt_tol::Union{Nothing,Real} = nothing
    max_time::Real = 3600.0
    print_interval::Int = 1
    store_level::Symbol = :none
    stationarity_norm::Symbol = :euclidean
    beta::Symbol = :DY
    beta_factor::Union{Nothing,Real} = nothing
    initial_step_min::Real = 1e-2
    initial_step_max::Real = 1e2
    first_step::Symbol = :inverse_norm
    tau::Union{Nothing,Real} = nothing

    function ConjugateGradientOptions(verbose, max_iter, opt_tol, max_time, print_interval, store_level,
                                      stationarity_norm, beta, beta_factor, initial_step_min, initial_step_max,
                                      first_step, tau)
        options = new(Int(verbose), Int(max_iter), opt_tol, max_time, Int(print_interval), store_level,
                      stationarity_norm, beta, beta_factor, initial_step_min, initial_step_max, first_step, tau)
        return _validate_conjugate_gradient_options(options)
    end
end

"""
    struct ConjugateGradientParams{T<:AbstractFloat}

Parameters of the conjugate gradient solver in the element type `T` of `x0`; see
[`ConjugateGradient_options`](@ref) for the meaning of each field. `opt_tol` is resolved;
`beta_factor` and `tau` stay `nothing` when the default of the β rule applies.
"""
struct ConjugateGradientParams{T<:AbstractFloat}
    verbose::Int
    max_iter::Int
    opt_tol::T
    max_time::Float64
    print_interval::Int
    store_level::Symbol
    stationarity_norm::Symbol
    beta::Symbol
    beta_factor::Union{Nothing,T}
    initial_step_min::T
    initial_step_max::T
    first_step::Symbol
    tau::Union{Nothing,T}
end

# β rules of the conjugate gradient solver: Dai–Yuan, conjugate descent and modified Dai–Yuan.
const CONJUGATE_GRADIENT_BETAS = (:DY, :CD, :mDY)
const CONJUGATE_GRADIENT_FIRST_STEPS = (:at_least_one, :inverse_norm)

"""
    ConjugateGradient_options(; kw...)

Create a public `ConjugateGradientOptions` configuration object.

# Keywords
- `verbose::Integer = 1`: Verbose level (0: none, 1: normal, 2: detailed).
- `max_iter::Integer = 10000`: Maximum number of iterations.
- `opt_tol::Union{Nothing,Real} = nothing`: Stop when `abs_theta < opt_tol`, strictly;
  `nothing` means `5√eps(T)`, with `T` the element type of `x0` (about `7.45e-8` in `Float64`,
  `1.73e-3` in `Float32`).
- `max_time::Real = 3600.0`: Maximum time in seconds.
- `print_interval::Integer = 1`: Print interval.
- `store_level::Symbol = :none`: Traces kept in the result, as in [`SteepestDescent_options`](@ref).
- `stationarity_norm::Symbol = :euclidean`: Measure of stationarity stored in `abs_theta` and
  used by the stopping test, as in [`SteepestDescent_options`](@ref): `:euclidean` gives
  `½‖v(x)‖²`, `:max` the measure computed by a linear program.
- `beta::Symbol = :DY`: Rule of the conjugate parameter β: `:DY` (Dai–Yuan), `:CD` (conjugate
  descent) or `:mDY` (modified Dai–Yuan).
- `beta_factor::Union{Nothing,Real} = nothing`: Factor `η ∈ [0, 1]` of `β = η·β^DY` and of
  `β = η·β^CD`. `nothing` means `η = 0.99(1 - σ)/(1 + σ)` with `:DY` and `η = 0.99(1 - σ)` with
  `:CD`, where `σ` is the `c_2` of the line search (`0.81` and `0.891` with `c_2 = 0.1`).
  `η = 1` is the parameter without the factor; `η = 0` gives the steepest descent method with the
  Wolfe line search. It must be `nothing` with `:mDY`.
- `tau::Union{Nothing,Real} = nothing`: Parameter `τ ≥ 1` of `β^mDY`, accepted only with
  `beta = :mDY`; `nothing` means `τ = 1.02`. `τ = 1` gives the Dai–Yuan parameter without the factor.
- `initial_step_min::Real = 1e-2`, `initial_step_max::Real = 1e2`: Truncation of the initial
  step of the line search after the first iteration, with `0 < initial_step_min < initial_step_max`;
  `initial_step_min` must not be below the `minstep` of the line search.
- `first_step::Symbol = :inverse_norm`: First trial step of the first iteration, before the bound
  `maxstep` of the line search: `:inverse_norm` gives `1/‖v(x₀)‖`, the rule stated by Lucambio
  Pérez and Prudente (2018); `:at_least_one` gives `max(1/‖v(x₀)‖, 1)`.

# Returns
- `ConjugateGradientOptions`: A public configuration object for the conjugate gradient solver.
"""
function ConjugateGradient_options(; verbose=1, max_iter=10000, opt_tol=nothing, max_time=3600.0, print_interval=1,
                                   store_level=:none, stationarity_norm=:euclidean, beta=:DY, beta_factor=nothing,
                                   initial_step_min=1e-2, initial_step_max=1e2, first_step=:inverse_norm,
                                   tau=nothing)
    return ConjugateGradientOptions(verbose, max_iter, opt_tol, max_time, print_interval, store_level,
                                    stationarity_norm, beta, beta_factor, initial_step_min, initial_step_max,
                                    first_step, tau)
end

function _validate_conjugate_gradient_options(options::ConjugateGradientOptions)
    options.max_iter >= 0 || throw(ArgumentError("`max_iter` must be nonnegative."))
    !isnan(options.max_time) && options.max_time >= 0.0 || throw(ArgumentError("`max_time` must be nonnegative or Inf."))
    options.print_interval > 0 || throw(ArgumentError("`print_interval` must be positive."))
    options.store_level in STORE_LEVELS ||
        throw(ArgumentError("The store level is not supported: $(options.store_level)"))
    options.stationarity_norm in STATIONARITY_NORMS ||
        throw(ArgumentError("`stationarity_norm` must be one of $(STATIONARITY_NORMS)."))
    options.beta in CONJUGATE_GRADIENT_BETAS ||
        throw(ArgumentError("`beta` must be one of $(CONJUGATE_GRADIENT_BETAS); got $(repr(options.beta))."))
    _check_beta_factor(options.beta_factor)
    _check_tau(options.tau)
    (options.beta === :mDY ? options.beta_factor === nothing : options.tau === nothing) ||
        throw(ArgumentError("`beta = :mDY` takes `tau` and no `beta_factor`; the other rules take " *
                            "`beta_factor` and no `tau`."))
    _check_cg_opt_tol(options.opt_tol)
    _check_initial_step_bounds(options.initial_step_min, options.initial_step_max)
    options.first_step in CONJUGATE_GRADIENT_FIRST_STEPS ||
        throw(ArgumentError("`first_step` must be one of $(CONJUGATE_GRADIENT_FIRST_STEPS); got $(repr(options.first_step))."))
    return options
end

_check_beta_factor(::Nothing) = nothing
_check_beta_factor(eta) = zero(eta) <= eta <= one(eta) ? nothing :
    throw(ArgumentError("`beta_factor` must be `nothing` or a real number in [0, 1]."))

_check_tau(::Nothing) = nothing
_check_tau(tau) = isfinite(tau) && tau >= one(tau) ? nothing :
    throw(ArgumentError("`tau` must be `nothing` or a finite real number not below 1."))

_check_cg_opt_tol(::Nothing) = nothing
_check_cg_opt_tol(tol) = isfinite(tol) && tol >= zero(tol) ? nothing :
    throw(ArgumentError("`opt_tol` must be `nothing` or finite and nonnegative."))

function _check_initial_step_bounds(lo, hi)
    isfinite(lo) && isfinite(hi) && zero(lo) < lo < hi ||
        throw(ArgumentError("`initial_step_min` and `initial_step_max` must be finite with " *
                            "0 < initial_step_min < initial_step_max."))
    return nothing
end

function _convert_conjugate_gradient_options(::Type{T}, options::ConjugateGradientOptions) where {T<:AbstractFloat}
    opt_tol = options.opt_tol === nothing ? 5 * sqrt(eps(T)) : T(options.opt_tol)
    _check_cg_opt_tol(opt_tol)
    beta_factor = options.beta_factor === nothing ? nothing : T(options.beta_factor)
    _check_beta_factor(beta_factor)
    tau = options.tau === nothing ? nothing : T(options.tau)
    _check_tau(tau)
    step_min, step_max = T(options.initial_step_min), T(options.initial_step_max)
    _check_initial_step_bounds(step_min, step_max)
    return ConjugateGradientParams{T}(options.verbose, options.max_iter, opt_tol, Float64(options.max_time),
                                      options.print_interval, options.store_level, options.stationarity_norm,
                                      options.beta, beta_factor, step_min, step_max, options.first_step, tau)
end

"""
    CONJUGATE_GRADIENT_LINESEARCH

Default line search of [`ConjugateGradient`](@ref): strong Wolfe conditions with `c_1 = 1e-4`
and `c_2 = 0.1`, steps in `[1e-15, 1e10]`, other options as in `Wolfe()`.
"""
const CONJUGATE_GRADIENT_LINESEARCH = Wolfe(condition=:strong, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10)

# β of Dai–Yuan scaled by η. Each rule is a type with its own methods of `_conjugate_beta` and
# `_direction_test`.
struct _DYRule{T<:AbstractFloat}
    eta::T
end

# β of conjugate descent scaled by η.
struct _CDRule{T<:AbstractFloat}
    eta::T
end

# β of the modified Dai–Yuan rule, with the parameter τ.
struct _mDYRule{T<:AbstractFloat}
    tau::T
end

"""
    _conjugate_gradient_rule(params, linesearch) -> rule

β rule of the run, by `params.beta`. `:DY`: `η = beta_factor`, or `0.99(1 - σ)/(1 + σ)` with
`σ = T(linesearch.c_2)` when `beta_factor` is `nothing`. `:CD`: `η = beta_factor`, or
`0.99(1 - σ)`. `:mDY`: `τ = tau`, or `1.02`.
"""
function _conjugate_gradient_rule(params::ConjugateGradientParams{T}, linesearch) where {T}
    params.beta === :mDY && return _mDYRule{T}(params.tau === nothing ? T(1.02) : params.tau)
    if params.beta === :CD
        params.beta_factor === nothing || return _CDRule{T}(params.beta_factor)
        return _CDRule{T}(T(0.99) * (one(T) - T(linesearch.c_2)))
    end
    if params.beta_factor === nothing
        sigma = T(linesearch.c_2)
        return _DYRule{T}(T(0.99) * (one(T) - sigma) / (one(T) + sigma))
    end
    return _DYRule{T}(params.beta_factor)
end

"""
    _conjugate_beta(rule::_DYRule, fxv, fxdprev, theta_prev) -> (beta, valid)

β of Dai–Yuan, `β = η·(-f(xₖ, vₖ))/(f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁))`, from `fxv = f(xₖ, vₖ)`,
`fxdprev = f(xₖ, dₖ₋₁)` and `theta_prev = f(xₖ₋₁, dₖ₋₁)`, where `f(x, u) = maxᵢ (JF(x)u)ᵢ`.
A denominator that is not positive, or a β that is not finite or is negative, gives
`(0, false)`: the direction restarts.
"""
function _conjugate_beta(rule::_DYRule{T}, fxv::T, fxdprev::T, theta_prev::T) where {T}
    denominator = fxdprev - theta_prev
    denominator > zero(T) || return zero(T), false
    beta = rule.eta * (-fxv) / denominator
    isfinite(beta) && beta >= zero(T) || return zero(T), false
    return beta, true
end

"""
    _conjugate_beta(rule::_CDRule, fxv, theta_prev) -> (beta, valid)

β of conjugate descent, `β = η·f(xₖ, vₖ)/f(xₖ₋₁, dₖ₋₁)`, from `fxv = f(xₖ, vₖ)` and
`theta_prev = f(xₖ₋₁, dₖ₋₁)`. A `theta_prev` that is not negative, or a β that is not finite or
is negative, gives `(0, false)`: the direction restarts.
"""
function _conjugate_beta(rule::_CDRule{T}, fxv::T, theta_prev::T) where {T}
    theta_prev < zero(T) || return zero(T), false
    beta = rule.eta * fxv / theta_prev
    isfinite(beta) && beta >= zero(T) || return zero(T), false
    return beta, true
end

"""
    _conjugate_beta(rule::_mDYRule, fxv, fxdprev, theta_prev) -> (beta, valid)

Modified Dai–Yuan β, `β = -f(xₖ, vₖ)/(f(xₖ, dₖ₋₁) - τ·f(xₖ₋₁, dₖ₋₁))`, with the arguments of
the Dai–Yuan method. A denominator that is not positive, or a β that is not finite or is
negative, gives `(0, false)`: the direction restarts.
"""
function _conjugate_beta(rule::_mDYRule{T}, fxv::T, fxdprev::T, theta_prev::T) where {T}
    denominator = fxdprev - rule.tau * theta_prev
    denominator > zero(T) || return zero(T), false
    beta = -fxv / denominator
    isfinite(beta) && beta >= zero(T) || return zero(T), false
    return beta, true
end

# β from the buffers of the run, with `state.work = JF(xₖ)·v(xₖ)`; each rule reads what it needs.
_conjugate_beta(rule::Union{_DYRule,_mDYRule}, state) =
    _conjugate_beta(rule, maximum(state.work), state.fdprev, state.theta_dir_prev)
_conjugate_beta(rule::_CDRule, state) = _conjugate_beta(rule, maximum(state.work), state.theta_dir_prev)

# Test of a new conjugate direction before its line search: `:accept` keeps it. Rules with a
# sufficient descent test (P3–P5) will also return `:redo` or `:restart`.
_direction_test(::Union{_DYRule,_CDRule,_mDYRule}, state) = :accept

# Buffers of the run. The pairs (current, previous) are swapped by reference when a step is
# accepted, so `x_prev`, `Fx_prev`, `JF_prev`, `v_prev`, `d_prev` and `slopes_prev` hold the
# values at the previous iterate.
mutable struct ConjugateGradientState{T<:AbstractFloat}
    x::Vector{T}
    Fx::Vector{T}
    JF::Matrix{T}
    v::Vector{T}           # steepest descent direction v(x)
    d::Vector{T}           # search direction
    slopes::Vector{T}      # JF·d
    x_prev::Vector{T}
    Fx_prev::Vector{T}
    JF_prev::Matrix{T}
    v_prev::Vector{T}
    d_prev::Vector{T}
    slopes_prev::Vector{T}
    work::Vector{T}        # JF·v
    alpha_prev::T          # accepted step of the previous iteration
    theta_dir_prev::T      # f(x_prev, d_prev) = maximum(slopes_prev)
    fdprev::T              # f(x, d_prev) = maximum of the directional derivatives at the accepted step
    beta::T
    restart::Bool          # the next direction is v(x)
end

function ConjugateGradientState(x::Vector{T}, Fx::Vector{T}) where {T<:AbstractFloat}
    n, m = length(x), length(Fx)
    vec_n() = zeros(T, n)
    vec_m() = zeros(T, m)
    return ConjugateGradientState{T}(x, Fx, zeros(T, m, n), vec_n(), vec_n(), vec_m(),
                                     vec_n(), vec_m(), zeros(T, m, n), vec_n(), vec_n(), vec_m(), vec_m(),
                                     T(NaN), T(NaN), T(NaN), zero(T), true)
end

# Accept the trial point: the current buffers become the previous ones, and the trial values are
# copied into the former previous buffers (the result arrays belong to the line search).
function _accept_step!(state::ConjugateGradientState, ls_result)
    state.x, state.x_prev = state.x_prev, state.x
    state.Fx, state.Fx_prev = state.Fx_prev, state.Fx
    state.JF, state.JF_prev = state.JF_prev, state.JF
    state.v, state.v_prev = state.v_prev, state.v
    state.d, state.d_prev = state.d_prev, state.d
    state.slopes, state.slopes_prev = state.slopes_prev, state.slopes
    state.x .= ls_result.x_trial
    state.Fx .= ls_result.F_trial
    state.fdprev = maximum(ls_result.D_trial)
    state.alpha_prev = ls_result.alpha
    state.theta_dir_prev = maximum(state.slopes_prev)
    return state
end

_is_descent(slopes) = all(isfinite, slopes) && maximum(slopes) < zero(eltype(slopes))

"""
    _conjugate_direction!(state, rule, first_iteration) -> Symbol

Write the search direction `d` and its slopes `JF·d`. `d = v(x)` in the first iteration and
when `state.restart` is set; otherwise β comes from `rule` (an invalid β sets `state.restart`)
and `d = v(x) + β·d_prev`. A conjugate direction whose slopes are not finite or have a
nonnegative maximum is replaced by `v(x)`, also setting `state.restart`. Returns `:first`,
`:conjugate`, `:restart` (`d = v(x)` after the first iteration) or `:not_descent`, when `v(x)`
itself fails that test.
"""
function _conjugate_direction!(state::ConjugateGradientState, rule, first_iteration::Bool)
    if !first_iteration && !state.restart
        mul!(state.work, state.JF, state.v)
        state.beta, valid = _conjugate_beta(rule, state)
        state.restart = !valid
    end
    if first_iteration || state.restart
        state.d .= state.v
    else
        state.d .= state.v .+ state.beta .* state.d_prev
    end
    mul!(state.slopes, state.JF, state.d)
    if _is_descent(state.slopes)
        return first_iteration ? :first : state.restart ? :restart : :conjugate
    end
    (first_iteration || state.restart) && return :not_descent
    state.restart = true
    state.d .= state.v
    mul!(state.slopes, state.JF, state.d)
    return _is_descent(state.slopes) ? :restart : :not_descent
end

# The line search of the iteration. `upper_tol` is reserved for the Wolfe search with an upper
# tolerance (P3–P5); it is not available yet.
function _cg_linesearch!(state::ConjugateGradientState, ls, alpha0; upper_tol=nothing)
    upper_tol === nothing || throw(ArgumentError("The upper tolerance of the line search is not available."))
    return MultiObjectiveLineSearches.perform_linesearch!(ls, state.x, state.d, state.Fx;
                                                          slopes=state.slopes, alpha0)
end

"""
    ConjugateGradient(evalf, evalJf, x0, options=ConjugateGradient_options(); callback=noop_callback,
                      linesearch=CONJUGATE_GRADIENT_LINESEARCH)

Minimize `F(x) = (f₁(x), …, fₘ(x))` over `ℝⁿ` by the nonlinear conjugate gradient method for
vector optimization of Lucambio Pérez and Prudente (SIAM J. Optim., 2018), with the parameter
β of Dai–Yuan (the default; see `beta` in [`ConjugateGradient_options`](@ref)) and the strong
Wolfe line search.

With `f(x, u) = maxᵢ ∇fᵢ(x)ᵀu` and `v(x) = -JF(x)ᵀγ` the steepest descent direction (`γ`
minimizes `½‖JF(x)ᵀγ‖²` over the unit simplex; exact for up to six objectives, Wolfe's
minimum-norm-point algorithm beyond),
the direction is `d₀ = v(x₀)` and `dₖ = v(xₖ) + βₖdₖ₋₁`, with

    βₖ = η·(-f(xₖ, v(xₖ))) / (f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁)),

and `xₖ₊₁ = xₖ + αₖdₖ`, where `αₖ` satisfies the strong Wolfe conditions. The first trial step
is `min(1/‖d₀‖, maxstep)` in the first iteration (`min(max(1/‖d₀‖, 1), maxstep)` with
`first_step = :at_least_one`) and
`αₖ₋₁·f(xₖ₋₁, dₖ₋₁)/f(xₖ, dₖ)` afterwards, truncated to
`[initial_step_min, min(initial_step_max, maxstep)]` (the upper bound prevails).

With `beta = :CD` (conjugate descent) the parameter is `βₖ = η·f(xₖ, v(xₖ))/f(xₖ₋₁, dₖ₋₁)`, and
with `beta = :mDY` (modified Dai–Yuan) it is
`βₖ = -f(xₖ, v(xₖ))/(f(xₖ, dₖ₋₁) - τ·f(xₖ₋₁, dₖ₋₁))`, both from the same article.

The direction restarts (`dₖ = v(xₖ)`) after a line-search warning, when β is not finite, is
negative or has a denominator that is not positive, and when the conjugate direction is not a
descent direction (`f(xₖ, dₖ) ≥ 0` or nonfinite slopes); `result.n_restarts` counts these
iterations.

When `v(xₖ)` itself fails that test, which happens in floating point when some gradient is
many orders of magnitude larger than `‖v(xₖ)‖`, the direction is the steepest descent direction
of the objectives scaled by `1/max(1, ‖∇fᵢ(xₖ)‖∞)`, a descent direction for every objective;
it counts as a restart after the first iteration, and `result.n_scaled_directions` counts every
iteration that uses it. The run stops with `:numerical_failure` only
if that direction fails the test too. `abs_theta` and the stopping test always use `v(x)`.

# Arguments
- `evalf::Function`: Evaluate the objectives, `evalf(x)` returns a vector of length `m`.
- `evalJf::Function`: Evaluate the Jacobian, `evalJf(x)` returns an `m × n` matrix whose
  row `i` is `∇fᵢ(x)ᵀ`.
- `x0::AbstractVector`: Initial point; its element type is the precision of the run.
- `options::ConjugateGradientOptions`: Options of the solver (see [`ConjugateGradient_options`](@ref)).

# Keywords
- `callback::Function`: Called after a nonconverged outer iteration as
  `callback(iter, result)`. Return exactly `true` to stop.
- `linesearch = CONJUGATE_GRADIENT_LINESEARCH`: `Wolfe` line search of
  MultiObjectiveLineSearches with `condition = :strong`, configured once in the element type
  of `x0`; its `minstep` must not exceed `initial_step_min`. Its `c_2` sets the default
  `beta_factor` of `:DY` and `:CD`. Each trial evaluates `F` and `JF` together, and the accepted step reuses the
  values and the Jacobian of its last trial. A warning (`status === :warning`) accepts the
  step, with a `@warn` when `verbose > 0`, and restarts the next direction, except when the
  trial point equals `x` (including `alpha == 0`): the run then stops with
  `:line_search_failure`, with the message of a trial point indistinguishable from `x`.
  `BackTracking` and `Wolfe(condition = :standard)` raise `ArgumentError`.

# Stopping and result
The run stops with `status = :optimality_tolerance` when `abs_theta < opt_tol` (see
`stationarity_norm`) or when `v(x)` is zero. Other statuses: `:max_iter`, `:max_time`,
`:callback`, `:evaluation_failure` (an evaluation failed during the line search),
`:subproblem_failure` (the subproblem gave no direction), `:line_search_failure` (the search
failed, or a warning returned `x` itself) and `:numerical_failure` (nonfinite values, or neither `v(x)`
nor the scaled direction above is a descent direction). `n_f_evals` and `n_Jf_evals` count every evaluation of `F` and of `JF`:
one per line-search trial plus the initial one each.

# Returns
- `result::OptimResult`: Solution `x`, objective values `Fval` and statistics, including
  `n_restarts`.
"""
function ConjugateGradient(evalf::Function, evalJf::Function, x0::AbstractVector{T},
                           options::ConjugateGradientOptions=ConjugateGradient_options();
                           callback=noop_callback, linesearch=CONJUGATE_GRADIENT_LINESEARCH) where {T<:AbstractFloat}
    start_time = time()
    params = _convert_conjugate_gradient_options(T, options)
    check_conjugate_gradient_linesearch(linesearch, params)
    rule = _conjugate_gradient_rule(params, linesearch)
    x = Vector{T}(x0)
    n = length(x)
    n > 0 || throw(ArgumentError("`x0` must be nonempty."))
    F0 = evalf(x)
    m = length(F0)
    m > 0 || throw(ArgumentError("`evalf` must return at least one objective."))

    result = OptimResult(x, fill(T(NaN), m))
    result.n_f_evals = 1

    function f!(f, y)
        result.n_f_evals += 1
        f .= evalf(y)
        return f
    end

    function Jf!(J, y)
        result.n_Jf_evals += 1
        J .= evalJf(y)
        return J
    end

    _ConjugateGradient_optimize!(result, f!, Jf!, T.(F0), params, rule, callback; linesearch,
                                 total_start_time=start_time)
    return result
end

"""
    _ConjugateGradient_optimize!(result, f!, Jf!, F0, options, rule, callback; linesearch)

Internal function that implements the conjugate gradient method. `F0 = F(x0)`, already counted.
"""
function _ConjugateGradient_optimize!(result::OptimResult, f!::Function, Jf!::Function, F0::AbstractVector{T},
                                      options::ConjugateGradientParams{T}, rule, callback::Function;
                                      linesearch, total_start_time=time()) where {T<:AbstractFloat}
    result.status = :running
    result.message = "Optimization in progress"

    state = ConjugateGradientState(copy(result.x), Vector{T}(F0))
    n, m = length(state.x), length(state.Fx)
    workspace = SteepestDescentWorkspace{T}(m, n)

    # Evaluation of F alone, required by the configuration of the search but not used by Wolfe
    function F!(Fy, y)
        try
            f!(Fy, y)
            return nothing
        catch e
            return "Error evaluating F: " * string(e)
        end
    end
    evaluator = WolfeEvaluator(f!, Jf!, T, n, m)
    ls = configure_conjugate_gradient_linesearch(linesearch, F!, evaluator, T, n, m)
    maxstep = T(linesearch.maxstep)

    if options.verbose > 0
        print_optimizer_header("ConjugateGradient", options, n, m)
    end

    Jf!(state.JF, state.x)
    if !all(isfinite, state.Fx) || !all(isfinite, state.JF)
        return _finalize_optimization!(result, options, total_start_time, :numerical_failure,
                                       "Nonfinite initial objective or Jacobian")
    end

    # v(x) and the stationarity measure at x. `usable` is false when a subproblem failed or v(x)
    # is not finite.
    function measure!()
        local γ, success, message, usable, value
        start_subproblem_time = time()
        γ, success, message = steepest_descent_direction!(state.v, state.JF, workspace)
        usable = all(isfinite, γ) && all(isfinite, state.v)
        value = dot(state.v, state.v) / 2
        if success && options.stationarity_norm === :max
            value, success, message = max_norm_measure(state.JF; max_time=_subproblem_time_limit(options.max_time, total_start_time))
            usable &= success
        end
        result.subproblem_time += time() - start_subproblem_time
        return value, usable, message
    end
    subproblem_failure(message) =
        _finalize_optimization!(result, options, total_start_time, :subproblem_failure,
                                "The subproblem of ConjugateGradient failed: " * message)

    abs_theta, usable, message = measure!()
    usable || return subproblem_failure(message)
    update!(result, x=state.x, Fval=state.Fx, abs_theta=abs_theta, norm_progress=T(NaN),
            store_level=options.store_level)
    result.F_init .= state.Fx
    options.verbose > 0 && print_table(result)
    if result.abs_theta < options.opt_tol || iszero(state.v)
        return _finalize_optimization!(result, options, total_start_time, :optimality_tolerance,
                                       "Solution found at initial point with |θ| < $(options.opt_tol)")
    end
    state.restart = false

    for iter in 1:options.max_iter
        if time() - total_start_time >= options.max_time
            return _finalize_optimization!(result, options, total_start_time, :max_time,
                                           "Maximum time reached $(options.max_time)")
        end

        first_iteration = iter == 1
        kind = _conjugate_direction!(state, rule, first_iteration)
        if kind === :not_descent
            # v(x) may fail the test only by rounding when the gradients are badly scaled; then the
            # direction of the scaled objectives restarts the method (_scaled_descent_direction!).
            _scaled_descent_direction!(state.d, state.slopes, state.JF) ||
                return _finalize_optimization!(result, options, total_start_time,
                                               :numerical_failure, "v(x) is not a descent direction")
            result.n_scaled_directions += 1
            state.restart = true
            kind = first_iteration ? :first : :restart
        end
        kind === :restart && (result.n_restarts += 1)
        _direction_test(rule, state) === :accept || error("Direction test not implemented for $(typeof(rule)).")
        theta_dir = maximum(state.slopes)

        alpha0 = if first_iteration
            min(options.first_step === :at_least_one ? max(inv(norm(state.d)), one(T)) : inv(norm(state.d)), maxstep)
        else
            min(max(state.alpha_prev * state.theta_dir_prev / theta_dir, options.initial_step_min),
                options.initial_step_max, maxstep)
        end

        ls_result = _cg_linesearch!(state, ls, alpha0)
        warning = ls_result.status === :warning
        if warning
            # The buffers are complete at alpha. Accept the step and restart the next direction,
            # unless the trial point is x (including alpha = 0): then stop as BackTracking does at
            # such a point.
            if ls_result.x_trial == state.x
                return _finalize_optimization!(result, options, total_start_time, :line_search_failure,
                                               "Line search failed: The trial point is indistinguishable from x ($(ls_result.reason))")
            end
            options.verbose > 0 &&
                @warn "Line search warning; step accepted and direction restarted" reason=ls_result.reason alpha=ls_result.alpha iter
        elseif !ls_result.success
            status = ls_result.reason === :evaluation_failure ? :evaluation_failure : :line_search_failure
            message = ls_result.reason === :evaluation_failure ? ls_result.message :
                      "Line search failed: " * ls_result.message
            return _finalize_optimization!(result, options, total_start_time, status, message)
        end

        _accept_step!(state, ls_result)
        norm_progress = T(norm(state.x - result.x, Inf) / max(1, norm(result.x, Inf)))
        cached_jacobian!(state.JF, evaluator, state.x) || Jf!(state.JF, state.x)
        if !all(isfinite, state.JF)
            return _finalize_optimization!(result, options, total_start_time, :numerical_failure,
                                           "Nonfinite Jacobian after the accepted step")
        end

        abs_theta, usable, message = measure!()
        usable || return subproblem_failure(message)
        state.restart = warning
        update!(result, x=state.x, Fval=state.Fx, abs_theta=abs_theta, norm_progress=norm_progress, iter=iter,
                store_level=options.store_level)

        if options.verbose > 0 && result.iter % options.print_interval == 0
            print_table(result)
        end

        if result.abs_theta < options.opt_tol
            return _finalize_optimization!(result, options, total_start_time, :optimality_tolerance,
                                           "The solution was found using |θ| < $(options.opt_tol)")
        end
        if iszero(state.v)
            return _finalize_optimization!(result, options, total_start_time, :optimality_tolerance,
                                           "The steepest descent direction is zero: x is Pareto critical")
        end

        if callback(iter, result) === true
            return _finalize_optimization!(result, options, total_start_time, :callback, "Interrupted by callback")
        end
    end

    return _finalize_optimization!(result, options, total_start_time, :max_iter,
                                   "Maximum number of iterations reached $(options.max_iter)")
end
