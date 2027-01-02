"""
    ConjugateGradientOptions

Public configuration object for the multiobjective nonlinear conjugate gradient solver.

`ConjugateGradientOptions` does not choose the solver's floating-point type. Numeric solver
options are converted once at the solver boundary to match the element type of `x0`; the
defaults of `beta_factor`, `tau`, `sufficient_descent`, `sufficient_descent_factor`, `hz_mu`,
`hz_eta` and `opt_tol` (`nothing`) are resolved there. The execution-time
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
    sufficient_descent::Union{Nothing,Real} = nothing
    sufficient_descent_factor::Union{Nothing,Real} = nothing
    hz_mu::Union{Nothing,Real} = nothing
    hz_eta::Union{Nothing,Real} = nothing
    search_condition::Union{Nothing,Symbol} = nothing

    function ConjugateGradientOptions(verbose, max_iter, opt_tol, max_time, print_interval, store_level,
                                      stationarity_norm, beta, beta_factor, initial_step_min, initial_step_max,
                                      first_step, tau, sufficient_descent, sufficient_descent_factor, hz_mu, hz_eta,
                                      search_condition)
        options = new(Int(verbose), Int(max_iter), opt_tol, max_time, Int(print_interval), store_level,
                      stationarity_norm, beta, beta_factor, initial_step_min, initial_step_max, first_step, tau,
                      sufficient_descent, sufficient_descent_factor, hz_mu, hz_eta, search_condition)
        return _validate_conjugate_gradient_options(options)
    end
end

"""
    struct ConjugateGradientParams{T<:AbstractFloat}

Parameters of the conjugate gradient solver in the element type `T` of `x0`; see
[`ConjugateGradient_options`](@ref) for the meaning of each field. `opt_tol` is resolved;
`beta_factor`, `tau`, `sufficient_descent`, `sufficient_descent_factor`, `hz_mu`, `hz_eta` and
`search_condition` stay `nothing` when the default of the β rule applies.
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
    sufficient_descent::Union{Nothing,T}
    sufficient_descent_factor::Union{Nothing,T}
    hz_mu::Union{Nothing,T}
    hz_eta::Union{Nothing,T}
    search_condition::Union{Nothing,Symbol}
end

# β rules of the conjugate gradient solver: Dai–Yuan, conjugate descent, modified Dai–Yuan,
# Polak–Ribière–Polyak and Hestenes–Stiefel, the last two truncated at zero, Fletcher–Reeves, and
# Hager–Zhang, truncated at a negative bound (:HZ) or at zero (:HZplus).
const CONJUGATE_GRADIENT_BETAS = (:DY, :CD, :mDY, :PRPplus, :HSplus, :FR, :HZ, :HZplus)
# Rules with the sufficient descent test, which take the Wolfe search with an upper tolerance.
const CONJUGATE_GRADIENT_TESTED_BETAS = (:PRPplus, :HSplus, :FR, :HZ, :HZplus)
# Rules that take `search_condition`, with its values.
const CONJUGATE_GRADIENT_SEARCH_BETAS = (:PRPplus, :HSplus, :FR)
const CONJUGATE_GRADIENT_SEARCH_CONDITIONS = (:standard, :strong)
const CONJUGATE_GRADIENT_FIRST_STEPS = (:at_least_one, :inverse_norm)

# Whether the first line search of each iteration asks for the strong Wolfe conditions: the default
# of the rules that take `search_condition`, and never with the other rules.
_strong_first_search(options) =
    options.beta in CONJUGATE_GRADIENT_SEARCH_BETAS && options.search_condition !== :standard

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
  descent), `:mDY` (modified Dai–Yuan), `:PRPplus` (Polak–Ribière–Polyak, truncated at zero),
  `:HSplus` (Hestenes–Stiefel, truncated at zero), `:FR` (Fletcher–Reeves), `:HZ` (Hager–Zhang,
  truncated at a negative bound) or `:HZplus` (Hager–Zhang, truncated at zero).
- `beta_factor::Union{Nothing,Real} = nothing`: Factor `η ∈ [0, 1]` of `β = η·β^DY` and of
  `β = η·β^CD`. `nothing` means `η = 0.99(1 - σ)/(1 + σ)` with `:DY` and `η = 0.99(1 - σ)` with
  `:CD`, where `σ` is the `c_2` of the line search (`0.81` and `0.891` with `c_2 = 0.1`).
  `η = 1` is the parameter without the factor; `η = 0` gives the steepest descent method with the
  Wolfe line search. With `:FR` it is the factor `δ ∈ (0, 1]` of `β = δ·β^FR`; `nothing` means
  `δ = 0.98`, and `δ = 1` is the parameter without the factor. It must be `nothing` with the
  other rules.
- `tau::Union{Nothing,Real} = nothing`: Parameter `τ ≥ 1` of `β^mDY`, accepted only with
  `beta = :mDY`; `nothing` means `τ = 1.02`. `τ = 1` gives the Dai–Yuan parameter without the factor.
- `sufficient_descent::Union{Nothing,Real} = nothing`: Constant `c ∈ (0, 1]` of the sufficient
  descent test `f(xₖ, dₖ) ≤ c·f(xₖ, v(xₖ))`, accepted only with `beta = :PRPplus`, `:HSplus`,
  `:FR`, `:HZ` and `:HZplus`; `nothing` means `c = 0.1` with `:PRPplus`, `:HSplus` and `:FR`, or
  `c = 0.4` with `search_condition = :standard`, and `c = 0.4` with `:HZ` and `:HZplus`. With
  `c = 1`, a direction that fails the test is replaced by `v(xₖ)` without repeating the line search.
- `sufficient_descent_factor::Union{Nothing,Real} = nothing`: Factor `ρ ∈ (0, 1]` that relaxes the
  sufficient descent test to `f(xₖ, dₖ) ≤ ρc·f(xₖ, v(xₖ))`, accepted with the same rules as
  `sufficient_descent`; `nothing` means `ρ = 1`, the test as stated above. The upper tolerance of a
  repeated line search and the correction of a negative β use `c` without the factor.
- `hz_mu::Union{Nothing,Real} = nothing`: Parameter `μ > 1/4` of `β^HZ`, accepted only with
  `beta = :HZ` and `beta = :HZplus`; `nothing` means `μ = 1`.
- `hz_eta::Union{Nothing,Real} = nothing`: Constant `η̄ > 0` of the truncation
  `β = max(β^HZ, -1/(‖dₖ₋₁‖·min(η̄, ‖v(xₖ₋₁)‖)))`, accepted only with `beta = :HZ`; `nothing` means
  `η̄ = 0.01`.
- `search_condition::Union{Nothing,Symbol} = nothing`: Curvature condition of the first line search
  of each iteration, accepted only with `beta = :PRPplus`, `:HSplus` and `:FR`. With `σ` the `c_2` of
  the line search, `:strong` gives `|f(xₖ₊₁, dₖ)| ≤ σ·|f(xₖ, dₖ)|`, the strong Wolfe conditions of the
  experiments of Lucambio Pérez and Prudente (2018), and `:standard` gives
  `f(xₖ₊₁, dₖ) ≥ σ·f(xₖ, dₖ)`, the standard Wolfe conditions of the scheme of Gonçalves and Prudente
  (2020). The option also sets the default of `sufficient_descent`. `nothing` means `:strong`.
- `initial_step_min::Real = 1e-2`, `initial_step_max::Real = 1e2`: Truncation of the initial
  step of the line search after the first iteration, with `0 < initial_step_min < initial_step_max`;
  `initial_step_min` must not be below the `minstep` of the line search.
- `first_step::Symbol = :inverse_norm`: First trial step of the first iteration, before the bounds
  `minstep` and `maxstep` of the line search: `:inverse_norm` gives `1/‖d₀‖`, the rule stated by Lucambio
  Pérez and Prudente (2018); `:at_least_one` gives `max(1/‖d₀‖, 1)`, where `d₀` is the first
  direction.

# Returns
- `ConjugateGradientOptions`: A public configuration object for the conjugate gradient solver.
"""
function ConjugateGradient_options(; verbose=1, max_iter=10000, opt_tol=nothing, max_time=3600.0, print_interval=1,
                                   store_level=:none, stationarity_norm=:euclidean, beta=:DY, beta_factor=nothing,
                                   initial_step_min=1e-2, initial_step_max=1e2, first_step=:inverse_norm,
                                   tau=nothing, sufficient_descent=nothing, sufficient_descent_factor=nothing,
                                   hz_mu=nothing, hz_eta=nothing, search_condition=nothing)
    return ConjugateGradientOptions(verbose, max_iter, opt_tol, max_time, print_interval, store_level,
                                    stationarity_norm, beta, beta_factor, initial_step_min, initial_step_max,
                                    first_step, tau, sufficient_descent, sufficient_descent_factor, hz_mu, hz_eta,
                                    search_condition)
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
    _check_sufficient_descent(options.sufficient_descent)
    _check_sufficient_descent_factor(options.sufficient_descent_factor)
    _check_hz_mu(options.hz_mu)
    _check_hz_eta(options.hz_eta)
    options.beta === :FR && _check_fr_factor(options.beta_factor)
    tested = options.beta in CONJUGATE_GRADIENT_TESTED_BETAS
    (options.beta in (:DY, :CD, :FR) || options.beta_factor === nothing) &&
        (options.beta === :mDY || options.tau === nothing) &&
        (tested || options.sufficient_descent === nothing && options.sufficient_descent_factor === nothing) &&
        (options.beta in (:HZ, :HZplus) || options.hz_mu === nothing) &&
        (options.beta === :HZ || options.hz_eta === nothing) &&
        (options.beta in CONJUGATE_GRADIENT_SEARCH_BETAS || options.search_condition === nothing) ||
        throw(ArgumentError("`beta = :DY` and `beta = :CD` take only `beta_factor`, `beta = :mDY` takes " *
                            "only `tau`, `beta = :PRPplus` and `beta = :HSplus` take only " *
                            "`sufficient_descent`, `sufficient_descent_factor` and `search_condition`, " *
                            "`beta = :FR` takes only `beta_factor`, `sufficient_descent`, " *
                            "`sufficient_descent_factor` and `search_condition`, " *
                            "`beta = :HZ` takes only `hz_mu`, `hz_eta`, `sufficient_descent` and " *
                            "`sufficient_descent_factor`, and `beta = :HZplus` takes only `hz_mu`, " *
                            "`sufficient_descent` and `sufficient_descent_factor`."))
    options.search_condition === nothing || options.search_condition in CONJUGATE_GRADIENT_SEARCH_CONDITIONS ||
        throw(ArgumentError("`search_condition` must be `nothing` or one of $(CONJUGATE_GRADIENT_SEARCH_CONDITIONS); " *
                            "got $(repr(options.search_condition))."))
    _check_cg_opt_tol(options.opt_tol)
    _check_initial_step_bounds(options.initial_step_min, options.initial_step_max)
    options.first_step in CONJUGATE_GRADIENT_FIRST_STEPS ||
        throw(ArgumentError("`first_step` must be one of $(CONJUGATE_GRADIENT_FIRST_STEPS); got $(repr(options.first_step))."))
    return options
end

_check_beta_factor(::Nothing) = nothing
_check_beta_factor(eta) = zero(eta) <= eta <= one(eta) ? nothing :
    throw(ArgumentError("`beta_factor` must be `nothing` or a real number in [0, 1]."))

# The factor δ of the Fletcher–Reeves rule, which does not take zero.
_check_fr_factor(::Nothing) = nothing
_check_fr_factor(delta) = zero(delta) < delta <= one(delta) ? nothing :
    throw(ArgumentError("`beta_factor` must be `nothing` or a real number in (0, 1] with `beta = :FR`."))

_check_tau(::Nothing) = nothing
_check_tau(tau) = isfinite(tau) && tau >= one(tau) ? nothing :
    throw(ArgumentError("`tau` must be `nothing` or a finite real number not below 1."))

_check_sufficient_descent(::Nothing) = nothing
_check_sufficient_descent(c) = zero(c) < c <= one(c) ? nothing :
    throw(ArgumentError("`sufficient_descent` must be `nothing` or a real number in (0, 1]."))

_check_sufficient_descent_factor(::Nothing) = nothing
_check_sufficient_descent_factor(rho) = zero(rho) < rho <= one(rho) ? nothing :
    throw(ArgumentError("`sufficient_descent_factor` must be `nothing` or a real number in (0, 1]."))

_check_hz_mu(::Nothing) = nothing
_check_hz_mu(mu) = isfinite(mu) && 4mu > one(mu) ? nothing :
    throw(ArgumentError("`hz_mu` must be `nothing` or a finite real number greater than 1/4."))

_check_hz_eta(::Nothing) = nothing
_check_hz_eta(eta) = isfinite(eta) && eta > zero(eta) ? nothing :
    throw(ArgumentError("`hz_eta` must be `nothing` or a finite positive real number."))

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
    options.beta === :FR && _check_fr_factor(beta_factor)
    tau = options.tau === nothing ? nothing : T(options.tau)
    _check_tau(tau)
    sufficient_descent = options.sufficient_descent === nothing ? nothing : T(options.sufficient_descent)
    _check_sufficient_descent(sufficient_descent)
    sufficient_descent_factor = options.sufficient_descent_factor === nothing ? nothing :
                                T(options.sufficient_descent_factor)
    _check_sufficient_descent_factor(sufficient_descent_factor)
    hz_mu = options.hz_mu === nothing ? nothing : T(options.hz_mu)
    _check_hz_mu(hz_mu)
    hz_eta = options.hz_eta === nothing ? nothing : T(options.hz_eta)
    _check_hz_eta(hz_eta)
    step_min, step_max = T(options.initial_step_min), T(options.initial_step_max)
    _check_initial_step_bounds(step_min, step_max)
    return ConjugateGradientParams{T}(options.verbose, options.max_iter, opt_tol, Float64(options.max_time),
                                      options.print_interval, options.store_level, options.stationarity_norm,
                                      options.beta, beta_factor, step_min, step_max, options.first_step, tau,
                                      sufficient_descent, sufficient_descent_factor, hz_mu, hz_eta,
                                      options.search_condition)
end

"""
    CONJUGATE_GRADIENT_LINESEARCH

Default line search of [`ConjugateGradient`](@ref): strong Wolfe conditions with `c_1 = 1e-4`
and `c_2 = 0.1`, steps in `[1e-15, 1e10]`, other options as in `Wolfe()`.
"""
const CONJUGATE_GRADIENT_LINESEARCH = Wolfe(condition=:strong, c_1=1e-4, c_2=0.1, minstep=1e-15, maxstep=1e10)

"""
    CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH

Default line search of [`ConjugateGradient`](@ref) with `beta = :PRPplus`, `:HSplus`, `:FR`,
`:HZ` and `:HZplus`: Wolfe conditions with an upper tolerance on the curvature (`condition = :tolerance`), with the
other options of [`CONJUGATE_GRADIENT_LINESEARCH`](@ref).
"""
const CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH = Wolfe(condition=:tolerance, c_1=1e-4, c_2=0.1, minstep=1e-15,
                                                      maxstep=1e10)

# Line search of the run: the one given, or the default of the β rule.
_conjugate_gradient_linesearch(linesearch, params) = linesearch
_conjugate_gradient_linesearch(::Nothing, params) =
    params.beta in CONJUGATE_GRADIENT_TESTED_BETAS ? CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH :
    CONJUGATE_GRADIENT_LINESEARCH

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

# β of Polak–Ribière–Polyak truncated at zero, with the constant c of the sufficient descent test
# and the factor of c in that test.
struct _PRPRule{T<:AbstractFloat}
    c::T
    factor::T
end

# β of Hestenes–Stiefel truncated at zero, with the constant c of the sufficient descent test and
# the factor of c in that test.
struct _HSRule{T<:AbstractFloat}
    c::T
    factor::T
end

# β of Fletcher–Reeves scaled by δ, with the constant c of the sufficient descent test and the
# factor of c in that test.
struct _FRRule{T<:AbstractFloat}
    delta::T
    c::T
    factor::T
end

# β of Hager–Zhang with the parameter μ, truncated at a negative bound that depends on η, with the
# constant c of the sufficient descent test and the factor of c in that test.
struct _HZRule{T<:AbstractFloat}
    mu::T
    eta::T
    c::T
    factor::T
end

# β of Hager–Zhang with the parameter μ, truncated at zero, with the constant c of the sufficient
# descent test and the factor of c in that test.
struct _HZplusRule{T<:AbstractFloat}
    mu::T
    c::T
    factor::T
end

# Rules whose direction must pass the sufficient descent test.
const _TestedRule{T} = Union{_PRPRule{T},_HSRule{T},_FRRule{T},_HZRule{T},_HZplusRule{T}}

"""
    _conjugate_gradient_rule(params, linesearch) -> rule

β rule of the run, by `params.beta`. `:DY`: `η = beta_factor`, or `0.99(1 - σ)/(1 + σ)` with
`σ = T(linesearch.c_2)` when `beta_factor` is `nothing`. `:CD`: `η = beta_factor`, or
`0.99(1 - σ)`. `:mDY`: `τ = tau`, or `1.02`. The other rules: `c = sufficient_descent`, or `0.4`
(`0.1` when the first search asks for the strong Wolfe conditions, the default of `:PRPplus`,
`:HSplus` and `:FR`), and `factor = sufficient_descent_factor`, or `1`;
`:FR` also has `δ = beta_factor`, or `0.98`,
`:HZ` and `:HZplus` have `μ = hz_mu`, or `1`, and `:HZ` has `η = hz_eta`, or `0.01`.
"""
function _conjugate_gradient_rule(params::ConjugateGradientParams{T}, linesearch) where {T}
    if params.beta in CONJUGATE_GRADIENT_TESTED_BETAS
        c = params.sufficient_descent !== nothing ? params.sufficient_descent :
            _strong_first_search(params) ? T(0.1) : T(0.4)
        factor = params.sufficient_descent_factor === nothing ? one(T) : params.sufficient_descent_factor
        params.beta === :FR &&
            return _FRRule{T}(params.beta_factor === nothing ? T(0.98) : params.beta_factor, c, factor)
        if params.beta in (:HZ, :HZplus)
            mu = params.hz_mu === nothing ? one(T) : params.hz_mu
            params.beta === :HZplus && return _HZplusRule{T}(mu, c, factor)
            return _HZRule{T}(mu, params.hz_eta === nothing ? T(0.01) : params.hz_eta, c, factor)
        end
        return params.beta === :PRPplus ? _PRPRule{T}(c, factor) : _HSRule{T}(c, factor)
    end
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

"""
    _conjugate_beta(rule::_PRPRule, fxv, fxprevv, fxprevvprev) -> (beta, valid)

β of Polak–Ribière–Polyak truncated at zero,
`β = max((-f(xₖ, vₖ) + f(xₖ₋₁, vₖ))/(-f(xₖ₋₁, vₖ₋₁)), 0)`, from `fxv = f(xₖ, vₖ)`,
`fxprevv = f(xₖ₋₁, vₖ)` and `fxprevvprev = f(xₖ₋₁, vₖ₋₁)`. An `fxv` or an `fxprevvprev` that is
not negative, or a quotient that is not finite, gives `(0, false)`: the direction restarts.
"""
function _conjugate_beta(::_PRPRule{T}, fxv::T, fxprevv::T, fxprevvprev::T) where {T}
    fxv < zero(T) && fxprevvprev < zero(T) || return zero(T), false
    beta = (-fxv + fxprevv) / -fxprevvprev
    isfinite(beta) || return zero(T), false
    return max(beta, zero(T)), true
end

"""
    _conjugate_beta(rule::_HSRule, fxv, fxprevv, fxdprev, theta_prev) -> (beta, valid)

β of Hestenes–Stiefel truncated at zero,
`β = max((-f(xₖ, vₖ) + f(xₖ₋₁, vₖ))/(f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁)), 0)`, with the arguments of
the Polak–Ribière–Polyak and of the Dai–Yuan methods. An `fxv` that is not negative, a
denominator that is not positive, or a quotient that is not finite, gives `(0, false)`: the
direction restarts.
"""
function _conjugate_beta(::_HSRule{T}, fxv::T, fxprevv::T, fxdprev::T, theta_prev::T) where {T}
    denominator = fxdprev - theta_prev
    fxv < zero(T) && denominator > zero(T) || return zero(T), false
    beta = (-fxv + fxprevv) / denominator
    isfinite(beta) || return zero(T), false
    return max(beta, zero(T)), true
end

"""
    _conjugate_beta(rule::_FRRule, fxv, fxprevvprev) -> (beta, valid)

β of Fletcher–Reeves, `β = δ·f(xₖ, vₖ)/f(xₖ₋₁, vₖ₋₁)`, from `fxv = f(xₖ, vₖ)` and
`fxprevvprev = f(xₖ₋₁, vₖ₋₁)`. An `fxv` or an `fxprevvprev` that is not negative, or a quotient
that is not finite, gives `(0, false)`: the direction restarts.
"""
function _conjugate_beta(rule::_FRRule{T}, fxv::T, fxprevvprev::T) where {T}
    fxv < zero(T) && fxprevvprev < zero(T) || return zero(T), false
    beta = rule.delta * fxv / fxprevvprev
    isfinite(beta) || return zero(T), false
    return beta, true
end

"""
    _hager_zhang_beta(mu, fxv, fxprevv, fxvprev, fxprevvprev, fxdprev, theta_prev) -> (beta, valid)

β of Hager–Zhang without truncation, `β = (τ₁ - μ·f(xₖ, dₖ₋₁)·(τ₁ + τ₃)/Δ)/Δ`, with
`τ₁ = -f(xₖ, vₖ) + f(xₖ₋₁, vₖ)`, `τ₃ = f(xₖ, vₖ₋₁) - f(xₖ₋₁, vₖ₋₁)` and
`Δ = f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁)`, from `fxv = f(xₖ, vₖ)`, `fxprevv = f(xₖ₋₁, vₖ)`,
`fxvprev = f(xₖ, vₖ₋₁)`, `fxprevvprev = f(xₖ₋₁, vₖ₋₁)`, `fxdprev = f(xₖ, dₖ₋₁)` and
`theta_prev = f(xₖ₋₁, dₖ₋₁)`. An `fxv` that is not negative, a `Δ` that is not positive, or a β
that is not finite, gives `(0, false)`: the direction restarts.
"""
function _hager_zhang_beta(mu::T, fxv::T, fxprevv::T, fxvprev::T, fxprevvprev::T, fxdprev::T, theta_prev::T) where {T}
    denominator = fxdprev - theta_prev
    fxv < zero(T) && denominator > zero(T) || return zero(T), false
    tau_1 = -fxv + fxprevv
    tau_3 = fxvprev - fxprevvprev
    beta = (tau_1 - mu * fxdprev * (tau_1 + tau_3) / denominator) / denominator
    isfinite(beta) || return zero(T), false
    return beta, true
end

"""
    _conjugate_beta(rule::_HZRule, fxv, fxprevv, fxvprev, fxprevvprev, fxdprev, theta_prev,
                    norm_dprev, norm_vprev) -> (beta, valid)

β of Hager–Zhang truncated at a negative bound,
`β = max(β^HZ, -1/(‖dₖ₋₁‖·min(η, ‖vₖ₋₁‖)))`, with `β^HZ` and the invalid cases of
[`_hager_zhang_beta`](@ref).
"""
function _conjugate_beta(rule::_HZRule{T}, fxv::T, fxprevv::T, fxvprev::T, fxprevvprev::T, fxdprev::T, theta_prev::T,
                         norm_dprev::T, norm_vprev::T) where {T}
    beta, valid = _hager_zhang_beta(rule.mu, fxv, fxprevv, fxvprev, fxprevvprev, fxdprev, theta_prev)
    valid || return zero(T), false
    return max(beta, -inv(norm_dprev * min(rule.eta, norm_vprev))), true
end

"""
    _conjugate_beta(rule::_HZplusRule, fxv, fxprevv, fxvprev, fxprevvprev, fxdprev, theta_prev) -> (beta, valid)

β of Hager–Zhang truncated at zero, `β = max(β^HZ, 0)`, with `β^HZ` and the invalid cases of
[`_hager_zhang_beta`](@ref).
"""
function _conjugate_beta(rule::_HZplusRule{T}, fxv::T, fxprevv::T, fxvprev::T, fxprevvprev::T, fxdprev::T,
                         theta_prev::T) where {T}
    beta, valid = _hager_zhang_beta(rule.mu, fxv, fxprevv, fxvprev, fxprevvprev, fxdprev, theta_prev)
    return max(beta, zero(T)), valid
end

# β from the buffers of the run, with `state.work = JF(xₖ)·v(xₖ)`; each rule reads what it needs.
_conjugate_beta(rule::Union{_DYRule,_mDYRule}, state) =
    _conjugate_beta(rule, maximum(state.work), state.fdprev, state.theta_dir_prev)
_conjugate_beta(rule::_CDRule, state) = _conjugate_beta(rule, maximum(state.work), state.theta_dir_prev)

# The products with the previous Jacobian go through `state.work_prev`, so `state.work` is kept.
function _conjugate_beta(rule::_PRPRule, state)
    mul!(state.work_prev, state.JF_prev, state.v)
    fxprevv = maximum(state.work_prev)
    mul!(state.work_prev, state.JF_prev, state.v_prev)
    return _conjugate_beta(rule, maximum(state.work), fxprevv, maximum(state.work_prev))
end

function _conjugate_beta(rule::_HSRule, state)
    mul!(state.work_prev, state.JF_prev, state.v)
    return _conjugate_beta(rule, maximum(state.work), maximum(state.work_prev), state.fdprev,
                           state.theta_dir_prev)
end

function _conjugate_beta(rule::_FRRule, state)
    mul!(state.work_prev, state.JF_prev, state.v_prev)
    return _conjugate_beta(rule, maximum(state.work), maximum(state.work_prev))
end

_conjugate_beta(rule::_HZRule, state) =
    _conjugate_beta(rule, _hager_zhang_products!(state)..., norm(state.d_prev), norm(state.v_prev))
_conjugate_beta(rule::_HZplusRule, state) = _conjugate_beta(rule, _hager_zhang_products!(state)...)

# The six values of f that enter β^HZ, in the order of the arguments of `_hager_zhang_beta`.
function _hager_zhang_products!(state)
    mul!(state.work_prev, state.JF_prev, state.v)
    fxprevv = maximum(state.work_prev)
    mul!(state.work_prev, state.JF, state.v_prev)
    fxvprev = maximum(state.work_prev)
    mul!(state.work_prev, state.JF_prev, state.v_prev)
    return maximum(state.work), fxprevv, fxvprev, maximum(state.work_prev), state.fdprev, state.theta_dir_prev
end

"""
    _direction_test(rule, state) -> Symbol

Test of a conjugate direction, with `state.slopes = JF(xₖ)·dₖ` and `state.work = JF(xₖ)·v(xₖ)`.
The Dai–Yuan, conjugate descent and modified Dai–Yuan rules have no test: `:accept`.

The other rules accept the direction when `f(xₖ, dₖ) ≤ ρc·f(xₖ, v(xₖ))`, with `ρ = rule.factor`.
The upper tolerance uses `c` without the factor. When the test fails, the result is `:correct` if
the rule is `_HZRule` and `βₖ < 0`. Otherwise the upper tolerance of the next search from `xₖ₋₁` is

    ε = min(-0.75(1 - c)·f(xₖ, v(xₖ))/βₖ, f(xₖ, dₖ₋₁)/2),

written to `state.upper_tol`, and the result is `:redo`; with `ε < eps(T)/2` (or not a number)
the result is `:restart`, as it is with slopes that are not finite.
"""
_direction_test(::Union{_DYRule,_CDRule,_mDYRule}, state) = :accept

function _direction_test(rule::_TestedRule{T}, state) where {T}
    all(isfinite, state.slopes) || return :restart
    fxv = maximum(state.work)
    maximum(state.slopes) <= rule.factor * rule.c * fxv && return :accept
    rule isa _HZRule && state.beta < zero(T) && return :correct
    upper_tol = min(-T(0.75) * (one(T) - rule.c) * fxv / state.beta, state.fdprev / 2)
    upper_tol >= eps(T) / 2 || return :restart
    state.upper_tol = upper_tol
    return :redo
end

"""
    _correct_direction!(state, rule) -> Symbol

Replace a negative βₖ whose direction failed the sufficient descent test by
`βₖ = (1 - c)·f(xₖ, v(xₖ))/f(xₖ, -dₖ₋₁)`, with `c = rule.c`, and recompute `dₖ` and its slopes.
In exact arithmetic `f(xₖ, dₖ) ≤ c·f(xₖ, v(xₖ))`, and the result is `:accept`. It is `:restart`
when rounding makes `f(xₖ, -dₖ₋₁)` not positive, βₖ not finite, or `dₖ` not a descent direction.
"""
function _correct_direction!(state, rule::_TestedRule{T}) where {T}
    mul!(state.work_prev, state.JF, state.d_prev)
    fxneg = -minimum(state.work_prev)
    fxneg > zero(T) || return :restart
    state.beta = (one(T) - rule.c) * maximum(state.work) / fxneg
    isfinite(state.beta) || return :restart
    state.d .= state.v .+ state.beta .* state.d_prev
    mul!(state.slopes, state.JF, state.d)
    return _is_descent(state.slopes) ? :accept : :restart
end

"""
    _prepare_direction!(state, rule) -> Symbol

Called at a new point `xₖ` that does not end the run and was not reached with a line-search
warning. The rules without the sufficient descent test do nothing and return `:accept`: their
direction is computed at the start of the next iteration.

The other rules compute βₖ, `dₖ = v(xₖ) + βₖdₖ₋₁` and its slopes, and apply
[`_direction_test`](@ref), with [`_correct_direction!`](@ref) after `:correct`. `:accept` sets
`state.prepared`: the direction is ready for the next iteration. `:restart` (also with an invalid
β) sets `state.restart`. `:redo` asks for a new search from `xₖ₋₁` along `dₖ₋₁` with the upper
tolerance `state.upper_tol`.
"""
_prepare_direction!(state, ::Union{_DYRule,_CDRule,_mDYRule}) = :accept

function _prepare_direction!(state, rule::_TestedRule)
    mul!(state.work, state.JF, state.v)
    state.beta, valid = _conjugate_beta(rule, state)
    verdict = :restart
    if valid
        state.d .= state.v .+ state.beta .* state.d_prev
        mul!(state.slopes, state.JF, state.d)
        verdict = _direction_test(rule, state)
        verdict === :correct && (verdict = _correct_direction!(state, rule))
    end
    state.prepared = verdict === :accept
    state.restart = verdict === :restart
    return verdict
end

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
    work_prev::Vector{T}   # products with JF_prev
    alpha_prev::T          # accepted step of the previous iteration
    theta_dir_prev::T      # f(x_prev, d_prev) = maximum(slopes_prev)
    fdprev::T              # f(x, d_prev) = maximum of the directional derivatives at the accepted step
    beta::T
    upper_tol::T           # upper tolerance of the search repeated after a failed sufficient descent test
    restart::Bool          # the next direction is v(x)
    prepared::Bool         # d and slopes already hold the next direction, which passed the test
end

function ConjugateGradientState(x::Vector{T}, Fx::Vector{T}) where {T<:AbstractFloat}
    n, m = length(x), length(Fx)
    vec_n() = zeros(T, n)
    vec_m() = zeros(T, m)
    return ConjugateGradientState{T}(x, Fx, zeros(T, m, n), vec_n(), vec_n(), vec_m(),
                                     vec_n(), vec_m(), zeros(T, m, n), vec_n(), vec_n(), vec_m(), vec_m(), vec_m(),
                                     T(NaN), T(NaN), T(NaN), zero(T), T(NaN), true, false)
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

# Undo `_accept_step!` after a failed sufficient descent test: the buffers of the previous point
# become the current ones again; the others are rewritten by the next accepted step.
function _revert_step!(state::ConjugateGradientState)
    state.x, state.x_prev = state.x_prev, state.x
    state.Fx, state.Fx_prev = state.Fx_prev, state.Fx
    state.JF, state.JF_prev = state.JF_prev, state.JF
    state.v, state.v_prev = state.v_prev, state.v
    state.d, state.d_prev = state.d_prev, state.d
    state.slopes, state.slopes_prev = state.slopes_prev, state.slopes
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

# The line search of the iteration. `upper_tol` is the upper tolerance of a search repeated after
# a failed sufficient descent test; the first search of an iteration has one only when it asks for
# the strong Wolfe conditions (`_strong_first_search`).
_cg_linesearch!(state::ConjugateGradientState, ls, alpha0; upper_tol=nothing) =
    MultiObjectiveLineSearches.perform_linesearch!(ls, state.x, state.d, state.Fx;
                                                   slopes=state.slopes, alpha0, upper_tol)

"""
    ConjugateGradient(evalf, evalJf, x0, options=ConjugateGradient_options(); callback=noop_callback,
                      linesearch=nothing)

Minimize `F(x) = (f₁(x), …, fₘ(x))` over `ℝⁿ` by the nonlinear conjugate gradient method for
vector optimization of Lucambio Pérez and Prudente (SIAM J. Optim., 2018), with the parameter
β of Dai–Yuan (the default; see `beta` in [`ConjugateGradient_options`](@ref)) and the strong
Wolfe line search.

With `f(x, u) = maxᵢ ∇fᵢ(x)ᵀu` and `v(x) = -JF(x)ᵀγ` the steepest descent direction (`γ`
minimizes `½‖JF(x)ᵀγ‖²` over the unit simplex; from the faces of the simplex for up to six
objectives, compared with Wolfe's minimum-norm-point algorithm when they fail a check on the
gradients, and from that algorithm beyond six),
the direction is `d₀ = v(x₀)` and `dₖ = v(xₖ) + βₖdₖ₋₁`, with

    βₖ = η·(-f(xₖ, v(xₖ))) / (f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁)),

and `xₖ₊₁ = xₖ + αₖdₖ`, where `αₖ` satisfies the strong Wolfe conditions. The first trial step
is `1/‖d₀‖` in the first iteration (`max(1/‖d₀‖, 1)` with `first_step = :at_least_one`), limited
to the interval `[minstep, maxstep]` of the line search, and
`αₖ₋₁·f(xₖ₋₁, dₖ₋₁)/f(xₖ, dₖ)` afterwards, truncated to
`[initial_step_min, min(initial_step_max, maxstep)]` (the upper bound prevails).

With `beta = :CD` (conjugate descent) the parameter is `βₖ = η·f(xₖ, v(xₖ))/f(xₖ₋₁, dₖ₋₁)`, and
with `beta = :mDY` (modified Dai–Yuan) it is
`βₖ = -f(xₖ, v(xₖ))/(f(xₖ, dₖ₋₁) - τ·f(xₖ₋₁, dₖ₋₁))`, both from the same article.

With `beta = :PRPplus` (Polak–Ribière–Polyak) and `beta = :HSplus` (Hestenes–Stiefel) the
parameter is `βₖ = max(βₖ^PRP, 0)` and `βₖ = max(βₖ^HS, 0)`, also from that article, where

    βₖ^PRP = (-f(xₖ, v(xₖ)) + f(xₖ₋₁, v(xₖ))) / (-f(xₖ₋₁, v(xₖ₋₁))),
    βₖ^HS  = (-f(xₖ, v(xₖ)) + f(xₖ₋₁, v(xₖ))) / (f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁)).

With `beta = :FR` (Fletcher–Reeves) the parameter is `βₖ = δ·f(xₖ, v(xₖ))/f(xₖ₋₁, v(xₖ₋₁))`, also
from that article, with `δ = beta_factor`.

With `beta = :HZ` and `beta = :HZplus` (Hager–Zhang) the parameter is the one of Gonçalves and
Prudente (Comput. Optim. Appl., 2020),

    βₖ^HZ = (τ₁ - μ·f(xₖ, dₖ₋₁)·(τ₁ + τ₃)/Δ)/Δ,

with `τ₁ = -f(xₖ, v(xₖ)) + f(xₖ₋₁, v(xₖ))`, `τ₃ = f(xₖ, v(xₖ₋₁)) - f(xₖ₋₁, v(xₖ₋₁))`,
`Δ = f(xₖ, dₖ₋₁) - f(xₖ₋₁, dₖ₋₁)` and `μ = hz_mu`. `:HZ` uses
`βₖ = max(βₖ^HZ, -1/(‖dₖ₋₁‖·min(η̄, ‖v(xₖ₋₁)‖)))`, with `η̄ = hz_eta`, and `:HZplus` uses
`βₖ = max(βₖ^HZ, 0)`.

These five rules use the Wolfe conditions with an upper tolerance and the scheme of Algorithm 1
of Gonçalves and Prudente (2020). The step to `xₖ` first satisfies the
standard Wolfe conditions with `:HZ` and `:HZplus`, and the strong ones with `:PRPplus`, `:HSplus`
and `:FR` (see `search_condition` below). The direction `dₖ` is accepted when it passes the
sufficient descent test `f(xₖ, dₖ) ≤ c·f(xₖ, v(xₖ))`, with `c = sufficient_descent` (`sufficient_descent_factor`
relaxes the test to `ρc` in place of `c`). With `:HZ`, a negative `βₖ` whose direction fails the
test is replaced by `βₖ = (1 - c)·f(xₖ, v(xₖ))/f(xₖ, -dₖ₋₁)` at the same point, and the new direction,
which satisfies the test in exact arithmetic, is accepted. Otherwise the line search
from `xₖ₋₁` along `dₖ₋₁` is repeated with the condition `f(xₖ, dₖ₋₁) ≤ ε`, where

    ε = min(-0.75(1 - c)·f(xₖ, v(xₖ))/βₖ, f(xₖ, dₖ₋₁)/2)

is computed at the rejected point, and its first trial step is the rejected step. This gives a
new `xₖ`, and the test is applied again. When `ε < eps(T)/2`, with `T` the element type of `x0`,
the search is not repeated: the point is kept and `dₖ = v(xₖ)`. A point that ends the run by
the stopping test is not tested. `result.n_repeated_searches` counts the repeated searches,
which do not count as iterations.

With `beta = :PRPplus`, `:HSplus` and `:FR`, the default is the line search of the experiments of
Lucambio Pérez and Prudente (2018): the step to `xₖ` first satisfies the strong Wolfe conditions,
`|f(xₖ, dₖ₋₁)| ≤ σ·|f(xₖ₋₁, dₖ₋₁)|` with `σ` the `c_2` of the line search, and the default of `c` is
`0.1`. Since `ε ≤ f(xₖ, dₖ₋₁)/2`, the steps of the repeated searches also satisfy the strong Wolfe
conditions. With the option `search_condition = :standard` the first step satisfies the standard
Wolfe conditions and the default of `c` is `0.4`, as with `:HZ` and `:HZplus`. The rest of the scheme
is the same.

The direction restarts (`dₖ = v(xₖ)`) after a line-search warning and when β is not finite or
has a denominator that is not positive. With `:DY`, `:CD` and `:mDY` it also restarts when β is
negative or the conjugate direction is not a descent direction (`f(xₖ, dₖ) ≥ 0` or nonfinite
slopes). With the other rules it also restarts when `f(xₖ, v(xₖ)) ≥ 0` (with
`:FR`, also when `f(xₖ₋₁, v(xₖ₋₁)) ≥ 0`), when the slopes of the conjugate direction are not
finite, when `ε` is below the threshold above, and when rounding prevents the replacement of a
negative `βₖ` or makes its direction not a descent direction.
`result.n_restarts` counts these iterations.

When `v(xₖ)` itself is not a descent direction in this sense, which happens in floating point when some gradient is
many orders of magnitude larger than `‖v(xₖ)‖`, the direction is the steepest descent direction
of the objectives scaled by `1/max(1, ‖∇fᵢ(xₖ)‖∞)`, a descent direction for every objective;
it counts as a restart after the first iteration, and `result.n_scaled_directions` counts every
iteration in which it is formed, including the one whose line search fails. The run stops with `:numerical_failure` only
if that direction is not a descent direction either. `abs_theta` and the stopping test always use `v(x)`.

# Arguments
- `evalf::Function`: Evaluate the objectives, `evalf(x)` returns a vector of length `m`.
- `evalJf::Function`: Evaluate the Jacobian, `evalJf(x)` returns an `m × n` matrix whose
  row `i` is `∇fᵢ(x)ᵀ`.
- `x0::AbstractVector`: Initial point; its element type is the precision of the run.
- `options::ConjugateGradientOptions`: Options of the solver (see [`ConjugateGradient_options`](@ref)).

# Keywords
- `callback::Function`: Called after a nonconverged outer iteration as
  `callback(iter, result)`. Return exactly `true` to stop.
- `linesearch = nothing`: `Wolfe` line search of MultiObjectiveLineSearches, configured once in
  the element type of `x0`; `nothing` means [`CONJUGATE_GRADIENT_LINESEARCH`](@ref) with `:DY`,
  `:CD` and `:mDY`, and [`CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH`](@ref) with the other rules.
  The first three rules require `condition = :strong` and the others
  `condition = :tolerance`. With `:PRPplus`, `:HSplus` and `:FR` the solver gives the upper
  tolerance `-c_2·f(xₖ, dₖ)` to the first search, unless `search_condition = :standard`.
  Its `minstep` must not exceed
  `initial_step_min`. Its `c_2` sets the default `beta_factor` of `:DY` and `:CD`. Each trial
  evaluates `F` and `JF` together, and the accepted step reuses the values and the Jacobian of its
  last trial. A warning (`status === :warning`) accepts the
  step, with a `@warn` when `verbose > 0`, and restarts the next direction, except when the
  trial point equals `x` (including `alpha == 0`): the run then stops with
  `:line_search_failure`, with the message of a trial point indistinguishable from `x`.
  `BackTracking`, `Wolfe(condition = :standard)` and a condition that the rule does not take
  raise `ArgumentError`.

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
  `n_restarts` and `n_repeated_searches`.
"""
function ConjugateGradient(evalf::Function, evalJf::Function, x0::AbstractVector{T},
                           options::ConjugateGradientOptions=ConjugateGradient_options();
                           callback=noop_callback, linesearch=nothing) where {T<:AbstractFloat}
    start_time = time()
    params = _convert_conjugate_gradient_options(T, options)
    linesearch = _conjugate_gradient_linesearch(linesearch, params)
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
    minstep, maxstep = T(linesearch.minstep), T(linesearch.maxstep)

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
        # A direction prepared by the sufficient descent test of the previous iteration is used as it is.
        kind = state.prepared ? :conjugate : _conjugate_direction!(state, rule, first_iteration)
        state.prepared = false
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
        theta_dir = maximum(state.slopes)

        alpha0 = if first_iteration
            clamp(options.first_step === :at_least_one ? max(inv(norm(state.d)), one(T)) : inv(norm(state.d)),
                  minstep, maxstep)
        else
            min(max(state.alpha_prev * state.theta_dir_prev / theta_dir, options.initial_step_min),
                options.initial_step_max, maxstep)
        end

        # With this upper tolerance the first search asks for the strong Wolfe conditions. That of a
        # repeated search is at most half of f(x, d) at the rejected step, hence smaller.
        upper_tol = _strong_first_search(options) ? -T(linesearch.c_2) * theta_dir : nothing
        ls_result = _cg_linesearch!(state, ls, alpha0; upper_tol)
        local warning, norm_progress
        # The step is accepted at once by the rules without the sufficient descent test. With the
        # test, the direction of the next iteration is computed at the new point; while it fails
        # the test, the search is repeated from the same point with an upper tolerance.
        while true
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
            (warning || abs_theta < options.opt_tol || iszero(state.v)) && break
            _prepare_direction!(state, rule) === :redo || break
            _revert_step!(state)
            result.n_repeated_searches += 1
            ls_result = _cg_linesearch!(state, ls, state.alpha_prev; upper_tol=state.upper_tol)
        end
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
