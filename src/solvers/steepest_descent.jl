"""
    SteepestDescentOptions

Public configuration object for the multiobjective steepest descent solver.

`SteepestDescentOptions` does not choose the solver's floating-point type. Numeric
solver options are converted once at the solver boundary to match the element
type of `x0`. The execution-time limit is measured in seconds and converted
separately to `Float64`.
"""
Base.@kwdef struct SteepestDescentOptions
    verbose::Int = 1
    max_iter::Int = 1000
    opt_tol::Real = 1e-4
    max_time::Real = 3600.0
    print_interval::Int = 1
    store_level::Symbol = :none
    stationarity_norm::Symbol = :euclidean
    initial_step::Symbol = :unit
    bb_min::Real = 1e-10
    bb_max::Real = 1e10
    memory::Int = 0

    function SteepestDescentOptions(verbose, max_iter, opt_tol, max_time, print_interval, store_level,
                                    stationarity_norm, initial_step, bb_min, bb_max, memory)
        options = new(Int(verbose), Int(max_iter), opt_tol, max_time, Int(print_interval), store_level,
                      stationarity_norm, initial_step, bb_min, bb_max, Int(memory))
        return _validate_steepest_descent_options(options)
    end
end

"""
    struct SteepestDescentParams{T<:AbstractFloat}

Parameters of the steepest descent solver in the element type `T` of `x0`; see
[`SteepestDescent_options`](@ref) for the meaning of each field.
"""
struct SteepestDescentParams{T<:AbstractFloat}
    verbose::Int
    max_iter::Int
    opt_tol::T
    max_time::Float64
    print_interval::Int
    store_level::Symbol
    stationarity_norm::Symbol
    initial_step::Symbol
    bb_min::T
    bb_max::T
    memory::Int
end

const STATIONARITY_NORMS = (:euclidean, :max)
const STEEPEST_DESCENT_INITIAL_STEPS = (:unit, :bb)

"""
    SteepestDescent_options(; kw...)

Create a public `SteepestDescentOptions` configuration object.

# Keywords
- `verbose::Integer = 1`: Verbose level (0: none, 1: normal, 2: detailed).
- `max_iter::Integer = 1000`: Maximum number of iterations.
- `opt_tol::Real = 1e-4`: Stop when `abs_theta < opt_tol`, strictly; `abs_theta` depends on
  `stationarity_norm`.
- `max_time::Real = 3600.0`: Maximum time in seconds.
- `print_interval::Integer = 1`: Print interval.
- `store_level::Symbol = :none`: Traces kept in the result. `:none` keeps none; `:low` keeps
  `Fval_trace`, `abs_theta_trace` and `norm_progress_trace`; `:medium` adds `x_trace`;
  `:high` is currently the same as `:medium`.
- `stationarity_norm::Symbol = :euclidean`: Measure of stationarity stored in `abs_theta`
  and used by the stopping test. `:euclidean` gives `|θ(x)| = ½‖d(x)‖²`, the optimal
  value of the subproblem of the direction in absolute value; `:max` gives
  `min ‖Σᵢ γᵢ∇fᵢ(x)‖_∞` over the unit simplex, computed by a linear program (HiGHS, limited
  to the time left of `max_time`). Both vanish
  exactly at Pareto critical points; the direction is the same.
- `initial_step::Symbol = :unit`: First trial step of each line search. `:unit` is 1;
  `:bb` is the Barzilai–Borwein step `⟨s, s⟩/⟨s, y⟩`, with `s = xₖ - xₖ₋₁` and
  `y = (JF(xₖ) - JF(xₖ₋₁))ᵀγₖ`, where `γₖ` are the weights of the current direction,
  truncated to `[bb_min, bb_max]`; it is 1 in the first iteration and when `⟨s, y⟩ ≤ 0`.
- `bb_min::Real = 1e-10`, `bb_max::Real = 1e10`: Truncation of the Barzilai–Borwein step;
  they must lie within `[minstep, maxstep]` of the line search.
- `memory::Integer = 0`: Nonmonotone memory `M`. The line search compares each objective
  with its largest value over the last `min(k, M) + 1` iterates; `M = 0` is the monotone
  Armijo condition.

# Returns
- `SteepestDescentOptions`: A public configuration object for the steepest descent solver.
"""
function SteepestDescent_options(; verbose=1, max_iter=1000, opt_tol=1e-4, max_time=3600.0, print_interval=1,
                                 store_level=:none, stationarity_norm=:euclidean, initial_step=:unit,
                                 bb_min=1e-10, bb_max=1e10, memory=0)
    return SteepestDescentOptions(verbose, max_iter, opt_tol, max_time, print_interval, store_level,
                                  stationarity_norm, initial_step, bb_min, bb_max, memory)
end

function _validate_steepest_descent_options(options::SteepestDescentOptions)
    options.max_iter >= 0 || throw(ArgumentError("`max_iter` must be nonnegative."))
    !isnan(options.max_time) && options.max_time >= 0.0 || throw(ArgumentError("`max_time` must be nonnegative or Inf."))
    options.print_interval > 0 || throw(ArgumentError("`print_interval` must be positive."))
    options.store_level in STORE_LEVELS ||
        throw(ArgumentError("The store level is not supported: $(options.store_level)"))
    options.stationarity_norm in STATIONARITY_NORMS ||
        throw(ArgumentError("`stationarity_norm` must be one of $(STATIONARITY_NORMS)."))
    options.initial_step in STEEPEST_DESCENT_INITIAL_STEPS ||
        throw(ArgumentError("`initial_step` must be one of $(STEEPEST_DESCENT_INITIAL_STEPS)."))
    options.memory >= 0 || throw(ArgumentError("`memory` must be nonnegative."))
    return options
end

function _convert_steepest_descent_options(::Type{T}, options::SteepestDescentOptions) where {T<:AbstractFloat}
    opt_tol, bb_min, bb_max = T(options.opt_tol), T(options.bb_min), T(options.bb_max)
    isfinite(opt_tol) && opt_tol >= zero(T) || throw(ArgumentError("`opt_tol` must be finite and nonnegative."))
    isfinite(bb_max) && zero(T) < bb_min <= one(T) <= bb_max ||
        throw(ArgumentError("`bb_min` and `bb_max` must satisfy 0 < bb_min ≤ 1 ≤ bb_max < Inf."))
    return SteepestDescentParams{T}(options.verbose, options.max_iter, opt_tol, Float64(options.max_time),
                                    options.print_interval, options.store_level, options.stationarity_norm,
                                    options.initial_step, bb_min, bb_max, options.memory)
end

"""
    STEEPEST_DESCENT_LINESEARCH

Default line search of [`SteepestDescent`](@ref): Armijo condition with `c_1 = 1e-4`, halving
of the step (`tau_1 = tau_2 = 0.5`), steps in `[1e-20, 1e10]`.
"""
const STEEPEST_DESCENT_LINESEARCH = BackTracking(c_1=1e-4, tau_1=0.5, tau_2=0.5, minstep=1e-20, maxstep=1e10)

"""
    SteepestDescent(evalf, evalJf, x0, options=SteepestDescent_options(); callback=noop_callback,
                    linesearch=STEEPEST_DESCENT_LINESEARCH)

Minimize `F(x) = (f₁(x), …, fₘ(x))` over `ℝⁿ` by the multiobjective steepest descent method
of Fliege and Svaiter, with an optional Barzilai–Borwein initial step and the max-type
nonmonotone line search of Mita, Fukuda and Yamashita.

At `xₖ`, the direction is `d = -JF(xₖ)ᵀγ`, where `γ` minimizes `½‖JF(xₖ)ᵀγ‖²` over the
unit simplex (the dual of the subproblem of Fliege and Svaiter; from the faces of the simplex
for up to six objectives, compared with Wolfe's minimum-norm-point algorithm when they fail a
check on the gradients, and from that algorithm beyond six). A step `α` is accepted when, for every objective,
`fᵢ(xₖ + αd) ≤ Rᵢ + c₁α∇fᵢ(xₖ)ᵀd`, where `R` is the componentwise maximum of `F` over the
last `min(k, memory) + 1` iterates.

# Arguments
- `evalf::Function`: Evaluate the objectives, `evalf(x)` returns a vector of length `m`.
- `evalJf::Function`: Evaluate the Jacobian, `evalJf(x)` returns an `m × n` matrix whose
  row `i` is `∇fᵢ(x)ᵀ`.
- `x0::AbstractVector`: Initial point; its element type is the precision of the run.
- `options::SteepestDescentOptions`: Options of the solver (see [`SteepestDescent_options`](@ref)).

# Keywords
- `callback::Function`: Called after a nonconverged outer iteration as
  `callback(iter, result)`. Return exactly `true` to stop.
- `linesearch = STEEPEST_DESCENT_LINESEARCH`: `BackTracking` or `Wolfe` line search of
  MultiObjectiveLineSearches, configured once in the element type of `x0`. Its
  `[minstep, maxstep]` must contain `[bb_min, bb_max]` when `initial_step = :bb`, and 1.
  `Wolfe` requires `memory = 0`; it receives the slopes `JF(x)·d` and the initial step
  (1 or BB), evaluates `F` and `JF` together at each trial, and the accepted step reuses the
  values and the Jacobian of its last trial. A `Wolfe` warning (`status === :warning`) accepts
  the step, with a `@warn` when `verbose > 0`, except when the trial point equals `x`
  (including `alpha == 0`): the run then stops with `:line_search_failure`, as with a
  `BackTracking` trial point indistinguishable from `x`.

# Stopping and result
The run stops with `status = :optimality_tolerance` when `abs_theta < opt_tol` (see
`stationarity_norm`) or when the direction is zero. Other statuses: `:max_iter`,
`:max_time`, `:callback`, `:evaluation_failure` (an evaluation failed during the line
search), `:subproblem_failure` (the subproblem solver failed), `:line_search_failure` (the
search failed, or a `Wolfe` warning returned `x` itself) and `:numerical_failure` (nonfinite
values or a direction that is not of descent for every objective). When `v(x)` fails the
descent test, which happens in floating point when some gradient is many orders of magnitude
larger than `‖v(x)‖`, the iteration uses the steepest descent direction of the objectives
scaled by `1/max(1, ‖∇fᵢ(x)‖∞)`, a descent direction for every objective, and stops with
`:numerical_failure` only if that one fails too; `result.n_scaled_directions` counts these
iterations. `result.abs_theta` is the stationarity
measure at `result.x`; `n_f_evals` counts every evaluation of `F`, including the line-search
trials; `n_Jf_evals` counts the Jacobians: with `BackTracking`, one per iteration plus the
initial one; with `Wolfe`, one per trial plus the initial one.

# Returns
- `result::OptimResult`: Solution `x`, objective values `Fval` and statistics.
"""
function SteepestDescent(evalf::Function, evalJf::Function, x0::AbstractVector{T},
                         options::SteepestDescentOptions=SteepestDescent_options();
                         callback=noop_callback, linesearch=STEEPEST_DESCENT_LINESEARCH) where {T<:AbstractFloat}
    start_time = time()
    params = _convert_steepest_descent_options(T, options)
    check_steepest_descent_linesearch(linesearch, params)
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

    _SteepestDescent_optimize!(result, f!, Jf!, T.(F0), params, callback; linesearch, total_start_time=start_time)
    return result
end

"""
    _SteepestDescent_optimize!(result, f!, Jf!, F0, options, callback; linesearch)

Internal function that implements the steepest descent method. `F0 = F(x0)`, already counted.
"""
function _SteepestDescent_optimize!(result::OptimResult, f!::Function, Jf!::Function, F0::AbstractVector{T},
                                    options::SteepestDescentParams{T}, callback::Function;
                                    linesearch, total_start_time=time()) where {T<:AbstractFloat}
    result.status = :running
    result.message = "Optimization in progress"

    x = copy(result.x)
    n, m = length(x), length(F0)
    Fx = copy(F0)
    JF = zeros(T, m, n)
    d = zeros(T, n)
    slopes = zeros(T, m)
    workspace = SteepestDescentWorkspace{T}(m, n)

    # Line-search evaluation: fill Fy and return nothing, or return the failure message
    function F!(Fy, y)
        try
            f!(Fy, y)
            return nothing
        catch e
            return "Error evaluating F: " * string(e)
        end
    end
    # Wolfe evaluation: Fy = F(y) and Dy = JF(y)·d. The Jacobian of the last y is kept, so the
    # accepted step reuses it without a new evaluation.
    evaluator = WolfeEvaluator(f!, Jf!, T, n, m)
    ls = configure_steepest_descent_linesearch(linesearch, F!, evaluator, T, n, m)

    if options.verbose > 0
        print_optimizer_header("SteepestDescent", options, n, m)
    end

    Jf!(JF, x)
    if !all(isfinite, Fx) || !all(isfinite, JF)
        return _finalize_optimization!(result, options, total_start_time, :numerical_failure,
                                       "Nonfinite initial objective or Jacobian")
    end

    # Direction and stationarity measure at x
    function measure!()
        local γ, success, message, value
        start_subproblem_time = time()
        γ, success, message = steepest_descent_direction!(d, JF, workspace)
        value = dot(d, d) / 2
        if success && options.stationarity_norm === :max
            value, success, message = max_norm_measure(JF; max_time=_subproblem_time_limit(options.max_time, total_start_time))
        end
        result.subproblem_time += time() - start_subproblem_time
        return γ, value, success, message
    end

    γ, abs_theta, success, message = measure!()
    success || return _finalize_optimization!(result, options, total_start_time, :subproblem_failure,
                                              "The subproblem of SteepestDescent failed: " * message)
    update!(result, x=x, Fval=Fx, abs_theta=abs_theta, norm_progress=T(NaN), store_level=options.store_level)
    result.F_init .= Fx
    options.verbose > 0 && print_table(result)
    if result.abs_theta < options.opt_tol
        return _finalize_optimization!(result, options, total_start_time, :optimality_tolerance,
                                       "Solution found at initial point with |θ| < $(options.opt_tol)")
    end

    # Values of F at the last min(k, memory) + 1 iterates (nonmonotone reference)
    history = [copy(Fx)]
    reference = zeros(T, m)
    x_prev, JF_prev = similar(x), similar(JF)

    for iter in 1:options.max_iter
        if time() - total_start_time >= options.max_time
            return _finalize_optimization!(result, options, total_start_time, :max_time,
                                           "Maximum time reached $(options.max_time)")
        end
        if iszero(d)
            return _finalize_optimization!(result, options, total_start_time, :optimality_tolerance,
                                           "The direction is zero: x is Pareto critical")
        end

        mul!(slopes, JF, d)
        # v(x) may fail the test only by rounding when the gradients are badly scaled; then try
        # the direction of the scaled objectives (_scaled_descent_direction!).
        if !all(s -> isfinite(s) && s < zero(T), slopes)
            _scaled_descent_direction!(d, slopes, JF) ||
                return _finalize_optimization!(result, options, total_start_time, :numerical_failure,
                                               "The direction is not a descent direction for every objective")
            result.n_scaled_directions += 1
        end

        alpha0 = one(T)
        if options.initial_step === :bb && iter > 1
            s = x .- x_prev
            y = (JF .- JF_prev)' * γ
            sy = dot(s, y)
            alpha0 = sy > zero(T) ? clamp(dot(s, s) / sy, options.bb_min, options.bb_max) : one(T)
        end
        if options.memory > 0
            reference .= history[1]
            for F in history
                reference .= max.(reference, F)
            end
        end

        ls_result = if linesearch isa Wolfe
            MultiObjectiveLineSearches.perform_linesearch!(ls, x, d, Fx; slopes, alpha0)
        else
            MultiObjectiveLineSearches.perform_linesearch!(ls, x, d, Fx; slopes, factor=slopes,
                reference=options.memory > 0 ? reference : nothing, alpha0)
        end
        if ls_result.status === :warning
            # Wolfe warning: the step is evaluated and the buffers are complete at alpha. Accept it,
            # unless the trial point is x (including alpha = 0): then stop as BackTracking does at
            # such a point.
            if ls_result.x_trial == x
                return _finalize_optimization!(result, options, total_start_time, :line_search_failure,
                                               "Line search failed: The trial point is indistinguishable from x ($(ls_result.reason))")
            end
            options.verbose > 0 && @warn "Line search warning; step accepted" reason=ls_result.reason alpha=ls_result.alpha iter
        elseif !ls_result.success
            status = ls_result.reason === :evaluation_failure ? :evaluation_failure : :line_search_failure
            message = ls_result.reason === :evaluation_failure ? ls_result.message :
                      "Line search failed: " * ls_result.message
            return _finalize_optimization!(result, options, total_start_time, status, message)
        end

        # Accept the trial point; the result arrays belong to the search
        x_prev .= x
        JF_prev .= JF
        x .= ls_result.x_trial
        Fx .= ls_result.F_trial
        push!(history, copy(Fx))
        length(history) > options.memory + 1 && popfirst!(history)
        norm_progress = T(norm(x - result.x, Inf) / max(1, norm(result.x, Inf)))

        linesearch isa Wolfe && cached_jacobian!(JF, evaluator, x) || Jf!(JF, x)
        if !all(isfinite, JF)
            return _finalize_optimization!(result, options, total_start_time, :numerical_failure,
                                           "Nonfinite Jacobian after the accepted step")
        end

        γ, abs_theta, success, message = measure!()
        success || return _finalize_optimization!(result, options, total_start_time, :subproblem_failure,
                                                  "The subproblem of SteepestDescent failed: " * message)
        update!(result, x=x, Fval=Fx, abs_theta=abs_theta, norm_progress=norm_progress, iter=iter,
                store_level=options.store_level)

        if options.verbose > 0 && result.iter % options.print_interval == 0
            print_table(result)
        end

        if result.abs_theta < options.opt_tol
            return _finalize_optimization!(result, options, total_start_time, :optimality_tolerance,
                                           "The solution was found using |θ| < $(options.opt_tol)")
        end

        if callback(iter, result) === true
            return _finalize_optimization!(result, options, total_start_time, :callback, "Interrupted by callback")
        end
    end

    return _finalize_optimization!(result, options, total_start_time, :max_iter,
                                   "Maximum number of iterations reached $(options.max_iter)")
end
