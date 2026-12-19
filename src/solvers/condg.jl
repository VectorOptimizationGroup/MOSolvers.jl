"""
    CondGOptions

Public configuration object for the Conditional Gradient (CondG) solver.

`CondGOptions` does not choose the solver's floating-point type. Numeric solver
options are converted once at the solver boundary to match the element type of
`x0`. The execution-time limit is measured in seconds and converted separately
to `Float64`.
"""
Base.@kwdef struct CondGOptions
    verbose::Int = 1
    max_iter::Int = 1000
    opt_tol::Real = 1e-4
    max_time::Real = 3600.0
    print_interval::Int = 1
    store_level::Symbol = :none
    subproblem_tol::Union{Nothing,Real} = nothing

    function CondGOptions(
        verbose,
        max_iter,
        opt_tol,
        max_time,
        print_interval,
        store_level,
        subproblem_tol,
    )
        options = new(
            Int(verbose),
            Int(max_iter),
            opt_tol,
            max_time,
            Int(print_interval),
            store_level,
            subproblem_tol,
        )
        return _validate_condg_options(options)
    end
end

"""
    struct CondGParams{T<:AbstractFloat}

Parameters for the Conditional Gradient (CondG) solver.

# Fields
- `verbose::Int`: Verbose level (0: none, 1: normal, 2: detailed).
- `max_iter::Int`: Maximum number of iterations.
- `opt_tol::T`: Stop when `|θ| < opt_tol`.
- `max_time::Float64`: Maximum execution time in seconds.
- `print_interval::Int`: Interval for printing progress (in iterations).
- `store_level::Symbol`: Traces kept in the result (`:none`, `:low`, `:medium` or `:high`).
- `subproblem_tol::T`: Tolerance of the subproblem solver.
"""
struct CondGParams{T<:AbstractFloat}
    verbose::Int # Verbose level
    max_iter::Int # Maximum number of iterations
    opt_tol::T # Optimality tolerance
    max_time::Float64 # Maximum time in seconds
    print_interval::Int # Print interval
    store_level::Symbol # Trace level
    subproblem_tol::T # Tolerance of the subproblem solver
end


"""
    CondG_options(; kw...)

Create a public `CondGOptions` configuration object.

Numeric tolerances are converted to the element type of `x0` at the `CondG`
solver boundary. `max_time` is measured in seconds and stored internally as a
`Float64`.

# Keywords
- `verbose::Integer = 1`: Verbose level (0: none, 1: normal, 2: detailed).
- `max_iter::Integer = 1000`: Maximum number of iterations.
- `opt_tol::Real = 1e-4`: Stop when `|θ| < opt_tol`, strictly.
- `max_time::Real = 3600.0`: Maximum time in seconds.
- `print_interval::Integer = 1`: Print interval.
- `store_level::Symbol = :none`: Traces kept in the result. `:none` keeps none; `:low` keeps
  `Fval_trace`, `abs_theta_trace` and `norm_progress_trace`; `:medium` adds
  `x_trace`; `:high` is currently the same as `:medium`.
- `subproblem_tol::Union{Nothing,Real} = nothing`: Tolerance of the subproblem solver; `nothing` means `sqrt(eps(T))` for the element type `T` of `x0`.

# Returns
- `CondGOptions`: A public configuration object for the CondG solver.
"""
function CondG_options(; verbose=1, max_iter=1000, opt_tol=1e-4, max_time=3600.0, print_interval=1, store_level=:none, subproblem_tol=nothing)
    return CondGOptions(verbose, max_iter, opt_tol, max_time, print_interval, store_level, subproblem_tol)
end

function _validate_condg_options(options::CondGOptions)
    options.max_iter >= 0 || throw(ArgumentError("`max_iter` must be nonnegative."))
    !isnan(options.max_time) && options.max_time >= 0.0 || throw(ArgumentError("`max_time` must be nonnegative or Inf."))
    options.print_interval > 0 || throw(ArgumentError("`print_interval` must be positive."))
    options.store_level in STORE_LEVELS ||
        throw(ArgumentError("The store level is not supported: $(options.store_level)"))
    _check_subproblem_tol(options.subproblem_tol)
    return options
end

function _convert_condg_options(::Type{T}, options::CondGOptions) where {T<:AbstractFloat}
    opt_tol = T(options.opt_tol)

    isfinite(opt_tol) && opt_tol >= zero(T) || throw(ArgumentError("`opt_tol` must be finite and nonnegative."))

    return CondGParams{T}(
        options.verbose,
        options.max_iter,
        opt_tol,
        Float64(options.max_time),
        options.print_interval,
        options.store_level,
        options.subproblem_tol === nothing ? sqrt(eps(T)) : T(options.subproblem_tol),
    )
end

"""
    CondG(evalf, evalJf, x0, options=CondG_options(); h=nothing, lb=nothing, ub=nothing,
          linesearch=BackTracking(), callback=noop_callback)

Solve a composite multi-objective optimization problem using the Conditional Gradient (CondG) method.

The problem is defined as:
    min_{x ∈ Ω} F(x) = f(x) + h(x),   Ω = {x : lb ≤ x ≤ ub}

where f: R^n -> R^m is a smooth vector-valued function and h: R^n -> R^m is the convex term given by
the keyword `h` ([`AbstractConvexTerm`](@ref)): `h = nothing` (default) means h = 0, and
[`RobustTerm`](@ref)`(A, delta)` gives the robust term
    h_j(x) = max{<x,z> | z ∈ Z_j},   Z_j = { z ∈ R^n | -δ e ≤ A_j z ≤ δ e }.
The number of objectives m is `length(evalf(x0))`; that evaluation is the first one of the run
(it is counted once in `n_f_evals`).

# Arguments
- `evalf::Function`: Evaluate the objective function f(x).
- `evalJf::Function`: Evaluate the Jacobian of the objective function Jf(x).
- `x0::AbstractVector`: Initial guess.
- `options::CondGOptions`: Options for the solver (see [`CondG_options`]).

# Keywords
- `h::Union{Nothing, AbstractConvexTerm} = nothing`: Convex term h; `nothing` means h = 0. Its
  [`ncomponents`](@ref) must equal `length(evalf(x0))`.
  CondG solves its subproblem with HiGHS, so the epigraph of the term ([`term_epigraph!`](@ref)) must
  be polyhedral.
- `lb`: Lower-bounds vector. If omitted, variables are unbounded below.
- `ub`: Upper-bounds vector. If omitted, variables are unbounded above.
- `callback::Function`: Called after a nonconverged outer iteration as `callback(iter, result)`. Return exactly `true` to stop.
- `linesearch = BackTracking()`: Line search along `d = p - x`, from
  MultiObjectiveLineSearches, configured once in the element type of `x0`.
  Steps must not exceed 1: a larger `maxstep` or initial step raises
  `ArgumentError` before any evaluation.

# Returns
- `result::OptimResult`: Optimization result containing solution `x`, objective values `Fval`, and other statistics.

# Throws
- `ArgumentError`: invalid options, bounds of the wrong length or type, `evalf(x0)` empty, or a term
  `h` whose number of components differs from `length(evalf(x0))` (or, for a `RobustTerm`, whose
  matrices are not `n × n`). A `RobustTerm` given in another element type is rebuilt in the element
  type of `x0` and may throw the errors of its constructor.
"""
function CondG(evalf::Function, evalJf::Function,
    x0::AbstractVector{T}, options::CondGOptions=CondG_options();
    h=nothing,
    lb=nothing,
    ub=nothing,
    callback=noop_callback,
    linesearch=BackTracking()) where {T<:AbstractFloat}

    start_time = time()
    params = _convert_condg_options(T, options)
    x0_vec = Vector{T}(x0)
    # Reject an invalid line search before evaluating f; the run configures it again with m.
    configure_linesearch(linesearch, (Fy, y) -> nothing, T, length(x0_vec), 1)

    # Bounds, F0 = evalf(x0), m = length(F0) and the convex term in the element type T
    (; m, lb_vec, ub_vec, F0, term) = _prepare_composite_problem(evalf, x0_vec, h, lb, ub)

    # Create result structure
    result = OptimResult(x0_vec, fill(T(NaN), m))

    function f!(f, x)
        result.n_f_evals += 1
        f .= evalf(x)
        return f
    end

    function Jf!(Jf, x)
        result.n_Jf_evals += 1
        Jf .= evalJf(x)
        return Jf
    end

    # h(x) = (h_1(x), ..., h_m(x)) of the convex term; h = 0 without one
    h!(hx, x) = _evaluate_term!(hx, term, x)

    function subproblem(x, JF, h, method::Symbol)
        if method == :condg
            # HiGHS time limit: the time left of max_time, at most the former 5 s
            return subproblem_condg(x, JF, h, term, lb_vec, ub_vec; tol=params.subproblem_tol, verbose=params.verbose,
                                    max_time=_subproblem_time_limit(params.max_time, start_time, 5.0))
        elseif method == :proxgrad
            return subproblem_proxgrad(x, JF, h, term, lb_vec, ub_vec; tol=params.subproblem_tol, verbose=params.verbose)
        elseif method == :pdfpm
            return subproblem_pdfpm(x, JF, h, term, lb_vec, ub_vec; tol=params.subproblem_tol, verbose=params.verbose)
        else
            error("The subproblem method is not supported: $method")
        end
    end

    _CondG_optimize!(result, f!, Jf!, h!, m, subproblem, params, callback; linesearch, total_start_time=start_time, F0)
    return result
end

"""
    _CondG_optimize!(result, f!, Jf!, h!, m, subproblem, options, callback; linesearch, F0=nothing)

Internal function that implements the CondG algorithm. `F0`, when given, is `f(x0)` and replaces
the first evaluation of `f!` (see `_initial_f!`).
"""
function _CondG_optimize!(result::OptimResult, f!::Function, Jf!::Function, h!::Function, m::Int, subproblem::Function, options::CondGParams{T}, callback::Function; linesearch, total_start_time=time(), F0=nothing) where {T<:AbstractFloat}
    result.status = :running
    result.message = "Optimization in progress"

    # Initialize optimization
    x = copy(result.x)
    n = length(x)

    Fx = zeros(T, m)
    JF = zeros(T, m, n)
    h  = zeros(T, m)

    # Preallocated buffers for line search evaluations F(y) = f(y) + h(y)
    Fx_ls = zeros(T, m)
    h_ls  = zeros(T, m)

    # Start timing to check for maximum time
    start_time = time()

    # Composite objective F(y) = f(y) + h(y) for the line search: fill Fy and
    # return nothing, or return the failure message
    function F!(Fy, y)
        try
            f!(Fx_ls, y)
            success, message = h!(h_ls, y)
            success || return "Evaluation of h failed: " * message
            Fy .= Fx_ls .+ h_ls
            return nothing
        catch e
            # Preserve the existing policy for evaluator exceptions in the search.
            return "Error evaluating F: " * string(e)
        end
    end
    # Prepare the line search once per run, before any evaluation
    ls = configure_linesearch(linesearch, F!, T, n, m)

    if options.verbose > 0
        print_optimizer_header("CondG", options, n, m)
    end

    # Compute F and JF
    _initial_f!(f!, Fx, x, F0, result)
    Jf!(JF, x)
    success, message = h!(h, x)

    # Check if h! failed
    if !success
        return _finalize_optimization!(result, options, total_start_time, :evaluation_failure,
                                       "Evaluation of h failed: " * message)
    end

    if !all(isfinite, Fx) || !all(isfinite, JF) || !all(isfinite, h)
        return _finalize_optimization!(result, options, total_start_time, :numerical_failure,
                                       "Nonfinite initial objective or Jacobian")
    end
    result.Fval .= Fx .+ h
    result.F_init .= result.Fval

    # Solve the subproblem
    start_subproblem_time = time()
    theta, p, success, message = subproblem(x, JF, h, :condg)
    result.subproblem_time += time() - start_subproblem_time
    if !success
        return _finalize_optimization!(result, options, total_start_time, :subproblem_failure,
                                       "The subproblem of CondG failed: " * message)
    end
    if !isfinite(T(theta)) || !all(isfinite, p)
        return _finalize_optimization!(result, options, total_start_time, :numerical_failure,
                                       "The subproblem of CondG returned nonfinite theta or p (theta=$theta)")
    end

    update!(result, x=x, abs_theta=abs(theta), Fval=Fx + h, norm_progress=T(NaN), store_level=options.store_level)
    result.F_init .= result.Fval

    if options.verbose > 0
        if result.iter == 0 || (result.iter % options.print_interval == 0)
            print_table(result)
        end
    end

    # Stopping criterion
    if result.abs_theta < options.opt_tol
        return _finalize_optimization!(result, options, total_start_time, :optimality_tolerance,
                                       "Solution found at initial point with |θ_CondG| < $(options.opt_tol)")
    end

    # Direction and line-search buffers (reused)
    d = similar(x)
    F_trial = zeros(T, m)
    slopes = zeros(T, m)

    for iter in 1:options.max_iter
        if time() - start_time >= options.max_time
            return _finalize_optimization!(result, options, total_start_time, :max_time,
                                           "Maximum time reached $(options.max_time)")
        end

        # x is critical when θ = 0; the line search needs a finite, nonzero θ
        if iszero(T(theta))
            return _finalize_optimization!(result, options, total_start_time, :optimality_tolerance,
                                           "The solution was found with |θ_CondG| = 0")
        elseif !isfinite(T(theta))
            return _finalize_optimization!(result, options, total_start_time, :numerical_failure,
                                           "The subproblem of CondG returned θ = $theta")
        end

        # Define the search direction (reuse buffer)
        d .= p .- x

        # Compute the step size
        ls_result = perform_linesearch!(ls, x, JF, d, theta, result.Fval, slopes)

        # An evaluation failure already carries its message
        if !ls_result.success
            status = ls_result.reason === :evaluation_failure ? :evaluation_failure : :line_search_failure
            message = ls_result.reason === :evaluation_failure ? ls_result.message :
                      "Line search failed: " * ls_result.message
            return _finalize_optimization!(result, options, total_start_time, status, message)
        end

        # Accept the trial point; the result arrays belong to the search
        x .= ls_result.x_trial
        F_trial .= ls_result.F_trial

        norm_progress = T(norm(x - result.x, Inf) / max(1, norm(result.x, Inf)))

        # Compute F and JF
        f!(Fx, x)
        Jf!(JF, x)
        # Reduces the cost of calling h!: h .= F_trial - Fx (in-place)
        h .= F_trial
        h .-= Fx

        if !all(isfinite, Fx) || !all(isfinite, JF) || !all(isfinite, h)
            return _finalize_optimization!(result, options, total_start_time, :numerical_failure,
                                           "Nonfinite objective or Jacobian after the accepted step")
        end

        # Solve the subproblem
        start_subproblem_time = time()
        theta, p, success, message = subproblem(x, JF, h, :condg)
        result.subproblem_time += time() - start_subproblem_time
        if !success
            return _finalize_optimization!(result, options, total_start_time, :subproblem_failure,
                                           "The subproblem of CondG failed: " * message)
        end
        if !isfinite(T(theta)) || !all(isfinite, p)
            return _finalize_optimization!(result, options, total_start_time, :numerical_failure,
                                           "The subproblem of CondG returned nonfinite theta or p (theta=$theta)")
        end

        # Update
        update!(result, x=x, Fval=F_trial, abs_theta=abs(theta), norm_progress=norm_progress, iter=iter, store_level=options.store_level)

        if options.verbose > 0
            if result.iter == 0 || (result.iter % options.print_interval == 0)
                print_table(result)
            end
        end

        # Stopping criterion
        if result.abs_theta < options.opt_tol
            return _finalize_optimization!(result, options, total_start_time, :optimality_tolerance,
                                           "The solution was found using |θ_CondG| < $(options.opt_tol)")
        end

        abort = callback(iter, result)

        # External interruption
        if abort === true
            return _finalize_optimization!(result, options, total_start_time, :callback,
                                           "Interrupted by callback")
        end
    end

    # Only exhaustion reaches this epilogue; other causes return above.
    return _finalize_optimization!(result, options, total_start_time, :max_iter,
                                   "Maximum number of iterations reached $(options.max_iter)")
end
