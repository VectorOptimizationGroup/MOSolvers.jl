# Line search of CondG and ProxGrad, built on MultiObjectiveLineSearches.

"""
    configure_linesearch(linesearch, F!, ::Type{T}, n, m) where {T}

Prepare `linesearch` for a CondG or ProxGrad run with element type `T`, `n`
variables and `m` objectives, where `F!(Fy, y)` fills `Fy` with the objective
values at `y` and returns `nothing`, or returns a message on failure. Nothing is
evaluated. These solvers search along `d = p - x`, so steps must not exceed one:
a larger `maxstep` or initial step raises `ArgumentError`, as do invalid options.
"""
function configure_linesearch(linesearch::BackTracking, F!, ::Type{T}, n::Integer, m::Integer) where {T<:AbstractFloat}
    linesearch.maxstep <= 1 && linesearch.initial_step.alpha <= 1 ||
        throw(ArgumentError("CondG and ProxGrad search along p - x: the `maxstep` and initial step of `linesearch` must not exceed 1."))
    # Finite prototypes fix the element type and the axes; their values are not used.
    return MultiObjectiveLineSearches.configure_linesearch(linesearch, F!, zeros(T, n), zeros(T, m))
end

configure_linesearch(::Wolfe, F!, ::Type{T}, n::Integer, m::Integer) where {T<:AbstractFloat} =
    throw(ArgumentError("CondG and ProxGrad accept only `BackTracking`: `Wolfe` needs the derivatives of " *
                        "the objective along the search, and these solvers search along p - x with steps " *
                        "of at most 1 on a composite objective f + h."))

function configure_linesearch(linesearch, F!, ::Type{T}, n::Integer, m::Integer) where {T<:AbstractFloat}
    throw(ArgumentError("Unsupported line-search specification of type $(typeof(linesearch))."))
end

"""
    perform_linesearch!(ls, x, JF, d, theta, Fx, slopes)

Search along `d = p - x` from `x`, where `Fx` holds the objective values at `x`.
The slopes `JF*d` are written to `slopes`, and the decrease factor is
`-abs(theta)`, so `theta` must be finite and nonzero.

Returns the `LineSearchResult` of MultiObjectiveLineSearches. On success, its
`x_trial` and `F_trial` hold the accepted point and objective values; they are
buffers of `ls`, so copy them before the next search.
"""
function perform_linesearch!(ls, x, JF, d, theta, Fx, slopes)
    mul!(slopes, JF, d)
    return MultiObjectiveLineSearches.perform_linesearch!(ls, x, d, Fx; slopes, factor=-abs(theta))
end

"""
    check_steepest_descent_linesearch(linesearch, options)

Reject, before any evaluation, a line search that SteepestDescent cannot use: not a
`BackTracking` or `Wolfe`, or whose `[minstep, maxstep]` does not contain 1 and, when
`options.initial_step === :bb`, the interval `[bb_min, bb_max]` of the Barzilai–Borwein step.
`Wolfe` has no nonmonotone reference, so it also requires `options.memory == 0`.
"""
function check_steepest_descent_linesearch(linesearch::Union{BackTracking,Wolfe}, options)
    lo, hi = linesearch.minstep, linesearch.maxstep
    lo <= 1 <= hi || throw(ArgumentError("The `[minstep, maxstep]` of `linesearch` must contain 1."))
    options.initial_step === :bb && !(lo <= options.bb_min && options.bb_max <= hi) &&
        throw(ArgumentError("The `[minstep, maxstep]` of `linesearch` must contain `[bb_min, bb_max]`."))
    linesearch isa Wolfe && options.memory > 0 &&
        throw(ArgumentError("`Wolfe` has no nonmonotone reference: use `memory = 0` or `BackTracking`."))
    return nothing
end

check_steepest_descent_linesearch(linesearch, options) =
    throw(ArgumentError("Unsupported line-search specification of type $(typeof(linesearch))."))

"""
    configure_steepest_descent_linesearch(linesearch, F!, VD!, ::Type{T}, n, m)

Prepare a `linesearch` accepted by `check_steepest_descent_linesearch` in the element type `T`.
`F!(Fy, y)` evaluates the objectives; `VD!(Fy, Dy, y, d)` evaluates the objectives and their
directional derivatives `JF(y)·d`, and is used only by `Wolfe`.
"""
configure_steepest_descent_linesearch(linesearch::BackTracking, F!, VD!, ::Type{T}, n::Integer,
                                      m::Integer) where {T<:AbstractFloat} =
    MultiObjectiveLineSearches.configure_linesearch(linesearch, F!, zeros(T, n), zeros(T, m))

configure_steepest_descent_linesearch(linesearch::Wolfe, F!, VD!, ::Type{T}, n::Integer,
                                      m::Integer) where {T<:AbstractFloat} =
    MultiObjectiveLineSearches.configure_linesearch(linesearch, F!, zeros(T, n), zeros(T, m);
                                                    value_derivative! = VD!)

"""
    WolfeEvaluator(f!, Jf!, ::Type{T}, n, m)

`value_derivative!` callback of `Wolfe` for the solvers that receive the whole Jacobian from
the user. `(evaluator)(Fy, Dy, y, d)` evaluates `F(y)` with `f!(Fy, y)` and `JF(y)` with
`Jf!(J, y)` (both count their calls), writes `Dy = JF(y)·d` and returns `nothing`; if either
throws, it returns the message "Error evaluating F or its Jacobian: …". The Jacobian of the last
evaluated `y` stays in `JF_cache`, with `y` in `y_cache` (`NaN` after a failure), so the accepted
step can reuse it through [`cached_jacobian!`](@ref).
"""
struct WolfeEvaluator{T<:AbstractFloat,F,J}
    f!::F
    Jf!::J
    JF_cache::Matrix{T}
    y_cache::Vector{T}
end

WolfeEvaluator(f!, Jf!, ::Type{T}, n::Integer, m::Integer) where {T<:AbstractFloat} =
    WolfeEvaluator{T,typeof(f!),typeof(Jf!)}(f!, Jf!, zeros(T, m, n), fill(T(NaN), n))

function (evaluator::WolfeEvaluator{T})(Fy, Dy, y, dir) where {T}
    evaluator.y_cache .= T(NaN)
    try
        evaluator.f!(Fy, y)
        evaluator.Jf!(evaluator.JF_cache, y)
    catch e
        return "Error evaluating F or its Jacobian: " * string(e)
    end
    evaluator.y_cache .= y
    mul!(Dy, evaluator.JF_cache, dir)
    return nothing
end

"""
    cached_jacobian!(JF, evaluator::WolfeEvaluator, x) -> Bool

Copy into `JF` the Jacobian of the last point evaluated by `evaluator` when that point equals
`x`, and return whether it did. Nothing is evaluated.
"""
function cached_jacobian!(JF, evaluator::WolfeEvaluator, x)
    evaluator.y_cache == x || return false
    JF .= evaluator.JF_cache
    return true
end

"""
    check_conjugate_gradient_linesearch(linesearch, params)

Reject, before any evaluation, a line search that ConjugateGradient cannot use: not a `Wolfe`
(`BackTracking` gives neither the strong Wolfe conditions nor the directional derivatives at
the accepted point that the β rules need), a `Wolfe` whose `condition` is not the one of the β
rule (`:tolerance` for the rules with the sufficient descent test, `:strong` for the others), or
one whose `minstep` exceeds `params.initial_step_min` or 1 in the element type of `params` (every
initial step of the solver is then in `[minstep, maxstep]`).
"""
function check_conjugate_gradient_linesearch(linesearch::Wolfe, params)
    T = typeof(params.initial_step_min)
    if params.beta in CONJUGATE_GRADIENT_TESTED_BETAS
        linesearch.condition === :tolerance ||
            throw(ArgumentError("ConjugateGradient with `beta = :$(params.beta)` requires the Wolfe conditions " *
                                "with an upper tolerance: use `Wolfe(condition = :tolerance)`. With `beta` in " *
                                "$(CONJUGATE_GRADIENT_SEARCH_BETAS), the option `search_condition = :strong` " *
                                "(the default) then gives the strong Wolfe conditions."))
    else
        linesearch.condition === :strong ||
            throw(ArgumentError("ConjugateGradient with `beta = :$(params.beta)` requires the strong Wolfe conditions: " *
                                "use `Wolfe(condition = :strong)`."))
    end
    T(linesearch.minstep) <= min(params.initial_step_min, one(T)) ||
        throw(ArgumentError("The `minstep` of `linesearch` must not exceed `initial_step_min` nor 1."))
    return nothing
end

check_conjugate_gradient_linesearch(::BackTracking, params) =
    throw(ArgumentError("ConjugateGradient requires `Wolfe`: the β rules need a curvature condition " *
                        "and the directional derivatives at the accepted point, which `BackTracking` " *
                        "does not give."))

check_conjugate_gradient_linesearch(linesearch, params) =
    throw(ArgumentError("Unsupported line-search specification of type $(typeof(linesearch))."))

"""
    configure_conjugate_gradient_linesearch(linesearch::Wolfe, F!, evaluator, ::Type{T}, n, m)

Prepare a `linesearch` accepted by `check_conjugate_gradient_linesearch` in the element type
`T`, with `evaluator` (a [`WolfeEvaluator`](@ref)) as `value_derivative!`.
"""
configure_conjugate_gradient_linesearch(linesearch::Wolfe, F!, evaluator, ::Type{T}, n::Integer,
                                        m::Integer) where {T<:AbstractFloat} =
    MultiObjectiveLineSearches.configure_linesearch(linesearch, F!, zeros(T, n), zeros(T, m);
                                                    value_derivative! = evaluator)
