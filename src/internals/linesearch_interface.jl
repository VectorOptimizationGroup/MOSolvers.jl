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
