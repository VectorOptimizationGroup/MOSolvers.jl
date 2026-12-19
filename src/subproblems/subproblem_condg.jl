"""
    subproblem_condg(x, Jf, h, term, lb, ub; kw...)

Solve the CondG linear subproblem at point `x`.

This function handles two cases:

**Without a term (`term === nothing`, or a `RobustTerm` with δ = 0, where h = 0 exactly):**
    min τ
    s.t.
    <∇f_j(x), u - x> ≤ τ,   (∀ j)
    lb ≤ u ≤ ub

**With a term:**
    min τ
    s.t.
    <∇f_j(x), u - x> + (t_j - h_j) ≤ τ,   (∀ j)
    t_j ≥ h_j(u) by the constraints of `term_epigraph!(model, term, j, u)`
    lb ≤ u ≤ ub

The epigraph must be polyhedral (HiGHS solves a linear program). For `RobustTerm` it is
`A_j' w_j = u`, `w_j ≥ 0`, `t_j = <b_j, w_j>` with `A_j = [Ã_j; -Ã_j]` and `b_j = δe`.

# Arguments
- `x::AbstractVector`: Current point.
- `Jf::AbstractMatrix`: Jacobian of `f` at `x`.
- `h::AbstractVector`: Value of `h` at `x`.
- `term::Union{Nothing, AbstractConvexTerm}`: The convex term, or `nothing` for `h = 0`.
- `lb::AbstractVector`, `ub::AbstractVector`: Bounds of `u`.

# Keywords
- `tol::Real`: Feasibility tolerances of HiGHS, at least `1e-10`, the smallest it accepts.
- `max_iter::Integer`: Maximum number of iterations.
- `max_time::Real`: Time limit of HiGHS, in seconds (`CondG` passes the time left of its
  `max_time`, at most 5).
- `verbose::Integer`: Verbosity level.
- `solver_cache::Union{Nothing, Model}`: Reusable JuMP model.
- `presolve::String`: HiGHS presolve option ("on", "off", "auto").

# Returns
- `tau::T`: Optimal objective value.
- `u::Vector{T}`: Solution vector.
- `success::Bool`: Whether the solver converged.
- `message::String`: Status message.
"""
function subproblem_condg(x::AbstractVector{T}, Jf::AbstractMatrix{T}, h::AbstractVector{T},
                          term::Union{Nothing, AbstractConvexTerm},
                          lb::AbstractVector, ub::AbstractVector;
                          tol::T = sqrt(eps(T)),
                          max_iter::Int = 10_000,
                          max_time::Real = 5.0,
                          verbose::Int = 0,
                          solver_cache::Union{Nothing, Model} = nothing,
                          presolve::String = "on") where {T<:AbstractFloat}

    # -----------------------
    # Lightweight input checks
    # -----------------------
    if any(!isfinite, x) || any(!isfinite, Jf) || any(!isfinite, h)
        return convert(T, NaN), fill(convert(T, NaN), length(x)), false, "Invalid input"
    end

    # Index set aligned with lb/ub/x
    Iu = eachindex(lb)
    m  = length(h)

    # h is omitted only where it is absent or vanishes identically (RobustTerm with δ = 0)
    all_h_zero = _without_term(term)

    # -----------------------
    # Build (or reuse) model
    # -----------------------
    model = solver_cache === nothing ? Model(HiGHS.Optimizer) : (empty!(solver_cache); solver_cache)

    # Verbosity
    if verbose <= 2
        set_silent(model)
        set_optimizer_attribute(model, "output_flag", false)
        set_optimizer_attribute(model, "log_to_console", false)
    else
        unset_silent(model)
        set_optimizer_attribute(model, "output_flag", true)
        set_optimizer_attribute(model, "log_to_console", true)
    end

    # Resource limits & tolerances (HiGHS uses Float64 internally)
    set_optimizer_attribute(model, "simplex_iteration_limit", max_iter)
    set_optimizer_attribute(model, "ipm_iteration_limit",      max_iter)
    set_optimizer_attribute(model, "time_limit",               float(max_time))
    # 1e-10 is the smallest value HiGHS accepts for these options
    pf_tol = Float64(max(tol, T(1e-10)))
    df_tol = Float64(max(tol, T(1e-10)))
    set_optimizer_attribute(model, "primal_feasibility_tolerance", pf_tol)
    set_optimizer_attribute(model, "dual_feasibility_tolerance",   df_tol)
    set_optimizer_attribute(model, "presolve", presolve)

    # -----------------------
    # Variables & objective
    # -----------------------
    @variable(model, tau)
    @variable(model, lb[i] <= u[i in Iu] <= ub[i])
    @objective(model, Min, tau)

    # -----------------------
    # Constraints
    # -----------------------
    if all_h_zero
        # Special model: only ⟨∇f_j(x), u - x⟩ ≤ τ for all j
        for j in 1:m
            grad_j = view(Jf, j, axes(Jf, 2))
            @constraint(model, dot(grad_j, [u[i] - x[i] for i in Iu]) <= tau)
        end
    else
        # General model: the epigraph t_j ≥ h_j(u) of each component
        for j in 1:m
            tj = term_epigraph!(model, term, j, u)

            # ⟨∇f_j(x), u - x⟩ + (t_j - h_j) ≤ τ
            grad_j = view(Jf, j, axes(Jf, 2))
            @constraint(model,dot(grad_j, [u[i] - x[i] for i in Iu]) + (tj - h[j]) <= tau)
        end
    end

    # -----------------------
    # Solve & status handling
    # -----------------------
    # An exception of HiGHS or JuMP (e.g. data HiGHS refuses) is a failure of the subproblem.
    status = try
        optimize!(model)
        termination_status(model)
    catch e
        e isa InterruptException && rethrow()
        return convert(T, NaN), [T(NaN) for _ in Iu], false, "HiGHS: exception " * _exception_summary(e)
    end

    if status in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED, MOI.ALMOST_OPTIMAL, MOI.ALMOST_LOCALLY_SOLVED)
        tau_val = convert(T, value(tau))
        u_val   = [convert(T, value(u[i])) for i in Iu]
        return tau_val, u_val, true, string(status)
    elseif status == MOI.INFEASIBLE
        return convert(T, Inf), [T(NaN) for _ in Iu], false, "Infeasible"
    else
        return convert(T, NaN), [T(NaN) for _ in Iu], false, string(status)
    end
end