"""
    subproblem_proxgrad(x, Jf, h, term, lb, ub; kw...)

Solve the proximal subproblem at point `x`.

This function handles two cases:

**Without a term (`term === nothing`, or a `RobustTerm` with δ = 0, where h = 0 exactly):**
    min τ + (σ/2)||u - x||^2
    s.t.
    <∇f_j(x), u - x> ≤ τ,   (∀ j)
    lb ≤ u ≤ ub

**With a term:**
    min τ + (σ/2)||u - x||^2
    s.t.
    <∇f_j(x), u - x> + (t_j - h_j) ≤ τ,   (∀ j)
    t_j ≥ h_j(u) by the constraints of `term_epigraph!(model, term, j, u)`
    lb ≤ u ≤ ub

# Arguments
- `x::AbstractVector`: Current point.
- `Jf::AbstractMatrix`: Jacobian of `f` at `x`.
- `h::AbstractVector`: Value of `h` at `x`.
- `term::Union{Nothing, AbstractConvexTerm}`: The convex term, or `nothing` for `h = 0`.
- `lb::AbstractVector`, `ub::AbstractVector`: Bounds of `u`.

# Keywords
- `sigma::Real`: Proximal parameter σ.
- `tol::Real`: Tolerance.
- `max_iter::Integer`: Maximum number of iterations.
- `max_time::Real`: Maximum execution time.
- `verbose::Integer`: Verbosity level.
- `warm_start::Union{Nothing, AbstractVector}`: Initial guess for `u`.
- `solver_cache::Union{Nothing, Model}`: Reusable JuMP model.

# Returns
- `theta::T`: Modeled objective value: `τ* + (σ/2)||u* - x||^2`.
- `u::Vector{T}`: Solution vector.
- `success::Bool`: Whether the solver converged.
- `message::String`: Status message.
"""
function subproblem_proxgrad(x::AbstractVector{T}, Jf::AbstractMatrix{T}, h::AbstractVector{T},
                             term::Union{Nothing, AbstractConvexTerm},
                             lb::AbstractVector, ub::AbstractVector;
                             sigma::T = one(T),
                             tol::T = sqrt(eps(T)),
                             max_iter::Int = 3000,
                             max_time::Real = 5.0,
                             verbose::Int = 0,
                             warm_start::Union{Nothing, AbstractVector{T}} = nothing,
                             solver_cache::Union{Nothing, Model} = nothing) where {T<:AbstractFloat}

    # -- light checks --
    if !(isfinite(sigma) && sigma ≥ T(0)) || any(!isfinite, x) ||
       any(!isfinite, Jf) || any(!isfinite, h)
        return convert(T, NaN), fill(convert(T, NaN), length(x)), false, "Invalid input"
    end

    # shortcuts and axes
    Iu = eachindex(x)
    m  = length(h)

    # -- (Re)creates model --
    model = solver_cache === nothing ? Model(Ipopt.Optimizer) : (empty!(solver_cache); solver_cache)
    if verbose > 0; unset_silent(model); else; set_silent(model); end
    set_optimizer_attribute(model, "print_level", verbose)
    set_optimizer_attribute(model, "max_iter", max_iter)
    set_optimizer_attribute(model, "max_cpu_time", float(max_time))
    set_optimizer_attribute(model, "tol", max(tol, 1e-14))
    set_optimizer_attribute(model, "constr_viol_tol", max(tol, 1e-14))
    set_optimizer_attribute(model, "acceptable_tol", max(10*tol, 1e-12))
    set_optimizer_attribute(model, "nlp_scaling_method", "gradient-based")
    set_optimizer_attribute(model, "mu_strategy", "adaptive")
    set_optimizer_attribute(model, "honor_original_bounds", "yes")

    # -- variables --
    @variable(model, tau)
    @variable(model, lb[i] <= u[i in Iu] <= ub[i])

    # d = u - x (for the proximal term)
    @variable(model, d[i in Iu])
    @constraint(model, [i in Iu], d[i] == u[i] - x[i])

    # warm-start (if feasible)
    if warm_start !== nothing && length(warm_start) == length(Iu)
        for i in Iu
            v = warm_start[i]
            if lb[i] <= v <= ub[i]
                set_start_value(u[i], v)
            end
        end
    end

    # objective: τ + (σ/2)‖d‖²
    @objective(model, Min, tau + 0.5*sigma*sum(d[i]^2 for i in Iu))

    # -- h_j is omitted only where it is absent or vanishes identically (RobustTerm with δ = 0) --
    if _without_term(term)
        # ⟨∇f_j(x), d⟩ ≤ τ
        for j in 1:m
            grad_j = view(Jf, j, axes(Jf,2))
            @constraint(model, sum(grad_j[i] * d[i] for i in Iu) <= tau)
        end
    else
        # General case: the epigraph t_j ≥ h_j(u) of each component
        for j in 1:m
            tj = term_epigraph!(model, term, j, u)

            # ⟨∇f_j(x), d⟩ + (t_j - h_j) ≤ τ
            grad_j = view(Jf, j, axes(Jf,2))
            @constraint(model, sum(grad_j[i]*d[i] for i in Iu) + (tj - h[j]) <= tau)
        end
    end

    # -- solve --
    # An exception of Ipopt or JuMP is a failure of the subproblem.
    status = try
        optimize!(model)
        termination_status(model)
    catch e
        e isa InterruptException && rethrow()
        return convert(T, NaN), [T(NaN) for _ in Iu], false, "Ipopt: exception " * _exception_summary(e)
    end

    if status in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED, MOI.ALMOST_OPTIMAL, MOI.ALMOST_LOCALLY_SOLVED)
        τ = convert(T, value(tau))
        ū = [convert(T, value(u[i])) for i in Iu]
        θ = τ + 0.5*sigma*sum((ū[i] - x[i])^2 for i in Iu)
        return θ, ū, true, string(status)
    elseif status == MOI.INFEASIBLE
        return convert(T, Inf), [T(NaN) for _ in Iu], false, "Infeasible"
    else
        return convert(T, NaN), [T(NaN) for _ in Iu], false, string(status)
    end
end