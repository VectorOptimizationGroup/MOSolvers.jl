"""
    MOSolvers

A package for Multi-Objective Optimization using descent methods.

# Solvers
- [`CondG`]: Conditional Gradient Method.
- [`ProxGrad`]: Proximal Gradient Method.
- [`PDFPM`]: Partially Derivative-Free Proximal Method.
- [`SteepestDescent`]: Multiobjective steepest descent method.

# Convex term
`CondG`, `ProxGrad` and `PDFPM` minimize `F = f + h` over the box `lb ≤ x ≤ ub`; the keyword `h`
takes a convex term ([`AbstractConvexTerm`], built-in [`RobustTerm`]) or `nothing` for `h = 0`.

# Configuration
Each solver has a corresponding options constructor:
- [`CondG_options`]
- [`ProxGrad_options`]
- [`PDFPM_options`]
- [`SteepestDescent_options`]

`CondG`, `ProxGrad` and `SteepestDescent` take their line search from MultiObjectiveLineSearches;
`BackTracking`, `InitialStatic` and `Wolfe` are reexported. `Wolfe` is accepted only by
`SteepestDescent`.
"""
module MOSolvers

    using NLPModels
    using LinearAlgebra
    using SparseArrays
    using JuMP, HiGHS, Ipopt
    using Printf
    import MultiObjectiveLineSearches
    using MultiObjectiveLineSearches: BackTracking, InitialStatic, Wolfe

    # Include auxiliary functions
    include("utils/solver_utils.jl")
    include("internals/termination.jl")
    include("utils/input_conversion.jl")
    include("internals/linesearch_interface.jl")
    include("utils/convex_term.jl")

    # Include subproblems
    include("subproblems/subproblem_condg.jl")
    include("subproblems/subproblem_proxgrad.jl")
    include("subproblems/subproblem_pdfpm.jl")
    include("subproblems/subproblem_steepest_descent.jl")

    # Include solvers
    include("solvers/condg.jl")
    include("solvers/proxgrad.jl")
    include("solvers/pdfpm.jl")
    include("solvers/steepest_descent.jl")

    include("internals/display.jl")

    # Export solvers
    export CondG, CondG_options, ProxGrad, ProxGrad_options, PDFPM, PDFPM_options
    export SteepestDescent, SteepestDescent_options
    export converged

    # Reexport the line-search configurations (BackTracking: CondG, ProxGrad, SteepestDescent;
    # Wolfe: SteepestDescent)
    export BackTracking, InitialStatic, Wolfe

    # Export the convex term h of F = f + h and its protocol
    export AbstractConvexTerm, RobustTerm, ncomponents, term_value!, term_epigraph!, h_matrix_diagnostics
end
